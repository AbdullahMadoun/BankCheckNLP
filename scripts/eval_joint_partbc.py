"""Joint Part B + Part C reranking pipeline.

For each check:
  1. Run Part B on the courtesy patch to obtain top-K integer hypotheses and their log-probs.
  2. For each hypothesis integer, generate canonical Arabic legal-amount strings.
  3. Score each legal string against the legal patch using Part C's CTC.
  4. Pick the integer with the highest joint score:
        joint = α · logP_B(digit_string) + (1 - α) · logP_C(legal_string)

Reports:
  - Integer-match accuracy at K=1 (Part B greedy baseline).
  - Integer-match accuracy with joint reranking at various K.
  - Mean log-prob delta when reranker overrides Part B.
  - Cases where Part C corrected a wrong Part B prediction (and the inverse).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from PIL import Image

# Setup module path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from partb.beam import prefix_beam_topk
from partb.dataset import IMG_HEIGHT as IMG_H_B
from partb.dataset import IMG_MAX_WIDTH as IMG_W_B
from partb.dataset import MEAN as MEAN_B
from partb.dataset import STD as STD_B
from partb.decode import sanitize_amount
from partb.model import CRNN as PartBCRNN
from partc.forced_align import compute_logp, score_candidate
from partc.forced_align import load_image_tensor as load_legal_image
from partc.model import CRNN as PartCCRNN
from partc.numgrammar import gen_legal_raw


def load_courtesy_image(image_path: Path) -> torch.Tensor:
    """Loads and preprocesses a courtesy amount image for the Part B model.

    Args:
        image_path: Path to the courtesy amount image.

    Returns:
        A normalized and resized image tensor of shape (1, 1, IMG_H_B, width).
    """
    img = Image.open(image_path).convert("L")
    width, height = img.size
    
    # Resize image to match model's expected height while maintaining aspect ratio
    new_width = max(1, int(round(width * IMG_H_B / height)))
    img = img.resize((new_width, IMG_H_B), Image.BILINEAR)
    
    # Crop if the image width exceeds the maximum allowed width
    if new_width > IMG_W_B:
        img = img.crop((0, 0, IMG_W_B, IMG_H_B))
        
    img_array = np.array(img, dtype=np.uint8)
    tensor = torch.from_numpy(img_array).float().div_(255.0)
    tensor = (tensor - MEAN_B) / STD_B
    
    return tensor.unsqueeze(0).unsqueeze(0)


def parse_digit_string_to_int(digit_string: str) -> Optional[int]:
    """Parses a raw digit string prediction to an integer.

    Args:
        digit_string: The raw string prediction from the Part B model.

    Returns:
        The parsed integer value, or None if the string cannot be parsed.
    """
    clean_string, _ = sanitize_amount(digit_string)
    if not clean_string:
        return None
        
    # Ignore decimal parts for integer comparison
    if "." in clean_string:
        clean_string = clean_string.split(".")[0]
        
    try:
        return int(clean_string)
    except ValueError:
        return None


def load_courtesy_int_map(dataset_root: Path) -> Dict[str, int]:
    """Loads a mapping from file IDs to their ground truth integer amounts.

    Args:
        dataset_root: The root directory of the dataset.

    Returns:
        A dictionary mapping file IDs to their ground truth integers.
    """
    courtesy_dir = dataset_root / "dataset" / "CourtesyAmounts_raw"
    int_map: Dict[str, int] = {}
    
    # Load from raw text files
    if courtesy_dir.exists():
        for text_file in sorted(courtesy_dir.glob("*.txt")):
            for line in text_file.read_text(encoding="utf-8").splitlines():
                if "\t" not in line:
                    continue
                tag, val = line.split("\t", 1)
                file_id = tag.lstrip("C").rsplit(".", 1)[0]
                try:
                    int_map[file_id] = int(val.strip())
                except ValueError:
                    continue
                    
    # Load from test split tokenized file
    test_courtesy_path = dataset_root / "dataset" / "test" / "CourtesyAmounts.txt"
    if test_courtesy_path.exists():
        for line in test_courtesy_path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            tag, toks_str = line.split("\t", 1)
            file_id = tag.lstrip("C").rsplit(".", 1)[0]
            try:
                tokens = ast.literal_eval(toks_str)
            except (ValueError, SyntaxError):
                continue
                
            digits = []
            for token in tokens:
                if token == 10:  # Skip separator/comma
                    continue
                if token == 11:  # Decimal point reached
                    break
                digits.append(token)
                
            if digits:
                try:
                    int_map[file_id] = int("".join(str(d) for d in digits))
                except ValueError:
                    pass
                    
    return int_map


def load_models(
    partb_ckpt: str, partc_ckpt: str, device: str
) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Loads Part B and Part C CRNN models from their checkpoints.

    Args:
        partb_ckpt: Path to the Part B checkpoint.
        partc_ckpt: Path to the Part C checkpoint.
        device: The device to load the models onto ('cpu' or 'cuda').

    Returns:
        A tuple containing the initialized Part B and Part C models in eval mode.
    """
    print(f"Loading Part B from {partb_ckpt}...")
    partb = PartBCRNN()
    state_dict_b = torch.load(partb_ckpt, map_location=device, weights_only=False)
    if "model" in state_dict_b:
        state_dict_b = state_dict_b["model"]
    partb.load_state_dict(state_dict_b)
    partb.eval().to(device)

    print(f"Loading Part C from {partc_ckpt}...")
    partc = PartCCRNN()
    state_dict_c = torch.load(partc_ckpt, map_location=device, weights_only=False)
    if "model" in state_dict_c:
        state_dict_c = state_dict_c["model"]
    partc.load_state_dict(state_dict_c)
    partc.eval().to(device)

    return partb, partc


def score_with_partc(
    partc: torch.nn.Module,
    legal_image_tensor: torch.Tensor,
    candidate_ints: List[Tuple[int, float]],
    alpha: float,
    variants: int,
    reduce_method: str,
) -> int:
    """Scores candidate integers against the legal amount image using Part C.

    Args:
        partc: The Part C CRNN model.
        legal_image_tensor: The legal amount image tensor.
        candidate_ints: A list of (candidate_integer, normalized_log_prob_b) tuples.
        alpha: The weight given to the Part B log-probability.
        variants: The number of spelling variants to generate per integer.
        reduce_method: How to aggregate scores over multiple variants ('max' or 'logsumexp').

    Returns:
        The integer candidate with the highest joint score.
    """
    logp_c_matrix = compute_logp(partc, legal_image_tensor)
    
    scored_candidates: List[Tuple[int, float, float, float]] = []
    
    for candidate_int, logp_b in candidate_ints:
        legal_strings = gen_legal_raw(candidate_int, variants=variants)
        partc_scores = [score_candidate(logp_c_matrix, s) for s in legal_strings]
        valid_scores = [s for s in partc_scores if s != float("-inf")]
        
        if not valid_scores:
            logp_c = float("-inf")
        elif reduce_method == "logsumexp":
            max_score = max(valid_scores)
            logp_c = max_score + math.log(sum(math.exp(s - max_score) for s in valid_scores))
        else:
            logp_c = max(valid_scores)
            
        joint_score = alpha * logp_b + (1 - alpha) * logp_c
        scored_candidates.append((candidate_int, logp_b, logp_c, joint_score))
        
    # Sort candidates by descending joint score and return the top integer
    scored_candidates.sort(key=lambda x: -x[3])
    return scored_candidates[0][0]


def evaluate_pipeline(args: argparse.Namespace) -> None:
    """Runs the full evaluation pipeline for joint Part B + Part C reranking.

    Args:
        args: Parsed command-line arguments.
    """
    partb, partc = load_models(args.partb_ckpt, args.partc_ckpt, args.device)
    int_map = load_courtesy_int_map(ROOT)
    
    manifest_path = ROOT / "dataset" / "patches" / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
        
    samples = manifest["courtesy"].get(args.split, [])
    if args.limit:
        samples = samples[: args.limit]

    # Metrics trackers
    n_total = 0
    correct_greedy = 0
    correct_joint = 0
    correct_oracle_topk = 0
    n_overridden = 0
    n_overridden_correct = 0
    n_overridden_wrong = 0
    skipped = 0
    
    timings: List[float] = []
    failures_b_correct_joint_wrong: List[Tuple[str, int, int, int]] = []
    fixes_b_wrong_joint_correct: List[Tuple[str, int, int, int]] = []

    for i, record in enumerate(samples):
        file_id = record["name"]
        ground_truth_int = int_map.get(file_id)
        
        if ground_truth_int is None:
            skipped += 1
            continue

        courtesy_path = ROOT / record["patch"]
        if not courtesy_path.exists():
            skipped += 1
            continue

        # ---------------------------------------------------------------------
        # 1. Part B Forward Pass
        # ---------------------------------------------------------------------
        x_b = load_courtesy_image(courtesy_path).to(args.device)
        
        start_time = time.time()
        with torch.no_grad():
            logp_b = partb(x_b).squeeze(1)
            
        topk_predictions = prefix_beam_topk(logp_b, k=args.topk)
        
        # Parse top-k predictions into integers and normalize log-probs
        candidate_ints: List[Tuple[int, float]] = []
        seen_ints: Set[int] = set()
        
        for digit_string, log_prob in topk_predictions:
            candidate_int = parse_digit_string_to_int(digit_string)
            if candidate_int is None or candidate_int in seen_ints:
                continue
                
            seen_ints.add(candidate_int)
            normalized_log_prob = log_prob / max(1, len(digit_string))
            candidate_ints.append((candidate_int, normalized_log_prob))
            
        if not candidate_ints:
            skipped += 1
            continue

        # The greedy prediction is the first candidate (highest CTC prob from Part B)
        greedy_int = candidate_ints[0][0]

        # ---------------------------------------------------------------------
        # 2. Part C Reranking
        # ---------------------------------------------------------------------
        legal_path = ROOT / "dataset" / "patches" / "legal" / args.split / f"{file_id}.png"
        
        if not legal_path.exists():
            # Fall back to greedy Part B prediction if legal patch is missing
            joint_int = greedy_int
        else:
            x_c = load_legal_image(legal_path).to(args.device)
            joint_int = score_with_partc(
                partc=partc,
                legal_image_tensor=x_c,
                candidate_ints=candidate_ints,
                alpha=args.alpha,
                variants=args.variants,
                reduce_method=args.reduce,
            )

        timings.append(time.time() - start_time)
        n_total += 1

        # ---------------------------------------------------------------------
        # 3. Metrics Collection
        # ---------------------------------------------------------------------
        if greedy_int == ground_truth_int:
            correct_greedy += 1
        if joint_int == ground_truth_int:
            correct_joint += 1
        if any(c_int == ground_truth_int for c_int, _ in candidate_ints):
            correct_oracle_topk += 1
            
        if joint_int != greedy_int:
            n_overridden += 1
            if joint_int == ground_truth_int:
                n_overridden_correct += 1
                fixes_b_wrong_joint_correct.append(
                    (file_id, ground_truth_int, greedy_int, joint_int)
                )
            elif greedy_int == ground_truth_int:
                n_overridden_wrong += 1
                failures_b_correct_joint_wrong.append(
                    (file_id, ground_truth_int, greedy_int, joint_int)
                )

        # Print progress
        if (i + 1) % 50 == 0:
            print(
                f"  [{i+1}/{len(samples)}]  "
                f"greedy={correct_greedy/max(1, n_total):.2%}  "
                f"joint={correct_joint/max(1, n_total):.2%}  "
                f"oracle@{args.topk}={correct_oracle_topk/max(1, n_total):.2%}  "
                f"overrides={n_overridden}"
            )

    # -------------------------------------------------------------------------
    # 4. Final Report
    # -------------------------------------------------------------------------
    print()
    print(f"=== {args.split} joint Part B+C eval (top-K={args.topk}, α={args.alpha}) ===")
    print(f"  Scored: {n_total}    Skipped: {skipped}")
    print(f"  Part B greedy int-match:        {correct_greedy/max(1, n_total):>6.2%}")
    print(f"  Joint reranked int-match:       {correct_joint/max(1, n_total):>6.2%}")
    print(f"  Oracle top-{args.topk} (any in beam): {correct_oracle_topk/max(1, n_total):>6.2%}")
    print(f"  Overrides (joint ≠ greedy):     {n_overridden}")
    print(f"    → Joint correct, B wrong:     {n_overridden_correct}  (HELPED)")
    print(f"    → B correct, joint wrong:     {n_overridden_wrong}    (HURT)")
    
    if timings:
        avg_time = sum(timings) * 1000 / len(timings)
        print(f"  Avg time / sample: {avg_time:.0f} ms")

    if fixes_b_wrong_joint_correct:
        print("\n=== Sample fixes (Part C rerank corrected Part B) ===")
        for file_id, gt, gr, jt in fixes_b_wrong_joint_correct[:8]:
            print(f"  {file_id}  GT={gt:<8}  partB-greedy={gr:<8}  →  joint={jt}")
            
    if failures_b_correct_joint_wrong:
        print("\n=== Sample failures (Part C rerank broke Part B) ===")
        for file_id, gt, gr, jt in failures_b_correct_joint_wrong[:8]:
            print(f"  {file_id}  GT={gt:<8}  partB-greedy={gr:<8}  →  joint={jt}")


def main() -> None:
    """Parses command-line arguments and starts the evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Evaluate Joint Part B + C reranking.")
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="Dataset split to evaluate on.")
    parser.add_argument("--topk", type=int, default=5,
                        help="Number of beam search candidates from Part B.")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight on Part B log-prob (1.0 = ignore Part C, 0.0 = ignore Part B).")
    parser.add_argument("--variants", type=int, default=1,
                        help="Spelling variants per integer for Part C scoring.")
    parser.add_argument("--reduce", default="max", choices=["max", "logsumexp"],
                        help="How to reduce Part C scores over multiple candidates per integer.")
    parser.add_argument("--partb-ckpt", default="models/partb_crnn_v2_best.pt",
                        help="Path to Part B model checkpoint.")
    parser.add_argument("--partc-ckpt", default="models/partc_crnn_v2_best.pt",
                        help="Path to Part C model checkpoint.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit the number of samples to process (0 = all).")
    parser.add_argument("--device", default="cpu",
                        help="Device to run inference on ('cpu' or 'cuda').")
                        
    args = parser.parse_args()
    evaluate_pipeline(args)


if __name__ == "__main__":
    main()

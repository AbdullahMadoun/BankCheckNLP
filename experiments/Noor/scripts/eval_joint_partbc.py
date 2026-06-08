"""Joint Part B + Part C reranking pipeline.

For each check:
  1. Run Part B on the courtesy patch → top-K integer hypotheses + log-probs.
  2. For each hypothesis integer, generate one canonical Arabic legal-amount
     string via partc.numgrammar.
  3. Score that legal string against the legal patch using Part C's CTC.
  4. Pick the integer with the highest joint score:
        joint = α · logP_B(digit_string) + (1-α) · logP_C(legal_string)

Reports:
  - integer-match accuracy at K=1 (Part B greedy baseline)
  - integer-match accuracy with joint reranking at various K
  - mean log-prob delta when reranker overrides Part B
  - cases where Part C corrected a wrong Part B (and inverse)

Run from repo root:
  python3 scripts/eval_joint_partbc.py --split val --topk 5 --alpha 0.5
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from partb.beam import prefix_beam_topk, score_digit_string
from partb.decode import sanitize_amount
from partb.model import CRNN as PartBCRNN
from partb.dataset import IMG_HEIGHT as IMG_H_B, IMG_MAX_WIDTH as IMG_W_B, MEAN as MEAN_B, STD as STD_B
from partc.forced_align import compute_logp, score_candidate, load_image_tensor as load_legal_image
from partc.model import CRNN as PartCCRNN
from partc.numgrammar import gen_legal_raw


def _load_courtesy_image(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("L")
    w, h = img.size
    new_w = max(1, int(round(w * IMG_H_B / h)))
    img = img.resize((new_w, IMG_H_B), Image.BILINEAR)
    if new_w > IMG_W_B:
        img = img.crop((0, 0, IMG_W_B, IMG_H_B))
    arr = np.array(img, dtype=np.uint8)
    t = torch.from_numpy(arr).float().div_(255.0)
    t = (t - MEAN_B) / STD_B
    return t.unsqueeze(0).unsqueeze(0)


def _digit_string_to_int(s: str) -> int | None:
    clean, _ = sanitize_amount(s)
    if not clean:
        return None
    if "." in clean:
        clean = clean.split(".")[0]
    try:
        return int(clean)
    except ValueError:
        return None


def load_courtesy_int_map() -> dict[str, int]:
    courtesy_dir = ROOT / "dataset" / "CourtesyAmounts_raw"
    out: dict[str, int] = {}
    for f in sorted(courtesy_dir.glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            tag, val = line.split("\t", 1)
            file_id = tag.lstrip("C").rsplit(".", 1)[0]
            try:
                out[file_id] = int(val.strip())
            except ValueError:
                continue
    # Test split (tokenized)
    import ast
    test_courtesy = ROOT / "dataset" / "test" / "CourtesyAmounts.txt"
    if test_courtesy.exists():
        for line in test_courtesy.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            tag, toks_str = line.split("\t", 1)
            file_id = tag.lstrip("C").rsplit(".", 1)[0]
            try:
                toks = ast.literal_eval(toks_str)
            except (ValueError, SyntaxError):
                continue
            digits = []
            for t in toks:
                if t == 10:
                    continue
                if t == 11:
                    break
                digits.append(t)
            if digits:
                try:
                    out[file_id] = int("".join(str(d) for d in digits))
                except ValueError:
                    pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="Weight on Part B log-prob (1.0 = ignore Part C, 0.0 = ignore Part B)")
    ap.add_argument("--variants", type=int, default=1,
                    help="Spelling variants per integer for Part C scoring")
    ap.add_argument("--reduce", default="max", choices=["max", "logsumexp"],
                    help="How to reduce Part C scores over multiple candidates per integer")
    ap.add_argument("--partb-ckpt", default="models/partb_crnn_v2_best.pt")
    ap.add_argument("--partc-ckpt", default="models/partc_crnn_v2_best.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    print(f"Loading Part B from {args.partb_ckpt}...")
    partb = PartBCRNN()
    st = torch.load(args.partb_ckpt, map_location=args.device, weights_only=False)
    if "model" in st:
        st = st["model"]
    partb.load_state_dict(st)
    partb.eval().to(args.device)

    print(f"Loading Part C from {args.partc_ckpt}...")
    partc = PartCCRNN()
    st = torch.load(args.partc_ckpt, map_location=args.device, weights_only=False)
    if "model" in st:
        st = st["model"]
    partc.load_state_dict(st)
    partc.eval().to(args.device)

    int_map = load_courtesy_int_map()
    manifest = json.loads((ROOT / "dataset" / "patches" / "manifest.json").read_text())
    samples = manifest["courtesy"][args.split]
    if args.limit:
        samples = samples[: args.limit]

    n_total = 0
    correct_greedy = 0
    correct_joint = 0
    correct_oracle_topk = 0          # right answer EVER appears in top-K
    n_overridden = 0
    n_overridden_correct = 0
    n_overridden_wrong = 0
    timings: list[float] = []
    failures_b_correct_joint_wrong: list[tuple[str, int, int, int]] = []
    fixes_b_wrong_joint_correct: list[tuple[str, int, int, int]] = []

    skipped = 0

    for i, r in enumerate(samples):
        fid = r["name"]
        gt_int = int_map.get(fid)
        if gt_int is None:
            skipped += 1
            continue

        # Part B forward
        cpath = ROOT / r["patch"]
        if not cpath.exists():
            skipped += 1
            continue
        x_b = _load_courtesy_image(cpath).to(args.device)
        t0 = time.time()
        with torch.no_grad():
            logp_b = partb(x_b).squeeze(1)
        topk = prefix_beam_topk(logp_b, k=args.topk)
        # Convert to (int, normalized log-prob)
        cand_ints: list[tuple[int, float]] = []
        seen_ints: set[int] = set()
        for s, lp in topk:
            n = _digit_string_to_int(s)
            if n is None or n in seen_ints:
                continue
            seen_ints.add(n)
            # Length-normalize log-prob by digit-string length
            cand_ints.append((n, lp / max(1, len(s))))
        if not cand_ints:
            skipped += 1
            continue

        # Part B greedy = first candidate (highest CTC prob)
        greedy_int = cand_ints[0][0]

        # Score each cand integer with Part C
        legal_path = ROOT / "dataset" / "patches" / "legal" / args.split / f"{fid}.png"
        if not legal_path.exists():
            # Can't rerank without legal patch — fall back to greedy
            joint_int = greedy_int
        else:
            x_c = load_legal_image(legal_path).to(args.device)
            logp_c = compute_logp(partc, x_c)
            import math
            scored: list[tuple[int, float, float, float]] = []
            for n, lp_b in cand_ints:
                cands = gen_legal_raw(n, variants=args.variants)
                cscores = [score_candidate(logp_c, c) for c in cands]
                cscores = [s for s in cscores if s != float("-inf")]
                if not cscores:
                    lp_c = float("-inf")
                elif args.reduce == "logsumexp":
                    m = max(cscores)
                    lp_c = m + math.log(sum(math.exp(s - m) for s in cscores))
                else:
                    lp_c = max(cscores)
                joint = args.alpha * lp_b + (1 - args.alpha) * lp_c
                scored.append((n, lp_b, lp_c, joint))
            scored.sort(key=lambda x: -x[3])
            joint_int = scored[0][0]

        timings.append(time.time() - t0)
        n_total += 1
        if greedy_int == gt_int:
            correct_greedy += 1
        if joint_int == gt_int:
            correct_joint += 1
        if any(n == gt_int for n, _ in cand_ints):
            correct_oracle_topk += 1
        if joint_int != greedy_int:
            n_overridden += 1
            if joint_int == gt_int:
                n_overridden_correct += 1
                fixes_b_wrong_joint_correct.append((fid, gt_int, greedy_int, joint_int))
            elif greedy_int == gt_int:
                n_overridden_wrong += 1
                failures_b_correct_joint_wrong.append((fid, gt_int, greedy_int, joint_int))

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(samples)}]  greedy={correct_greedy/max(1,n_total):.2%}  "
                  f"joint={correct_joint/max(1,n_total):.2%}  "
                  f"oracle@{args.topk}={correct_oracle_topk/max(1,n_total):.2%}  "
                  f"overrides={n_overridden}")

    print()
    print(f"=== {args.split} joint Part B+C eval (top-K={args.topk}, α={args.alpha}) ===")
    print(f"  scored: {n_total}    skipped: {skipped}")
    print(f"  Part B greedy int-match:        {correct_greedy/max(1,n_total):>6.2%}")
    print(f"  Joint reranked int-match:       {correct_joint/max(1,n_total):>6.2%}")
    print(f"  Oracle top-{args.topk} (any in beam): {correct_oracle_topk/max(1,n_total):>6.2%}")
    print(f"  Overrides (joint ≠ greedy):     {n_overridden}")
    print(f"    → joint correct, B wrong:     {n_overridden_correct}  (HELPED)")
    print(f"    → B correct, joint wrong:     {n_overridden_wrong}    (HURT)")
    if timings:
        print(f"  Avg time / sample: {sum(timings)*1000/len(timings):.0f} ms")

    if fixes_b_wrong_joint_correct[:8]:
        print()
        print("=== Sample fixes (Part C rerank corrected Part B) ===")
        for fid, gt, gr, jt in fixes_b_wrong_joint_correct[:8]:
            print(f"  {fid}  GT={gt:<8}  partB-greedy={gr:<8}  →  joint={jt}")
    if failures_b_correct_joint_wrong[:8]:
        print()
        print("=== Sample failures (Part C rerank broke Part B) ===")
        for fid, gt, gr, jt in failures_b_correct_joint_wrong[:8]:
            print(f"  {fid}  GT={gt:<8}  partB-greedy={gr:<8}  →  joint={jt}")


if __name__ == "__main__":
    main()

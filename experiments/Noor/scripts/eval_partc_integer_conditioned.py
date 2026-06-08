"""Integer-conditioned Part-C evaluation.

Pipeline:
  1. For each val sample, get the courtesy integer from labels.
  2. Generate raw candidate strings via partc.numgrammar.gen_legal_raw.
  3. Score each candidate with CTC forced alignment using v2 weights.
  4. Pick the highest-scoring candidate as the prediction.

Reports (vs writer's actual legal-amount text):
  - Amount-EM (normalized exact match)
  - Normalized CER
  - Integer-match (parse picked → integer, compare to GT integer)
  - Comparison vs v2 greedy baseline

Modes:
  --integer-source gt          → use GT courtesy integer (oracle)
  --integer-source partb       → run Part B on courtesy patches, use that

Run from repo root:
  python3 scripts/eval_partc_integer_conditioned.py --integer-source gt
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from partc.forced_align import (
    load_model, load_image_tensor, compute_logp, score_candidate,
)
from partc.numgrammar import gen_legal_raw, normalize
from partc.decode import greedy_decode, edit_distance


def load_label_files() -> tuple[dict[str, str], dict[str, int]]:
    """Read legal raw_text and courtesy integer from train/val sources +
    rebuild test labels from the tokenized files."""
    legal_dir = ROOT / "dataset" / "LegalAmounts_raw_text"
    courtesy_dir = ROOT / "dataset" / "CourtesyAmounts_raw"

    legal_map: dict[str, str] = {}
    for f in sorted(legal_dir.glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            tag, text = line.split("\t", 1)
            file_id = tag.lstrip("L").rsplit(".", 1)[0]
            legal_map[file_id] = text.strip()

    courtesy_map: dict[str, int] = {}
    for f in sorted(courtesy_dir.glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            tag, val = line.split("\t", 1)
            file_id = tag.lstrip("C").rsplit(".", 1)[0]
            try:
                courtesy_map[file_id] = int(val.strip())
            except ValueError:
                continue

    # Test labels: tokenized only.
    import ast
    test_legal = ROOT / "dataset" / "test" / "LegalAmounts.txt"
    test_courtesy = ROOT / "dataset" / "test" / "CourtesyAmounts.txt"
    if test_legal.exists():
        for line in test_legal.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            tag, toks_str = line.split("\t", 1)
            file_id = tag.lstrip("L").rsplit(".", 1)[0]
            try:
                toks = ast.literal_eval(toks_str)
            except (ValueError, SyntaxError):
                continue
            # Reconstruct rough writer text by joining tokens with spaces.
            legal_map[file_id] = " ".join(toks)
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
            # SOS/EOS = 10, decimal = 11. Take integer-part digits before first 11.
            digits: list[int] = []
            for t in toks:
                if t == 10:
                    continue
                if t == 11:
                    break
                digits.append(t)
            if digits:
                try:
                    courtesy_map[file_id] = int("".join(str(d) for d in digits))
                except ValueError:
                    continue

    return legal_map, courtesy_map


_DECORATION_TOKENS = frozenset({
    "و", "فقط", "لا", "غير", "لاغير", "ريال", "ريالا",
    "قدره", "وقدره", "مبلغ", "بمبلغ", "وهو", "سعودي",
})


def _strip_spaces_around_waw(s: str) -> str:
    """Treat 'الف و مائة' and 'الف ومائة' as identical."""
    import re as _re
    s = _re.sub(r"\s*و\s+", " و ", s)
    s = _re.sub(r"\s+و\s*", " و ", s)
    return _re.sub(r"\s+", " ", s).strip()


def cer_norm(pred: str, gold: str) -> float:
    p, g = _strip_spaces_around_waw(normalize(pred)), _strip_spaces_around_waw(normalize(gold))
    if not g:
        return 0.0 if not p else 1.0
    return edit_distance(p, g) / len(g)


def cer_nospace(pred: str, gold: str) -> float:
    """CER ignoring all whitespace — fair for tokenized gold labels."""
    p = normalize(pred).replace(" ", "")
    g = normalize(gold).replace(" ", "")
    if not g:
        return 0.0 if not p else 1.0
    return edit_distance(p, g) / len(g)


def amount_em_norm(pred: str, gold: str) -> bool:
    return _strip_spaces_around_waw(normalize(pred)) == _strip_spaces_around_waw(normalize(gold))


def amount_em_nospace(pred: str, gold: str) -> bool:
    return normalize(pred).replace(" ", "") == normalize(gold).replace(" ", "")


def amount_em_token(pred: str, gold: str) -> bool:
    """Forgiving EM: split on whitespace, drop decoration tokens, compare
    the remaining number-word sequence."""
    def core(s: str) -> tuple[str, ...]:
        toks = normalize(s).split()
        return tuple(t for t in toks if t not in _DECORATION_TOKENS)
    return core(pred) == core(gold)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/partc_crnn_v2_best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--integer-source", default="gt", choices=["gt", "partb", "joint"])
    ap.add_argument("--joint-topk", type=int, default=5)
    ap.add_argument("--joint-alpha", type=float, default=0.5)
    ap.add_argument("--joint-confidence-gate", type=float, default=0.0,
                    help="If Part B top1-top2 log-prob gap (per char) > this, "
                         "trust Part B greedy and skip reranking. 0 disables.")
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--device", default="cpu",
                    help="cpu | cuda — MPS lacks ctc_loss kernel.")
    ap.add_argument("--limit", type=int, default=0,
                    help="0 = all samples")
    args = ap.parse_args()

    print(f"Loading v2 model from {args.checkpoint} on {args.device}...")
    model = load_model(args.checkpoint, device=args.device)

    legal_text_map, courtesy_int_map = load_label_files()

    manifest = json.loads((ROOT / "dataset" / "patches" / "manifest.json").read_text())
    samples = manifest["legal"][args.split]
    if args.limit:
        samples = samples[: args.limit]

    # If using Part B / joint: pre-compute integers per sample.
    partb_int_map: dict[str, int] = {}
    if args.integer_source in ("partb", "joint"):
        print(f"Integer source = {args.integer_source!r} — preparing Part B...")
        sys.path.insert(0, str(ROOT))
        import partb.dataset as pbds
        import partb.model as pbm
        import partb.decode as pbd
        partb = pbm.CRNN()
        st = torch.load("models/partb_crnn_v2_best.pt",
                        map_location=args.device, weights_only=False)
        if "model" in st:
            st = st["model"]
        partb.load_state_dict(st)
        partb.eval().to(args.device)

        from PIL import Image
        import numpy as np
        if args.integer_source == "joint":
            from partb.beam import prefix_beam_topk
            from partc.numgrammar import gen_legal_raw as _gen_legal_raw
            from partc.forced_align import (
                load_image_tensor as _load_legal,
                compute_logp as _compute_logp_partc,
                score_candidate as _score_partc,
            )
            n_overridden = 0
            n_overrides_helped = 0

        for r in samples:
            cid = r["name"]
            cpath = ROOT / "dataset" / "patches" / "courtesy" / args.split / f"{cid}.png"
            if not cpath.exists():
                continue
            img = Image.open(cpath).convert("L")
            w, h = img.size
            new_w = max(1, int(round(w * pbds.IMG_HEIGHT / h)))
            img = img.resize((new_w, pbds.IMG_HEIGHT), Image.BILINEAR)
            if new_w > pbds.IMG_MAX_WIDTH:
                img = img.crop((0, 0, pbds.IMG_MAX_WIDTH, pbds.IMG_HEIGHT))
            arr = np.array(img, dtype=np.uint8)
            t = torch.from_numpy(arr).float().div_(255.0)
            t = (t - pbds.MEAN) / pbds.STD
            x = t.unsqueeze(0).unsqueeze(0).to(args.device)
            with torch.no_grad():
                logp = partb(x)
            pred_str = pbd.greedy_decode(logp.cpu())[0]
            try:
                clean, _ = pbd.sanitize_amount(pred_str)
                if "." in clean:
                    clean = clean.split(".")[0]
                greedy_int = int(clean) if clean else 0
            except Exception:
                greedy_int = -1

            if args.integer_source == "partb":
                partb_int_map[cid] = greedy_int
                continue

            # JOINT: top-K Part B + Part C reranking, with optional confidence gate.
            logp_b = logp.squeeze(1)
            topk = prefix_beam_topk(logp_b, k=args.joint_topk)
            if not topk:
                partb_int_map[cid] = greedy_int
                continue

            # Confidence gate: if top-1 and top-2 are far apart, trust Part B.
            if args.joint_confidence_gate > 0 and len(topk) >= 2:
                gap = (topk[0][1] / max(1, len(topk[0][0]))) - \
                      (topk[1][1] / max(1, len(topk[1][0])))
                if gap > args.joint_confidence_gate:
                    partb_int_map[cid] = greedy_int
                    continue

            cand_ints: list[tuple[int, float]] = []
            seen: set[int] = set()
            for s, lp in topk:
                try:
                    clean, _ = pbd.sanitize_amount(s)
                    if "." in clean:
                        clean = clean.split(".")[0]
                    n = int(clean) if clean else None
                except Exception:
                    n = None
                if n is None or n in seen:
                    continue
                seen.add(n)
                cand_ints.append((n, lp / max(1, len(s))))
            if not cand_ints:
                partb_int_map[cid] = greedy_int
                continue

            # Score each integer candidate with Part C
            legal_path = ROOT / "dataset" / "patches" / "legal" / args.split / f"{cid}.png"
            if not legal_path.exists():
                partb_int_map[cid] = cand_ints[0][0]
                continue
            x_c = _load_legal(legal_path).to(args.device)
            logp_c = _compute_logp_partc(model, x_c)
            scored = []
            for n, lp_b in cand_ints:
                cands = _gen_legal_raw(n, variants=1)
                lp_c = max((_score_partc(logp_c, c) for c in cands),
                           default=float("-inf"))
                joint = args.joint_alpha * lp_b + (1 - args.joint_alpha) * lp_c
                scored.append((n, joint))
            scored.sort(key=lambda x: -x[1])
            partb_int_map[cid] = scored[0][0]

    # Stats
    n_total = 0
    n_em = 0
    n_em_tok = 0
    n_em_ns = 0
    n_em_baseline_tok = 0
    n_em_baseline_ns = 0
    n_int_match = 0
    cer_sum = 0.0
    cer_ns_sum = 0.0
    cer_baseline_sum = 0.0
    cer_baseline_ns_sum = 0.0
    em_baseline = 0
    skipped = 0
    timings: list[float] = []
    failures: list[tuple[str, int, str, str, str]] = []

    for i, r in enumerate(samples):
        fid = r["name"]
        gold = r.get("raw_text") or legal_text_map.get(fid, "")
        if not gold:
            skipped += 1
            continue
        gt_int = courtesy_int_map.get(fid)
        if gt_int is None:
            skipped += 1
            continue

        if args.integer_source == "gt":
            cond_int = gt_int
        else:
            cond_int = partb_int_map.get(fid, -1)
        if cond_int < 0:
            skipped += 1
            continue

        # Generate candidates
        cands = gen_legal_raw(cond_int, variants=args.variants)
        if not cands:
            skipped += 1
            continue

        # Image → log-probs
        patch_path = ROOT / r["patch"]
        img = load_image_tensor(patch_path).to(args.device)
        t0 = time.time()
        logp = compute_logp(model, img)
        scores = [score_candidate(logp, c) for c in cands]
        timings.append(time.time() - t0)

        best_i = max(range(len(cands)), key=lambda i: scores[i])
        pred = cands[best_i]
        # baseline: v2 greedy
        baseline = greedy_decode(logp.unsqueeze(1))[0]

        n_total += 1
        if amount_em_norm(pred, gold):
            n_em += 1
        if amount_em_token(pred, gold):
            n_em_tok += 1
        if amount_em_nospace(pred, gold):
            n_em_ns += 1
        if amount_em_norm(baseline, gold):
            em_baseline += 1
        if amount_em_token(baseline, gold):
            n_em_baseline_tok += 1
        if amount_em_nospace(baseline, gold):
            n_em_baseline_ns += 1
        cer_sum += cer_norm(pred, gold)
        cer_ns_sum += cer_nospace(pred, gold)
        cer_baseline_sum += cer_norm(baseline, gold)
        cer_baseline_ns_sum += cer_nospace(baseline, gold)

        # Integer match: by construction, our prediction parses to cond_int.
        # When integer-source == gt, this is trivially gt_int. We instead
        # check whether the cond_int *equals* gt_int (i.e. Part B was right).
        if cond_int == gt_int:
            n_int_match += 1
        # Baseline integer-match: we don't have a parser yet; skip.

        if not amount_em_norm(pred, gold) and len(failures) < 30:
            failures.append((fid, gt_int, gold, pred, baseline))

        if (i + 1) % 30 == 0:
            print(f"  [{i+1}/{len(samples)}]  tok-EM={n_em_tok/max(1,n_total):.2%}  "
                  f"CER={cer_sum/max(1,n_total):.3f}  "
                  f"baseline tok-EM={n_em_baseline_tok/max(1,n_total):.2%}")

    print()
    print(f"=== {args.split} eval (integer-source={args.integer_source}) ===")
    print(f"  scored: {n_total}    skipped: {skipped}")
    print(f"  Amount-EM strict       (cond):     {n_em/max(1,n_total):>6.2%}")
    print(f"  Amount-EM strict       (baseline): {em_baseline/max(1,n_total):>6.2%}")
    print(f"  Amount-EM token-set    (cond):     {n_em_tok/max(1,n_total):>6.2%}")
    print(f"  Amount-EM token-set    (baseline): {n_em_baseline_tok/max(1,n_total):>6.2%}")
    print(f"  Amount-EM no-whitespace (cond):     {n_em_ns/max(1,n_total):>6.2%}")
    print(f"  Amount-EM no-whitespace (baseline): {n_em_baseline_ns/max(1,n_total):>6.2%}")
    print(f"  Normalized CER         (cond):     {cer_sum/max(1,n_total):>6.3f}")
    print(f"  Normalized CER         (baseline): {cer_baseline_sum/max(1,n_total):>6.3f}")
    print(f"  No-whitespace CER      (cond):     {cer_ns_sum/max(1,n_total):>6.3f}")
    print(f"  No-whitespace CER      (baseline): {cer_baseline_ns_sum/max(1,n_total):>6.3f}")
    if args.integer_source == "partb":
        print(f"  Part B integer-match accuracy:    {n_int_match/max(1,n_total):>6.2%}")
    if timings:
        print(f"  Avg time / sample (forward+score): {sum(timings)*1000/len(timings):.0f} ms")

    if failures:
        print()
        print("=== First 15 failures (cond pred ≠ gold) ===")
        for fid, n, gold, pred, baseline in failures[:15]:
            print(f"  {fid} n={n}")
            print(f"    gold      : {gold!r}")
            print(f"    cond pred : {pred!r}")
            print(f"    baseline  : {baseline!r}")
            print()


if __name__ == "__main__":
    main()

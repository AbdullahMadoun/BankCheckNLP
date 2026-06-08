"""Evaluate a trained Part B CRNN on a split.

Outputs:
    results/partb_<run>/<split>/predictions.json   list of {name, gold, pred, cer, ok}
    results/partb_<run>/<split>/report.json        aggregate metrics + worst-case list

Usage:
    python scripts/eval_partb.py --checkpoint runs/partb_crnn_v1/best.pt --split val
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from collections import Counter

from partb.dataset import CourtesyDataset, collate
from partb.decode import amount_equal, cer, greedy_decode, sanitize_amount
from partb.model import CRNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu"
    )

    out = args.out_dir or (ROOT / "results" / f"partb_{args.checkpoint.parent.name}" / args.split)
    out.mkdir(parents=True, exist_ok=True)

    ds = CourtesyDataset(args.split)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate)
    model = CRNN().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()

    rows = []
    failures: Counter[str] = Counter()
    with torch.no_grad():
        for imgs, _, _, _, names, golds in loader:
            preds = greedy_decode(model(imgs.to(device)))
            for name, gold, pred in zip(names, golds, preds):
                clean, fail = sanitize_amount(pred)
                failures[fail] += 1
                rows.append({
                    "name": name,
                    "gold": gold,
                    "pred": pred,
                    "clean": clean,
                    "fail": fail,
                    "cer": round(cer(pred, gold), 4),
                    "strict_ok": amount_equal(pred, gold),
                    "lenient_ok": amount_equal(clean, gold),
                })

    (out / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))

    n = len(rows)
    avg_cer = sum(r["cer"] for r in rows) / n
    strict_acc = sum(1 for r in rows if r["strict_ok"]) / n
    lenient_acc = sum(1 for r in rows if r["lenient_ok"]) / n
    worst = sorted(rows, key=lambda r: -r["cer"])[:30]
    report = {
        "split": args.split,
        "n": n,
        "strict_amount_accuracy": round(strict_acc, 4),
        "lenient_amount_accuracy": round(lenient_acc, 4),
        "mean_cer": round(avg_cer, 4),
        "exact_string_match": round(sum(1 for r in rows if r["pred"] == r["gold"]) / n, 4),
        "failure_types": dict(failures),
        "worst_cases": worst,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"{args.split}: n={n}  strict_acc={strict_acc:.4f}  lenient_acc={lenient_acc:.4f}  CER={avg_cer:.4f}")
    print(f"  failures: {dict(failures)}")
    print(f"  → {out}/")


if __name__ == "__main__":
    main()

"""Evaluate a trained Part C CRNN on a split."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from partc.dataset import LegalDataset, collate
from partc.decode import cer, wer, exact_match, greedy_decode
from partc.model import CRNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu"
    )

    out = args.out_dir or (ROOT / "results" / f"partc_{args.checkpoint.parent.name}" / args.split)
    out.mkdir(parents=True, exist_ok=True)

    ds = LegalDataset(args.split)
    if len(ds) == 0:
        print(f"{args.split} has no entries with raw_text — nothing to evaluate.")
        return
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate)

    model = CRNN().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()

    rows = []
    with torch.no_grad():
        for imgs, _, _, _, names, golds in loader:
            preds = greedy_decode(model(imgs.to(device)))
            for name, gold, pred in zip(names, golds, preds):
                rows.append({
                    "name": name, "gold": gold, "pred": pred,
                    "cer": round(cer(pred, gold), 4),
                    "wer": round(wer(pred, gold), 4),
                    "em": exact_match(pred, gold),
                })
    (out / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))

    n = len(rows)
    avg_cer = sum(r["cer"] for r in rows) / n
    avg_wer = sum(r["wer"] for r in rows) / n
    em = sum(1 for r in rows if r["em"]) / n
    worst = sorted(rows, key=lambda r: -r["cer"])[:30]
    report = {
        "split": args.split, "n": n,
        "mean_cer": round(avg_cer, 4),
        "mean_wer": round(avg_wer, 4),
        "exact_match": round(em, 4),
        "worst_cases": worst,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"{args.split}: n={n}  CER={avg_cer:.4f}  WER={avg_wer:.4f}  EM={em:.4f}")
    print(f"  → {out}/")


if __name__ == "__main__":
    main()

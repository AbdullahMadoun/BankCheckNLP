"""Train the Part B CRNN (CNN-BiLSTM-CTC) on courtesy crops.

Observability:
    - Val eval every epoch (drives best.pt selection — only val).
    - Test eval every --test-every-n epochs (logged for visibility, NEVER drives
      selection — using test for tuning is leakage).
    - TensorBoard event file in <out>/tb/.
    - Per-epoch sample dump <out>/samples_epoch_NN.json (worst & best 5).
    - Per-epoch failure-type breakdown for both val and test.

Usage:
    python scripts/train_partb.py --epochs 50 --batch 64 --lr 1e-3
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader

from partb.dataset import CourtesyDataset, collate
from partb.decode import amount_equal, cer, greedy_decode, sanitize_amount
from partb.model import CRNN

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


def evaluate(model: CRNN, loader: DataLoader, device: torch.device, ctc_loss: nn.CTCLoss):
    """Run a full pass and return (loss, mean_cer, strict_acc, lenient_acc, failures, samples)."""
    model.eval()
    n = 0
    sum_cer = 0.0
    strict_correct = 0
    lenient_correct = 0
    sum_loss = 0.0
    failures: Counter[str] = Counter()
    samples: list[dict] = []
    with torch.no_grad():
        for imgs, targets, target_lens, _, names, golds in loader:
            imgs = imgs.to(device, non_blocking=True)
            logp = model(imgs)
            input_lens = torch.full(
                (imgs.size(0),), logp.size(0), dtype=torch.long, device=device
            )
            loss = ctc_loss(logp, targets.to(device), input_lens, target_lens.to(device))
            sum_loss += loss.item() * imgs.size(0)
            preds = greedy_decode(logp)
            for name, pred, gold in zip(names, preds, golds):
                c = cer(pred, gold)
                strict_ok = amount_equal(pred, gold)
                clean, fail = sanitize_amount(pred)
                lenient_ok = amount_equal(clean, gold)
                failures[fail] += 1
                strict_correct += int(strict_ok)
                lenient_correct += int(lenient_ok)
                sum_cer += c
                n += 1
                samples.append({
                    "name": name, "gold": gold, "pred": pred,
                    "clean": clean, "fail": fail,
                    "cer": round(c, 4),
                    "strict_ok": strict_ok, "lenient_ok": lenient_ok,
                })
    return {
        "loss": sum_loss / max(n, 1),
        "cer": sum_cer / max(n, 1),
        "strict_acc": strict_correct / max(n, 1),
        "lenient_acc": lenient_correct / max(n, 1),
        "failures": dict(failures),
        "samples": samples,
        "n": n,
    }


def _dump_samples(samples: list[dict], path: Path, k: int = 5):
    """Worst k by CER + best k correct, written as a small JSON for live viewing."""
    worst = sorted(samples, key=lambda r: -r["cer"])[:k]
    best = [r for r in samples if r["strict_ok"]][:k]
    path.write_text(json.dumps({"worst": worst, "best": best}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs/partb_crnn_v1")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--test-every-n", type=int, default=5,
                    help="Run test-set eval every N epochs (visibility only, NOT used for selection)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu"
    )

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    tb = SummaryWriter(out / "tb") if HAS_TB else None

    train_ds = CourtesyDataset("train", augment=True)
    val_ds = CourtesyDataset("val")
    test_ds = CourtesyDataset("test")
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} device={device} tb={'on' if tb else 'off'}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate, drop_last=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                             num_workers=args.workers, collate_fn=collate)

    model = CRNN().to(device)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # CSV header — wide enough to track everything without re-running the eval
    csv_path = out / "results.csv"
    with csv_path.open("w", newline="") as fh:
        csv.writer(fh).writerow([
            "epoch", "lr", "train_loss",
            "val_loss", "val_cer", "val_strict_acc", "val_lenient_acc",
            "test_cer", "test_strict_acc", "test_lenient_acc",
            "secs",
        ])

    # config snapshot for provenance
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for imgs, targets, target_lens, _, _, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            logp = model(imgs)
            input_lens = torch.full(
                (imgs.size(0),), logp.size(0), dtype=torch.long, device=device
            )
            loss = ctc(logp, targets.to(device), input_lens, target_lens.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item() * imgs.size(0)
            seen += imgs.size(0)
        sched.step()
        train_loss = running / max(seen, 1)
        lr_now = opt.param_groups[0]["lr"]

        # Val eval (every epoch — drives selection)
        val = evaluate(model, val_loader, device, ctc)
        _dump_samples(val["samples"], out / "samples" / f"val_ep{epoch:03d}.json")

        # Test eval — ONLY periodically and ONLY for observability
        test = None
        if epoch % args.test_every_n == 0 or epoch == args.epochs:
            test = evaluate(model, test_loader, device, ctc)
            _dump_samples(test["samples"], out / "samples" / f"test_ep{epoch:03d}.json")

        secs = time.time() - t0
        print(
            f"ep {epoch:3d}/{args.epochs} | lr {lr_now:.5f} | "
            f"tr {train_loss:.4f} | "
            f"val cer {val['cer']:.4f} acc {val['strict_acc']:.4f} (lenient {val['lenient_acc']:.4f}) "
            + (f"| TEST cer {test['cer']:.4f} acc {test['strict_acc']:.4f} " if test else "")
            + f"| {secs:.0f}s"
        )
        if val["failures"]:
            top_fails = ", ".join(f"{k}:{v}" for k, v in
                                  sorted(val["failures"].items(), key=lambda x: -x[1])[:4])
            print(f"        val failure-types: {top_fails}")

        with csv_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([
                epoch, f"{lr_now:.6f}", f"{train_loss:.4f}",
                f"{val['loss']:.4f}", f"{val['cer']:.4f}",
                f"{val['strict_acc']:.4f}", f"{val['lenient_acc']:.4f}",
                f"{test['cer']:.4f}" if test else "",
                f"{test['strict_acc']:.4f}" if test else "",
                f"{test['lenient_acc']:.4f}" if test else "",
                f"{secs:.1f}",
            ])
        if tb:
            tb.add_scalar("loss/train", train_loss, epoch)
            tb.add_scalar("loss/val", val["loss"], epoch)
            tb.add_scalar("cer/val", val["cer"], epoch)
            tb.add_scalar("acc_strict/val", val["strict_acc"], epoch)
            tb.add_scalar("acc_lenient/val", val["lenient_acc"], epoch)
            tb.add_scalar("lr", lr_now, epoch)
            for fail, count in val["failures"].items():
                tb.add_scalar(f"failures_val/{fail}", count, epoch)
            if test:
                tb.add_scalar("cer/test", test["cer"], epoch)
                tb.add_scalar("acc_strict/test", test["strict_acc"], epoch)
                tb.add_scalar("acc_lenient/test", test["lenient_acc"], epoch)
                for fail, count in test["failures"].items():
                    tb.add_scalar(f"failures_test/{fail}", count, epoch)

        torch.save({"model": model.state_dict(), "epoch": epoch}, out / "last.pt")
        if val["strict_acc"] > best_acc:           # selection: VAL only.
            best_acc = val["strict_acc"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_strict_acc": val["strict_acc"]}, out / "best.pt")

    if tb:
        tb.close()
    print(f"best val strict-acc: {best_acc:.4f}  →  {out/'best.pt'}")


if __name__ == "__main__":
    main()

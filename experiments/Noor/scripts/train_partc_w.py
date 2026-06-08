"""Train the Part C word-level CRNN (token CTC) on legal-amount crops.

Same observability pattern as `train_partc.py` (per-epoch val metrics +
TensorBoard + sample dumps + CSV log) but on the 162-class token vocab.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader

from partc_w.dataset import LegalTokenDataset, collate
from partc_w.decode import cer, wer, exact_match, word_accuracy, greedy_decode
from partc_w.model import TokenCRNN

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


def evaluate(model, loader, device, ctc_loss):
    model.eval()
    n = 0; sum_cer = 0.0; sum_wer = 0.0; em = 0; sum_loss = 0.0
    sum_word_acc = 0.0
    samples = []
    with torch.no_grad():
        for imgs, targets, target_lens, _, names, golds in loader:
            imgs = imgs.to(device, non_blocking=True)
            logp = model(imgs)
            input_lens = torch.full((imgs.size(0),), logp.size(0),
                                     dtype=torch.long, device=device)
            loss = ctc_loss(logp, targets.to(device), input_lens, target_lens.to(device))
            sum_loss += loss.item() * imgs.size(0)
            preds = greedy_decode(logp)
            for name, pred, gold in zip(names, preds, golds):
                c = cer(pred, gold); w = wer(pred, gold)
                wa = word_accuracy(pred, gold)
                ok = exact_match(pred, gold)
                sum_cer += c; sum_wer += w; sum_word_acc += wa
                em += int(ok); n += 1
                samples.append({"name": name, "gold": gold, "pred": pred,
                                "cer": round(c, 4), "wer": round(w, 4),
                                "word_acc": round(wa, 4), "em": ok})
    return {"loss": sum_loss / max(n, 1),
            "cer": sum_cer / max(n, 1),
            "wer": sum_wer / max(n, 1),
            "word_acc": sum_word_acc / max(n, 1),
            "em":  em / max(n, 1),
            "samples": samples, "n": n}


def _dump(samples, path, k=8):
    worst = sorted(samples, key=lambda r: -r["cer"])[:k]
    best  = [r for r in samples if r["em"]][:k]
    path.write_text(json.dumps({"worst": worst, "best": best},
                                ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs/partc_w_v1")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-synth", type=int, default=3000)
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

    train_ds = LegalTokenDataset("train", augment=True, n_synth=args.n_synth)
    val_ds   = LegalTokenDataset("val")
    print(f"train={len(train_ds)} (n_synth={args.n_synth}) val={len(val_ds)} device={device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate, drop_last=True,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate)

    model = TokenCRNN().to(device)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    csv_path = out / "results.csv"
    with csv_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "lr", "train_loss",
                                  "val_loss", "val_cer", "val_wer",
                                  "val_word_acc", "val_em", "secs"])
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    best_wer = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for imgs, targets, target_lens, _, _, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            logp = model(imgs)
            input_lens = torch.full((imgs.size(0),), logp.size(0),
                                     dtype=torch.long, device=device)
            loss = ctc(logp, targets.to(device), input_lens, target_lens.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item() * imgs.size(0); seen += imgs.size(0)
        sched.step()
        train_loss = running / max(seen, 1)
        lr_now = opt.param_groups[0]["lr"]

        ev = evaluate(model, val_loader, device, ctc)
        _dump(ev["samples"], out / "samples" / f"val_ep{epoch:03d}.json")
        secs = time.time() - t0
        print(f"ep {epoch:3d}/{args.epochs} | lr {lr_now:.5f} | tr {train_loss:.4f} | "
              f"val cer {ev['cer']:.4f} wer {ev['wer']:.4f} word_acc {ev['word_acc']:.4f} "
              f"em {ev['em']:.4f} | {secs:.0f}s")

        with csv_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([
                epoch, f"{lr_now:.6f}", f"{train_loss:.4f}",
                f"{ev['loss']:.4f}", f"{ev['cer']:.4f}",
                f"{ev['wer']:.4f}", f"{ev['word_acc']:.4f}",
                f"{ev['em']:.4f}", f"{secs:.1f}",
            ])
        if tb:
            tb.add_scalar("loss/train", train_loss, epoch)
            tb.add_scalar("loss/val", ev["loss"], epoch)
            tb.add_scalar("cer/val", ev["cer"], epoch)
            tb.add_scalar("wer/val", ev["wer"], epoch)
            tb.add_scalar("word_acc/val", ev["word_acc"], epoch)
            tb.add_scalar("em/val",  ev["em"],  epoch)
            tb.add_scalar("lr", lr_now, epoch)
        torch.save({"model": model.state_dict(), "epoch": epoch}, out / "last.pt")
        if ev["wer"] < best_wer:                # selection on val WER (more stable than EM at 0%)
            best_wer = ev["wer"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_wer": ev["wer"], "val_word_acc": ev["word_acc"],
                        "val_em": ev["em"]}, out / "best.pt")
    if tb: tb.close()
    print(f"best val WER: {best_wer:.4f}  →  {out/'best.pt'}")


if __name__ == "__main__":
    main()

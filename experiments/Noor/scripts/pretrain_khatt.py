"""Pretrain a char-level CRNN on KHATT lines (Teklia/KHATT_v1.0 from HF).

Phase 1 of the Part-C pipeline. Output `best.pt` is then used to warm-start
the legal-amount fine-tune.

Init details (per the diagnostic in the project log):
  - Linear LR warmup over the first epoch (kills early-training spikes).
  - Output-head bias initialized to log empirical char frequency, with the
    blank class bumped to +2 so CTC starts emitting blanks aggressively.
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

from partc.charset import VOCAB_SIZE, encode
from partc.dataset import collate
from partc.decode import cer, wer, exact_match, greedy_decode
from partc.khatt_dataset import KhattDataset
from partc.model_uni import UniCRNN

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


def evaluate(model, loader, device, ctc_loss):
    model.eval()
    n = 0; sum_cer = 0.0; sum_wer = 0.0; em = 0; sum_loss = 0.0
    with torch.no_grad():
        for imgs, targets, target_lens, _, names, golds in loader:
            imgs = imgs.to(device, non_blocking=True)
            logp = model(imgs)
            input_lens = torch.full((imgs.size(0),), logp.size(0),
                                     dtype=torch.long, device=device)
            loss = ctc_loss(logp, targets.to(device), input_lens, target_lens.to(device))
            sum_loss += loss.item() * imgs.size(0)
            preds = greedy_decode(logp)
            for pred, gold in zip(preds, golds):
                sum_cer += cer(pred, gold)
                sum_wer += wer(pred, gold)
                em += int(exact_match(pred, gold))
                n += 1
    return {"loss": sum_loss / max(n, 1),
            "cer": sum_cer / max(n, 1),
            "wer": sum_wer / max(n, 1),
            "em":  em / max(n, 1), "n": n}


def _compute_log_freqs(train_ds: KhattDataset) -> torch.Tensor:
    """Empirical log-frequency of each char-class on KHATT (for head-bias init)."""
    cnt = Counter()
    for r in train_ds.rows:
        for c in r["text"]:
            cnt[c] += 1
    total = sum(cnt.values())
    log_freqs = torch.full((VOCAB_SIZE,), -10.0)     # very low default
    from partc.charset import CHAR_TO_IDX
    for c, n in cnt.items():
        if c in CHAR_TO_IDX:
            log_freqs[CHAR_TO_IDX[c]] = (n / total).__class__.__call__(0)  # placeholder
            log_freqs[CHAR_TO_IDX[c]] = torch.log(torch.tensor(n / total))
    return log_freqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup-frac", type=float, default=0.05,
                    help="Fraction of total steps for linear LR warmup")
    ap.add_argument("--out", default="runs/partc_khatt_pretrain_v1")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=None,
                    help="Cap KHATT train samples (debug)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu"
    )

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(out / "tb") if HAS_TB else None

    train_ds = KhattDataset("train", augment=True, max_samples=args.max_train)
    val_ds   = KhattDataset("validation")
    print(f"khatt train={len(train_ds)} val={len(val_ds)} device={device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate, drop_last=True,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate)

    model = UniCRNN().to(device)
    log_freqs = _compute_log_freqs(train_ds).to(device)
    model.init_head_bias(log_freqs, blank_bias=2.0)

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        # cosine decay after warmup
        import math
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    csv_path = out / "results.csv"
    with csv_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "lr", "train_loss",
                                  "val_loss", "val_cer", "val_wer", "val_em", "secs"])
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    best_cer = float("inf")
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for imgs, targets, target_lens, _, _, _ in train_loader:
            mult = lr_at(global_step)
            for pg in opt.param_groups:
                pg["lr"] = args.lr * mult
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
            global_step += 1
        train_loss = running / max(seen, 1)
        lr_now = opt.param_groups[0]["lr"]

        ev = evaluate(model, val_loader, device, ctc)
        secs = time.time() - t0
        print(f"ep {epoch:3d}/{args.epochs} | lr {lr_now:.5f} | tr {train_loss:.4f} | "
              f"val cer {ev['cer']:.4f} wer {ev['wer']:.4f} em {ev['em']:.4f} | {secs:.0f}s")

        with csv_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([
                epoch, f"{lr_now:.6f}", f"{train_loss:.4f}",
                f"{ev['loss']:.4f}", f"{ev['cer']:.4f}",
                f"{ev['wer']:.4f}", f"{ev['em']:.4f}", f"{secs:.1f}",
            ])
        if tb:
            tb.add_scalar("loss/train", train_loss, epoch)
            tb.add_scalar("loss/val", ev["loss"], epoch)
            tb.add_scalar("cer/val", ev["cer"], epoch)
            tb.add_scalar("wer/val", ev["wer"], epoch)
            tb.add_scalar("em/val", ev["em"], epoch)
            tb.add_scalar("lr", lr_now, epoch)
        torch.save({"model": model.state_dict(), "epoch": epoch}, out / "last.pt")
        if ev["cer"] < best_cer:
            best_cer = ev["cer"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_cer": ev["cer"], "val_wer": ev["wer"]},
                       out / "best.pt")
    if tb: tb.close()
    print(f"best KHATT val CER: {best_cer:.4f}  →  {out/'best.pt'}")


if __name__ == "__main__":
    main()

"""Fine-tune the KHATT-pretrained CRNN on legal-amount crops.

Phase 2 of the Part-C pipeline. Loads `init_from` weights, then:
  - trains on real handwritten legal crops + synthetic typeset renderings
  - uses Focal CTC (gamma=1) so the loss focuses on hard real samples once
    the synth ones are easy
  - reports CER/WER/EM on val with both greedy and vocabulary-constrained
    beam decoding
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
from torch.utils.data import DataLoader

from partc.beam import beam_decode
from partc.charset import VOCAB_SIZE
from partc.dataset import collate
from partc.dataset_uni import LegalDatasetUni
from partc.decode import cer, wer, exact_match, greedy_decode
from partc.focal_ctc import FocalCTCLoss
from partc.model_uni import UniCRNN

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


def evaluate(model, loader, device, ctc_loss, *, do_beam: bool = False, beam_size: int = 8):
    model.eval()
    n = 0
    sum_cer = sum_wer = sum_loss = 0.0
    em = 0
    sum_cer_beam = sum_wer_beam = 0.0; em_beam = 0
    samples = []
    with torch.no_grad():
        for imgs, targets, target_lens, _, names, golds in loader:
            imgs = imgs.to(device, non_blocking=True)
            logp = model(imgs)
            input_lens = torch.full((imgs.size(0),), logp.size(0),
                                     dtype=torch.long, device=device)
            loss = ctc_loss(logp, targets.to(device), input_lens, target_lens.to(device))
            sum_loss += loss.item() * imgs.size(0)
            preds_g = greedy_decode(logp)
            preds_b = beam_decode(logp, beam_size=beam_size) if do_beam else preds_g
            for name, pg, pb, gold in zip(names, preds_g, preds_b, golds):
                cg = cer(pg, gold); wg = wer(pg, gold); okg = exact_match(pg, gold)
                cb = cer(pb, gold); wb = wer(pb, gold); okb = exact_match(pb, gold)
                sum_cer += cg; sum_wer += wg; em += int(okg)
                sum_cer_beam += cb; sum_wer_beam += wb; em_beam += int(okb)
                n += 1
                samples.append({"name": name, "gold": gold,
                                "pred_greedy": pg, "pred_beam": pb,
                                "cer_g": round(cg, 4), "cer_b": round(cb, 4),
                                "em_g": okg, "em_b": okb})
    return {"loss": sum_loss / max(n, 1),
            "cer": sum_cer / max(n, 1), "wer": sum_wer / max(n, 1),
            "em":  em  / max(n, 1),
            "cer_beam": sum_cer_beam / max(n, 1),
            "wer_beam": sum_wer_beam / max(n, 1),
            "em_beam":  em_beam  / max(n, 1),
            "samples": samples, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, type=Path,
                    help="KHATT-pretrained checkpoint (e.g. runs/.../best.pt)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="Lower than pretrain — fine-tune doesn't need 1e-3")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-synth", type=int, default=2000)
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="Focal CTC focusing exponent (0 = vanilla CTC)")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--beam-size", type=int, default=8)
    ap.add_argument("--out", default="runs/partc_finetune_v1")
    ap.add_argument("--device", default="auto")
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

    train_ds = LegalDatasetUni("train", augment=True, n_synth=args.n_synth)
    val_ds = LegalDatasetUni("val")
    print(f"train={len(train_ds)} (n_synth={args.n_synth}) val={len(val_ds)} device={device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate, drop_last=True,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate)

    model = UniCRNN().to(device)
    state = torch.load(args.init_from, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    print(f"warm-start from {args.init_from} (epoch {state.get('epoch','?')}, "
          f"khatt_val_cer {state.get('val_cer','?')})")

    focal = FocalCTCLoss(blank=0, gamma=args.gamma).to(device)
    ctc_metric = torch.nn.CTCLoss(blank=0, zero_infinity=True)   # for val loss reporting
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        import math
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    csv_path = out / "results.csv"
    with csv_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "lr", "train_loss",
                                  "val_loss", "val_cer", "val_wer", "val_em",
                                  "val_cer_beam", "val_wer_beam", "val_em_beam",
                                  "secs"])
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    best_em_beam = -1.0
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
            loss = focal(logp, targets.to(device), input_lens, target_lens.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item() * imgs.size(0); seen += imgs.size(0)
            global_step += 1
        train_loss = running / max(seen, 1)
        lr_now = opt.param_groups[0]["lr"]

        # Beam every 5 epochs (it's slow); greedy every epoch.
        do_beam = (epoch % 5 == 0) or (epoch == args.epochs)
        ev = evaluate(model, val_loader, device, ctc_metric,
                      do_beam=do_beam, beam_size=args.beam_size)
        secs = time.time() - t0
        beam_part = (f" | BEAM cer {ev['cer_beam']:.4f} em {ev['em_beam']:.4f}"
                     if do_beam else "")
        print(f"ep {epoch:3d}/{args.epochs} | lr {lr_now:.5f} | tr {train_loss:.4f} | "
              f"val cer {ev['cer']:.4f} wer {ev['wer']:.4f} em {ev['em']:.4f}"
              f"{beam_part} | {secs:.0f}s")

        with csv_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([
                epoch, f"{lr_now:.6f}", f"{train_loss:.4f}",
                f"{ev['loss']:.4f}", f"{ev['cer']:.4f}",
                f"{ev['wer']:.4f}", f"{ev['em']:.4f}",
                f"{ev['cer_beam']:.4f}" if do_beam else "",
                f"{ev['wer_beam']:.4f}" if do_beam else "",
                f"{ev['em_beam']:.4f}" if do_beam else "",
                f"{secs:.1f}",
            ])
        if tb:
            tb.add_scalar("loss/train", train_loss, epoch)
            tb.add_scalar("loss/val", ev["loss"], epoch)
            tb.add_scalar("cer/val_greedy", ev["cer"], epoch)
            tb.add_scalar("wer/val_greedy", ev["wer"], epoch)
            tb.add_scalar("em/val_greedy", ev["em"], epoch)
            tb.add_scalar("lr", lr_now, epoch)
            if do_beam:
                tb.add_scalar("cer/val_beam", ev["cer_beam"], epoch)
                tb.add_scalar("wer/val_beam", ev["wer_beam"], epoch)
                tb.add_scalar("em/val_beam", ev["em_beam"], epoch)

        # Sample dump (every epoch — small file)
        worst = sorted(ev["samples"], key=lambda r: -r["cer_g"])[:8]
        best  = [r for r in ev["samples"] if r["em_g"] or r["em_b"]][:8]
        (out / "samples" / f"val_ep{epoch:03d}.json").write_text(
            json.dumps({"worst": worst, "best": best}, ensure_ascii=False, indent=2)
        )

        torch.save({"model": model.state_dict(), "epoch": epoch}, out / "last.pt")
        # Selection: prefer the BEAM EM signal when we have it (every 5 ep);
        # otherwise fall back to a slowly-improving CER.
        score = ev["em_beam"] if do_beam else ev["em"]
        if score > best_em_beam:
            best_em_beam = score
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_em_beam": score, "val_cer": ev["cer"]},
                       out / "best.pt")
    if tb: tb.close()
    print(f"best val EM (beam): {best_em_beam:.4f}  →  {out/'best.pt'}")


if __name__ == "__main__":
    main()

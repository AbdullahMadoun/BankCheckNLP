"""Train the Part C CRNN (CNN-BiLSTM-CTC, char-level) on legal-amount crops.

This script trains a CRNN model on Arabic legal amount crops. It tracks 
validation CER (Character Error Rate), WER (Word Error Rate), and 
EM (Exact Match) per epoch. Training metrics and model checkpoints 
are exported, along with TensorBoard logs and sample predictions.
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

# Setup paths
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from partc.dataset import LegalDataset, collate
from partc.decode import cer, wer, exact_match, greedy_decode
from partc.model import CRNN

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(message)s")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the training script.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Train the Part C CRNN model.")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=32, help="Batch size for training and validation.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for the optimizer.")
    parser.add_argument("--workers", type=int, default=4, help="Number of DataLoader workers.")
    parser.add_argument("--out", type=str, default="runs/partc_crnn_v1", help="Output directory for runs.")
    parser.add_argument("--device", type=str, default="auto", help="Device to train on ('auto', 'cuda', 'mps', 'cpu').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--n-synth", type=int, default=0,
                        help="Synthetic samples per epoch (training only). 0 = real-only.")
    parser.add_argument("--synth-only", action="store_true",
                        help="Train on synthetic data ONLY (curriculum phase 1). Requires --n-synth > 0.")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="Load model weights from this checkpoint before training. "
                             "Useful for warm-starting from a pre-trained model.")
    return parser.parse_args()


def evaluate_model(
    model: nn.Module, 
    data_loader: DataLoader, 
    device: torch.device, 
    ctc_loss: nn.CTCLoss
) -> Dict[str, Any]:
    """Evaluate the model on a validation or test set.

    Args:
        model: The CRNN model to evaluate.
        data_loader: DataLoader providing evaluation data.
        device: Compute device to run the evaluation on.
        ctc_loss: The CTC loss function.

    Returns:
        Dictionary containing aggregated loss, CER, WER, EM, and sample predictions.
    """
    model.eval()
    total_samples = 0
    total_cer = 0.0
    total_wer = 0.0
    exact_match_count = 0
    total_loss = 0.0
    prediction_samples: List[Dict[str, Any]] = []

    with torch.no_grad():
        for images, targets, target_lengths, _, sample_names, gold_texts in data_loader:
            images = images.to(device, non_blocking=True)
            log_probs = model(images)
            
            # log_probs shape: (sequence_length, batch_size, num_classes)
            # input_lengths indicates the predicted sequence length for each item in the batch
            input_lengths = torch.full(
                (images.size(0),), log_probs.size(0), dtype=torch.long, device=device
            )
            
            loss = ctc_loss(log_probs, targets.to(device), input_lengths, target_lengths.to(device))
            total_loss += loss.item() * images.size(0)
            
            predictions = greedy_decode(log_probs)
            
            for name, prediction, gold in zip(sample_names, predictions, gold_texts):
                char_error_rate = cer(prediction, gold)
                word_error_rate = wer(prediction, gold)
                is_exact_match = exact_match(prediction, gold)
                
                total_cer += char_error_rate
                total_wer += word_error_rate
                exact_match_count += int(is_exact_match)
                total_samples += 1
                
                prediction_samples.append({
                    "name": name,
                    "gold": gold,
                    "pred": prediction,
                    "cer": round(char_error_rate, 4),
                    "wer": round(word_error_rate, 4),
                    "em": is_exact_match
                })

    # Avoid division by zero
    normalization_factor = max(total_samples, 1)
    
    return {
        "loss": total_loss / normalization_factor,
        "cer": total_cer / normalization_factor,
        "wer": total_wer / normalization_factor,
        "em": exact_match_count / normalization_factor,
        "samples": prediction_samples,
        "total_samples": total_samples
    }


def save_prediction_samples(samples: List[Dict[str, Any]], file_path: Path, top_k: int = 8) -> None:
    """Dump the best and worst sample predictions into a JSON file for analysis.

    Args:
        samples: List of prediction dictionaries.
        file_path: Path to the output JSON file.
        top_k: Number of best/worst samples to retain. Defaults to 8.
    """
    worst_samples = sorted(samples, key=lambda sample: -sample["cer"])[:top_k]
    best_samples = [sample for sample in samples if sample["em"]][:top_k]
    
    output_data = {
        "worst": worst_samples,
        "best": best_samples
    }
    
    file_path.write_text(json.dumps(output_data, ensure_ascii=False, indent=2))


def train_one_epoch(
    model: nn.Module, 
    data_loader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    scheduler: Any, 
    ctc_loss: nn.CTCLoss, 
    device: torch.device
) -> float:
    """Run a single training epoch.

    Args:
        model: The CRNN model to train.
        data_loader: DataLoader providing the training dataset.
        optimizer: Optimization algorithm.
        scheduler: Learning rate scheduler.
        ctc_loss: The CTC loss function.
        device: Compute device.

    Returns:
        The average training loss for the epoch.
    """
    model.train()
    running_loss = 0.0
    samples_seen = 0

    for images, targets, target_lengths, _, _, _ in data_loader:
        images = images.to(device, non_blocking=True)
        log_probs = model(images)
        
        input_lengths = torch.full(
            (images.size(0),), log_probs.size(0), dtype=torch.long, device=device
        )
        
        loss = ctc_loss(log_probs, targets.to(device), input_lengths, target_lengths.to(device))
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        samples_seen += images.size(0)

    # Step the learning rate scheduler per epoch
    scheduler.step()
    
    average_loss = running_loss / max(samples_seen, 1)
    return average_loss


def determine_device(device_arg: str) -> torch.device:
    """Determine the PyTorch compute device based on availability and user input.

    Args:
        device_arg: The requested device ('auto', 'cuda', 'mps', 'cpu').

    Returns:
        The resolved PyTorch device.
    """
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    
    return torch.device(device_arg)


def main() -> None:
    """Main function to configure and execute the training pipeline."""
    args = parse_arguments()

    torch.manual_seed(args.seed)
    device = determine_device(args.device)

    # Setup directories
    output_dir = ROOT_DIR / args.out
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(exist_ok=True)
    
    # Setup TensorBoard
    tensorboard_writer = SummaryWriter(output_dir / "tb") if HAS_TENSORBOARD else None

    # Initialize datasets and dataloaders
    train_dataset = LegalDataset(
        split="train", 
        augment=True, 
        n_synth=args.n_synth,
        synth_only=args.synth_only
    )
    val_dataset = LegalDataset(split="val")
    
    logging.info(
        f"Initialized Datasets -> Train: {len(train_dataset)} "
        f"(synth_only={args.synth_only}, n_synth={args.n_synth}) | "
        f"Val: {len(val_dataset)} | Device: {device}"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate, drop_last=True,
        pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=collate
    )

    # Initialize model
    model = CRNN().to(device)
    
    # Warm-start logic
    if args.init_from is not None:
        state = torch.load(args.init_from, map_location=device, weights_only=False)
        model_weights = state["model"] if "model" in state else state
        model.load_state_dict(model_weights)
        
        epoch_str = state.get('epoch', '?')
        val_cer_str = state.get('val_cer', '?')
        logging.info(f"Warm-started from {args.init_from} (Epoch: {epoch_str}, Val CER: {val_cer_str})")

    # Define loss function, optimizer, and scheduler
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Setup metrics CSV
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "epoch", "lr", "train_loss", "val_loss", 
            "val_cer", "val_wer", "val_em", "duration_secs"
        ])
        
    # Save training arguments configuration
    config_path = output_dir / "train_args.json"
    config_path.write_text(json.dumps(vars(args), indent=2, default=str))

    best_val_cer = float("inf")

    # Main training loop
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train for one epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, ctc_loss, device)
        current_lr = optimizer.param_groups[0]["lr"]

        # Evaluate model
        eval_metrics = evaluate_model(model, val_loader, device, ctc_loss)
        
        # Dump best/worst predictions
        sample_path = samples_dir / f"val_ep{epoch:03d}.json"
        save_prediction_samples(eval_metrics["samples"], sample_path)
        
        duration = time.time() - start_time
        
        # Log epoch summary
        logging.info(
            f"Ep {epoch:3d}/{args.epochs} | LR {current_lr:.5f} | Tr {train_loss:.4f} | "
            f"Val CER {eval_metrics['cer']:.4f} WER {eval_metrics['wer']:.4f} EM {eval_metrics['em']:.4f} | "
            f"{duration:.0f}s"
        )

        # Write to metrics CSV
        with csv_path.open("a", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                epoch, 
                f"{current_lr:.6f}", 
                f"{train_loss:.4f}",
                f"{eval_metrics['loss']:.4f}", 
                f"{eval_metrics['cer']:.4f}",
                f"{eval_metrics['wer']:.4f}", 
                f"{eval_metrics['em']:.4f}", 
                f"{duration:.1f}",
            ])
            
        # Log to TensorBoard
        if tensorboard_writer:
            tensorboard_writer.add_scalar("loss/train", train_loss, epoch)
            tensorboard_writer.add_scalar("loss/val", eval_metrics["loss"], epoch)
            tensorboard_writer.add_scalar("cer/val", eval_metrics["cer"], epoch)
            tensorboard_writer.add_scalar("wer/val", eval_metrics["wer"], epoch)
            tensorboard_writer.add_scalar("em/val", eval_metrics["em"], epoch)
            tensorboard_writer.add_scalar("lr", current_lr, epoch)
            
        # Save checkpoints
        last_checkpoint_path = output_dir / "last.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch}, last_checkpoint_path)
        
        # Model selection based on Validation CER
        if eval_metrics["cer"] < best_val_cer:
            best_val_cer = eval_metrics["cer"]
            best_checkpoint_path = output_dir / "best.pt"
            torch.save({
                "model": model.state_dict(), 
                "epoch": epoch,
                "val_cer": eval_metrics["cer"], 
                "val_em": eval_metrics["em"]
            }, best_checkpoint_path)

    if tensorboard_writer:
        tensorboard_writer.close()
        
    best_checkpoint_path = output_dir / "best.pt"
    logging.info(f"Best Val CER: {best_val_cer:.4f}  →  {best_checkpoint_path}")


if __name__ == "__main__":
    main()

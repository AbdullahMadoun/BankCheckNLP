"""CTC forced-alignment scorer using the existing v2 char-CRNN.

Given an image and a candidate string, compute log P(candidate | image)
via the CTC forward algorithm. We use ``torch.nn.functional.ctc_loss``
which returns negative log-likelihood; we negate and length-normalize.

Two normalization options:
  - per-character: divide by len(candidate) (default)
  - per-frame:     divide by T (CNN time-steps)

Per-character is the standard length-normalization for CTC scoring of
candidate strings — without it, shorter strings always win.
"""
from __future__ import annotations
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

from .model import CRNN
from .vocab import encode, BLANK
from .dataset import IMG_HEIGHT, IMG_MAX_WIDTH, MEAN, STD


def load_image_tensor(path: str | Path) -> torch.Tensor:
    """Load and preprocess a legal-patch image to a (1, 1, H, W) tensor."""
    img = Image.open(path).convert("L")
    w, h = img.size
    new_w = max(1, int(round(w * IMG_HEIGHT / h)))
    img = img.resize((new_w, IMG_HEIGHT), Image.BILINEAR)
    if new_w > IMG_MAX_WIDTH:
        img = img.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
    arr = np.array(img, dtype=np.uint8)
    t = torch.from_numpy(arr).float().div_(255.0)
    t = (t - MEAN) / STD
    return t.unsqueeze(0).unsqueeze(0)              # (1, 1, H, W)


def load_model(checkpoint: str | Path, *, device: str = "cpu") -> CRNN:
    model = CRNN()
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval().to(device)
    return model


@torch.no_grad()
def compute_logp(model: CRNN, image_tensor: torch.Tensor) -> torch.Tensor:
    """Run forward pass and return (T, V) log-probability matrix."""
    logp = model(image_tensor)                      # (T, B=1, V)
    return logp.squeeze(1)                          # (T, V)


def score_candidate(logp: torch.Tensor, candidate: str,
                    *, normalize_by: str = "char") -> float:
    """Score a candidate string against pre-computed (T, V) log-probs.

    Returns length-normalized log P(candidate | image). Higher is better
    (i.e. less negative). Returns -inf for empty/CTC-infeasible candidates.

    normalize_by:
      'char'  → divide by len(target) (default)
      'frame' → divide by T
      'none'  → return raw log-prob (will be biased toward shorter strings)
    """
    target = encode(candidate, strict=False)
    if not target:
        return float("-inf")
    T = logp.size(0)
    # CTC needs T >= len(target) (loose lower bound; tighter is 2L+1 with
    # repeats but our targets typically don't repeat consecutive chars).
    if T < len(target):
        return float("-inf")

    logp_t = logp.unsqueeze(1)                      # (T, 1, V)
    target_t = torch.tensor(target, dtype=torch.long).unsqueeze(0)
    input_lens = torch.tensor([T], dtype=torch.long)
    target_lens = torch.tensor([len(target)], dtype=torch.long)
    loss = F.ctc_loss(
        logp_t, target_t, input_lens, target_lens,
        blank=BLANK, reduction="sum", zero_infinity=True,
    )
    log_prob = -loss.item()
    if normalize_by == "char":
        return log_prob / len(target)
    if normalize_by == "frame":
        return log_prob / T
    return log_prob


def best_candidate(logp: torch.Tensor, candidates: list[str],
                   *, normalize_by: str = "char") -> tuple[str, float, list[float]]:
    """Pick highest-scoring candidate. Returns (best, best_score, all_scores)."""
    if not candidates:
        return "", float("-inf"), []
    scores = [score_candidate(logp, c, normalize_by=normalize_by) for c in candidates]
    best_i = max(range(len(candidates)), key=lambda i: scores[i])
    return candidates[best_i], scores[best_i], scores

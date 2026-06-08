"""Focal CTC loss (Feng et al., 2019).

Standard CTC loss is `-log P(target | input)` reduced over the batch.
Focal CTC weights each sample by ``(1 - exp(-loss))^gamma`` so hard,
high-loss samples dominate the gradient. Useful when synth/real domain
mismatch causes some samples to plateau while others train fine.

Reduces to vanilla CTC when gamma == 0.
"""
from __future__ import annotations

import torch
from torch import nn


class FocalCTCLoss(nn.Module):
    def __init__(self, blank: int = 0, gamma: float = 1.0, zero_infinity: bool = True):
        super().__init__()
        self.gamma = gamma
        # We need per-sample CTC loss, so reduction='none'.
        self.ctc_none = nn.CTCLoss(blank=blank, reduction="none", zero_infinity=zero_infinity)
        self.ctc_mean = nn.CTCLoss(blank=blank, reduction="mean", zero_infinity=zero_infinity)

    def forward(self, log_probs, targets, input_lengths, target_lengths):
        if self.gamma == 0:
            return self.ctc_mean(log_probs, targets, input_lengths, target_lengths)
        per_sample = self.ctc_none(log_probs, targets, input_lengths, target_lengths)
        # Normalize by target length to avoid penalizing long sequences twice.
        per_sample = per_sample / target_lengths.clamp_min(1).to(per_sample.dtype)
        # Down-weight easy (low-loss) samples.
        weight = (1.0 - torch.exp(-per_sample)).clamp(min=1e-6) ** self.gamma
        return (weight * per_sample).mean()

"""Focal Connectionist Temporal Classification (CTC) Loss.

This module implements the Focal CTC loss as proposed in Feng et al. (2019).
Standard CTC loss is computed as `-log P(target | input)` reduced over the batch.
Focal CTC loss introduces a weighting factor `(1 - exp(-loss))^gamma` to each sample.
This focuses the training gradient on hard, high-loss samples and prevents easy,
low-loss samples from overwhelming the gradient. This is particularly useful in
scenarios like synthetic/real domain mismatch, where some samples plateau quickly
while others continue to train.

When `gamma` is set to 0.0, this reduces to vanilla CTC loss.
"""

from __future__ import annotations

import torch
from torch import nn


class FocalCTCLoss(nn.Module):
    """Focal CTC Loss module for sequence-to-sequence tasks.
    
    Attributes:
        gamma: The focusing parameter. Higher values place more focus on hard
            examples. When gamma is 0, this behaves exactly like standard CTCLoss.
        ctc_none: Standard PyTorch CTCLoss instance with no reduction, used
            to calculate per-sample losses.
        ctc_mean: Standard PyTorch CTCLoss instance with mean reduction, used
            as a fallback when gamma == 0.
    """

    def __init__(self, blank: int = 0, gamma: float = 1.0, zero_infinity: bool = True):
        """Initializes the FocalCTCLoss module.

        Args:
            blank: The index of the blank label in the vocabulary.
            gamma: The focusing parameter. Set to 0.0 for standard CTC loss.
            zero_infinity: Whether to zero infinite losses and the associated gradients.
                Often useful when input sequences are too short to align to target sequences.
        """
        super().__init__()
        self.gamma = gamma
        
        # Unreduced CTC loss for calculating the focal weights per sample.
        self.ctc_none = nn.CTCLoss(
            blank=blank, 
            reduction="none", 
            zero_infinity=zero_infinity
        )
        
        # Mean-reduced CTC loss used as a fast fallback when gamma == 0.
        self.ctc_mean = nn.CTCLoss(
            blank=blank, 
            reduction="mean", 
            zero_infinity=zero_infinity
        )

    def forward(
        self, 
        log_probs: torch.Tensor, 
        targets: torch.Tensor, 
        input_lengths: torch.Tensor, 
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Computes the Focal CTC Loss.

        Args:
            log_probs: Log probabilities of the outputs. Shape is typically
                (input_length, batch_size, num_classes).
            targets: Target sequences. Shape can be either (batch_size, target_length)
                or a 1D tensor of concatenated targets.
            input_lengths: Lengths of the inputs (batch_size,).
            target_lengths: Lengths of the targets (batch_size,).

        Returns:
            A scalar tensor containing the computed Focal CTC loss over the batch.
        """
        # Fallback to standard CTC loss if focusing parameter is 0
        if self.gamma == 0.0:
            return self.ctc_mean(log_probs, targets, input_lengths, target_lengths)
            
        # Calculate raw unreduced per-sample CTC loss
        per_sample_loss = self.ctc_none(log_probs, targets, input_lengths, target_lengths)
        
        # Normalize the loss by target length to prevent excessively penalizing long sequences
        target_lengths_clamped = target_lengths.clamp_min(1).to(per_sample_loss.dtype)
        normalized_loss = per_sample_loss / target_lengths_clamped
        
        # Calculate the focal weight: (1 - exp(-loss))^gamma
        # Clamped to min 1e-6 for numerical stability
        focal_weight = (1.0 - torch.exp(-normalized_loss)).clamp(min=1e-6) ** self.gamma
        
        # Apply the focal weight and compute the mean across the batch
        focal_loss = (focal_weight * normalized_loss).mean()
        
        return focal_loss

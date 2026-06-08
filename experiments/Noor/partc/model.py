"""CRNN: CNN backbone + 2-layer BiLSTM + linear classifier for Part C.

Designed for fixed-height input (H=64). The CNN downsamples height to 1 with
height-only pooling, preserving width as the time dimension fed to the LSTM.
Total CNN downsample factor on width is 4 (two 2-stride width pools).
"""
from __future__ import annotations

import torch
from torch import nn

from .vocab import VOCAB_SIZE


def _conv(in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, s, p),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class CRNN(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, lstm_hidden: int = 384, lstm_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            _conv(1, 64),                           # H=64
            nn.MaxPool2d(2, 2),                     # H=32, W/2
            _conv(64, 128),
            nn.MaxPool2d(2, 2),                     # H=16, W/4
            _conv(128, 256),
            _conv(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),           # H=8, W/4
            _conv(256, 512),
            _conv(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),           # H=4, W/4
            nn.Conv2d(512, 512, kernel_size=(4, 1), stride=1, padding=0),  # H=1, W/4
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * lstm_hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 64, W) → log-probs (T, B, vocab_size) for CTC."""
        feat = self.cnn(x)                          # (B, 512, 1, T)
        assert feat.size(2) == 1, f"expected H=1, got {feat.size(2)}"
        feat = feat.squeeze(2).permute(2, 0, 1)     # (T, B, 512)
        seq, _ = self.lstm(feat)
        logits = self.head(seq)                     # (T, B, V)
        return logits.log_softmax(dim=-1)

    def time_steps_for_width(self, w: int) -> int:
        return w // 4

"""Char-level CRNN over the unified KHATT+legal vocab (`partc.charset`).

Same backbone as `partc.model.CRNN` but:
  - output dim = unified VOCAB_SIZE (77 with blank)
  - linear-head bias initializer accepts a per-class log-frequency prior so
    the model starts with the empirical character distribution as its prior
    instead of uniform — gives a 5-10 epoch head start on convergence.
"""
from __future__ import annotations

import torch
from torch import nn

from .charset import VOCAB_SIZE, BLANK


def _conv(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, 1, 1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class UniCRNN(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE,
                 lstm_hidden: int = 384, lstm_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            _conv(1, 64),                            # H=64
            nn.MaxPool2d(2, 2),                      # H=32, W/2
            _conv(64, 128),
            nn.MaxPool2d(2, 2),                      # H=16, W/4
            _conv(128, 256),
            _conv(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),            # H=8,  W/4
            _conv(256, 512),
            _conv(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),            # H=4,  W/4
            nn.Conv2d(512, 512, kernel_size=(4, 1), stride=1, padding=0),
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
        self.vocab_size = vocab_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)
        assert feat.size(2) == 1, f"expected H=1, got {feat.size(2)}"
        feat = feat.squeeze(2).permute(2, 0, 1)
        seq, _ = self.lstm(feat)
        logits = self.head(seq)
        return logits.log_softmax(dim=-1)

    def time_steps_for_width(self, w: int) -> int:
        return w // 4

    @torch.no_grad()
    def init_head_bias(self, log_freqs: torch.Tensor, blank_bias: float = 2.0):
        """Initialize the linear head's per-class bias from log-frequency prior.

        log_freqs: (vocab_size,) tensor of log P(class) — for the blank class
        we override with `blank_bias` (positive ⇒ favor blanks early).
        """
        assert log_freqs.shape == (self.vocab_size,)
        b = log_freqs.clone()
        b[BLANK] = blank_bias
        # Center so largest is 0 to avoid huge logits in first batches.
        b = b - b.max()
        self.head.bias.data.copy_(b)

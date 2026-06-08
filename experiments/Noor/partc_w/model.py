"""CRNN with extra width pooling for token-level legal-amount recognition.

Same backbone shape as `partc.model.CRNN` but with one additional width-2
maxpool to bring the time dimension down from W/4 to W/8. Reasoning: token
sequences are 8 entries on median (vs ~35 chars). With T=W/4≈192 timesteps
and only 8 emit positions, CTC overwhelmingly emits blanks and the model
collapses onto the most-frequent token. Halving T to W/8≈96 tightens the
alignment without hurting capacity.
"""
from __future__ import annotations

import torch
from torch import nn

from .vocab import VOCAB_SIZE


def _conv(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, 1, 1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class TokenCRNN(nn.Module):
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
            nn.MaxPool2d((2, 2), (2, 2)),            # H=8,  W/8   ← extra width pool
            _conv(256, 512),
            _conv(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),            # H=4,  W/8
            nn.Conv2d(512, 512, kernel_size=(4, 1), stride=1, padding=0),  # H=1, W/8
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
        feat = self.cnn(x)
        assert feat.size(2) == 1, f"expected H=1, got {feat.size(2)}"
        feat = feat.squeeze(2).permute(2, 0, 1)      # (T, B, 512)
        seq, _ = self.lstm(feat)
        logits = self.head(seq)                      # (T, B, V)
        return logits.log_softmax(dim=-1)

    def time_steps_for_width(self, w: int) -> int:
        return w // 8

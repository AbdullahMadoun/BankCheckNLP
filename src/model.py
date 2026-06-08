"""
CRNN Architecture for Arabic Bank Check Recognition.

This module implements a Convolutional Recurrent Neural Network (CRNN) that combines
a CNN backbone with a 2-layer Bidirectional LSTM and a linear classifier.

It is specifically designed for input images with a fixed height of 64 pixels.
The CNN downsamples the height to 1 using height-only pooling, while preserving
the width as the time dimension which is subsequently fed into the LSTM.
The total CNN downsampling factor on the width is 4 (via two 2-stride width pools).
"""

from __future__ import annotations

import torch
from torch import nn

from .vocab import VOCAB_SIZE


def _create_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
) -> nn.Sequential:
    """
    Creates a standard convolutional block containing a Conv2d layer, 
    Batch Normalization, and a ReLU activation.

    Args:
        in_channels (int): Number of channels in the input image.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int, optional): Size of the convolving kernel. Defaults to 3.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Zero-padding added to both sides of the input. Defaults to 1.

    Returns:
        nn.Sequential: A sequential container with the Conv2d, BatchNorm2d, and ReLU layers.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network (CRNN) for Optical Character Recognition.

    This model extracts visual features using a CNN backbone and sequences them
    through a Bidirectional LSTM. The output is projected to vocabulary logits
    for Connectionist Temporal Classification (CTC) loss.

    Attributes:
        cnn (nn.Sequential): Convolutional feature extractor.
        lstm (nn.LSTM): Bidirectional LSTM for sequence modeling.
        head (nn.Linear): Linear classifier to project LSTM outputs to vocabulary size.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        lstm_hidden: int = 384,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ):
        """
        Initializes the CRNN model.

        Args:
            vocab_size (int): Size of the target vocabulary. Defaults to VOCAB_SIZE.
            lstm_hidden (int): Number of hidden units in each LSTM layer. Defaults to 384.
            lstm_layers (int): Number of recurrent layers in the LSTM. Defaults to 2.
            dropout (float): Dropout probability applied between LSTM layers. Defaults to 0.2.
        """
        super().__init__()

        # CNN Backbone Architecture
        # Input image expected shape: (Batch, 1, 64, Width)
        self.cnn = nn.Sequential(
            _create_conv_block(1, 64),               # Feature shape: (B, 64, 64, W)
            nn.MaxPool2d(2, 2),                      # Feature shape: (B, 64, 32, W/2)
            
            _create_conv_block(64, 128),             # Feature shape: (B, 128, 32, W/2)
            nn.MaxPool2d(2, 2),                      # Feature shape: (B, 128, 16, W/4)
            
            _create_conv_block(128, 256),            # Feature shape: (B, 256, 16, W/4)
            _create_conv_block(256, 256),            # Feature shape: (B, 256, 16, W/4)
            nn.MaxPool2d((2, 1), (2, 1)),            # Feature shape: (B, 256, 8, W/4)
            
            _create_conv_block(256, 512),            # Feature shape: (B, 512, 8, W/4)
            _create_conv_block(512, 512),            # Feature shape: (B, 512, 8, W/4)
            nn.MaxPool2d((2, 1), (2, 1)),            # Feature shape: (B, 512, 4, W/4)
            
            # Final convolution to collapse height from 4 to 1
            nn.Conv2d(
                512, 512, kernel_size=(4, 1), stride=1, padding=0
            ),                                       # Feature shape: (B, 512, 1, W/4)
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Bidirectional LSTM for Sequence Modeling
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Linear Classifier Head
        self.head = nn.Linear(2 * lstm_hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the CRNN model.

        Args:
            x (torch.Tensor): Input image tensor of shape (Batch, 1, 64, Width).

        Returns:
            torch.Tensor: Log-probabilities tensor of shape (Time, Batch, vocab_size)
                          suitable for use with CTC loss.
        """
        # Feature extraction
        feat = self.cnn(x)                           # Shape: (B, 512, 1, T)
        
        # Ensure the height has been properly collapsed to 1
        assert feat.size(2) == 1, f"Expected height of 1, but got {feat.size(2)}"
        
        # Prepare features for the LSTM
        # Remove height dimension and permute to (Time, Batch, Channels)
        feat = feat.squeeze(2).permute(2, 0, 1)      # Shape: (T, B, 512)
        
        # Sequence modeling
        seq, _ = self.lstm(feat)                     # Shape: (T, B, 2 * lstm_hidden)
        
        # Classification
        logits = self.head(seq)                      # Shape: (T, B, vocab_size)
        
        return logits.log_softmax(dim=-1)

    def time_steps_for_width(self, width: int) -> int:
        """
        Calculates the number of sequence time steps produced for a given input image width.
        
        Since the CNN backbone applies two 2x2 max-pooling layers with stride 2
        in the width dimension, the final width (time steps) will be input width / 4.

        Args:
            width (int): The original width of the input image.

        Returns:
            int: The resulting number of time steps along the sequence.
        """
        return width // 4

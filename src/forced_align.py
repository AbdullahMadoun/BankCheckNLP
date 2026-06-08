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

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset import IMG_HEIGHT, IMG_MAX_WIDTH, MEAN, STD
from .model import CRNN
from .vocab import BLANK, encode


def load_image_tensor(image_path: str | Path) -> torch.Tensor:
    """Loads and preprocesses an image for the CRNN model.

    The image is converted to grayscale, resized to a fixed height while
    maintaining the aspect ratio, and cropped if it exceeds the maximum width.
    The resulting tensor is normalized using predefined mean and standard deviation.

    Args:
        image_path (str | Path): The path to the image file to load.

    Returns:
        torch.Tensor: A 4D tensor of shape (1, 1, height, width) containing
            the normalized pixel values.
    """
    image = Image.open(image_path).convert("L")
    width, height = image.size

    # Resize image to target height while maintaining aspect ratio
    new_width = max(1, int(round(width * IMG_HEIGHT / height)))
    image = image.resize((new_width, IMG_HEIGHT), Image.BILINEAR)

    # Crop the image if the new width exceeds the maximum allowed width
    if new_width > IMG_MAX_WIDTH:
        image = image.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))

    # Convert to tensor and normalize
    image_array = np.array(image, dtype=np.uint8)
    image_tensor = torch.from_numpy(image_array).float().div_(255.0)
    normalized_tensor = (image_tensor - MEAN) / STD

    # Add batch and channel dimensions: (1, 1, H, W)
    return normalized_tensor.unsqueeze(0).unsqueeze(0)


def load_model(checkpoint: str | Path, *, device: str = "cpu") -> CRNN:
    """Loads the CRNN model from a checkpoint.

    Args:
        checkpoint (str | Path): Path to the model checkpoint file.
        device (str, optional): The device to load the model on ("cpu" or "cuda").
            Defaults to "cpu".

    Returns:
        CRNN: The loaded CRNN model in evaluation mode.
    """
    model = CRNN()
    state_dict = torch.load(checkpoint, map_location=device, weights_only=False)

    # Extract the model state if it is nested within a checkpoint dictionary
    if "model" in state_dict:
        state_dict = state_dict["model"]

    model.load_state_dict(state_dict)
    model.eval().to(device)

    return model


@torch.no_grad()
def compute_logp(model: CRNN, image_tensor: torch.Tensor) -> torch.Tensor:
    """Computes the log-probability matrix for a given image tensor.

    This function runs a forward pass through the CRNN model and returns the
    log-probabilities of character classes at each time step.

    Args:
        model (CRNN): The CRNN model to use for inference.
        image_tensor (torch.Tensor): The preprocessed image tensor of shape
            (1, 1, height, width).

    Returns:
        torch.Tensor: A 2D tensor of shape (time_steps, vocab_size) containing
            log-probabilities.
    """
    # Model output shape is (time_steps, batch_size=1, vocab_size)
    log_probabilities = model(image_tensor)

    # Remove the batch dimension to get (time_steps, vocab_size)
    return log_probabilities.squeeze(1)


def score_candidate(
    log_probabilities: torch.Tensor,
    candidate: str,
    *,
    normalize_by: str = "char"
) -> float:
    """Scores a candidate string against the computed log-probabilities.

    Calculates the length-normalized log-likelihood, P(candidate | image),
    using the CTC forward algorithm. Higher scores (less negative) indicate
    better matches. Returns -infinity for empty or CTC-infeasible candidates.

    Args:
        log_probabilities (torch.Tensor): A 2D tensor of shape
            (time_steps, vocab_size) containing log-probabilities from the model.
        candidate (str): The candidate string to score.
        normalize_by (str, optional): The normalization strategy to use.
            - "char": Divide by the length of the candidate string (default).
            - "frame": Divide by the number of time steps.
            - "none": Return the raw log-probability (biased towards shorter strings).

    Returns:
        float: The scored probability for the candidate string.
    """
    target_sequence = encode(candidate, strict=False)

    if not target_sequence:
        return float("-inf")

    num_time_steps = log_probabilities.size(0)
    target_length = len(target_sequence)

    # CTC requires the number of time steps to be at least the target length
    if num_time_steps < target_length:
        return float("-inf")

    # Add batch dimension: (time_steps, 1, vocab_size)
    log_probs_batched = log_probabilities.unsqueeze(1)

    # Prepare target tensors
    targets_tensor = torch.tensor(target_sequence, dtype=torch.long).unsqueeze(0)
    input_lengths = torch.tensor([num_time_steps], dtype=torch.long)
    target_lengths = torch.tensor([target_length], dtype=torch.long)

    # Calculate CTC loss (negative log-likelihood)
    loss = F.ctc_loss(
        log_probs_batched,
        targets_tensor,
        input_lengths,
        target_lengths,
        blank=BLANK,
        reduction="sum",
        zero_infinity=True,
    )

    # Convert loss to log-probability
    log_prob = -loss.item()

    # Normalize score based on the chosen strategy
    if normalize_by == "char":
        return log_prob / target_length
    if normalize_by == "frame":
        return log_prob / num_time_steps

    return log_prob


def best_candidate(
    log_probabilities: torch.Tensor,
    candidates: list[str],
    *,
    normalize_by: str = "char"
) -> tuple[str, float, list[float]]:
    """Selects the highest-scoring candidate from a list of candidates.

    Args:
        log_probabilities (torch.Tensor): A 2D tensor of shape
            (time_steps, vocab_size) containing log-probabilities from the model.
        candidates (list[str]): A list of candidate strings to evaluate.
        normalize_by (str, optional): The normalization strategy to use.
            Defaults to "char".

    Returns:
        tuple[str, float, list[float]]: A tuple containing:
            - The highest-scoring candidate string.
            - The score of the highest-scoring candidate.
            - A list of scores for all candidates in the same order.
    """
    if not candidates:
        return "", float("-inf"), []

    scores = [
        score_candidate(log_probabilities, candidate, normalize_by=normalize_by)
        for candidate in candidates
    ]

    best_index = max(range(len(candidates)), key=lambda i: scores[i])

    return candidates[best_index], scores[best_index], scores

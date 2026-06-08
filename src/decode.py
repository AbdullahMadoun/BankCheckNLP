"""CTC decoding and evaluation metrics for Part-C of the Bank Check NLP project.

This module provides utilities for greedy decoding of Connectionist Temporal
Classification (CTC) outputs and calculating standard NLP string evaluation
metrics like Character Error Rate (CER), Word Error Rate (WER), and exact match.
"""

from __future__ import annotations

from typing import Sequence

import torch

from .vocab import BLANK, IDX_TO_CHAR


def greedy_decode(log_probabilities: torch.Tensor) -> list[str]:
    """Decodes a batch of CTC log probabilities using greedy search.

    This function extracts the most likely character sequence for each item
    in the batch by finding the argmax at each time step. It collapses
    repeated characters and removes CTC blank tokens to form the final
    transcriptions.

    Args:
        log_probabilities: A tensor of shape (sequence_length, batch_size, vocab_size)
            containing the log probabilities of characters.

    Returns:
        A list of decoded strings corresponding to each item in the batch.
    """
    # Find the index of the max probability at each time step.
    # Transpose to shape (batch_size, sequence_length) for easier iteration.
    predicted_ids = log_probabilities.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    
    decoded_strings = []
    for sequence in predicted_ids:
        previous_token = -1
        decoded_chars = []
        
        for token in sequence:
            # Collapse repeated tokens and ignore the CTC blank token
            if token != previous_token and token != BLANK:
                # Get the character from the vocabulary, defaulting to empty string
                decoded_chars.append(IDX_TO_CHAR.get(token, ""))
            previous_token = token
            
        decoded_strings.append("".join(decoded_chars))
        
    return decoded_strings


def _levenshtein_distance(source: Sequence, target: Sequence) -> int:
    """Computes the Levenshtein edit distance between two sequences.

    This generalizes the edit distance calculation for both character-level
    (strings) and word-level (lists of strings) sequences. It calculates
    the minimum number of single-element insertions, deletions, or
    substitutions required to transform the source into the target.

    Args:
        source: The source sequence to be transformed.
        target: The target sequence to transform into.

    Returns:
        The integer edit distance.
    """
    source_len = len(source)
    target_len = len(target)

    # Fast paths for empty sequences
    if not source_len:
        return target_len
    if not target_len:
        return source_len

    # We use a 1D dynamic programming array to optimize space from O(N*M) to O(M).
    dp_array = list(range(target_len + 1))

    for i in range(1, source_len + 1):
        prev_diagonal = dp_array[0]
        dp_array[0] = i

        for j in range(1, target_len + 1):
            current_value = dp_array[j]
            cost = 0 if source[i - 1] == target[j - 1] else 1
            
            dp_array[j] = min(
                dp_array[j] + 1,           # Deletion from source
                dp_array[j - 1] + 1,       # Insertion into source
                prev_diagonal + cost       # Substitution
            )
            prev_diagonal = current_value

    return dp_array[target_len]


def edit_distance(source: str, target: str) -> int:
    """Computes the character-level edit distance between two strings.

    Args:
        source: The source string.
        target: The target string.

    Returns:
        The number of character operations required.
    """
    return _levenshtein_distance(source, target)


def edit_distance_words(source_words: list[str], target_words: list[str]) -> int:
    """Computes the word-level edit distance between two lists of words.

    Args:
        source_words: The source list of words.
        target_words: The target list of words.

    Returns:
        The number of word operations required.
    """
    return _levenshtein_distance(source_words, target_words)


def cer(prediction: str, gold_truth: str) -> float:
    """Calculates the Character Error Rate (CER) between prediction and ground truth.

    CER is defined as the edit distance between the two strings divided by
    the length of the ground truth string.

    Args:
        prediction: The predicted text string.
        gold_truth: The true ground truth text string.

    Returns:
        The calculated CER as a float. Returns 0.0 if both are empty,
        or 1.0 if only the gold truth is empty.
    """
    if not gold_truth:
        return 0.0 if not prediction else 1.0
    return edit_distance(prediction, gold_truth) / len(gold_truth)


def wer(prediction: str, gold_truth: str) -> float:
    """Calculates the Word Error Rate (WER) between prediction and ground truth.

    WER is defined as the word-level edit distance between the two sentences
    divided by the number of words in the ground truth sentence.

    Args:
        prediction: The predicted text string.
        gold_truth: The true ground truth text string.

    Returns:
        The calculated WER as a float. Returns 0.0 if both are empty,
        or 1.0 if only the gold truth is empty.
    """
    gold_words = gold_truth.split()
    predicted_words = prediction.split()
    
    if not gold_words:
        return 0.0 if not predicted_words else 1.0
        
    return edit_distance_words(predicted_words, gold_words) / len(gold_words)


def exact_match(prediction: str, gold_truth: str) -> bool:
    """Determines if the prediction exactly matches the ground truth.

    Args:
        prediction: The predicted text string.
        gold_truth: The true ground truth text string.

    Returns:
        True if the strings are identical, False otherwise.
    """
    return prediction == gold_truth

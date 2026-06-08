"""Vocabulary for Part B courtesy recognition.

Index 0 is the CTC blank. Indices 1..10 are digits '0'..'9'. Index 11 is '.'.
"""
from __future__ import annotations

BLANK = 0
CHARS = "0123456789."          # 11 emit-classes
VOCAB_SIZE = len(CHARS) + 1    # +1 for blank — total 12 output classes

CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}


def encode(s: str) -> list[int]:
    """String → list of class indices (1..11). Raises if any char is OOV."""
    return [CHAR_TO_IDX[c] for c in s]


def decode(ids: list[int]) -> str:
    """Class indices → string. Skips blanks; unknown indices become ''."""
    return "".join(IDX_TO_CHAR.get(i, "") for i in ids if i != BLANK)

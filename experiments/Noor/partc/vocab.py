"""Character-level vocabulary for Part C legal-amount recognition.

Character set was derived from all 1698 train+val raw_text labels in
dataset/patches/manifest.json — a frozen 60-character set. Index 0 is the
CTC blank; indices 1..60 are emit-classes.

Unlike the prior token-level Part C experiment, this vocab covers every
character that appears in the gold labels, so there is no silent OOV
filtering at the dataset level.
"""
from __future__ import annotations

BLANK = 0

# Sorted distinct chars across all raw_text. Order is stable so trained
# checkpoints stay decodable.
CHARS = (
    " #/0123456789\\"
    "،ءآأإئابةتثجحخدرسشصضطظعغفقكلمنهوىي"
    "ًَ"
    "٠١٢٣٤٥٦٧٨٩"
)
assert len(CHARS) == len(set(CHARS)), "duplicate char in vocab"

VOCAB_SIZE = len(CHARS) + 1            # 61: 60 emit-classes + blank

CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}


class UnknownCharError(ValueError):
    pass


def encode(s: str, *, strict: bool = True) -> list[int]:
    """String → list of class indices. With strict=True, raise on OOV."""
    out: list[int] = []
    for c in s:
        if c in CHAR_TO_IDX:
            out.append(CHAR_TO_IDX[c])
        elif strict:
            raise UnknownCharError(f"unknown char {c!r} in {s!r}")
    return out


def decode(ids: list[int]) -> str:
    return "".join(IDX_TO_CHAR.get(i, "") for i in ids if i != BLANK)

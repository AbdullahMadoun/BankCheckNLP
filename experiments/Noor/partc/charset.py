"""Unified character vocab covering KHATT (general Arabic) + legal-amount labels.

Built once, frozen here so saved checkpoints stay decodable. Index 0 is the
CTC blank; indices 1..len(CHARS) are emit classes. Character order is the
sorted union of everything observed in
  - dataset/patches/manifest.json (train+val raw_text for legal)
  - Teklia/KHATT_v1.0 train split (HF mirror)

79 characters total; blank-inclusive vocab size = 80.

If a char appears in either source, it's in the vocab — so the same model
can be pretrained on KHATT, fine-tuned on legal, and decode either domain.
"""
from __future__ import annotations

BLANK = 0

# Sorted union of: legal raw_text chars (60) + KHATT all-splits chars (58) → 79.
# Computed offline from train+val+test labels of both corpora.
CHARS = ' !"#,-./0123456789:;I\\_،؛؟ءآأؤإئابةتثجحخدذرزسشصضطظعغـفقكلمنهوىيًَُِّْ٠١٢٣٤٥٦٧٨٩'
assert len(CHARS) == len(set(CHARS)), "duplicate char in unified vocab"

VOCAB_SIZE = len(CHARS) + 1                # 72: 71 emit + blank

CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}


class UnknownCharError(ValueError):
    pass


def encode(s: str, *, strict: bool = True) -> list[int]:
    out: list[int] = []
    for c in s:
        if c in CHAR_TO_IDX:
            out.append(CHAR_TO_IDX[c])
        elif strict:
            raise UnknownCharError(f"unknown char {c!r} in {s!r}")
    return out


def decode(ids: list[int]) -> str:
    return "".join(IDX_TO_CHAR.get(i, "") for i in ids if i != BLANK)

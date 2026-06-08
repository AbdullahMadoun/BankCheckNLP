"""Token-level vocab adapter.

Reuses the closed Arabic number-word vocabulary built earlier in
`training/part_c_legal/vocabulary.py` so we don't rewrite the long
spelling-variant table. Wraps it with the same surface API as
`partc.vocab` so `partc_w.dataset` / `model` can be drop-in.
"""
from __future__ import annotations
import sys
from pathlib import Path

# Allow `import training.part_c_legal.vocabulary` whether or not the project
# root is on sys.path (it is when run from project root, may not be on remote).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training.part_c_legal.vocabulary import (   # noqa: E402
    BLANK,
    NUM_CLASSES,        # = len(TOKENS) + 1   (CTC output dim)
    VOCAB_SIZE as _EMIT_CLASSES,
    TOKENS,
    TOKEN_TO_IDX,
    IDX_TO_TOKEN,
    UnknownTokenError,
    encode as _strict_encode,
    decode as _strict_decode,
    can_encode,
)

VOCAB_SIZE = NUM_CLASSES                  # alias used by model.py


def encode(s: str, *, strict: bool = False) -> list[int]:
    """Encode an Arabic legal-amount string into token IDs.

    Default strict=False — silently skip OOV words. About 9.7% of train+val
    labels have at least one OOV word under the base vocab; dropping the
    word is preferable to dropping the sample.
    """
    return _strict_encode(s, strict=strict)


def decode(ids: list[int]) -> str:
    """Token-id list → space-joined Arabic string."""
    return _strict_decode(ids)

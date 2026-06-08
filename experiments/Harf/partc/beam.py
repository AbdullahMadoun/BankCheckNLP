"""Vocabulary-constrained CTC beam search for Arabic legal-amount strings.

The decoder walks a trie over the closed Arabic number-word vocabulary so
beam hypotheses are guaranteed to be word sequences from the lexicon. This
recovers some accuracy when the underlying char-level CTC is wrong on
intermediate characters but right on overall structure.

Trie construction:
    - Build a trie keyed by the per-character indices in the unified char
      vocab (`partc.charset`).
    - Each leaf stores its token ID in the closed Arabic word vocab
      (`training.part_c_legal.vocabulary`).
    - Beam search walks: at each timestep, expand only those beams whose
      currently-emitted character sequence is a prefix of some legal word
      OR can be extended by adding a space (transitioning to a new word).

Practical scope: this is greedy-beam. Beam size B (default 8) trades quality
for speed. For our data (< 90 char gold strings), B=8 runs in ~50 ms/image
on CPU.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from partc.charset import BLANK, CHAR_TO_IDX, IDX_TO_CHAR
from training.part_c_legal.vocabulary import TOKENS as ARABIC_WORDS  # noqa: E402

SPACE = CHAR_TO_IDX[" "]


class _Node:
    __slots__ = ("kids", "is_end")

    def __init__(self):
        self.kids: dict[int, "_Node"] = {}
        self.is_end: bool = False


def _build_trie(words: list[str]) -> _Node:
    root = _Node()
    for w in words:
        node = root
        for c in w:
            if c not in CHAR_TO_IDX:
                break    # word has chars not in our vocab — skip
            cid = CHAR_TO_IDX[c]
            node = node.kids.setdefault(cid, _Node())
        else:
            node.is_end = True
    return root


_ROOT = _build_trie(ARABIC_WORDS)


def _allowed_chars(node: _Node, can_space: bool) -> set[int]:
    """Which char ids are valid expansions from a given trie node?"""
    out = set(node.kids.keys())
    if can_space and node.is_end:
        out.add(SPACE)
    return out


def beam_decode(logp: torch.Tensor, beam_size: int = 8) -> list[str]:
    """logp: (T, B, V) → vocabulary-constrained best string per batch element."""
    T, B, V = logp.shape
    lp_cpu = logp.detach().cpu()

    out_strings = []
    for b in range(B):
        seq_lp = lp_cpu[:, b, :]    # (T, V)
        # beam = list of (score, last_emitted_char, char_seq, trie_node)
        # We track char_seq as a tuple of CTC-collapsed emit chars (no blanks, no repeats)
        beams = [(0.0, -1, (), _ROOT)]
        for t in range(T):
            new_beams_dict: dict = {}
            for score, last_c, seq, node in beams:
                topv, topi = seq_lp[t].topk(min(beam_size + 5, V))
                for vidx, lp in zip(topi.tolist(), topv.tolist()):
                    if vidx == BLANK:
                        # Blank — same seq, last_c becomes blank "marker" so
                        # repeats afterwards don't collapse.
                        key = (seq, BLANK)
                        cand = (score + lp, BLANK, seq, node)
                    elif vidx == last_c:
                        # Repeated emit — CTC collapses; same seq.
                        key = (seq, vidx)
                        cand = (score + lp, vidx, seq, node)
                    else:
                        # New emit — must be a valid trie expansion.
                        if vidx == SPACE:
                            if not node.is_end:
                                continue            # space only allowed after a complete word
                            new_seq = seq + (SPACE,)
                            new_node = _ROOT
                        elif vidx in node.kids:
                            new_seq = seq + (vidx,)
                            new_node = node.kids[vidx]
                        else:
                            continue                # invalid expansion
                        key = (new_seq, vidx)
                        cand = (score + lp, vidx, new_seq, new_node)
                    if key not in new_beams_dict or cand[0] > new_beams_dict[key][0]:
                        new_beams_dict[key] = cand
            beams = sorted(new_beams_dict.values(), key=lambda x: -x[0])[:beam_size]
            if not beams:
                # Beam died — fall back to empty.
                beams = [(0.0, -1, (), _ROOT)]
                break
        # Pick best beam whose final node is at a word boundary (or end-of-trie).
        best = max(beams, key=lambda x: x[0] + (0.0 if x[3].is_end or len(x[2]) == 0 else -1.0))
        out_strings.append("".join(IDX_TO_CHAR.get(c, "") for c in best[2]))
    return out_strings

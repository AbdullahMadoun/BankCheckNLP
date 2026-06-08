"""Prefix-beam CTC decoder for Part B (digit strings).

Standard CTC prefix-beam decoding. Vocabulary is 12 classes (blank, '0'-'9', '.'),
so we can afford a wide beam. Returns top-K hypotheses as (string, log_prob)
pairs, where log_prob is the LOG-PROBABILITY of the string given the image
under the CTC model — i.e. log Σ_alignments P(alignment | image).

We also expose a forced-alignment scorer (analogous to partc.forced_align)
so we can score arbitrary digit strings under Part B.
"""
from __future__ import annotations
from collections import defaultdict
import math

import torch
import torch.nn.functional as F

from .vocab import BLANK, IDX_TO_CHAR, CHAR_TO_IDX


def _logsumexp(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def prefix_beam_topk(logp: torch.Tensor, *, k: int = 10) -> list[tuple[str, float]]:
    """Return up-to-K decoded strings + their CTC log-probabilities.

    logp: (T, V) log-softmax outputs from the Part B CRNN. Returns a list of
    (string, log_prob) sorted by log_prob descending.

    Implementation: prefix-beam search. Each beam state tracks two
    probabilities: P(prefix ending in blank) and P(prefix ending in non-blank).
    """
    T, V = logp.shape
    # state: prefix (tuple of ints) → (log P_blank, log P_nonblank)
    NEG_INF = float("-inf")
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        next_beam: dict[tuple[int, ...], tuple[float, float]] = defaultdict(
            lambda: (NEG_INF, NEG_INF)
        )
        # Take top-K classes per frame as a pruning heuristic to avoid
        # iterating the full vocab × beam every step.
        topk_classes = torch.topk(logp[t], min(V, k * 2)).indices.tolist()
        # Always include blank
        if BLANK not in topk_classes:
            topk_classes.append(BLANK)
        for prefix, (pb, pnb) in beam.items():
            for c in topk_classes:
                lp = logp[t, c].item()
                if c == BLANK:
                    nb_pb, nb_pnb = next_beam[prefix]
                    nb_pb = _logsumexp(nb_pb, _logsumexp(pb + lp, pnb + lp))
                    next_beam[prefix] = (nb_pb, nb_pnb)
                else:
                    if prefix and prefix[-1] == c:
                        # Same char as previous: extending non-blank requires
                        # blank between (so we use pb only); staying on the
                        # same char doubles non-blank prob (collapse to one).
                        new_prefix = prefix + (c,)
                        nb_pb, nb_pnb = next_beam[new_prefix]
                        nb_pnb = _logsumexp(nb_pnb, pb + lp)
                        next_beam[new_prefix] = (nb_pb, nb_pnb)
                        # repeat without extension
                        nb_pb2, nb_pnb2 = next_beam[prefix]
                        nb_pnb2 = _logsumexp(nb_pnb2, pnb + lp)
                        next_beam[prefix] = (nb_pb2, nb_pnb2)
                    else:
                        new_prefix = prefix + (c,)
                        nb_pb, nb_pnb = next_beam[new_prefix]
                        nb_pnb = _logsumexp(nb_pnb, _logsumexp(pb + lp, pnb + lp))
                        next_beam[new_prefix] = (nb_pb, nb_pnb)
        # Prune to top-K beams by combined log-prob
        scored = [
            (prefix, _logsumexp(pb, pnb))
            for prefix, (pb, pnb) in next_beam.items()
        ]
        scored.sort(key=lambda x: -x[1])
        beam = {prefix: next_beam[prefix] for prefix, _ in scored[:k]}

    # Final ranking
    out: list[tuple[str, float]] = []
    for prefix, (pb, pnb) in beam.items():
        lp = _logsumexp(pb, pnb)
        s = "".join(IDX_TO_CHAR.get(c, "") for c in prefix)
        out.append((s, lp))
    out.sort(key=lambda x: -x[1])
    return out


def score_digit_string(logp: torch.Tensor, s: str,
                       *, normalize_by: str = "char") -> float:
    """Score a candidate digit string against pre-computed (T, V) log-probs."""
    target = [CHAR_TO_IDX[c] for c in s if c in CHAR_TO_IDX]
    if not target:
        return float("-inf")
    T = logp.size(0)
    if T < len(target):
        return float("-inf")
    logp_t = logp.unsqueeze(1)
    target_t = torch.tensor(target, dtype=torch.long).unsqueeze(0)
    input_lens = torch.tensor([T], dtype=torch.long)
    target_lens = torch.tensor([len(target)], dtype=torch.long)
    loss = F.ctc_loss(
        logp_t, target_t, input_lens, target_lens,
        blank=BLANK, reduction="sum", zero_infinity=True,
    )
    log_prob = -loss.item()
    if normalize_by == "char":
        return log_prob / len(target)
    if normalize_by == "frame":
        return log_prob / T
    return log_prob

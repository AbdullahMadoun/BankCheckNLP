"""CTC decoding + Part-C-word metrics."""
from __future__ import annotations

import torch

from .vocab import BLANK, IDX_TO_TOKEN


def greedy_decode(logp: torch.Tensor) -> list[str]:
    """logp: (T, B, V) → list of space-joined Arabic strings (length B)."""
    ids = logp.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out = []
    for seq in ids:
        prev = -1
        toks = []
        for k in seq:
            if k != prev and k != BLANK:
                toks.append(IDX_TO_TOKEN.get(k, ""))
            prev = k
        out.append(" ".join(toks))
    return out


def _edit_distance(a, b):
    n, m = len(a), len(b)
    if n == 0: return m
    if m == 0: return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]; dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def cer(pred: str, gold: str) -> float:
    if not gold:
        return 0.0 if not pred else 1.0
    return _edit_distance(pred, gold) / len(gold)


def wer(pred: str, gold: str) -> float:
    g = gold.split()
    if not g:
        return 0.0 if not pred.split() else 1.0
    return _edit_distance(pred.split(), g) / len(g)


def exact_match(pred: str, gold: str) -> bool:
    return pred.split() == gold.split()    # whitespace-tolerant


def word_accuracy(pred: str, gold: str) -> float:
    """Per-word agreement counted at corresponding positions (truncate to min)."""
    p, g = pred.split(), gold.split()
    if not g:
        return 1.0 if not p else 0.0
    n = min(len(p), len(g))
    if n == 0: return 0.0
    matches = sum(1 for i in range(n) if p[i] == g[i])
    return matches / max(len(p), len(g))    # penalize length mismatch

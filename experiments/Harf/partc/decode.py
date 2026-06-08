"""CTC decoding + Part-C metrics."""
from __future__ import annotations

import torch

from .vocab import BLANK, IDX_TO_CHAR


def greedy_decode(logp: torch.Tensor) -> list[str]:
    ids = logp.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out = []
    for seq in ids:
        prev = -1
        chars = []
        for k in seq:
            if k != prev and k != BLANK:
                chars.append(IDX_TO_CHAR.get(k, ""))
            prev = k
        out.append("".join(chars))
    return out


def edit_distance(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def cer(pred: str, gold: str) -> float:
    if not gold:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, gold) / len(gold)


def wer(pred: str, gold: str) -> float:
    g = gold.split()
    if not g:
        return 0.0 if not pred.split() else 1.0
    return edit_distance_words(pred.split(), g) / len(g)


def edit_distance_words(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if n == 0: return m
    if m == 0: return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def exact_match(pred: str, gold: str) -> bool:
    return pred == gold

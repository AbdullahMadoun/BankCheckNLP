"""CTC decoding + Part-B metrics."""
from __future__ import annotations

import torch

from .vocab import BLANK, IDX_TO_CHAR


def greedy_decode(logp: torch.Tensor) -> list[str]:
    """logp: (T, B, V) log-probs → list of decoded strings (length B).

    Standard CTC greedy: argmax per time step, collapse repeats, drop blanks.
    """
    ids = logp.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T)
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


def cer(pred: str, gold: str) -> float:
    """Character error rate via Levenshtein distance / |gold|."""
    if not gold:
        return 0.0 if not pred else 1.0
    n, m = len(pred), len(gold)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if pred[i - 1] == gold[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m] / m


def amount_equal(pred: str, gold: str, *, tol_fils: int = 0) -> bool:
    """Are pred and gold the same SAR amount?

    Both interpreted as decimal SAR; missing decimal == .00. Optional tolerance
    in fils (1/100 SAR) lets us be lenient on the cents portion if needed.
    """
    try:
        a = round(float(pred) * 100)
        b = round(float(gold) * 100)
    except ValueError:
        return False
    return abs(a - b) <= tol_fils


# Saudi check courtesy format: <digits>(.<1-2 digits>)?  with no thousands sep.
_VALID = __import__("re").compile(r"^\d+(\.\d{1,2})?$")


def sanitize_amount(pred: str) -> tuple[str, str]:
    """Normalize a CRNN prediction into a parseable Saudi-check amount string.

    Returns (clean, failure_type) where failure_type is one of:
        ok               -- already valid
        empty            -- model produced nothing
        leading_period   -- ".123" -> "0.123"
        trailing_period  -- "123." -> "123"
        multi_period     -- "12.3.4" -> dropped extra periods, kept first
        too_many_decimals -- "12.345" -> truncated to "12.34"
        invalid          -- could not be coerced into a valid amount
    """
    if not pred:
        return "", "empty"
    s = pred
    fail = "ok"
    if s.startswith("."):
        s = "0" + s
        fail = "leading_period"
    if s.endswith("."):
        s = s[:-1]
        fail = "trailing_period" if fail == "ok" else fail
    if s.count(".") > 1:
        # keep first '.', drop the rest
        first = s.find(".")
        s = s[: first + 1] + s[first + 1 :].replace(".", "")
        fail = "multi_period" if fail == "ok" else fail
    if "." in s:
        whole, frac = s.split(".", 1)
        if len(frac) > 2:
            s = whole + "." + frac[:2]
            fail = "too_many_decimals" if fail == "ok" else fail
    if not _VALID.match(s):
        return s, "invalid"
    return s, fail

"""Arabic legal-amount grammar generator.

Maps an integer N to a set of Arabic strings that a Saudi-check writer
might use to spell N out as a legal amount. Two outputs:

  - gen_amount(n)        → set of NORMALIZED candidate body strings
                           (used for set-membership coverage scoring)
  - gen_amount_raw(n)    → small set of RAW candidate strings (~5–20)
                           selected as plausible canonical spellings;
                           used as the candidate set for CTC forced
                           alignment against an image.
  - gen_legal_raw(n)     → adds prefix/currency/suffix decoration to raw

We deliberately over-generate at the *normalized* level (writer
behavior is irregular: gender concord broken, ة/ه swapped, hamza
variants, ألف vs آلاف misuses) but stay parsimonious at the raw
level.

Implementation note
-------------------
All composition runs on normalized sets to avoid the prefix×body×
currency×suffix cross-product blowup. Raw forms are only materialized
on demand and only for the canonical subset.
"""
from __future__ import annotations
import re

# ─────────────────────────────────────────────────────────────────────────────
# Normalization (HATFormer-style)

_TASHKEEL = re.compile(r"[ً-ْٰ]")
_HAMZA = re.compile(r"[أإآٱ]")
_TATWEEL = "ـ"


def normalize(s: str) -> str:
    """Canonicalize Arabic for fair comparison.

    1. drop tashkeel + alef-khanjariya
    2. drop tatweel ـ
    3. أ إ آ ٱ → ا
    4. ى → ي
    5. ة → ه
    6. collapse whitespace
    """
    s = _TASHKEEL.sub("", s)
    s = s.replace(_TATWEEL, "")
    s = _HAMZA.sub("ا", s)
    s = s.replace("ى", "ي")
    s = s.replace("ة", "ه")
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ─────────────────────────────────────────────────────────────────────────────
# Lexicon (raw forms — what a writer might literally produce)

_UNIT_RAW: dict[int, list[str]] = {
    1: ["واحد"],
    2: ["اثنان", "اثنين", "اثنتان", "اثنتين"],
    3: ["ثلاثة", "ثلاث"],
    4: ["أربعة", "أربع"],
    5: ["خمسة", "خمس"],
    6: ["ستة", "ست"],
    7: ["سبعة", "سبع"],
    8: ["ثمانية", "ثماني", "ثمان"],
    9: ["تسعة", "تسع"],
}

_TEEN_RAW: dict[int, list[str]] = {
    10: ["عشرة", "عشر"],
    11: ["أحد عشر", "إحدى عشرة", "إحدى عشر"],
    12: ["اثنا عشر", "اثني عشر", "اثنتا عشرة", "اثنتي عشرة"],
    13: ["ثلاثة عشر", "ثلاث عشرة", "ثلاث عشر"],
    14: ["أربعة عشر", "أربع عشرة", "أربع عشر"],
    15: ["خمسة عشر", "خمس عشرة", "خمس عشر"],
    16: ["ستة عشر", "ست عشرة", "ست عشر"],
    17: ["سبعة عشر", "سبع عشرة", "سبع عشر"],
    18: ["ثمانية عشر", "ثمان عشرة", "ثماني عشرة", "ثمان عشر", "ثماني عشر"],
    19: ["تسعة عشر", "تسع عشرة", "تسع عشر"],
}

_TENS_RAW: dict[int, list[str]] = {
    20: ["عشرون", "عشرين"],
    30: ["ثلاثون", "ثلاثين"],
    40: ["أربعون", "أربعين"],
    50: ["خمسون", "خمسين"],
    60: ["ستون", "ستين"],
    70: ["سبعون", "سبعين"],
    80: ["ثمانون", "ثمانين"],
    90: ["تسعون", "تسعين"],
}

_HUNDRED_PREFIX: dict[int, list[str]] = {
    300: ["ثلاث", "ثلاثة"],
    400: ["أربع", "أربعة"],
    500: ["خمس"],
    600: ["ست"],
    700: ["سبع"],
    800: ["ثمان", "ثماني"],
    900: ["تسع"],
}
_HUNDRED_SUFFIX = ["مائة", "مئة", "ماءة"]   # Arabic spellings for "100"
_HUNDRED_RAW: dict[int, list[str]] = {
    100: ["مائة", "مئة"],
    200: ["مائتان", "مائتين", "مئتان", "مئتين", "مائتتان"],
}
for _h, _prefixes in _HUNDRED_PREFIX.items():
    forms: list[str] = []
    for _p in _prefixes:
        for _s in _HUNDRED_SUFFIX:
            forms.append(f"{_p}{_s}")        # compound: ثلاثمائة
            forms.append(f"{_p} {_s}")       # separate: ثلاث مائة
    _HUNDRED_RAW[_h] = forms

_THOUSAND_SG = ["ألف"]
_THOUSAND_DUAL = ["ألفان", "ألفين"]
_THOUSAND_PL = ["آلاف"]

_MILLION_SG = ["مليون"]
_MILLION_DUAL = ["مليونان", "مليونين"]
_MILLION_PL = ["ملايين"]

RIYAL_RAW = ["ريال", "ريالا", "ريالاً", "ريال سعودي", "ريالا سعوديا"]
PREFIX_RAW = ["", "فقط ", "و قدره ", "وقدره ", "قدره ", "مبلغ ", "وهو ", "بمبلغ "]
SUFFIX_RAW = ["", " لا غير", " لاغير", " فقط لا غير", " فقط لاغير", " فقط",
              " فقط لا غيره"]


# ─────────────────────────────────────────────────────────────────────────────
# Pre-normalized lexicon (as frozensets) for fast set-based composition

def _norm_set(strs: list[str]) -> frozenset[str]:
    return frozenset(normalize(s) for s in strs if s)


UNIT_N = {k: _norm_set(v) for k, v in _UNIT_RAW.items()}
TEEN_N = {k: _norm_set(v) for k, v in _TEEN_RAW.items()}
TENS_N = {k: _norm_set(v) for k, v in _TENS_RAW.items()}
HUNDRED_N = {k: _norm_set(v) for k, v in _HUNDRED_RAW.items()}
THOUSAND_SG_N = _norm_set(_THOUSAND_SG)
THOUSAND_DUAL_N = _norm_set(_THOUSAND_DUAL)
THOUSAND_PL_N = _norm_set(_THOUSAND_PL)
MILLION_SG_N = _norm_set(_MILLION_SG)
MILLION_DUAL_N = _norm_set(_MILLION_DUAL)
MILLION_PL_N = _norm_set(_MILLION_PL)
RIYAL_N = _norm_set(RIYAL_RAW)
PREFIX_N = frozenset(normalize(p).strip() for p in PREFIX_RAW)
SUFFIX_N = frozenset(normalize(s).strip() for s in SUFFIX_RAW)


# ─────────────────────────────────────────────────────────────────────────────
# Set-based composition (normalized everywhere)

def _waw_join(left_set: frozenset[str] | set[str],
              right_set: frozenset[str] | set[str]) -> set[str]:
    """Compose two normalized sets with optional waw connector
    (full ' و ', elided ' و', or no waw — Saudi-vernacular drop)."""
    out: set[str] = set()
    for l in left_set:
        for r in right_set:
            if not r:
                out.add(l); continue
            if not l:
                out.add(r); continue
            out.add(f"{l} و {r}")
            out.add(f"{l} و{r}")
            out.add(f"{l} {r}")
    return out


def _under_100_n(n: int) -> set[str]:
    if n == 0:
        return {""}
    if 1 <= n <= 9:
        return set(UNIT_N[n])
    if 10 <= n <= 19:
        return set(TEEN_N[n])
    if n % 10 == 0 and 20 <= n <= 90:
        return set(TENS_N[n])
    unit = n % 10
    ten = n - unit
    return _waw_join(UNIT_N[unit], TENS_N[ten])


def _under_1000_n(n: int) -> set[str]:
    if n < 100:
        return _under_100_n(n)
    hundreds = (n // 100) * 100
    rest = n % 100
    if rest == 0:
        return set(HUNDRED_N[hundreds])
    return _waw_join(HUNDRED_N[hundreds], _under_100_n(rest))


def _thousand_phrase_n(thousands: int) -> set[str]:
    if thousands == 1:
        return set(THOUSAND_SG_N)
    if thousands == 2:
        return set(THOUSAND_DUAL_N)
    if 3 <= thousands <= 10:
        units = TEEN_N[10] if thousands == 10 else UNIT_N[thousands]
        out: set[str] = set()
        for u in units:
            for plr in THOUSAND_PL_N:
                out.add(f"{u} {plr}")
            for sg in THOUSAND_SG_N:
                out.add(f"{u} {sg}")
        return out
    out = set()
    for nf in _under_1000_n(thousands):
        for sg in THOUSAND_SG_N:
            out.add(f"{nf} {sg}")
        for plr in THOUSAND_PL_N:
            out.add(f"{nf} {plr}")
    return out


def _million_phrase_n(millions: int) -> set[str]:
    if millions == 1:
        return set(MILLION_SG_N)
    if millions == 2:
        return set(MILLION_DUAL_N)
    if 3 <= millions <= 10:
        units = TEEN_N[10] if millions == 10 else UNIT_N[millions]
        out: set[str] = set()
        for u in units:
            for plr in MILLION_PL_N:
                out.add(f"{u} {plr}")
            for sg in MILLION_SG_N:
                out.add(f"{u} {sg}")
        return out
    out = set()
    for nf in _under_1000_n(millions):
        for sg in MILLION_SG_N:
            out.add(f"{nf} {sg}")
    return out


def gen_amount(n: int) -> set[str]:
    """Set of NORMALIZED amount-body strings for n (no decoration)."""
    if n == 0:
        return {"صفر"}
    if n < 1000:
        return _under_1000_n(n)
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        t_set = _thousand_phrase_n(thousands)
        if rest == 0:
            return t_set
        return _waw_join(t_set, _under_1000_n(rest))
    millions, rest = divmod(n, 1_000_000)
    m_set = _million_phrase_n(millions)
    if rest == 0:
        return m_set
    return _waw_join(m_set, gen_amount(rest))


def gen_legal(n: int) -> set[str]:
    """Set of NORMALIZED full legal-amount strings (prefix + body + currency + suffix)."""
    bodies = gen_amount(n)
    out: set[str] = set()
    for pre in PREFIX_N:
        prefix = (pre + " ") if pre else ""
        for body in bodies:
            for cur in RIYAL_N:
                for sfx in SUFFIX_N:
                    suffix = (" " + sfx) if sfx else ""
                    s = f"{prefix}{body} {cur}{suffix}"
                    out.add(re.sub(r"\s+", " ", s).strip())
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Canonical raw forms — small, well-chosen set per integer for CTC scoring.

def _under_100_raw(n: int, *, variants: int = 1) -> list[str]:
    """Variants 1 = canonical only, 2-3 = include alt unit/teen/ten forms."""
    if n == 0:
        return [""]
    if 1 <= n <= 9:
        return _UNIT_RAW[n][:variants]
    if 10 <= n <= 19:
        return _TEEN_RAW[n][:variants]
    if n % 10 == 0:
        return _TENS_RAW[n][:variants]
    unit = n % 10
    ten = n - unit
    out = []
    for u in _UNIT_RAW[unit][:variants]:
        for t in _TENS_RAW[ten][:variants]:
            out.append(f"{u} و{t}")
    return out


def _under_1000_raw(n: int, *, variants: int = 1) -> list[str]:
    if n < 100:
        return _under_100_raw(n, variants=variants)
    hundreds = (n // 100) * 100
    rest = n % 100
    hs = _HUNDRED_RAW[hundreds][:variants]
    if rest == 0:
        return hs
    rs = _under_100_raw(rest, variants=variants)
    return [f"{h} و{r}" for h in hs for r in rs]


def _thousand_phrase_raw(thousands: int, *, variants: int = 1) -> list[str]:
    if thousands == 1:
        return _THOUSAND_SG[:variants]
    if thousands == 2:
        return _THOUSAND_DUAL[:variants]
    if 3 <= thousands <= 10:
        units = _TEEN_RAW[10] if thousands == 10 else _UNIT_RAW[thousands]
        out = []
        for u in units[:variants]:
            out.append(f"{u} {_THOUSAND_PL[0]}")
        return out
    out = []
    for nf in _under_1000_raw(thousands, variants=variants):
        out.append(f"{nf} {_THOUSAND_SG[0]}")
    return out


def _million_phrase_raw(millions: int) -> list[str]:
    if millions == 1:
        return [_MILLION_SG[0]]
    if millions == 2:
        return [_MILLION_DUAL[0]]
    if 3 <= millions <= 10:
        u = _TEEN_RAW[10][0] if millions == 10 else _UNIT_RAW[millions][0]
        return [f"{u} {_MILLION_PL[0]}"]
    out = []
    for nf in _under_1000_raw(millions):
        out.append(f"{nf} {_MILLION_SG[0]}")
    return out


def _million_phrase_raw_v(millions: int, *, variants: int = 1) -> list[str]:
    return _million_phrase_raw(millions)


def gen_amount_raw(n: int, *, variants: int = 1) -> list[str]:
    """Raw amount strings for n. variants ∈ {1,2,3}: 1 = canonical only,
    higher = include unit/ten/hundred alt forms (gender flips, مائة/مئة, etc.)."""
    if n == 0:
        return ["صفر"]
    if n < 1000:
        return _under_1000_raw(n, variants=variants)
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        t = _thousand_phrase_raw(thousands, variants=variants)
        if rest == 0:
            return t
        out = []
        for ti in t:
            for ri in _under_1000_raw(rest, variants=variants):
                out.append(f"{ti} و{ri}")
        return out
    millions, rest = divmod(n, 1_000_000)
    m = _million_phrase_raw(millions)
    if rest == 0:
        return m
    out = []
    for mi in m:
        for ri in gen_amount_raw(rest, variants=variants):
            out.append(f"{mi} و{ri}")
    return out


def gen_legal_raw(n: int, *,
                  prefixes: list[str] | None = None,
                  suffixes: list[str] | None = None,
                  currency: list[str] | None = None,
                  variants: int = 2) -> list[str]:
    """Raw legal-amount candidate strings for CTC scoring.

    variants controls body-spelling diversity:
      1 = single canonical spelling
      2 = include 1-2 unit/teen alt forms per slot (≈ 6-30 candidates per int)
      3 = full alt-form expansion (can be hundreds of candidates)
    """
    if prefixes is None:
        prefixes = ["", "فقط "]
    if suffixes is None:
        suffixes = ["", " لا غير", " فقط لا غير"]
    if currency is None:
        currency = ["ريال"]
    out: list[str] = []
    bodies = gen_amount_raw(n, variants=variants)
    for pre in prefixes:
        for body in bodies:
            for cur in currency:
                for sfx in suffixes:
                    s = f"{pre}{body} {cur}{sfx}"
                    s = re.sub(r"\s+", " ", s).strip()
                    out.append(s)
    seen: set[str] = set()
    dedup: list[str] = []
    for s in out:
        if s not in seen:
            seen.add(s); dedup.append(s)
    return dedup

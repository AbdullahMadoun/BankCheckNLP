"""Arabic legal-amount grammar generator.

Maps an integer `n` to a set of Arabic strings that a Saudi-check writer
might use to spell `n` out as a legal amount.

Provides three main outputs:
  - gen_amount(n):
        Returns a set of NORMALIZED candidate body strings.
        (used for set-membership coverage scoring)
  - gen_amount_raw(n):
        Returns a small set of RAW candidate strings (~5-20) selected as
        plausible canonical spellings. Used as the candidate set for CTC
        forced alignment against an image.
  - gen_legal_raw(n):
        Adds prefix/currency/suffix decoration to the raw forms.

We deliberately over-generate at the *normalized* level to account for
irregular writer behavior (e.g., broken gender concord, ة/ه swapping,
hamza variants, ألف vs آلاف misuses) but stay parsimonious at the raw level.

Implementation Note:
--------------------
All composition runs on normalized sets to avoid the blowup of the
prefix × body × currency × suffix cross-product. Raw forms are only
materialized on demand and only for the canonical subset.
"""

from __future__ import annotations

import re

# ─────────────────────────────────────────────────────────────────────────────
# Normalization (HATFormer-style)
# ─────────────────────────────────────────────────────────────────────────────

_TASHKEEL = re.compile(r"[ً-ْٰ]")
_HAMZA = re.compile(r"[أإآٱ]")
_TATWEEL = "ـ"


def normalize(text: str) -> str:
    """Canonicalizes Arabic text for fair comparison.

    Performs the following normalizations:
    1. Drops tashkeel and alef-khanjariya
    2. Drops tatweel (ـ)
    3. Normalizes all hamza variants (أ إ آ ٱ) to a plain alef (ا)
    4. Converts alef maksura (ى) to yaa (ي)
    5. Converts taa marbuta (ة) to haa (ه)
    6. Collapses all whitespace into single spaces

    Args:
        text: The Arabic string to normalize.

    Returns:
        The fully normalized string.
    """
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = _HAMZA.sub("ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Lexicon (Raw forms — what a writer might literally produce)
# ─────────────────────────────────────────────────────────────────────────────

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

_HUNDRED_SUFFIX = ["مائة", "مئة", "ماءة"]  # Plausible Arabic spellings for "100"


def _build_hundreds_raw() -> dict[int, list[str]]:
    """Builds the dictionary of raw hundred forms."""
    hundreds = {
        100: ["مائة", "مئة"],
        200: ["مائتان", "مائتين", "مئتان", "مئتين", "مائتتان"],
    }
    for amount, prefixes in _HUNDRED_PREFIX.items():
        forms: list[str] = []
        for prefix in prefixes:
            for suffix in _HUNDRED_SUFFIX:
                forms.append(f"{prefix}{suffix}")  # Compound spelling: ثلاثمائة
                forms.append(f"{prefix} {suffix}")  # Separate spelling: ثلاث مائة
        hundreds[amount] = forms
    return hundreds


_HUNDRED_RAW: dict[int, list[str]] = _build_hundreds_raw()

_THOUSAND_SG = ["ألف"]
_THOUSAND_DUAL = ["ألفان", "ألفين"]
_THOUSAND_PL = ["آلاف"]

_MILLION_SG = ["مليون"]
_MILLION_DUAL = ["مليونان", "مليونين"]
_MILLION_PL = ["ملايين"]

RIYAL_RAW = ["ريال", "ريالا", "ريالاً", "ريال سعودي", "ريالا سعوديا"]
PREFIX_RAW = ["", "فقط ", "و قدره ", "وقدره ", "قدره ", "مبلغ ", "وهو ", "بمبلغ "]
SUFFIX_RAW = ["", " لا غير", " لاغير", " فقط لا غير", " فقط لاغير", " فقط", " فقط لا غيره"]


# ─────────────────────────────────────────────────────────────────────────────
# Pre-normalized lexicon (as frozensets) for fast set-based composition
# ─────────────────────────────────────────────────────────────────────────────

def _norm_set(strings: list[str]) -> frozenset[str]:
    """Helper to generate a frozenset of normalized non-empty strings."""
    return frozenset(normalize(s) for s in strings if s)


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
# Set-based composition (Normalized everywhere)
# ─────────────────────────────────────────────────────────────────────────────

def _waw_join(
    left_set: frozenset[str] | set[str], 
    right_set: frozenset[str] | set[str]
) -> set[str]:
    """Composes two normalized sets with an optional 'waw' connector.

    Explores variants such as:
      - Full connector: ' و '
      - Elided space connector: ' و'
      - No connector (Saudi-vernacular drop): ' '

    Args:
        left_set: Set of strings for the left operand.
        right_set: Set of strings for the right operand.

    Returns:
        A combined set containing all plausible connector forms.
    """
    out: set[str] = set()
    for left_str in left_set:
        for right_str in right_set:
            if not right_str:
                out.add(left_str)
                continue
            if not left_str:
                out.add(right_str)
                continue
                
            out.add(f"{left_str} و {right_str}")
            out.add(f"{left_str} و{right_str}")
            out.add(f"{left_str} {right_str}")
    return out


def _under_100_n(n: int) -> set[str]:
    """Generates normalized strings for numbers under 100.

    Args:
        n: Integer less than 100.

    Returns:
        Set of normalized Arabic representations.
    """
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
    """Generates normalized strings for numbers under 1,000.

    Args:
        n: Integer less than 1,000.

    Returns:
        Set of normalized Arabic representations.
    """
    if n < 100:
        return _under_100_n(n)
        
    hundreds = (n // 100) * 100
    rest = n % 100
    
    if rest == 0:
        return set(HUNDRED_N[hundreds])
        
    return _waw_join(HUNDRED_N[hundreds], _under_100_n(rest))


def _thousand_phrase_n(thousands: int) -> set[str]:
    """Generates normalized strings for thousand phrases.

    Args:
        thousands: Number of thousands.

    Returns:
        Set of normalized Arabic representations.
    """
    if thousands == 1:
        return set(THOUSAND_SG_N)
    if thousands == 2:
        return set(THOUSAND_DUAL_N)
        
    if 3 <= thousands <= 10:
        units = TEEN_N[10] if thousands == 10 else UNIT_N[thousands]
        out: set[str] = set()
        for unit in units:
            for plural in THOUSAND_PL_N:
                out.add(f"{unit} {plural}")
            for singular in THOUSAND_SG_N:
                out.add(f"{unit} {singular}")
        return out
        
    out = set()
    for number_form in _under_1000_n(thousands):
        for singular in THOUSAND_SG_N:
            out.add(f"{number_form} {singular}")
        for plural in THOUSAND_PL_N:
            out.add(f"{number_form} {plural}")
    return out


def _million_phrase_n(millions: int) -> set[str]:
    """Generates normalized strings for million phrases.

    Args:
        millions: Number of millions.

    Returns:
        Set of normalized Arabic representations.
    """
    if millions == 1:
        return set(MILLION_SG_N)
    if millions == 2:
        return set(MILLION_DUAL_N)
        
    if 3 <= millions <= 10:
        units = TEEN_N[10] if millions == 10 else UNIT_N[millions]
        out: set[str] = set()
        for unit in units:
            for plural in MILLION_PL_N:
                out.add(f"{unit} {plural}")
            for singular in MILLION_SG_N:
                out.add(f"{unit} {singular}")
        return out
        
    out = set()
    for number_form in _under_1000_n(millions):
        for singular in MILLION_SG_N:
            out.add(f"{number_form} {singular}")
    return out


def gen_amount(n: int) -> set[str]:
    """Generates normalized amount-body strings for a given number.
    
    This function outputs the body only, without prefixes, suffixes, or currency.

    Args:
        n: The integer amount to process.

    Returns:
        A set of normalized candidate strings.
    """
    if n == 0:
        return {"صفر"}
        
    if n < 1000:
        return _under_1000_n(n)
        
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        thousands_set = _thousand_phrase_n(thousands)
        if rest == 0:
            return thousands_set
        return _waw_join(thousands_set, _under_1000_n(rest))
        
    millions, rest = divmod(n, 1_000_000)
    millions_set = _million_phrase_n(millions)
    if rest == 0:
        return millions_set
    return _waw_join(millions_set, gen_amount(rest))


def gen_legal(n: int) -> set[str]:
    """Generates normalized full legal-amount strings.

    Combines the amount string with all plausible prefixes, suffixes, and currencies.

    Args:
        n: The integer amount to process.

    Returns:
        A set of fully normalized legal amount strings.
    """
    bodies = gen_amount(n)
    out: set[str] = set()
    
    for pre in PREFIX_N:
        prefix = (pre + " ") if pre else ""
        for body in bodies:
            for cur in RIYAL_N:
                for sfx in SUFFIX_N:
                    suffix = (" " + sfx) if sfx else ""
                    amount_str = f"{prefix}{body} {cur}{suffix}"
                    out.add(re.sub(r"\s+", " ", amount_str).strip())
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Canonical Raw Forms (Small, well-chosen set per integer for CTC scoring)
# ─────────────────────────────────────────────────────────────────────────────

def _under_100_raw(n: int, *, variants: int = 1) -> list[str]:
    """Generates raw strings for numbers under 100.

    Args:
        n: Integer less than 100.
        variants: 1 = canonical only, >1 = include alternative unit/teen/ten forms.

    Returns:
        List of raw Arabic representations.
    """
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
    out: list[str] = []
    for unit_str in _UNIT_RAW[unit][:variants]:
        for ten_str in _TENS_RAW[ten][:variants]:
            out.append(f"{unit_str} و{ten_str}")
    return out


def _under_1000_raw(n: int, *, variants: int = 1) -> list[str]:
    """Generates raw strings for numbers under 1,000.

    Args:
        n: Integer less than 1,000.
        variants: Variant inclusion level.

    Returns:
        List of raw Arabic representations.
    """
    if n < 100:
        return _under_100_raw(n, variants=variants)
        
    hundreds = (n // 100) * 100
    rest = n % 100
    hundreds_str = _HUNDRED_RAW[hundreds][:variants]
    
    if rest == 0:
        return hundreds_str
        
    rest_str = _under_100_raw(rest, variants=variants)
    return [f"{h} و{r}" for h in hundreds_str for r in rest_str]


def _thousand_phrase_raw(thousands: int, *, variants: int = 1) -> list[str]:
    """Generates raw strings for thousand phrases.

    Args:
        thousands: Number of thousands.
        variants: Variant inclusion level.

    Returns:
        List of raw Arabic representations.
    """
    if thousands == 1:
        return _THOUSAND_SG[:variants]
    if thousands == 2:
        return _THOUSAND_DUAL[:variants]
        
    if 3 <= thousands <= 10:
        units = _TEEN_RAW[10] if thousands == 10 else _UNIT_RAW[thousands]
        out: list[str] = []
        for unit_str in units[:variants]:
            out.append(f"{unit_str} {_THOUSAND_PL[0]}")
        return out
        
    out = []
    for number_form in _under_1000_raw(thousands, variants=variants):
        out.append(f"{number_form} {_THOUSAND_SG[0]}")
    return out


def _million_phrase_raw(millions: int) -> list[str]:
    """Generates raw strings for million phrases.

    Args:
        millions: Number of millions.

    Returns:
        List of raw Arabic representations.
    """
    if millions == 1:
        return [_MILLION_SG[0]]
    if millions == 2:
        return [_MILLION_DUAL[0]]
        
    if 3 <= millions <= 10:
        unit_str = _TEEN_RAW[10][0] if millions == 10 else _UNIT_RAW[millions][0]
        return [f"{unit_str} {_MILLION_PL[0]}"]
        
    out: list[str] = []
    for number_form in _under_1000_raw(millions):
        out.append(f"{number_form} {_MILLION_SG[0]}")
    return out


def _million_phrase_raw_v(millions: int, *, variants: int = 1) -> list[str]:
    """Alias for `_million_phrase_raw` providing a consistent interface."""
    return _million_phrase_raw(millions)


def gen_amount_raw(n: int, *, variants: int = 1) -> list[str]:
    """Generates raw amount strings for a given number.

    Args:
        n: The integer amount to process.
        variants: Diversity scale:
                  1 = canonical only
                  >1 = include unit/ten/hundred alternative forms
                  (e.g., gender flips, مائة/مئة).

    Returns:
        List of raw amount strings.
    """
    if n == 0:
        return ["صفر"]
    if n < 1000:
        return _under_1000_raw(n, variants=variants)
        
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        thousands_str = _thousand_phrase_raw(thousands, variants=variants)
        if rest == 0:
            return thousands_str
            
        out: list[str] = []
        for t_str in thousands_str:
            for r_str in _under_1000_raw(rest, variants=variants):
                out.append(f"{t_str} و{r_str}")
        return out
        
    millions, rest = divmod(n, 1_000_000)
    millions_str = _million_phrase_raw(millions)
    if rest == 0:
        return millions_str
        
    out = []
    for m_str in millions_str:
        for r_str in gen_amount_raw(rest, variants=variants):
            out.append(f"{m_str} و{r_str}")
    return out


def gen_legal_raw(
    n: int,
    *,
    prefixes: list[str] | None = None,
    suffixes: list[str] | None = None,
    currency: list[str] | None = None,
    variants: int = 2
) -> list[str]:
    """Generates raw legal-amount candidate strings for CTC scoring.

    Args:
        n: The integer amount to process.
        prefixes: List of prefix candidates. Defaults to ["", "فقط "].
        suffixes: List of suffix candidates. Defaults to ["", " لا غير", " فقط لا غير"].
        currency: List of currency candidates. Defaults to ["ريال"].
        variants: Controls body-spelling diversity:
                  1 = single canonical spelling
                  2 = include 1-2 unit/teen alternative forms per slot
                  3 = full alternative-form expansion

    Returns:
        A list of fully constructed, unique legal amount candidate strings.
    """
    prefixes = prefixes if prefixes is not None else ["", "فقط "]
    suffixes = suffixes if suffixes is not None else ["", " لا غير", " فقط لا غير"]
    currency = currency if currency is not None else ["ريال"]

    out: list[str] = []
    bodies = gen_amount_raw(n, variants=variants)
    
    for pre in prefixes:
        for body in bodies:
            for cur in currency:
                for sfx in suffixes:
                    amount_str = f"{pre}{body} {cur}{sfx}"
                    amount_str = re.sub(r"\s+", " ", amount_str).strip()
                    out.append(amount_str)
                    
    # Deduplicate while preserving order
    seen: set[str] = set()
    deduplicated: list[str] = []
    for amount_str in out:
        if amount_str not in seen:
            seen.add(amount_str)
            deduplicated.append(amount_str)
            
    return deduplicated

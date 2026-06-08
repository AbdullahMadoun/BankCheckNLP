"""
Rule-based Arabic check-amount parser.

Parses a legal-amount string (Arabic words) into a numeric value, or returns None
if the string can't be parsed unambiguously.

Features:
- Handles Saudi check structures: optional prefix, number-in-words, currency, halala part, optional suffix.
- Parses hundreds compounds (e.g., ثلاثمائه), dual forms (e.g., ألفان), and plural thousands (e.g., آلاف).
- Splits glued conjunctions (e.g., وعشرون -> و عشرون).
- Robust to spelling variants (e.g., ة/ه, alef variants, ى/ي) via arabic_normalize.heavy.

Returns a float when there's a halala component, and an int otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from arabic_normalize import heavy

# ============================================================================
# Lexicons
# ============================================================================
# All keys must already be in heavy-normalized form: alef->ا, ى->ي, ة->ه
# ============================================================================

UNITS: dict[str, int] = {
    "صفر": 0,
    "واحد": 1, "احد": 1, "احدي": 1,
    "اثنان": 2, "اثنين": 2, "اثنا": 2, "اثني": 2, "اثنتان": 2, "اثنتين": 2,
    "ثلاثه": 3, "ثلاث": 3, "ثلاثا": 3,
    "اربعه": 4, "اربع": 4, "اربعا": 4,
    "خمسه": 5, "خمس": 5, "خمسا": 5,
    "سته": 6, "ست": 6, "ستا": 6,
    "سبعه": 7, "سبع": 7, "سبعا": 7,
    "ثمانيه": 8, "ثماني": 8, "ثمانيا": 8, "ثمنيه": 8,
    "تسعه": 9, "تسع": 9, "تسعا": 9,
}

# 10 — note ثمان is 8, ثمانون is 80; عشر/عشره is 10
TEN: dict[str, int] = {
    "عشر": 10, "عشره": 10,
}

# 20-90, both nominative (-ون) and accusative (-ين)
TENS: dict[str, int] = {
    "عشرون": 20, "عشرين": 20,
    "ثلاثون": 30, "ثلاثين": 30, "ثلثون": 30, "ثلثين": 30,
    "اربعون": 40, "اربعين": 40, "ربعون": 40, "ربعين": 40,
    "خمسون": 50, "خمسين": 50,
    "ستون": 60, "ستين": 60, "ستعون": 60, "ستعين": 60,
    "سبعون": 70, "سبعين": 70,
    "ثمانون": 80, "ثمانين": 80, "ثمنون": 80, "ثمنين": 80,
    "تسعون": 90, "تسعين": 90, "تسون": 90, "تسوين": 90,
}

# Compound hundreds — single word forms (300-900 written as one word).
# Many spelling variants for 100/200 in handwritten checks: مائه, مئه, ميه, مايه, ماه.
HUNDREDS: dict[str, int] = {
    # 100 variants
    "مائه": 100, "مايه": 100, "مئه": 100, "ميه": 100, "ماه": 100,
    # 200 variants (dual form: مائتان/مئتان; oblique: مائتين/مئتين/ماتين)
    "مائتان": 200, "مائتين": 200,
    "مئتان": 200, "مئتين": 200,
    "ماتين": 200, "ميتين": 200,
    "مايتان": 200, "مايتين": 200,
    # 300-900 compound (with variants for the unit-prefix and 100-suffix)
    "ثلاثمائه": 300, "ثلثمائه": 300, "ثلاثمئه": 300, "ثلاثميه": 300,
    "اربعمائه": 400, "اربعمئه": 400, "اربعميه": 400,
    "خمسمائه": 500, "خمسمئه": 500, "خمسميه": 500,
    "ستمائه": 600, "ستمئه": 600, "ستميه": 600,
    "سبعمائه": 700, "سبعمئه": 700, "سبعميه": 700,
    "ثمانمائه": 800, "ثمنمائه": 800, "ثمانمئه": 800, "ثمانيمئه": 800,
    "تسعمائه": 900, "تسعمئه": 900, "تسعميه": 900,
}

# 1000 family — `الف` (1000), `الاف` (plural marker, used after 3-9), variants with extra alef are typos.
THOUSANDS_SCALAR: dict[str, int] = {
    "الف": 1000, "الفا": 1000, "الفي": 1000,
    "الاف": 1000, "االف": 1000,  # last form is a known typo (extra alef)
}

THOUSANDS_DUAL: dict[str, int] = {
    "الفان": 2000, "الفين": 2000,
}

MILLIONS_SCALAR: dict[str, int] = {
    "مليون": 1_000_000, "مليونا": 1_000_000, "مليوني": 1_000_000,
    "ملايين": 1_000_000,
}

MILLIONS_DUAL: dict[str, int] = {
    "مليونان": 2_000_000, "مليونين": 2_000_000,
}

# Words to ignore when parsing the numeric content
IGNORE_WORDS: set[str] = {
    "و",                                             # conjunction
    "ريال", "ريالا", "ريالات", "ريالاتا",             # currency
    "فقط", "لا", "غير", "لاغير",                     # suffix markers
    "بمبلغ", "وقدره", "قدره", "وقدرها", "قدرها",
    "هذا", "الشيك", "هو", "هي",
    "السعودي", "السعوديه", "سعودي", "سعوديه",         # currency nationality (Saudi)
}

HALALA_MARKERS: set[str] = {"هلله", "هللات", "هلل"}

# Words that, when found at the start of a token, can be split off if the rest is a number word.
# (e.g., وعشرون -> و + عشرون).
PREFIX_WA = "و"

# ============================================================================
# Regular Expressions
# ============================================================================

DIGIT_TOKEN_REGEX = re.compile(r"^(\d+)(?:[\\/]100)?$")     # "20", "20/100", "20\100"
DIGIT_GLUED_HALALA_REGEX = re.compile(r"^(\d+)(?:[\\/]100)?(هلل[هة]?)$")  # "20هلله"

# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class ParseResult:
    """Represents the outcome of parsing a check amount."""
    value: Optional[float]
    riyals: Optional[int]
    halalas: Optional[int]                            # 0..99 if present
    unknown_tokens: list[str]                         # tokens we couldn't account for
    raw_tokens: list[str]
    norm_tokens: list[str]


# ============================================================================
# Tokenization & Normalization
# ============================================================================

def _split_glued_wa(token: str) -> list[str]:
    """
    Split the 'و' prefix from a token if the remaining part is a known word or digit.

    Args:
        token: The normalized token to inspect.

    Returns:
        A list containing the split tokens (e.g., ['و', 'عشرون']) or the original token
        if it cannot be meaningfully split.
    """
    if not token.startswith(PREFIX_WA) or len(token) <= 1:
        return [token]
    
    rest = token[1:]
    
    # Check if the remaining part is a recognized entity
    is_recognized = (
        rest in UNITS or rest in TEN or rest in TENS or rest in HUNDREDS
        or rest in THOUSANDS_SCALAR or rest in THOUSANDS_DUAL
        or rest in MILLIONS_SCALAR or rest in MILLIONS_DUAL
        or rest in IGNORE_WORDS or rest in HALALA_MARKERS
        or DIGIT_TOKEN_REGEX.match(rest) or DIGIT_GLUED_HALALA_REGEX.match(rest)
    )
    
    if is_recognized:
        return [PREFIX_WA, rest]
    
    return [token]


def _explode_digit_glue(token: str) -> list[str]:
    """
    Separate digits that are glued directly to a halala marker.

    Example: `20هلله` or `20/100هلله` becomes `['20', 'هلله']`.

    Args:
        token: The token to separate.

    Returns:
        A list of separated strings.
    """
    match = DIGIT_GLUED_HALALA_REGEX.match(token)
    if match:
        return [match.group(1), match.group(2)]
    return [token]


def _normalize_and_tokenize(text: str) -> tuple[list[str], list[str]]:
    """
    Tokenizes and normalizes the input text, splitting glued words where applicable.

    Args:
        text: Raw input text from the check.

    Returns:
        A tuple containing (raw_tokens, normalized_tokens).
    """
    raw_tokens = (text or "").strip().split()
    norm_tokens: list[str] = []
    
    for raw_token in raw_tokens:
        norm = heavy(raw_token)
        if not norm:
            continue
            
        for piece in _split_glued_wa(norm):
            for sub_piece in _explode_digit_glue(piece):
                norm_tokens.append(sub_piece)
                
    return raw_tokens, norm_tokens


# ============================================================================
# Parsing Logic
# ============================================================================

def _parse_number_words(tokens: list[str]) -> tuple[int, list[str]]:
    """
    Parse a list of Arabic number tokens into an integer value.

    Standard text-to-number algorithm: maintains a running 'current' value for small 
    groups, applies scale multipliers, and commits to a 'total' on thousand/million.

    Unknown tokens are silently skipped but returned to the caller for inspection.

    Args:
        tokens: A list of normalized Arabic tokens.

    Returns:
        A tuple containing the calculated integer value and a list of unknown tokens.
    """
    total = 0
    current = 0
    unknown_tokens: list[str] = []

    for token in tokens:
        if token in IGNORE_WORDS:
            continue
            
        # Pure-digit token (e.g. "20" or "20/100") — common in halala fractions
        digit_match = DIGIT_TOKEN_REGEX.match(token)
        if digit_match:
            current += int(digit_match.group(1))
            continue
            
        if token in UNITS:
            current += UNITS[token]
        elif token in TEN:
            # "عشر" can be standalone 10 or part of teens (3..9 + عشر = 13..19)
            current += 10
        elif token in TENS:
            current += TENS[token]
        elif token in HUNDREDS:
            value = HUNDREDS[token]
            if value == 100:
                # Standalone مائه needs a unit multiplier (default 1)
                current = (current or 1) * 100
            else:
                # 200..900 are full values already
                current += value
        elif token in THOUSANDS_DUAL:
            total += THOUSANDS_DUAL[token]
            current = 0
        elif token in THOUSANDS_SCALAR:
            current = max(current, 1) * 1000
            total += current
            current = 0
        elif token in MILLIONS_DUAL:
            total += MILLIONS_DUAL[token]
            current = 0
        elif token in MILLIONS_SCALAR:
            current = max(current, 1) * 1_000_000
            total += current
            current = 0
        else:
            unknown_tokens.append(token)

    return total + current, unknown_tokens


def _find_halala_and_riyal_indices(norm_tokens: list[str]) -> tuple[Optional[int], int]:
    """
    Locates the halala marker and the corresponding riyal marker before it.

    Args:
        norm_tokens: The list of normalized tokens.

    Returns:
        A tuple (halala_idx, riyal_marker_idx). If no halala marker is found, 
        halala_idx is None. riyal_marker_idx defaults to -1 if not found.
    """
    halala_idx = next((i for i, t in enumerate(norm_tokens) if t in HALALA_MARKERS), None)
    
    riyal_marker_idx = -1
    if halala_idx is not None:
        for j in range(halala_idx - 1, -1, -1):
            if norm_tokens[j] in {"ريال", "ريالا", "ريالات"}:
                riyal_marker_idx = j
                break
                
    return halala_idx, riyal_marker_idx


def _split_riyal_and_halala_tokens(
    norm_tokens: list[str], 
    halala_idx: int, 
    riyal_marker_idx: int
) -> tuple[list[str], list[str]]:
    """
    Splits the token list into riyal tokens and halala tokens based on marker positions.

    Handles two valid layouts:
      A) ... ريال و <halala-count> هلله [suffix]      (Count BEFORE marker)
      B) ... ريال ... هلله <halala-count> [suffix]    (Count AFTER marker)

    Args:
        norm_tokens: The full list of normalized tokens.
        halala_idx: The index of the halala marker.
        riyal_marker_idx: The index of the riyal marker before the halala marker.

    Returns:
        A tuple (riyal_tokens, halala_tokens).
    """
    after_marker_tokens = norm_tokens[halala_idx + 1:]
    
    # Check if there is a number after the halala marker (Layout B)
    has_count_after_marker = any(
        DIGIT_TOKEN_REGEX.match(t) or t in UNITS or t in TEN or t in TENS
        for t in after_marker_tokens
    )

    if has_count_after_marker:
        # Layout B: Count comes after the marker
        halala_tokens = after_marker_tokens
        if riyal_marker_idx >= 0:
            riyal_tokens = norm_tokens[:riyal_marker_idx + 1]
        else:
            riyal_tokens = norm_tokens[:halala_idx]
            
    elif riyal_marker_idx >= 0:
        # Layout A: Count comes before the marker, and a riyal marker exists
        halala_tokens = norm_tokens[riyal_marker_idx + 1:halala_idx]
        riyal_tokens = norm_tokens[:riyal_marker_idx + 1]
        
    else:
        # Fallback: No riyal marker, count comes before halala marker
        halala_tokens = norm_tokens[:halala_idx]
        riyal_tokens = []
        
    return riyal_tokens, halala_tokens


def parse(text: str) -> ParseResult:
    """
    Parse an Arabic check-amount string into a numeric value.

    Args:
        text: The string representing the legal amount on a check.

    Returns:
        A ParseResult dataclass containing the final float value, the discrete riyals 
        and halalas, any unrecognized tokens, and the original/normalized tokens.
    """
    raw_tokens, norm_tokens = _normalize_and_tokenize(text)

    halala_idx, riyal_marker_idx = _find_halala_and_riyal_indices(norm_tokens)

    if halala_idx is None:
        # No halala part; parse the whole thing as riyals
        riyal_value, unknown_tokens = _parse_number_words(norm_tokens)
        
        if riyal_value == 0 and not norm_tokens:
            return ParseResult(
                value=None, 
                riyals=None, 
                halalas=None, 
                unknown_tokens=[], 
                raw_tokens=raw_tokens, 
                norm_tokens=norm_tokens
            )
            
        return ParseResult(
            value=float(riyal_value), 
            riyals=riyal_value, 
            halalas=None, 
            unknown_tokens=unknown_tokens, 
            raw_tokens=raw_tokens, 
            norm_tokens=norm_tokens
        )

    # We have a halala component
    riyal_tokens, halala_tokens = _split_riyal_and_halala_tokens(
        norm_tokens, halala_idx, riyal_marker_idx
    )

    riyal_value, unknown_riyals = _parse_number_words(riyal_tokens)
    
    if halala_tokens:
        halala_value, unknown_halalas = _parse_number_words(halala_tokens)
    else:
        halala_value, unknown_halalas = 0, []
        
    # Cap halalas between 0 and 99
    halala_value = max(0, min(99, halala_value))
    
    combined_value = riyal_value + halala_value / 100.0
    all_unknowns = unknown_riyals + unknown_halalas
    
    return ParseResult(
        value=combined_value, 
        riyals=riyal_value, 
        halalas=halala_value, 
        unknown_tokens=all_unknowns, 
        raw_tokens=raw_tokens, 
        norm_tokens=norm_tokens
    )


# ============================================================================
# Token Re-gluing (For fragmented test-set evaluation)
# ============================================================================

def _all_known_words() -> set[str]:
    """Combines all lexicons into a single set of recognized Arabic words."""
    return (
        set(UNITS) | set(TEN) | set(TENS) | set(HUNDREDS) |
        set(THOUSANDS_SCALAR) | set(THOUSANDS_DUAL) |
        set(MILLIONS_SCALAR) | set(MILLIONS_DUAL) |
        IGNORE_WORDS | HALALA_MARKERS
    )


_GLUE_LEXICON: Optional[set[str]] = None
_MAX_GLUE = 6


def reglue_tokens(tokens: list[str]) -> list[str]:
    """
    Greedy left-to-right re-gluing of fragmented tokens into known words.

    The test set splits words much more aggressively than the train set
    (e.g. `ثلاثون` -> `['ثلا', 'ثو', 'ن']`). This function re-assembles them by
    finding the longest concatenation of consecutive tokens that, after
    heavy normalization, matches a known number/marker word.

    Args:
        tokens: A list of potentially fragmented subword tokens.

    Returns:
        A new list of tokens with known entities stitched back together.
    """
    global _GLUE_LEXICON
    if _GLUE_LEXICON is None:
        _GLUE_LEXICON = _all_known_words()
        
    out: list[str] = []
    i = 0
    n = len(tokens)
    
    while i < n:
        merged = False
        # Try finding the longest match first
        for j in range(min(n, i + _MAX_GLUE), i, -1):
            cand_norm = heavy("".join(tokens[i:j]))
            if cand_norm in _GLUE_LEXICON:
                out.append(cand_norm)
                i = j
                merged = True
                break
                
        if not merged:
            out.append(heavy(tokens[i]))
            i += 1
            
    return out


def parse_tokens(token_list: list[str]) -> ParseResult:
    """
    Parse a list of subword tokens (e.g., from LegalAmounts_tokenized) into a number.
    Re-glues fragments first, then runs the standard text parser.

    Args:
        token_list: Fragmented list of text tokens.

    Returns:
        The resulting ParseResult.
    """
    glued_tokens = reglue_tokens(token_list)
    text = " ".join(glued_tokens)
    return parse(text)


# ============================================================================
# Tests
# ============================================================================

if __name__ == "__main__":
    # Test cases: (Text, Expected Value)
    _TESTS: list[tuple[str, float]] = [
        ("ثمانيه و اربعون الف و ستمائة و سته و عشرون ريال", 48626),
        ("ألف و ثلاثمائة و خمسون ريال فقط لا غير", 1350),
        ("فقط الف و خمسمائه ريال لا غير", 1500),
        ("ألفان و أربعمائة و خمس عشر ريال لا غير", 2415),
        ("فقط اربعة الاف و خمسمائة ريال لا غير", 4500),
        ("ثمانيه الاف ريال فقط", 8000),
        ("فقط ألفين و خمسمائة و خمسون ريال لا غير", 2550),
        ("فقط ألف و مائتان و خمسون ريال لا غير", 1250),
        ("ستة آلاف وأربعمائه واحد و ثلاثون ريال و خمسه و عشرون هللة فقط", 6431.25),
        ("ثلاثون ريال لاغير", 30),
        ("عشرة آلاف ريال فقط لا غير", 10000),
        ("مائه ألف ريال", 100000),
        ("ثلاثمائه ريال", 300),
        ("خمسة عشر ريال", 15),
        ("اثنا عشر ريال", 12),
    ]

    _TOKEN_TESTS: list[tuple[list[str], float]] = [
        (['عشر', 'ة', 'آ', 'لا', 'ف', 'ر', 'يا', 'ل', 'فقط', 'لا', 'غير'], 10000),
        (['ثلا', 'ثما', 'ئه', 'ا', 'لف', 'ر', 'يا', 'ل'], 300000),
        (['ما', 'ئه', 'ا', 'لف', 'ر', 'يا', 'ل', 'فقط'], 100000),
        (['ما', 'ئه', 'و', 'ثلا', 'ثو', 'ن', 'أ', 'لف'], 130000),
        (['أ', 'لف', 'و', 'خمسما', 'ئه', 'ر', 'يا', 'ل'], 1500),
    ]

    fails = 0
    
    print("--- text-based tests ---")
    for text_case, expected_val in _TESTS:
        result = parse(text_case)
        is_ok = result.value is not None and abs(result.value - expected_val) < 0.005
        mark = "✓" if is_ok else "✗"
        print(f" {mark} {text_case}")
        print(f"    expected={expected_val}  got={result.value}  unknown={result.unknown_tokens}")
        if not is_ok: 
            fails += 1

    print("\n--- token-based tests (test-set subword granularity) ---")
    for tokens_case, expected_val in _TOKEN_TESTS:
        result = parse_tokens(tokens_case)
        is_ok = result.value is not None and abs(result.value - expected_val) < 0.005
        mark = "✓" if is_ok else "✗"
        print(f" {mark} {tokens_case}")
        print(f"    expected={expected_val}  got={result.value}  unknown={result.unknown_tokens}")
        if not is_ok: 
            fails += 1

    total_tests = len(_TESTS) + len(_TOKEN_TESTS)
    print(f"\n{total_tests - fails}/{total_tests} passing")

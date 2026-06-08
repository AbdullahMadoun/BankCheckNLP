"""Arabic text normalization for the bank check amount dataset.

This module provides utilities to clean and normalize Arabic text.
It supports two normalization modes:
- Light Normalization: Applies NFKC normalization, removes diacritics, zero-width
  characters, tatweel (kashida), converts Indic digits to ASCII, and collapses
  whitespace. It preserves alef, yaa, and taa variants. This is primarily used
  for emitting predictions that match the original gold spelling.
- Heavy Normalization: Applies all light normalization steps and additionally folds
  alef variants to a bare alef, yaa variants to a regular yaa, and taa marbuta
  to haa. This is a lossy transformation intended for matching, lookup, and parsing.
"""

from __future__ import annotations

import re
import unicodedata

# Pre-compile regular expressions for performance.
# Matches Arabic diacritics:
# - U+064B..U+0652: Harakat (short vowels)
# - U+0670: Superscript alef
# - U+06D6..U+06ED: Quranic marks
_DIACRITICS_REGEX = re.compile(r"[ؗ-ًؚ-ْٰۖ-ۭ]")

# Matches Bidirectional controls, zero-width characters, and Byte Order Marks (BOM).
_ZERO_WIDTH_BIDI_REGEX = re.compile(r"[​-‏‪-‮⁦-⁩﻿]")

# Translation table for mapping Eastern Arabic (Indic) numerals to ASCII digits.
_ARABIC_TO_ASCII_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# The Arabic Tatweel (Kashida) character used for text elongation.
_TATWEEL_CHAR = "ـ"


def normalize_light(text: str) -> str:
    """Applies light normalization to the given Arabic text.

    This function performs the following operations:
        1. NFKC unicode normalization.
        2. Removes all Arabic diacritics.
        3. Removes zero-width and bidi control characters.
        4. Removes the tatweel (kashida) character.
        5. Translates Eastern Arabic numerals to ASCII digits.
        6. Collapses multiple spaces into a single space and strips padding.

    Args:
        text (str): The input Arabic text to be normalized.

    Returns:
        str: The lightly normalized Arabic text.
    """
    # Apply NFKC normalization to compose and standardize characters
    normalized_text = unicodedata.normalize("NFKC", text)

    # Remove diacritical marks
    normalized_text = _DIACRITICS_REGEX.sub("", normalized_text)

    # Remove zero-width and bidirectional formatting characters
    normalized_text = _ZERO_WIDTH_BIDI_REGEX.sub("", normalized_text)

    # Remove tatweel (kashida) characters
    normalized_text = normalized_text.replace(_TATWEEL_CHAR, "")

    # Convert Eastern Arabic digits to standard ASCII digits
    normalized_text = normalized_text.translate(_ARABIC_TO_ASCII_DIGITS)

    # Collapse consecutive whitespace characters into a single space and strip
    return re.sub(r"\s+", " ", normalized_text).strip()


def normalize_heavy(text: str) -> str:
    """Applies heavy normalization to the given Arabic text.

    This function first applies `normalize_light`, then performs lossy character
    folding to simplify the text for matching or parsing purposes:
        - Folds all Alef variants (إ, أ, آ) into a bare Alef (ا).
        - Folds Alif Maksura (ى) into a regular Yaa (ي).
        - Folds Taa Marbuta (ة) into Haa (ه).

    Args:
        text (str): The input Arabic text to be heavily normalized.

    Returns:
        str: The heavily normalized Arabic text, suitable for string matching.
    """
    # Start with light normalization
    text = normalize_light(text)

    # Fold Alef variants to bare Alef
    text = re.sub(r"[إأآا]", "ا", text)

    # Fold Alif Maksura to Yaa
    text = text.replace("ى", "ي")

    # Fold Taa Marbuta to Haa
    text = text.replace("ة", "ه")

    return text


if __name__ == "__main__":
    # Demonstration of the normalization functions with sample inputs
    sample_texts = [
        "ثمانيه و اربعون الف و ستمائة و سته و عشرون ريال",
        "أ‍لف ـ و ثَلاثمائَة​ خَمْسون ريال",  # Includes zero-width, tatweel, and diacritics
        "٤٨٦٢٦",  # Eastern Arabic digits
    ]

    for sample in sample_texts:
        print(f"Original: {repr(sample)}")
        print(f"Light   : {repr(normalize_light(sample))}")
        print(f"Heavy   : {repr(normalize_heavy(sample))}")
        print("-" * 50)

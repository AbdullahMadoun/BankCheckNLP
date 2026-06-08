"""Part C — word-level token CTC over a closed Arabic number-word vocabulary.

The closed vocab (162 tokens covering Arabic digit-words, scale words, etc.)
matches the approach reported by Hassan et al. 2024, who treat legal-amount
recognition as classification over a near-closed lexicon. We reuse the
existing token vocab from ``training/part_c_legal/vocabulary.py`` and pair
it with a CRNN-BiLSTM backbone (same architecture that worked for Part B).
"""

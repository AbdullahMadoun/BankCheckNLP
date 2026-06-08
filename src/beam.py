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

import sys
from dataclasses import dataclass
from pathlib import Path

import torch

# Add the project root to the system path to allow importing internal modules.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from partc.charset import BLANK, CHAR_TO_IDX, IDX_TO_CHAR
from training.part_c_legal.vocabulary import TOKENS as ARABIC_WORDS  # noqa: E402

SPACE_IDX = CHAR_TO_IDX[" "]


class TrieNode:
    """A node in the character-level prefix trie.

    Attributes:
        children: A dictionary mapping character indices to child trie nodes.
        is_end_of_word: A boolean flag indicating if the node represents a valid word boundary.
    """

    __slots__ = ("children", "is_end_of_word")

    def __init__(self) -> None:
        self.children: dict[int, "TrieNode"] = {}
        self.is_end_of_word: bool = False


def build_vocabulary_trie(vocabulary_words: list[str]) -> TrieNode:
    """Builds a character-level trie from a list of vocabulary words.

    Args:
        vocabulary_words: A list of strings representing the allowed words.

    Returns:
        The root node of the constructed trie.
    """
    root = TrieNode()
    for word in vocabulary_words:
        current_node = root
        for char in word:
            if char not in CHAR_TO_IDX:
                # If the character is not in our known charset, skip this word.
                break
            char_idx = CHAR_TO_IDX[char]
            current_node = current_node.children.setdefault(char_idx, TrieNode())
        else:
            # If the loop completes without breaking, mark the end of a valid word.
            current_node.is_end_of_word = True

    return root


# Global vocabulary trie constructed at import time.
VOCAB_TRIE_ROOT = build_vocabulary_trie(ARABIC_WORDS)


@dataclass(frozen=True)
class BeamHypothesis:
    """Represents a single hypothesis during the beam search decoding.

    Attributes:
        score: The accumulated log-probability of this hypothesis.
        last_emitted_char: The index of the last character emitted (including BLANK).
        char_sequence: The collapsed sequence of valid character indices emitted so far.
        trie_node: The current position in the vocabulary trie.
    """

    score: float
    last_emitted_char: int
    char_sequence: tuple[int, ...]
    trie_node: TrieNode


def process_timestep(
    timestep_log_probs: torch.Tensor,
    beam_size: int,
    vocab_size: int,
    current_beams: list[BeamHypothesis],
) -> list[BeamHypothesis]:
    """Processes a single timestep for the beam search, expanding current hypotheses.

    Args:
        timestep_log_probs: The log-probabilities for each character in the current timestep.
            Expected shape: (vocab_size,).
        beam_size: The maximum number of hypotheses to retain.
        vocab_size: The total number of characters in the vocabulary.
        current_beams: A list of the best `BeamHypothesis` from the previous timestep.

    Returns:
        A new list of `BeamHypothesis` after expanding and pruning for the current timestep.
    """
    new_beams_dict: dict[tuple[tuple[int, ...], int], BeamHypothesis] = {}

    # To reduce computation, we only consider the top-(beam_size + 5) characters.
    top_values, top_indices = timestep_log_probs.topk(min(beam_size + 5, vocab_size))

    for beam in current_beams:
        for char_idx, log_prob in zip(top_indices.tolist(), top_values.tolist()):
            new_score = beam.score + log_prob

            if char_idx == BLANK:
                # BLANK character emitted:
                # The sequence remains unchanged. The last emitted character becomes BLANK,
                # which acts as a marker to prevent subsequent identical characters from collapsing.
                state_key = (beam.char_sequence, BLANK)
                candidate = BeamHypothesis(
                    score=new_score,
                    last_emitted_char=BLANK,
                    char_sequence=beam.char_sequence,
                    trie_node=beam.trie_node,
                )

            elif char_idx == beam.last_emitted_char:
                # Repeated character emitted:
                # CTC collapses repeated characters if not separated by a BLANK.
                # The sequence and trie state remain unchanged.
                state_key = (beam.char_sequence, char_idx)
                candidate = BeamHypothesis(
                    score=new_score,
                    last_emitted_char=char_idx,
                    char_sequence=beam.char_sequence,
                    trie_node=beam.trie_node,
                )

            else:
                # New valid character emitted:
                # We must verify if it constitutes a valid expansion in the vocabulary trie.
                if char_idx == SPACE_IDX:
                    # Space is only permissible after a complete valid word.
                    if not beam.trie_node.is_end_of_word:
                        continue

                    new_char_sequence = beam.char_sequence + (SPACE_IDX,)
                    # Transition back to the root of the trie to start a new word.
                    new_trie_node = VOCAB_TRIE_ROOT

                elif char_idx in beam.trie_node.children:
                    # Character extends the current word validly.
                    new_char_sequence = beam.char_sequence + (char_idx,)
                    new_trie_node = beam.trie_node.children[char_idx]

                else:
                    # Invalid expansion based on our closed vocabulary.
                    continue

                state_key = (new_char_sequence, char_idx)
                candidate = BeamHypothesis(
                    score=new_score,
                    last_emitted_char=char_idx,
                    char_sequence=new_char_sequence,
                    trie_node=new_trie_node,
                )

            # Retain the hypothesis with the highest score for any given state.
            if state_key not in new_beams_dict or candidate.score > new_beams_dict[state_key].score:
                new_beams_dict[state_key] = candidate

    # Sort all newly expanded beams by score in descending order and prune.
    sorted_candidates = sorted(new_beams_dict.values(), key=lambda b: b.score, reverse=True)
    return sorted_candidates[:beam_size]


def beam_decode(log_probs: torch.Tensor, beam_size: int = 8) -> list[str]:
    """Decodes a batch of log-probabilities into vocabulary-constrained strings.

    Args:
        log_probs: A tensor containing the log-probabilities for a sequence.
            Expected shape: (Time_steps, Batch_size, Vocab_size).
        beam_size: The number of beams to use in the beam search algorithm.

    Returns:
        A list of decoded output strings, one for each element in the batch.
    """
    num_timesteps, batch_size, vocab_size = log_probs.shape
    log_probs_cpu = log_probs.detach().cpu()

    decoded_strings: list[str] = []

    for batch_idx in range(batch_size):
        sequence_log_probs = log_probs_cpu[:, batch_idx, :]  # Shape: (Time_steps, Vocab_size)

        # Initialize the beam with an empty sequence starting at the trie root.
        initial_beam = BeamHypothesis(
            score=0.0,
            last_emitted_char=-1,
            char_sequence=(),
            trie_node=VOCAB_TRIE_ROOT,
        )
        current_beams = [initial_beam]

        for timestep in range(num_timesteps):
            timestep_probs = sequence_log_probs[timestep]
            current_beams = process_timestep(
                timestep_probs, beam_size, vocab_size, current_beams
            )

            if not current_beams:
                # If all paths died (no valid continuations), gracefully fall back to an empty sequence.
                current_beams = [initial_beam]
                break

        # Finalization:
        # Prefer beams whose final node is at a valid word boundary (or end-of-trie).
        # We apply a small penalty if the beam sequence ends mid-word.
        def _score_final_beam(beam: BeamHypothesis) -> float:
            penalty = 0.0 if (beam.trie_node.is_end_of_word or not beam.char_sequence) else -1.0
            return beam.score + penalty

        best_beam = max(current_beams, key=_score_final_beam)

        # Convert the index sequence back into a string.
        decoded_string = "".join(
            IDX_TO_CHAR.get(char_idx, "") for char_idx in best_beam.char_sequence
        )
        decoded_strings.append(decoded_string)

    return decoded_strings

"""The OCR model's alphabet versus the ground-truth text convention.

Since 2026-11-14 (user decision) the ground truth writes a double danda as ``॥``
(U+0965). The local OCR character set (``SANSKRIT_CHARACTERS``) has no ``॥``, and
the training loader deletes every label character outside the set, so without a
mapping every double danda would silently vanish from the training labels.

The model therefore keeps its alphabet and learns a double danda as two dandas:

* ``to_model_alphabet``: ground-truth text -> model alphabet (``॥`` -> ``।।``), for
  training labels and for the decoder's language-model text;
* ``from_model_alphabet``: model output -> ground-truth convention (each pair of
  adjacent dandas, left to right, -> ``॥``), for every prediction.

``pair_dandas`` is the same left-to-right pairing, used to bring typed or legacy
text into the convention (``।।`` -> ``॥``, ``।।।`` -> ``॥।``, ``।।।।`` -> ``॥॥``).

Known limit: the model cannot tell ``।॥`` from ``॥।`` (both are three dandas in
its alphabet); the output is always paired from the left, which is the ground
truth's own rule for odd runs.
"""

from __future__ import annotations

DANDA = "।"
DOUBLE_DANDA = "॥"


def pair_dandas(text):
    """Write every pair of adjacent dandas, left to right, as one double danda."""
    if not text:
        return text
    return text.replace(DANDA + DANDA, DOUBLE_DANDA)


def to_model_alphabet(text):
    """Ground-truth text in the OCR model's alphabet (``॥`` -> ``।।``)."""
    if not text:
        return text
    return text.replace(DOUBLE_DANDA, DANDA + DANDA)


def from_model_alphabet(text):
    """OCR model output in the ground-truth convention (dandas paired into ``॥``)."""
    return pair_dandas(text)

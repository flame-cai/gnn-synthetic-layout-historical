"""Count the units CRAFT is expected to detect in a text-line transcript.

This adapts ``app/get_graphemes.py::get_gc_tokens`` (left unchanged) into the
gold label for CRAFT: one unit per visible grapheme cluster (akshara) that a
character detector should put one peak on.

Rules (decided with the user, 2026-11-11):

* Whitespace is never a unit and always ends the current unit.
* A conjunct is one unit: consonant + virama + consonant ... (``स्त`` = 1,
  ``क्ष`` = 1, ``त्त्व`` = 1).
* A word-final virama stays on its consonant (``वाक्`` -> ``वा``, ``क्``).
  A virama that is followed by anything other than a consonant ends the unit,
  so ``वाक्।`` is three units (``get_gc_tokens`` merged the danda into ``क्``).
* ZWJ / ZWSP are invisible and are removed before counting, so ``क्‍ष`` is one
  unit (``get_gc_tokens`` stripped them after splitting and returned two).
  ZWNJ after a virama asks for the visible-virama form, so it ends the unit
  (``त्‌स`` = 2) and is then dropped.
* Every other visible character starts a unit: independent vowels,
  consonants, Devanagari and ASCII digits, Latin letters, punctuation
  (``- = , . : ~ & + ( )`` ...), danda ``।`` (so ``।।`` = 2), avagraha ``ऽ``,
  the ``X`` marker. ``॥`` counts 2, matching ``।।``, the repository convention.
* Combining marks (matras, anusvara, visarga, candrabindu, nukta, Vedic
  marks, any Unicode Mn/Mc/Me) attach to the current unit.

``count_range`` also returns a diagnostic upper bound in which every
half-form-capable consonant inside a conjunct may be its own peak (scribes
often write ``स्त`` as half-स + त side by side). The gold count is the lower
bound; the range is reported only to explain residual errors.
"""

from __future__ import annotations

import unicodedata

VIRAMA = "्"
ZWNJ = "‌"
INVISIBLE = ("‍", "​", "﻿", "⁠")
DOUBLE_DANDA = "॥"
RA = "र"

# Kept from get_gc_tokens for non-Devanagari phonetic transcriptions.
_EXTRA_COMBINING = frozenset("ːʱᵊʰ")


def _is_consonant(ch: str) -> bool:
    cp = ord(ch)
    return 0x0915 <= cp <= 0x0939 or 0x0958 <= cp <= 0x095F or 0x0978 <= cp <= 0x097F


def _is_combining(ch: str) -> bool:
    return unicodedata.category(ch) in ("Mn", "Mc", "Me") or ch in _EXTRA_COMBINING


def detector_units(text: str | None) -> list[str]:
    """Split a transcript into the units a character detector should find."""
    if not text:
        return []
    text = unicodedata.normalize("NFC", text)
    for ch in INVISIBLE:
        text = text.replace(ch, "")
    text = text.replace(DOUBLE_DANDA, "।।")

    units: list[str] = []
    current: list[str] = []
    join_next = False  # previous char was a virama inside a word

    def close() -> None:
        nonlocal current, join_next
        if current:
            units.append("".join(current))
        current = []
        join_next = False

    for ch in text:
        if ch.isspace():
            close()
            continue
        if ch == ZWNJ:
            join_next = False  # visible virama: the next consonant starts a unit
            continue
        if ch == VIRAMA:
            if current:
                current.append(ch)
                join_next = True
            else:
                current = [ch]
                join_next = False
            continue
        if _is_combining(ch):
            if current:
                current.append(ch)
            else:
                current = [ch]  # stray mark with no base: still visible ink
            continue
        if join_next and _is_consonant(ch) and current:
            current.append(ch)  # conjunct continues
            join_next = False
            continue
        close()
        current = [ch]
    close()
    return units


def count_detector_units(text: str | None) -> int:
    """Gold count: conjunct = 1, spaces not counted."""
    return len(detector_units(text))


def _max_visual_parts(unit: str) -> int:
    consonants = [ch for ch in unit if _is_consonant(ch)]
    if len(consonants) <= 1:
        return 1
    # Repha / rakar conjuncts (र्क, क्र) are drawn as one glyph plus a mark.
    non_ra = sum(1 for ch in consonants if ch != RA)
    return max(1, non_ra)


def count_range(text: str | None) -> tuple[int, int]:
    """(gold count, diagnostic upper bound with conjuncts split into parts)."""
    units = detector_units(text)
    return len(units), sum(_max_visual_parts(u) for u in units)


if __name__ == "__main__":
    samples = [
        "श्रीगणेशाय नमः ।।",
        "क्ष",
        "क्‍ष",
        "वाक्।",
        "वाक् ।",
        "त्‌।",
        "न्‌स",
        " १२३ abc",
        "सर्व-धर्म",
        "तत्त्वमसि",
        "पूर्वोऽयं",
        "रामः X १",
        "अस्ति नास्ति",
        "M-39 १=घात",
        "अर्थः॥",
    ]
    for sample in samples:
        print(repr(sample), count_detector_units(sample), count_range(sample), detector_units(sample))

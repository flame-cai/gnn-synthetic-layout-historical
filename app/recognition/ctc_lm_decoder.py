"""CTC prefix beam search with a character n-gram language model of a manuscript's corrected
text (shallow fusion): score = log P_ctc(prefix) + alpha log P_lm(prefix) + beta |prefix|.

The OCR recipe's "char_lm_beam" decoder: the text of the pages corrected so far is the
language model's only data, so it costs nothing before the first correction (greedy
decoding is used then) and learns the manuscript's spelling as pages are corrected.
Duplicate classes of the character set are merged. The space is an ordinary symbol, so the
language model learns whether and where the corrected text divides words; the result's
spaces are normalized as greedy decoding's are (runs collapsed, ends trimmed). Until
2026-11-13 the space was folded into the blank and every space dropped. From
experiments/ocr_recipe_iterations iteration 5.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

try:  # the ground truth writes ॥, the model's alphabet has only । (recognition/text_alphabet.py)
    from .text_alphabet import to_model_alphabet
except ImportError:  # pragma: no cover - script execution fallback
    from text_alphabet import to_model_alphabet

NEG = -1e30


def _logaddexp(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


class CharNgramModel:
    """Interpolated Witten-Bell character n-gram model over `vocab_size` symbols."""

    def __init__(self, lines, order: int, vocab_size: int):
        self.order, self.vocab_size = order, vocab_size
        self.counts = defaultdict(lambda: defaultdict(int))  # context -> {char: count}
        for line in lines:
            for i, ch in enumerate(line):
                for k in range(order):
                    if i - k < 0:
                        break
                    self.counts[line[i - k:i]][ch] += 1
        self.total = {context: sum(seen.values()) for context, seen in self.counts.items()}
        self.types = {context: len(seen) for context, seen in self.counts.items()}
        self.cache = {}

    def logprob(self, history: str, ch: str) -> float:
        context = history[-(self.order - 1):] if self.order > 1 else ""
        key = (context, ch)
        if key not in self.cache:
            self.cache[key] = math.log(self._prob(context, ch))
        return self.cache[key]

    def _prob(self, context: str, ch: str) -> float:
        lower = 1.0 / self.vocab_size if context == "" else self._prob(context[1:], ch)
        total = self.total.get(context, 0)
        if not total:
            return lower
        types = self.types[context]
        return (self.counts[context].get(ch, 0) + types * lower) / (total + types)


class CtcCharLmDecoder:
    """Decodes [T, C] CTC log-probabilities over `classes` (index 0 the blank)."""

    def __init__(self, classes, text_lines, *, order=6, alpha=0.5, beta=1.0, beam=16, prune=-12.0):
        self.symbols = ["<blank>"]
        for c in classes[1:]:
            if c not in self.symbols:
                self.symbols.append(c)
        index = {c: i for i, c in enumerate(self.symbols)}
        self.group = np.array([0] + [index[c] for c in classes[1:]])
        self.alpha, self.beta, self.beam, self.prune = alpha, beta, beam, prune
        # the corrected text in the model's own alphabet, the one its outputs are written in
        self.lm = CharNgramModel([to_model_alphabet(line) for line in text_lines], order, len(self.symbols) - 1)

    def _merge(self, logp: np.ndarray) -> np.ndarray:
        merged = np.zeros((logp.shape[0], len(self.symbols)))
        np.add.at(merged.T, self.group, np.exp(logp.astype(np.float64)).T)
        return np.log(np.maximum(merged, 1e-30))

    def __call__(self, logp: np.ndarray) -> str:
        beams = {"": (0.0, NEG)}  # prefix -> (log P ending in blank, log P ending in a symbol)
        lm_score = {"": 0.0}

        def score(prefix, p_blank, p_symbol):
            return _logaddexp(p_blank, p_symbol) + self.alpha * lm_score[prefix] + self.beta * len(prefix)

        for row in self._merge(logp):
            blank = float(row[0])
            candidates = [(self.symbols[c], float(row[c])) for c in np.nonzero(row[1:] > self.prune)[0] + 1]
            if not candidates:
                beams = {prefix: (_logaddexp(pb, ps) + blank, NEG) for prefix, (pb, ps) in beams.items()}
                continue
            extended = defaultdict(lambda: [NEG, NEG])
            for prefix, (pb, ps) in beams.items():
                total = _logaddexp(pb, ps)
                same = extended[prefix]
                same[0] = _logaddexp(same[0], total + blank)
                last = prefix[-1] if prefix else None
                for ch, p in candidates:
                    longer = prefix + ch
                    if longer not in lm_score:
                        lm_score[longer] = lm_score[prefix] + self.lm.logprob(prefix, ch)
                    if ch == last:  # a repeated symbol needs a blank in between
                        same[1] = _logaddexp(same[1], ps + p)
                        extended[longer][1] = _logaddexp(extended[longer][1], pb + p)
                    else:
                        extended[longer][1] = _logaddexp(extended[longer][1], total + p)
            ranked = sorted(extended.items(), key=lambda item: -score(item[0], *item[1]))[: self.beam]
            beams = {prefix: (pb, ps) for prefix, (pb, ps) in ranked}
        best = max(beams.items(), key=lambda item: score(item[0], *item[1]))[0]
        return " ".join(best.split())

"""Character n-gram language model + CTC prefix beam search (shallow fusion), for the
iteration-5 `char_lm` knob: score = log P_ctc(prefix) + alpha log P_lm(prefix) + beta |prefix|.

The language model is built from the text of the pages corrected so far (and optionally a
background text), interpolated Witten-Bell. Duplicate classes of the OCR character set are
merged; the space is an ordinary symbol and the result's spaces are normalized as greedy
decoding's are (runs collapsed, ends trimmed), as in app/recognition/ctc_lm_decoder.py. Until
2026-11-13 the space was folded into blank and every space dropped (iterations 5-7 ran so).
Adapted from the round-3 decoding review's prototype.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

NEG = -1e30


def _lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


class CharLM:
    """Interpolated Witten-Bell character n-gram model over `vocab_size` symbols."""

    def __init__(self, lines, order: int, vocab_size: int):
        self.n, self.vocab_size = order, vocab_size
        self.counts = defaultdict(lambda: defaultdict(int))  # context -> {char: count}
        for line in lines:
            for i, ch in enumerate(line):
                for k in range(order):
                    if i - k < 0:
                        break
                    self.counts[line[i - k:i]][ch] += 1
        self.total = {h: sum(d.values()) for h, d in self.counts.items()}
        self.types = {h: len(d) for h, d in self.counts.items()}
        self.cache = {}

    def prob(self, history: str, ch: str) -> float:
        history = history[-(self.n - 1):] if self.n > 1 else ""
        key = (history, ch)
        if key not in self.cache:
            self.cache[key] = self._prob(history, ch)
        return self.cache[key]

    def _prob(self, history: str, ch: str) -> float:
        lower = 1.0 / self.vocab_size if history == "" else self._prob(history[1:], ch)
        seen, total, types = self.counts.get(history, {}), self.total.get(history, 0), self.types.get(history, 0)
        if not total:
            return lower
        return (seen.get(ch, 0) + types * lower) / (total + types)


class MixLM:
    def __init__(self, models, weights):
        self.models, self.weights = models, weights
        self.cache = {}

    def logprob(self, history: str, ch: str) -> float:
        key = (history[-8:], ch)
        if key not in self.cache:
            self.cache[key] = math.log(sum(w * m.prob(history, ch) for m, w in zip(self.models, self.weights)))
        return self.cache[key]


class Decoder:
    """Beam-search decoding of [T, C] CTC log-probabilities over the converter's classes."""

    def __init__(self, classes, local_lines, background_lines, *, order=6, background=0.6, alpha=0.5, beta=2.0,
                 beam=16, prune=-12.0):
        # classes[0] is the blank; duplicates are summed
        self.unique = ["<blank>"]
        for c in classes[1:]:
            if c not in self.unique:
                self.unique.append(c)
        index = {c: i for i, c in enumerate(self.unique)}
        self.group = np.array([0] + [index[c] for c in classes[1:]])
        self.alpha, self.beta, self.beam, self.prune = alpha, beta, beam, prune
        vocab = len(self.unique) - 1
        models, weights = [], []
        if background < 1.0:
            models.append(CharLM(local_lines, order, vocab)); weights.append(1.0 - background)
        if background > 0.0:
            models.append(CharLM(background_lines, order, vocab)); weights.append(background)
        self.lm = MixLM(models, weights)

    def merge(self, logp: np.ndarray) -> np.ndarray:
        p = np.exp(logp.astype(np.float64))
        out = np.zeros((logp.shape[0], len(self.unique)))
        np.add.at(out.T, self.group, p.T)
        return np.log(np.maximum(out, 1e-30))

    def __call__(self, logp: np.ndarray) -> str:
        lp = self.merge(logp)
        beams = {"": (0.0, NEG)}  # prefix -> (log P ending in blank, log P ending in non-blank)
        lm_score = {"": 0.0}

        def score(prefix, pb, pnb):
            return _lse(pb, pnb) + self.alpha * lm_score[prefix] + self.beta * len(prefix)

        for row in lp:
            p_blank = float(row[0])
            candidates = [(self.unique[c], float(row[c])) for c in np.nonzero(row[1:] > self.prune)[0] + 1]
            if not candidates:
                beams = {p: (_lse(pb, pnb) + p_blank, NEG) for p, (pb, pnb) in beams.items()}
                continue
            nxt = defaultdict(lambda: [NEG, NEG])
            for prefix, (pb, pnb) in beams.items():
                total = _lse(pb, pnb)
                entry = nxt[prefix]
                entry[0] = _lse(entry[0], total + p_blank)
                last = prefix[-1] if prefix else None
                for ch, p in candidates:
                    extended = prefix + ch
                    if extended not in lm_score:
                        lm_score[extended] = lm_score[prefix] + (self.lm.logprob(prefix, ch) if self.alpha else 0.0)
                    if ch == last:  # a repeat needs a blank in between to be a new character
                        entry[1] = _lse(entry[1], pnb + p)
                        nxt[extended][1] = _lse(nxt[extended][1], pb + p)
                    else:
                        nxt[extended][1] = _lse(nxt[extended][1], total + p)
            ranked = sorted(nxt.items(), key=lambda kv: -score(kv[0], *kv[1]))[: self.beam]
            beams = {k: (v[0], v[1]) for k, v in ranked}
        best = max(beams.items(), key=lambda kv: score(kv[0], *kv[1]))[0]
        return " ".join(best.split())

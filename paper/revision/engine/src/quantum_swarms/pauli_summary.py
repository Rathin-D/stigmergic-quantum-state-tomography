"""Scalable physical Pauli predictions and parity composite-likelihood gradients.

Observed parity counts may reuse shots and local summaries. Their product here
is an explicitly weighted composite objective, not independent Bayesian evidence.
"""

import numpy as np

from .joint_mps import _normalizer, _scaled, pack, unpack
from .physics import PAULI

OPERATORS = np.stack([PAULI[p] for p in "IXYZ"])


def checked_words(words, n):
    words = np.asarray(words)
    if words.ndim != 2 or words.shape[1] != n or not len(words) or words.dtype.kind not in "iu":
        raise ValueError("Expected nonempty encoded Pauli words (questions,N)")
    if not np.isin(words, [0, 1, 2, 3]).all():
        raise ValueError("Pauli words must use I/X/Y/Z encoded 0/1/2/3")
    return words


def _scales(tensors):
    env, values = np.ones((1, 1), dtype=complex), []
    for a in tensors:
        env = sum(a[:, s, :].conj().T @ env @ a[:, s, :] for s in range(2))
        value = float(np.trace(env).real)
        if value <= 0 or not np.isfinite(value):
            raise ValueError("Candidate has invalid norm")
        env /= value
        values.append(value)
    return values


def _forward(tensors, words, scales):
    env = np.ones((len(words), 1, 1), dtype=complex)
    left = [env]
    for i, a in enumerate(tensors):
        op = OPERATORS[words[:, i]]
        env = sum(a[:, s, :].conj().T @ env @ (
            op[:, s, 0, None, None] * a[:, 0, :] + op[:, s, 1, None, None] * a[:, 1, :]
        ) for s in range(2)) / scales[i]
        left.append(env)
    values = env[:, 0, 0]
    if np.max(np.abs(values.imag)) > 1e-8 or np.any(np.abs(values.real) > 1 + 1e-8):
        raise ValueError("Nonphysical or numerically invalid Pauli expectation")
    return np.clip(values.real, -1, 1), left


def predictions(tensors, words, *, batch_size=128, check=None):
    tensors, _ = _scaled(list(getattr(tensors, "tensors", tensors)))
    words = checked_words(words, len(tensors))
    scales = _scales(tensors)
    result = []
    for i in range(0, len(words), batch_size):
        if check:
            check()
        result.append(_forward(tensors, words[i:i + batch_size], scales)[0])
    return np.concatenate(result)


def _weighted_gradient(tensors, words, scales, weights, left):
    right = weights[:, None, None].astype(complex)
    gradient = [None] * len(tensors)
    for i in range(len(tensors) - 1, -1, -1):
        a, op = tensors[i], OPERATORS[words[:, i]]
        ket = [op[:, s, 0, None, None] * a[:, 0, :] + op[:, s, 1, None, None] * a[:, 1, :]
               for s in range(2)]
        gradient[i] = 2 * np.stack([
            np.sum(left[i] @ ket[s] @ right.transpose(0, 2, 1), axis=0) / scales[i]
            for s in range(2)
        ], axis=1)
        right = sum(a[:, s, :].conj() @ right @ ket[s].transpose(0, 2, 1)
                    for s in range(2)) / scales[i]
    return gradient


def grouped_words(word, region_width=8):
    """All nonempty products of the participating regional parity operators."""
    word = np.asarray(word, dtype=np.uint8)
    regions = [np.arange(i, min(i + region_width, len(word)))
               for i in range(0, len(word), region_width) if np.any(word[i:i + region_width])]
    k, masks = len(regions), []
    if not k:
        raise ValueError("A grouped question needs a nonidentity operator")
    for mask in range(1, 2**k):
        item = np.zeros_like(word)
        for j, sites in enumerate(regions):
            if mask & (1 << (k - j - 1)):
                item[sites] = word[sites]
        masks.append(item)
    signs = np.array([[(-1)**((row & mask).bit_count()) for mask in range(1, 2**k)]
                      for row in range(2**k)])
    return np.array(masks), signs


class GroupedParityLikelihood:
    """Exact joint likelihood of up to four communicated regional parity bits.

    For each question, a Walsh transform of commuting Pauli products gives the
    full coarse outcome distribution. Different questions/local statistics still
    reuse shots and therefore form a composite, not independent, objective.
    """

    def __init__(self, tensors, words, counts, *, region_width=8, eta=1e-9):
        tensors = list(tensors)
        _scaled(tensors)
        self.shapes = tuple(a.shape for a in tensors)
        self.initial_vector = pack(tensors)
        self.words = checked_words(words, len(tensors))
        self.groups = [grouped_words(w, region_width) for w in self.words]
        self.counts = [np.asarray(c, dtype=float) for c in counts]
        if len(self.counts) != len(self.groups) or not 0 < eta < 1:
            raise ValueError("Invalid grouped observations or hedge")
        for observed, (_, signs) in zip(self.counts, self.groups, strict=True):
            if (observed.shape != (len(signs),) or not np.isfinite(observed).all()
                    or np.any(observed < 0) or observed.sum() <= 0):
                raise ValueError("Invalid grouped outcome counts")
        self.eta = eta

    def tensors(self, x):
        return unpack(np.asarray(x), self.shapes)

    def value_and_grad(self, x, *, check=None):
        tensors, original_scales = _scaled(self.tensors(x))
        scales = _scales(tensors)
        _, normal = _normalizer(tensors, True)
        gradient = [np.zeros_like(a) for a in tensors]
        value, norm_weight = 0.0, 0.0
        total = sum(c.sum() for c in self.counts)
        # Groups are batched together for efficient small-matrix contractions.
        for first in range(0, len(self.groups), 8):
            if check:
                check()
            groups = self.groups[first:first + 8]
            words = np.concatenate([g[0] for g in groups])
            q, left = _forward(tensors, words, scales)
            weights = np.empty(len(q))
            offset = 0
            for j, (group, signs) in enumerate(groups):
                size, outcomes = len(group), len(signs)
                raw = (1 + signs @ q[offset:offset + size]) / outcomes
                if np.min(raw) < -1e-8:
                    raise ValueError("Nonphysical grouped outcome probability")
                probability = (1 - self.eta) * np.maximum(raw, 0) + self.eta / outcomes
                observed = self.counts[first + j]
                value -= float(observed @ np.log(probability)) / total
                weights[offset:offset + size] = -(1 - self.eta) * signs.T @ (observed / probability) / (outcomes * total)
                offset += size
            contribution = _weighted_gradient(tensors, words, scales, weights, left)
            for i, g in enumerate(contribution):
                gradient[i] += g
            norm_weight += float(weights @ q)
        result = pack([(g - norm_weight * ng) / s for g, ng, s in
                       zip(gradient, normal, original_scales, strict=True)])
        if not np.isfinite(value) or not np.isfinite(result).all():
            raise ValueError("Nonfinite grouped likelihood/gradient")
        return value, result


class ParityLikelihood:
    """Mean parity-binomial NLL, with an explicit eta/2 observation hedge."""

    def __init__(self, tensors, words, counts, *, eta=1e-9, batch_size=64):
        tensors = list(getattr(tensors, "tensors", tensors))
        _scaled(tensors)
        self.shapes = tuple(a.shape for a in tensors)
        self.initial_vector = pack(tensors)
        self.words = checked_words(words, len(tensors))
        counts = np.asarray(counts)
        if (counts.shape != (len(self.words), 2) or counts.dtype.kind not in "iuf"
                or not np.isfinite(counts).all() or np.any(counts < 0)
                or np.any(counts.sum(1) <= 0)):
            raise ValueError("Expected nonnegative observed counts (questions,plus/minus)")
        if not 0 < eta < 1 or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Invalid hedge or batch size")
        self.counts, self.eta, self.batch_size = counts.astype(float), float(eta), batch_size

    def tensors(self, x):
        x = np.asarray(x)
        if x.shape != self.initial_vector.shape or not np.isfinite(x).all():
            raise ValueError("Invalid finite tensor parameter vector")
        return unpack(x, self.shapes)

    def value_and_grad(self, x, *, check=None):
        tensors, original_scales = _scaled(self.tensors(x))
        scales = _scales(tensors)
        _, norm_gradient = _normalizer(tensors, True)
        gradient = [np.zeros_like(a) for a in tensors]
        value, norm_weight = 0.0, 0.0
        total = self.counts.sum()
        for first in range(0, len(self.words), self.batch_size):
            if check:
                check()
            words = self.words[first:first + self.batch_size]
            counts = self.counts[first:first + self.batch_size]
            q, left = _forward(tensors, words, scales)
            plus = (1 + (1 - self.eta) * q) / 2
            p = np.stack((plus, 1 - plus), axis=1)
            value -= float(np.sum(counts * np.log(p))) / total
            weights = -(1 - self.eta) * (counts[:, 0] / p[:, 0] - counts[:, 1] / p[:, 1]) / (2 * total)
            norm_weight += float(weights @ q)
            right = weights[:, None, None].astype(complex)
            for i in range(len(tensors) - 1, -1, -1):
                a, op = tensors[i], OPERATORS[words[:, i]]
                ket = [op[:, s, 0, None, None] * a[:, 0, :] + op[:, s, 1, None, None] * a[:, 1, :]
                       for s in range(2)]
                gradient[i] += 2 * np.stack([
                    np.sum(left[i] @ ket[s] @ right.transpose(0, 2, 1), axis=0) / scales[i]
                    for s in range(2)
                ], axis=1)
                right = sum(a[:, s, :].conj() @ right @ ket[s].transpose(0, 2, 1)
                            for s in range(2)) / scales[i]
        gradient = pack([(g - norm_weight * normal) / s
                         for g, normal, s in zip(gradient, norm_gradient, original_scales, strict=True)])
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite parity objective/gradient")
        return value, gradient

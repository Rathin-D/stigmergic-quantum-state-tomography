"""Low-rank regional density fitting from locally held Pauli outcomes.

Factors ensure positivity; limited measurement patterns and a rank cap remain
explicit assumptions. No target state or global model is an objective input.
"""

import numpy as np

from .bitstring_fit import local_counts, rotate_batch, shot_histograms
from .constructive_init import reconstruct_local_rdms


def normalize_factor(factor):
    factor = np.asarray(factor, dtype=complex)
    if factor.ndim != 2 or min(factor.shape) < 1 or not np.isfinite(factor).all():
        raise ValueError("Expected a nonempty finite density factor")
    scale = np.linalg.norm(factor)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Density factor has zero or nonfinite norm")
    return factor / scale


def density(factor):
    factor = normalize_factor(factor)
    return factor @ factor.conj().T


def truncate_factor(factor, rank):
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("Rank must be a positive integer")
    factor = normalize_factor(factor)
    u, s, _ = np.linalg.svd(factor, full_matrices=False)
    return normalize_factor(u[:, :rank] * s[:rank])


def spectral_factor(bits, axes, *, rank=16, width=4):
    """Training-only local-support penalty initializer; not a known subspace."""
    counts = local_counts(bits, axes, width)
    rdms, info = reconstruct_local_rdms(counts)
    n = np.asarray(bits).shape[-1]
    if not 1 <= rank <= 2**n:
        raise ValueError("Rank exceeds the regional Hilbert space")
    h = np.zeros((2**n, 2**n), dtype=complex)
    for site, rho in enumerate(rdms):
        _, vectors = np.linalg.eigh(rho)
        kept = vectors[:, -4:]
        penalty = np.eye(2**width) - kept @ kept.conj().T
        h += np.kron(np.eye(2**site), np.kron(penalty, np.eye(2**(n - site - width))))
    energies, vectors = np.linalg.eigh(h)
    weights = np.exp(-4 * (energies[:rank] - energies[0]))
    weights /= weights.sum()
    return vectors[:, :rank] * np.sqrt(weights), {
        "method": "regional four-site rank-4 support penalty; exp(-4 energy) lowest states",
        "rank": rank, "lowest_energies": energies[:rank + 1].tolist(), **info,
    }


class RegionalMixedLikelihood:
    """Normalized factor likelihood, with optional local-window coarse graining."""

    def __init__(self, factor, axes, counts, *, width=None, eta=1e-9):
        factor = normalize_factor(factor)
        d, self.rank = factor.shape
        self.n = d.bit_length() - 1
        if d != 2**self.n:
            raise ValueError("Factor dimension must be a power of two")
        supplied = np.asarray(axes)
        if (supplied.ndim != 2 or supplied.shape[1] != self.n or len(supplied) == 0
                or supplied.dtype.kind not in "iu" or not np.isin(supplied, [0, 1, 2]).all()):
            raise ValueError("Invalid Pauli setting table")
        self.axes = supplied.astype(np.uint8, copy=True)
        if np.asarray(counts).dtype.kind not in "iuf":
            raise ValueError("Counts must be real nonnegative observation weights")
        self.counts = np.array(counts, dtype=float, copy=True)
        if (self.counts.shape != (len(self.axes), d) or not np.isfinite(self.counts).all()
                or np.any(self.counts < 0) or not np.isfinite(self.counts.sum())
                or self.counts.sum() <= 0):
            raise ValueError("Invalid regional outcome counts")
        if not np.isfinite(eta) or not 0 < eta < 1:
            raise ValueError("Hedge must lie strictly between zero and one")
        if width is not None and (isinstance(width, bool) or not isinstance(width, int)
                                  or not 1 <= width <= self.n):
            raise ValueError("Invalid local width")
        self.width, self.eta = width, float(eta)
        self.initial_vector = self.vector(factor)
        self.total = self.counts.sum()
        self.local = []
        if width is not None:
            self.local = [self.marginal(self.counts, start) for start in range(self.n - width + 1)]
            self.total *= len(self.local)

    @staticmethod
    def vector(factor):
        return np.concatenate((factor.real.ravel(), factor.imag.ravel()))

    def factor(self, vector):
        vector = np.asarray(vector)
        size = 2**self.n * self.rank
        if vector.shape != (2 * size,) or not np.isfinite(vector).all():
            raise ValueError("Invalid real factor vector")
        return normalize_factor((vector[:size] + 1j * vector[size:]).reshape(-1, self.rank))

    def marginal(self, values, start):
        return values.reshape(len(self.axes), 2**start, 2**self.width,
                              2**(self.n - start - self.width)).sum(axis=(1, 3))

    def probabilities(self, vector):
        amplitude = rotate_batch(np.broadcast_to(self.factor(vector),
                                  (len(self.axes), 2**self.n, self.rank)), self.axes)
        return (1 - self.eta) * np.sum(np.abs(amplitude)**2, axis=-1) + self.eta / 2**self.n

    def value_and_grad(self, vector):
        factor = self.factor(vector)
        amplitude = rotate_batch(np.broadcast_to(factor,
                                  (len(self.axes), 2**self.n, self.rank)), self.axes)
        p = (1 - self.eta) * np.sum(np.abs(amplitude)**2, axis=-1) + self.eta / 2**self.n
        if self.width is None:
            value = -np.sum(self.counts * np.log(p)) / self.total
            weights = self.counts / (p * self.total)
        else:
            value, weights = 0., np.zeros_like(p)
            for start, counts in enumerate(self.local):
                marginal = self.marginal(p, start)
                value -= np.sum(counts * np.log(marginal)) / self.total
                spread = (counts / (marginal * self.total))[:, None, :, None]
                weights += np.broadcast_to(spread, (len(self.axes), 2**start, 2**self.width,
                               2**(self.n - start - self.width))).reshape(p.shape)
        gradient = -(1 - self.eta) * rotate_batch(weights[:, :, None] * amplitude,
                                                self.axes, adjoint=True).sum(axis=0)
        gradient -= factor * np.vdot(factor, gradient).real
        gradient /= np.linalg.norm(vector)
        return float(value), self.vector(2 * gradient)

    @classmethod
    def from_bits(cls, factor, axes, bits, **kwargs):
        bits = np.asarray(bits)
        if bits.ndim != 3 or bits.shape[-1] != factor.shape[0].bit_length() - 1:
            raise ValueError("Readout size and factor dimension disagree")
        return cls(factor, axes, shot_histograms(bits), **kwargs)

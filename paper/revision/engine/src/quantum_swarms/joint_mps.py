"""Joint Born likelihood and analytic complex-MPS gradients, without dense states.

Every observation is one full-register readout. The objective normalizes the MPS
and mixes its distribution with eta / 2**N, an explicitly declared hedge. Scaled
forward/backward contractions avoid exponentially small raw amplitudes. Tensor
gauges are unconstrained; no target, Hamiltonian or referee is accepted here.
"""

import time

import numpy as np

from .physics import basis

ROTATIONS = np.stack([basis(axis).conj().T for axis in "XYZ"])


def pack(tensors):
    return np.concatenate([part.ravel() for a in tensors for part in (a.real, a.imag)])


def unpack(vector, shapes):
    tensors, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        tensors.append((vector[offset:offset + size]
                        + 1j * vector[offset + size:offset + 2 * size]).reshape(shape))
        offset += 2 * size
    if offset != len(vector):
        raise ValueError("Parameter vector has the wrong length")
    return tensors


def _scaled(tensors):
    scaled, scales = [], []
    previous = 1
    for a in tensors:
        a = np.asarray(a, dtype=complex)
        if a.ndim != 3 or a.shape[0] != previous or a.shape[1] != 2 or min(a.shape) < 1:
            raise ValueError("Expected connected open MPS tensors (left,2,right)")
        scale = max(float(np.max(np.abs(a.real))), float(np.max(np.abs(a.imag))))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Every tensor must have finite nonzero scale")
        scaled.append(a.real / scale + 1j * (a.imag / scale))
        scales.append(scale)
        previous = a.shape[2]
    if not scaled or previous != 1:
        raise ValueError("Expected a nonempty open-boundary MPS")
    return scaled, scales


def _normalizer(tensors, gradient):
    """log norm squared and its real+i*imag gradient in scaled coordinates."""
    env = np.ones((1, 1), dtype=complex)
    left, scales, logz = [env], [], 0.0
    for a in tensors:
        env = sum(a[:, s, :].conj().T @ env @ a[:, s, :] for s in range(2))
        scale = float(np.trace(env).real)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("MPS has zero or nonfinite norm")
        env = env / scale
        left.append(env)
        scales.append(scale)
        logz += np.log(scale)
    if not gradient:
        return logz, None
    right = np.ones((1, 1), dtype=complex)
    result = [None] * len(tensors)
    for i in range(len(tensors) - 1, -1, -1):
        a = tensors[i]
        result[i] = 2 * np.stack(
            [left[i] @ a[:, s, :] @ right.T / scales[i] for s in range(2)], axis=1
        )
        right = sum(a[:, s, :].conj() @ right @ a[:, s, :].T for s in range(2)) / scales[i]
    return logz, result


class JointLikelihood:
    """Fit observed bits[P,S,N] in Pauli settings axes[P,N], in bounded batches.

    Parameters use consecutive real/imaginary entries per tensor, matching the
    local fitter. Optional row IDs select uniformly weighted stored observations;
    they permit stochastic optimization but do not represent new physical copies.
    ``check`` is an optional cooperative budget check between contraction batches.
    """

    def __init__(self, tensors, axes, bits, *, batch_size=4096, eta=1e-9):
        tensors = list(getattr(tensors, "tensors", tensors))
        arrays, _ = _scaled(tensors)
        self.shapes = tuple(a.shape for a in arrays)
        self.initial_vector = pack([np.asarray(a, dtype=complex) for a in tensors])
        self.axes = np.asarray(axes)
        self.bits = np.asarray(bits)
        n = len(arrays)
        if (self.bits.ndim != 3 or self.bits.shape[-1] != n
                or self.bits.dtype.kind not in "biu" or not np.isin(self.bits, [0, 1]).all()
                or min(self.bits.shape) < 1):
            raise ValueError("Expected nonempty integer bits (patterns,shots,N)")
        # Boolean readouts are binary values, not boolean advanced-index masks.
        # This is a no-op for the uint8 records used in the frozen screen.
        self.bits = self.bits.astype(np.uint8, copy=False)
        if (self.axes.shape != (len(self.bits), n) or self.axes.dtype.kind not in "iu"
                or not np.isin(self.axes, [0, 1, 2]).all()):
            raise ValueError("Expected Pauli axes (patterns,N) encoded 0,1,2")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not 0 < eta < 1:
            raise ValueError("eta must be strictly between zero and one")
        self.batch_size, self.eta = batch_size, float(eta)
        self.rows = self.bits.shape[0] * self.bits.shape[1]
        self.evaluations = self.examples = 0
        self.gradient_seconds = 0.0

    def tensors(self, vector):
        x = np.asarray(vector, dtype=float)
        if x.shape != self.initial_vector.shape or not np.isfinite(x).all():
            raise ValueError("Expected a finite MPS parameter vector")
        return unpack(x, self.shapes)

    def _rows(self, rows):
        if rows is None:
            return np.arange(self.rows)
        rows = np.asarray(rows)
        if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu"
                or np.any(rows < 0) or np.any(rows >= self.rows)):
            raise ValueError("Invalid stored shot row IDs")
        return rows

    def _batch(self, tensors, logz, ids, gradient):
        pattern, shot = np.divmod(ids, self.bits.shape[1])
        bra = ROTATIONS[self.axes[pattern], self.bits[pattern, shot]]
        size = len(ids)
        left, scales = [np.ones((size, 1), dtype=complex)], []
        logp = np.full(size, -logz)
        for i, a in enumerate(tensors):
            out = sum((left[-1] @ a[:, s, :]) * bra[:, i, s, None] for s in range(2))
            scale = np.linalg.norm(out, axis=1)
            with np.errstate(divide="ignore"):
                logp += 2 * np.log(scale)
            divisor = np.where(scale > 0, scale, 1)
            left.append(out / divisor[:, None])
            scales.append(divisor)
        if not gradient:
            return logp
        loghedge = np.log(self.eta) - len(tensors) * np.log(2)
        mixed = np.logaddexp(np.log1p(-self.eta) + logp, loghedge)
        weight = np.exp(np.log1p(-self.eta) + logp - mixed) / size
        right = np.divide(1, left[-1], out=np.zeros_like(left[-1]), where=left[-1] != 0)
        result = [None] * len(tensors)
        for i in range(len(tensors) - 1, -1, -1):
            a, divisor = tensors[i], scales[i]
            result[i] = -2 * np.stack([
                (left[i].T @ (right * (weight * bra[:, i, s] / divisor)[:, None])).conj()
                for s in range(2)
            ], axis=1)
            right = sum((right @ a[:, s, :].T) * bra[:, i, s, None]
                        for s in range(2)) / divisor[:, None]
        return float(-mixed.mean()), result, float(weight.sum())

    def log_probabilities(self, vector, rows=None, *, check=None):
        tensors, _ = _scaled(self.tensors(vector))
        logz, _ = _normalizer(tensors, False)
        ids = self._rows(rows)
        result = []
        for first in range(0, len(ids), self.batch_size):
            if check:
                check()
            result.append(self._batch(tensors, logz, ids[first:first + self.batch_size], False))
        return np.concatenate(result)

    def value_and_grad(self, vector, rows=None, *, check=None):
        started = time.perf_counter()
        tensors, scales = _scaled(self.tensors(vector))
        logz, normal = _normalizer(tensors, True)
        ids = self._rows(rows)
        value, gradient = 0.0, [np.zeros_like(a) for a in tensors]
        for first in range(0, len(ids), self.batch_size):
            if check:
                check()
            batch = ids[first:first + self.batch_size]
            v, g, alpha = self._batch(tensors, logz, batch, True)
            fraction = len(batch) / len(ids)
            value += fraction * v
            for i in range(len(tensors)):
                gradient[i] += fraction * (g[i] + alpha * normal[i]) / scales[i]
        gradient = pack(gradient)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite joint likelihood or gradient")
        self.evaluations += 1
        self.examples += len(ids)
        self.gradient_seconds += time.perf_counter() - started
        return float(value), gradient

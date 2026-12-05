"""Trusted joint product-Pauli readout with one ledger entry per physical copy.

Every row is one genuine Born-distributed full-register bitstring. Local marginal
tables derived from the same rows are correlated observations, not independent
physical shots or independent Bayesian likelihood factors. Keep the bitstrings for
joint scoring and shot-level uncertainty calculations. Private state is an in-process
capability convention, not a security sandbox.
"""

from itertools import product
from numbers import Integral

import numpy as np

MAX_BATCH_SHOTS = 4096
_BASES = {
    "X": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "Y": np.array([[1, 1], [1j, -1j]], dtype=complex) / np.sqrt(2),
    "Z": np.eye(2, dtype=complex),
}


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return int(value)


def _setting(setting, sites):
    if (
        not isinstance(setting, str)
        or len(setting) != sites
        or any(s not in _BASES for s in setting)
    ):
        raise ValueError("setting must contain one X, Y or Z for every site")
    return setting


def _scale(tensor):
    scale = max(float(np.max(np.abs(tensor.real))), float(np.max(np.abs(tensor.imag))))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("MPS must have nonzero finite norm")
    # Separate real division also handles extremely small or large tensor scalars.
    return tensor.real / scale + 1j * (tensor.imag / scale)


def _canonical_tensors(tensors):
    """Copy an open MPS and right-canonicalize it without changing its normalized state."""
    try:
        supplied = list(getattr(tensors, "tensors", tensors))
    except TypeError as error:
        raise ValueError("tensors must be a nonempty open-boundary MPS") from error
    if not supplied:
        raise ValueError("tensors must be a nonempty open-boundary MPS")
    arrays = []
    for tensor in supplied:
        tensor = np.asarray(tensor)
        if (
            tensor.dtype.kind not in "iufc"
            or tensor.ndim != 3
            or tensor.shape[1] != 2
            or any(size == 0 for size in tensor.shape)
            or not np.all(np.isfinite(tensor))
        ):
            raise ValueError("Each tensor needs finite numeric axes (left, 2, right)")
        arrays.append(_scale(np.asarray(tensor, dtype=complex)))
    if arrays[0].shape[0] != 1 or arrays[-1].shape[2] != 1:
        raise ValueError("MPS must have open boundary bonds of size one")
    if any(
        left.shape[2] != right.shape[0] for left, right in zip(arrays[:-1], arrays[1:], strict=True)
    ):
        raise ValueError("Adjacent MPS bond dimensions must match")
    for site in range(len(arrays) - 1, 0, -1):
        left, _, right = arrays[site].shape
        q, r = np.linalg.qr(arrays[site].reshape(left, 2 * right).T, mode="reduced")
        arrays[site] = q.T.reshape(q.shape[1], 2, right)
        arrays[site - 1] = _scale(np.tensordot(arrays[site - 1], r.T, axes=(-1, 0)))
    norm = float(np.linalg.norm(arrays[0]))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("MPS must have nonzero finite norm")
    arrays[0] /= norm
    return tuple(arrays)


def _bits(bits, sites):
    supplied = np.asarray(bits)
    if (
        supplied.dtype.kind not in "biu"
        or supplied.ndim != 2
        or supplied.shape[1] != sites
        or np.any((supplied != 0) & (supplied != 1))
    ):
        raise ValueError("bits must have shape (shots, sites) with integer/bool values zero or one")
    return np.asarray(supplied, dtype=np.uint8)


def _traverse(canonical, setting, shots, *, rng=None, observed=None):
    """Batched conditional amplitudes; no per-shot Python loop or dense statevector."""
    sites = len(canonical)
    rotated = [
        np.einsum("ps,asr->apr", _BASES[axis].conj().T, tensor, optimize=True)
        for tensor, axis in zip(canonical, setting, strict=True)
    ]
    result = np.empty((shots, sites), dtype=np.uint8) if observed is None else observed
    logs = np.zeros(shots) if observed is not None else None
    for first in range(0, shots, MAX_BATCH_SHOTS):
        stop = min(first + MAX_BATCH_SHOTS, shots)
        batch = stop - first
        amplitude = np.ones((batch, 1), dtype=complex)
        indices = np.arange(batch)
        for site, tensor in enumerate(rotated):
            right = tensor.shape[2]
            alternatives = (amplitude @ tensor.reshape(tensor.shape[0], 2 * right)).reshape(
                batch, 2, right
            )
            mass = np.sum(alternatives.real**2 + alternatives.imag**2, axis=-1)
            total = mass.sum(axis=-1)
            if not np.all(np.isfinite(total)):
                raise ValueError("Conditional Born probabilities became non-finite")
            if observed is None:
                if np.any(total <= 0):
                    raise ValueError("Sampled trajectory has zero conditional norm")
                zero = np.clip(mass[:, 0] / total, 0, 1)
                outcome = (rng.random(batch) >= zero).astype(np.uint8)
                result[first:stop, site] = outcome
            else:
                outcome = observed[first:stop, site]
            chosen = mass[indices, outcome]
            if logs is not None:
                probability = np.divide(chosen, total, out=np.zeros(batch), where=total > 0)
                with np.errstate(divide="ignore"):
                    logs[first:stop] += np.log(probability)
            selected = alternatives[indices, outcome]
            denominator = np.sqrt(chosen)[:, None]
            amplitude = np.divide(
                selected, denominator, out=np.zeros_like(selected), where=denominator > 0
            )
    return result, logs


def sample_product_basis(tensors, setting, shots, rng):
    """Return uint8[shots,N] joint Born samples in a full product-Pauli basis.

    Qubit zero is the leftmost bit; bit zero/one denotes the +1/−1 eigenvalue.
    Tensors use (left bond, physical qubit, right bond) axes and are not mutated.
    All randomness comes from the supplied NumPy Generator. Sampling is batched, so
    changing the requested batch size need not preserve a seeded sample prefix.
    """
    shots = _integer(shots, "shots", minimum=0)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a NumPy Generator")
    canonical = _canonical_tensors(tensors)
    setting = _setting(setting, len(canonical))
    return _traverse(canonical, setting, shots, rng=rng)[0]


def joint_log_probabilities(tensors, setting, bits):
    """Return normalized full-string log Born probabilities, in nats per physical copy.

    Impossible strings have log probability −inf; no unreported floor is applied.
    This is the joint likelihood, rather than a product of overlapping marginals.
    It only evaluates caller-supplied candidate tensors and does not expose a Lab's state.
    """
    canonical = _canonical_tensors(tensors)
    setting = _setting(setting, len(canonical))
    observed = _bits(bits, len(canonical))
    return _traverse(canonical, setting, len(observed), observed=observed)[1]


def periodic_patterns(n, width):
    """3**width global patterns covering every consecutive-width local Pauli setting.

    Repeating each word and truncating works for open chains even when n is not a
    multiple of width. This enumeration is exponential in width; intended widths are 3/4.
    """
    n, width = _integer(n, "n"), _integer(width, "width")
    if width > n:
        raise ValueError("width must not exceed n")
    return tuple(
        "".join(word[i % width] for i in range(n)) for word in product("XYZ", repeat=width)
    )


def marginal_counts(bits, global_basis, width):
    """Derive correlated local counts: (N-width+1, 3**width, 2**width).

    Setting axes follow product('XYZ', repeat=width); outcome bits are big-endian.
    Each window has one active setting for this global basis and one outcome per
    physical bitstring. Summing counts over windows therefore does NOT count copies.
    """
    if not isinstance(global_basis, str) or not global_basis:
        raise ValueError("global_basis must be a nonempty Pauli string")
    sites = len(global_basis)
    _setting(global_basis, sites)
    width = _integer(width, "width")
    if width > sites:
        raise ValueError("width must not exceed the register size")
    observed = _bits(bits, sites)
    windows, settings, outcomes = sites - width + 1, 3**width, 2**width
    local_bits = np.lib.stride_tricks.sliding_window_view(observed, width, axis=1)
    outcome_ids = local_bits @ (2 ** np.arange(width - 1, -1, -1, dtype=np.int64))
    axes = np.array(["XYZ".index(axis) for axis in global_basis], dtype=np.int64)
    local_axes = np.lib.stride_tricks.sliding_window_view(axes, width)
    setting_ids = local_axes @ (3 ** np.arange(width - 1, -1, -1, dtype=np.int64))
    offsets = (np.arange(windows) * settings + setting_ids) * outcomes
    packed = (outcome_ids + offsets).reshape(-1)
    return (
        np.bincount(packed, minlength=windows * settings * outcomes)
        .reshape(windows, settings, outcomes)
        .astype(np.int64, copy=False)
    )


class FullRegisterLab:
    """Trusted full-register sampler; charge physical state copies exactly once.

    Canonical target tensors are copied and cached privately once. Returned bitstrings
    may be routed to scoped agents, but the Lab exposes neither target probabilities
    nor target tensors. Array privacy remains a Python convention, not a sandbox.
    """

    def __init__(self, state, budget, seed):
        self.__canonical = _canonical_tensors(state)
        self.n = len(self.__canonical)
        self.__budget = _integer(budget, "budget")
        self.__shots_used = 0
        self.__rng = np.random.default_rng(seed)

    @property
    def budget(self):
        return self.__budget

    @property
    def shots_used(self):
        return self.__shots_used

    @property
    def budget_left(self):
        return self.__budget - self.__shots_used

    def measure(self, setting, shots):
        setting = _setting(setting, self.n)
        shots = _integer(shots, "shots")
        if shots > self.budget_left:
            raise ValueError("Measurement exceeds remaining physical-copy budget")
        bits = _traverse(self.__canonical, setting, shots, rng=self.__rng)[0]
        start = self.__shots_used
        self.__shots_used += shots
        return {
            "basis": setting,
            "bits": bits,
            "shots": shots,
            "shot_start": start,
            "shot_stop": self.__shots_used,
        }

"""Small-register matched-data likelihood controls with analytic gradients.

Full strings and local summaries have different information; neither objective
turns overlapping windows into independent physical copies. No hidden state is
an input to any fitting objective.
"""

from itertools import product

import numpy as np

from .parallel_readout import periodic_patterns
from .recoverability import normalized, pauli_rotations

HEDGE = 1e-9
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_ROTATIONS = np.array([_H, _H @ np.diag([1, -1j]), np.eye(2)])


def patterns(n, width=4):
    return np.array([["XYZ".index(c) for c in setting] for setting in periodic_patterns(n, width)])


def rotate_batch(values, axes, *, adjoint=False):
    """Apply product basis transforms to a batch of vectors (or isometry columns)."""
    axes = np.asarray(axes)
    n = axes.shape[1]
    values = np.asarray(values, dtype=complex)
    if values.ndim == 1:
        values = np.broadcast_to(values, (len(axes), len(values)))
    if values.shape[0] != len(axes) or values.shape[1] != 2**n:
        raise ValueError("Vector and setting dimensions disagree")
    original = values.shape
    field = values.copy()
    columns = int(np.prod(values.shape[2:]))
    for site in range(n):
        matrix = _ROTATIONS[axes[:, site]]
        if adjoint:
            matrix = matrix.conj().transpose(0, 2, 1)
        field = field.reshape(len(axes), 2**site, 2, 2**(n - site - 1) * columns)
        field = np.einsum("bij,bljr->blir", matrix, field)
    return field.reshape(original)


def outcome_bits(ids, n):
    return ((np.asarray(ids)[..., None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8)


def shot_histograms(bits):
    bits = np.asarray(bits)
    if bits.ndim != 3 or bits.dtype.kind not in "biu" or not np.isin(bits, [0, 1]).all():
        raise ValueError("Expected integer bits (settings, copies, qubits)")
    n = bits.shape[-1]
    ids = bits @ (2 ** np.arange(n - 1, -1, -1))
    return np.array([np.bincount(row, minlength=2**n) for row in ids])


def local_counts(bits, axes, width=4, *, cyclic=False):
    bits, axes = np.asarray(bits), np.asarray(axes)
    # Validate without constructing a 2**N histogram: local recounting also serves
    # large registers for which a dense full-outcome table is impossible.
    if bits.ndim != 3 or bits.dtype.kind not in "biu" or not np.isin(bits, [0, 1]).all():
        raise ValueError("Expected integer bits (settings, copies, qubits)")
    n = bits.shape[-1]
    if axes.shape != (bits.shape[0], n) or not np.isin(axes, [0, 1, 2]).all():
        raise ValueError("Invalid Pauli axis table")
    if not 1 <= width <= n:
        raise ValueError("Invalid local width")
    counts = np.zeros((n if cyclic else n - width + 1, 3**width, 2**width), dtype=np.int64)
    for start in range(len(counts)):
        sites = [(start + j) % n for j in range(width)]
        basis_ids = axes[:, sites] @ (3 ** np.arange(width - 1, -1, -1))
        outcome_ids = bits[:, :, sites] @ (2 ** np.arange(width - 1, -1, -1))
        packed = outcome_ids + basis_ids[:, None] * 2**width
        counts[start] = np.bincount(packed.ravel(), minlength=3**width * 2**width).reshape(3**width, 2**width)
    return counts


def pure_joint_objective(x, counts, axes, eta=HEDGE):
    d = len(x) // 2
    raw = x[:d] + 1j * x[d:]
    psi, norm = normalized(raw), np.linalg.norm(raw)
    amplitude = rotate_batch(psi, axes)
    p = (1 - eta) * np.abs(amplitude)**2 + eta / d
    weights = counts / (p * counts.sum())
    value = float(-np.sum(counts * np.log(p)) / counts.sum())
    gradient = -(1 - eta) * rotate_batch(weights * amplitude, axes, adjoint=True).sum(axis=0)
    gradient = (gradient - psi * np.vdot(psi, gradient).real) / norm
    return value, np.concatenate((2 * gradient.real, 2 * gradient.imag))


def pure_local_objective(x, counts, width=4, eta=HEDGE):
    d = len(x) // 2
    n = d.bit_length() - 1
    raw = x[:d] + 1j * x[d:]
    psi, norm = normalized(raw), np.linalg.norm(raw)
    rotations = pauli_rotations_cached(width)
    flat_rotations = rotations.reshape(-1, 2**width)
    total = counts.sum()
    value, gradient = 0.0, np.zeros_like(psi)
    for start, observed in enumerate(counts):
        state = psi.reshape(2**start, 2**width, -1)
        rho = np.einsum("axb,ayb->xy", state, state.conj())
        p = np.sum((flat_rotations @ rho) * flat_rotations.conj(), axis=-1).real.reshape(3**width, 2**width)
        p = (1 - eta) * p + eta / 2**width
        value -= float(np.sum(observed * np.log(p))) / total
        weighted = (observed / (p * total)).reshape(-1, 1) * flat_rotations
        operator = -(1 - eta) * (flat_rotations.conj().T @ weighted)
        gradient += np.einsum("xy,ayb->axb", operator, state).ravel()
    gradient = (gradient - psi * np.vdot(psi, gradient).real) / norm
    if len(counts) != n - width + 1:
        raise ValueError("Pure local fitter expects open windows")
    return value, np.concatenate((2 * gradient.real, 2 * gradient.imag))


_PAULI_CACHE = {}


def pauli_rotations_cached(width):
    if width not in _PAULI_CACHE:
        _PAULI_CACHE[width] = pauli_rotations(width)
    return _PAULI_CACHE[width]


def logical_effects(isometry, axes, *, local=False, cyclic=False, width=4):
    """Born effects on a PUBLIC small subspace, independent of its unknown state."""
    isometry = np.asarray(isometry, dtype=complex)
    d, r = isometry.shape
    n = d.bit_length() - 1
    if d != 2**n or not np.allclose(isometry.conj().T @ isometry, np.eye(r), atol=1e-12):
        raise ValueError("Expected an orthonormal qubit-register isometry")
    if not local:
        vectors = rotate_batch(np.broadcast_to(isometry, (len(axes), d, r)), axes)
        return np.einsum("boj,bok->bojk", vectors.conj(), vectors)
    rotations, out = pauli_rotations_cached(width), []
    for start in range(n if cyclic else n - width + 1):
        sites = [(start + j) % n for j in range(width)]
        rest = [s for s in range(n) if s not in sites]
        v = isometry.reshape((2,) * n + (r,)).transpose(sites + rest + [n]).reshape(2**width, -1, r)
        measured = np.einsum("box,xaj->boaj", rotations, v)
        out.append(np.einsum("boaj,boak->bojk", measured.conj(), measured))
    return np.array(out)


def logical_loss_gradient(rho, effects, counts, outcome_dim, eta=HEDGE):
    effects = np.asarray(effects).reshape(-1, rho.shape[0], rho.shape[0])
    counts = np.asarray(counts).reshape(-1)
    p = (1 - eta) * np.einsum("bij,ji->b", effects, rho).real + eta / outcome_dim
    if np.any(p <= 0) or counts.sum() <= 0:
        raise ValueError("Invalid positive probabilities/counts")
    value = float(-np.sum(counts * np.log(p)) / counts.sum())
    gradient = -(1 - eta) * np.einsum("b,bij->ij", counts / (p * counts.sum()), effects)
    return value, (gradient + gradient.conj().T) / 2


def factor_density(x, rank=4):
    size = rank**2
    factor = (x[:size] + 1j * x[size:]).reshape(rank, rank)
    scale = np.vdot(factor, factor).real
    if scale <= 0:
        raise ValueError("Density factor has zero norm")
    return factor @ factor.conj().T / scale


def logical_objective(x, effects, counts, outcome_dim, eta=HEDGE):
    rank = effects.shape[-1]
    size = rank**2
    factor = (x[:size] + 1j * x[size:]).reshape(rank, rank)
    scale = np.vdot(factor, factor).real
    rho = factor_density(x, rank)
    value, operator = logical_loss_gradient(rho, effects, counts, outcome_dim, eta)
    gradient = (operator @ factor - np.trace(operator @ rho).real * factor) / scale
    return value, np.concatenate((2 * gradient.real.ravel(), 2 * gradient.imag.ravel()))


def convex_objective_gap(rho, effects, counts, outcome_dim):
    """Frank-Wolfe objective gap on the PSD trace-one set, not a state certificate."""
    _, gradient = logical_loss_gradient(rho, effects, counts, outcome_dim)
    return float(np.trace(gradient @ rho).real - np.linalg.eigvalsh(gradient)[0])


def spectral_start(counts, width=4, retained_rank=4):
    from .constructive_init import reconstruct_local_rdms

    rdms, info = reconstruct_local_rdms(counts)
    n = len(counts) + width - 1
    hamiltonian = np.zeros((2**n, 2**n), dtype=complex)
    for site, rho in enumerate(rdms):
        _, vectors = np.linalg.eigh(rho)
        kept = vectors[:, -retained_rank:]
        penalty = np.eye(2**width) - kept @ kept.conj().T
        hamiltonian += np.kron(np.eye(2**site), np.kron(penalty, np.eye(2**(n - width - site))))
    eigenvalues, vectors = np.linalg.eigh(hamiltonian)
    return vectors[:, 0], {"method": "training-count spectral-penalty dense ground vector",
                           "retained_rank": retained_rank,
                           "penalty_gap": float(eigenvalues[1] - eigenvalues[0]), **info}


def squared_uhlmann(rho, sigma):
    values, vectors = np.linalg.eigh((rho + rho.conj().T) / 2)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.conj().T
    values = np.linalg.eigvalsh(root @ sigma @ root)
    return float(np.sum(np.sqrt(np.maximum(values, 0)))**2)


def basis_words(width):
    return tuple("".join(word) for word in product("XYZ", repeat=width))

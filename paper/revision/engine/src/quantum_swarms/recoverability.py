"""Small, exactly checkable tomography diagnostics; no deployment certificates.

Dense routines are intentionally limited to small registers. The marginal metric
is Frobenius geometry, not Fisher information for independent full-register shots.
"""

from itertools import product

import numpy as np
from scipy import sparse
from scipy.linalg import null_space
from scipy.sparse.linalg import expm_multiply


def normalized(vector):
    vector = np.asarray(vector, dtype=complex)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Expected a finite state vector")
    norm = np.linalg.norm(vector)
    if norm == 0 or len(vector) < 2 or len(vector) & (len(vector) - 1):
        raise ValueError("Expected a nonzero qubit state")
    return vector / norm


def quench_exact(n, time, g=1.0, hz=0.0):
    """Sparse exponential of -sum ZZ + g sum X + hz sum Z, open boundaries."""
    if not 2 <= n <= 12 or not np.isfinite([time, g, hz]).all():
        raise ValueError("Use 2..12 qubits and finite Hamiltonian parameters")
    indices = np.arange(2**n)
    z = 1 - 2 * ((indices[None, :] >> np.arange(n - 1, -1, -1)[:, None]) & 1)
    diagonal = -(z[:-1] * z[1:]).sum(axis=0) + hz * z.sum(axis=0)
    hamiltonian = sparse.diags(diagonal.astype(complex), format="csr")
    for site in range(n):
        flipped = indices ^ (1 << (n - site - 1))
        hamiltonian += sparse.csr_matrix((np.full(2**n, g), (indices, flipped)))
    initial = np.zeros(2**n, dtype=complex)
    initial[0] = 1
    return normalized(expm_multiply(-1j * time * hamiltonian, initial))


def reduced(vector, sites):
    vector = normalized(vector)
    n = vector.size.bit_length() - 1
    sites = list(sites)
    if len(set(sites)) != len(sites) or any(s < 0 or s >= n for s in sites):
        raise ValueError("Invalid subsystem")
    rest = [s for s in range(n) if s not in sites]
    matrix = vector.reshape((2,) * n).transpose(sites + rest).reshape(2**len(sites), -1)
    return matrix @ matrix.conj().T


def windows(vector, width, cyclic=False):
    vector = normalized(vector)
    n = vector.size.bit_length() - 1
    if not 1 <= width <= n:
        raise ValueError("Invalid window width")
    return np.array([
        reduced(vector, [(start + j) % n for j in range(width)])
        for start in range(n if cyclic else n - width + 1)
    ])


def marginal_derivative(vector, directions, width):
    """Columns are real parameter directions; no normalization applied to them."""
    vector = normalized(vector)
    n = vector.size.bit_length() - 1
    directions = np.asarray(directions, dtype=complex)
    if directions.ndim != 2 or directions.shape[0] != vector.size or not 1 <= width <= n:
        raise ValueError("Invalid derivative shape or window width")
    columns = directions.shape[1]
    blocks = []
    for start in range(n - width + 1):
        p = vector.reshape(2**start, 2**width, -1)
        q = directions.reshape(2**start, 2**width, -1, columns)
        image = np.einsum("axbk,ayb->xyk", q, p.conj())
        image += image.conj().transpose(1, 0, 2)
        blocks.append(np.concatenate((image.real.reshape(-1, columns),
                                      image.imag.reshape(-1, columns))))
    return np.vstack(blocks)


def residual(vector, targets, width):
    differences = windows(vector, width) - targets
    return np.concatenate([
        np.concatenate((delta.real.ravel(), delta.imag.ravel())) for delta in differences
    ])


def dense_objective(x, targets, width):
    """Squared Frobenius loss and analytic gradient for raw real/imag coordinates."""
    d = len(x) // 2
    raw = x[:d] + 1j * x[d:]
    norm = np.linalg.norm(raw)
    psi = normalized(raw)
    n = d.bit_length() - 1
    value, gradient = 0.0, np.zeros_like(psi)
    for start, target in enumerate(targets):
        p = psi.reshape(2**start, 2**width, 2**(n - width - start))
        delta = np.einsum("axb,ayb->xy", p, p.conj()) - target
        value += float(np.vdot(delta, delta).real)
        gradient += (2 * np.einsum("xy,ayb->axb", delta, p)).ravel()
    gradient = (gradient - psi * np.vdot(psi, gradient).real) / norm
    return value, np.concatenate((2 * gradient.real, 2 * gradient.imag))


def dense_residual_jacobian(x, width):
    d = len(x) // 2
    raw = x[:d] + 1j * x[d:]
    psi = normalized(raw)
    directions = np.concatenate((np.eye(d), 1j * np.eye(d)), axis=1)
    directions -= np.outer(psi, (psi.conj() @ directions).real)
    return marginal_derivative(psi, directions / np.linalg.norm(raw), width)


def tangent_spectrum(vector, width):
    """Remove norm/global phase exactly before reporting marginal sensitivity."""
    psi = normalized(vector)
    basis = null_space(psi.conj()[None, :])
    directions = np.concatenate((basis, 1j * basis), axis=1)
    jacobian = marginal_derivative(psi, directions, width)
    _, singular, vh = np.linalg.svd(jacobian, full_matrices=True)
    physical_dim = directions.shape[1]
    padded = np.pad(singular, (0, physical_dim - len(singular)))
    weakest = directions @ vh[-1]
    ranks = {str(tol): int(np.sum(singular > tol * singular[0]))
             for tol in (1e-7, 1e-9, 1e-11)}
    return padded, normalized(weakest), ranks


def pauli_rotations(width):
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    rotations = {"X": h, "Y": h @ np.diag([1, -1j]), "Z": np.eye(2)}
    out = []
    for labels in product("XYZ", repeat=width):
        unitary = np.ones((1, 1))
        for label in labels:
            unitary = np.kron(unitary, rotations[label])
        out.append(unitary)
    return np.array(out)


def ring_sectors(n, g):
    """Four orthogonal endpoint sectors and their coherent Wolf ring target."""
    bits = np.indices((2,) * n).reshape(n, -1)
    link = np.array([[1.0, 1.0], [g, 1.0]])
    amplitude = np.prod(link[bits[:-1], bits[1:]], axis=0)
    endpoint = 2 * bits[0] + bits[-1]
    sectors = amplitude[:, None] * (endpoint[:, None] == np.arange(4))
    sectors /= np.linalg.norm(sectors, axis=0)
    target = normalized(amplitude * link[bits[-1], bits[0]])
    return sectors.astype(complex), target


def periodic_probabilities(vector, width):
    """Exact full-register distributions for 3**width periodic product bases."""
    psi = normalized(vector)
    n = psi.size.bit_length() - 1
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    rotations = (h, h @ np.diag([1, -1j]), np.eye(2))
    out = []
    for pattern in product(range(3), repeat=width):
        state = psi.reshape((2,) * n)
        for site in range(n):
            state = np.tensordot(rotations[pattern[site % width]], state, axes=(1, site))
            state = np.moveaxis(state, 0, site)
        out.append(np.abs(state.ravel())**2)
    return np.array(out)

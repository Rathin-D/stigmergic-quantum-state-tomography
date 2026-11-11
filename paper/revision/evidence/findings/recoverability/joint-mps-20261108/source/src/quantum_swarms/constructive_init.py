"""Count-derived spectral initialization, not a reconstruction certificate.

Linear local tomography supplies PSD-projected RDM estimates. A fixed top-rank
truncation defines local penalties; an exact short-range MPO and bounded DMRG
produce a starting MPS. No Nature state, physical Hamiltonian, referee, or likelihood
fitter is accepted. For short, full-rank blocks this is a heuristic prior, not an
annihilating MPS parent Hamiltonian or the complete Cramer MPS-SVT algorithm.
"""

import hashlib
import time
from itertools import product
from numbers import Integral

import numpy as np

from ._window_widths import allowed_window_widths
from .physics import PAULI, kron_all


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _checked_counts(counts):
    supplied = np.asarray(counts)
    if supplied.dtype.kind not in "iuf":
        raise ValueError("Counts must be real nonnegative observation weights")
    if supplied.ndim != 3 or supplied.shape[0] < 1:
        raise ValueError("Expected local counts with shape (windows, 3**k, 2**k)")
    width = next((k for k in allowed_window_widths() if supplied.shape[1:] == (3**k, 2**k)), None)
    if width is None:
        raise ValueError(f"Only complete setting tables at widths {allowed_window_widths()} are supported")
    copied = np.array(supplied, dtype=float, copy=True)
    if not np.isfinite(copied).all() or np.any(copied < 0):
        raise ValueError("Counts must be finite and nonnegative")
    if not np.isfinite(copied.sum()) or np.any(copied.sum(axis=(1, 2)) <= 0):
        raise ValueError("Each window needs some positive observed shot weight")
    return copied, width


def reconstruct_local_rdms(counts):
    """Pool compatible Pauli estimators, then PSD-project each local estimate.

Settings are lexicographic products of XYZ, and outcome bits are MSB-first, with
0 denoting the +1 eigenvalue. For Pauli strings containing I, all compatible
settings are pooled by their observed shot weights. Unmeasured coefficients are
explicitly set to zero; these are not additional observations. Fractional weights
are accepted so declared symmetry-pooled training tables can be supplied.
"""
    observed, width = _checked_counts(counts)
    settings = tuple(product("XYZ", repeat=width))
    dim = 2**width
    rdms = np.tile(np.eye(dim, dtype=complex) / dim, (len(observed), 1, 1))
    missing = np.zeros(len(observed), dtype=int)
    bits = (np.arange(dim)[:, None] >> np.arange(width - 1, -1, -1)) & 1
    for word in product("IXYZ", repeat=width):
        axes = [i for i, letter in enumerate(word) if letter != "I"]
        if not axes:
            continue
        compatible = [
            i for i, setting in enumerate(settings)
            if all(setting[axis] == word[axis] for axis in axes)
        ]
        pooled = observed[:, compatible].sum(axis=1)
        weights = pooled.sum(axis=1)
        signs = 1 - 2 * (bits[:, axes].sum(axis=1) % 2)
        expectation = np.divide(
            pooled @ signs, weights, out=np.zeros(len(observed)), where=weights > 0
        )
        missing += weights == 0
        rdms += expectation[:, None, None] * kron_all(PAULI[p] for p in word) / dim
    rdms = (rdms + rdms.conj().transpose(0, 2, 1)) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(rdms)
    positive = np.maximum(eigenvalues, 0)
    positive /= positive.sum(axis=1, keepdims=True)
    projected = (eigenvectors * positive[:, None, :]) @ eigenvectors.conj().transpose(0, 2, 1)
    return projected, {
        "window_width": width,
        "windows": len(observed),
        "qubits": len(observed) + width - 1,
        "observed_shot_weight": float(observed.sum()),
        "missing_nonidentity_pauli_coefficients_by_window": missing.tolist(),
        "raw_min_eigenvalue_by_window": eigenvalues[:, 0].tolist(),
        "psd_projection_frobenius_change_by_window": np.linalg.norm(
            projected - rdms, axis=(1, 2)
        ).tolist(),
        "psd_projection": "Clip negative eigenvalues and normalize; not maximum-likelihood tomography",
        "unmeasured_coefficients": "Zero-fill, explicitly a heuristic completion",
    }


def _spectral_penalties(rdms, retained_rank):
    dim = rdms.shape[-1]
    rank = _positive_integer(retained_rank, "retained_rank")
    if rank >= dim:
        raise ValueError("retained_rank must be smaller than the local Hilbert-space dimension")
    eigenvalues, eigenvectors = np.linalg.eigh(rdms)
    kept = eigenvectors[:, :, -rank:]
    penalties = np.eye(dim)[None] - kept @ kept.conj().transpose(0, 2, 1)
    penalties = (penalties + penalties.conj().transpose(0, 2, 1)) / 2
    return penalties, {
        "retained_rank": rank,
        "local_eigenvalues_ascending": eigenvalues.tolist(),
        "spectral_cutoff_gap_by_window": (
            eigenvalues[:, -rank] - eigenvalues[:, -rank - 1]
        ).tolist(),
        "discarded_local_probability_by_window": eigenvalues[:, :-rank].sum(axis=1).tolist(),
        "local_penalty": "I minus projector onto the fixed number of largest estimated RDM eigenvectors",
        "warning": "Spectral truncation imposes a prior; penalties need not annihilate the unknown state",
    }


def _operator_cores(operator, width):
    """Exact local operator TT-SVD, axes (left,right,output,input)."""
    permutation = [axis for site in range(width) for axis in (site, width + site)]
    remaining = operator.reshape((2,) * (2 * width)).transpose(permutation)
    cores, left = [], 1
    for _site in range(width - 1):
        u, singular, vh = np.linalg.svd(remaining.reshape(left * 4, -1), full_matrices=False)
        rank = len(singular)  # No approximation/truncation of the local penalty.
        cores.append(u.reshape(left, 2, 2, rank).transpose(0, 3, 1, 2))
        remaining = singular[:, None] * vh
        left = rank
    cores.append(remaining.reshape(left, 1, 2, 2))
    return cores


def _sum_local_mpo(penalties, width):
    """Exact finite-state sum of contiguous terms; maximum MPO bond 26 for k=4.

At each cut, idle/completed channels and the active TT channels of at most
width-1 crossing terms are retained. No exponentially large global matrix or
large intermediate sum of full-chain MPOs is constructed.
    """
    import quimb.tensor as qtn

    n = len(penalties) + width - 1
    cores = [_operator_cores(term, width) for term in penalties]
    idle, done = "idle", "done"
    channels, dimensions = [], []
    for cut in range(n + 1):
        mapping, size = {}, 0
        for key in ((idle,) if cut == 0 else (done,) if cut == n else (idle, done)):
            mapping[key] = slice(size, size + 1)
            size += 1
        for window in range(max(0, cut - width + 1), min(cut, len(cores))):
            progress = cut - window
            rank = cores[window][progress - 1].shape[1]
            mapping[(window, progress)] = slice(size, size + rank)
            size += rank
        channels.append(mapping)
        dimensions.append(size)
    arrays = []
    for site in range(n):
        left, right = channels[site], channels[site + 1]
        a = np.zeros((dimensions[site], dimensions[site + 1], 2, 2), dtype=complex)
        for key in (idle, done):
            if key in left and key in right:
                a[left[key], right[key]] += np.eye(2)
        for window in range(max(0, site - width + 1), min(site + 1, len(cores))):
            progress = site - window
            left_key = idle if progress == 0 else (window, progress)
            right_key = done if progress == width - 1 else (window, progress + 1)
            a[left[left_key], right[right_key]] += cores[window][progress]
        if site == 0:
            a = a[0]
        elif site == n - 1:
            a = a[:, 0]
        arrays.append(a)
    return qtn.MatrixProductOperator(arrays, shape="lrud"), max(dimensions)


def initialize_from_counts(
    counts, bond=4, seed=0, *, retained_rank=None, max_sweeps=4, energy_tolerance=1e-6
):
    """Return ``(tensors, metadata)`` from observed k=3/4 counts only.

The default retained rank is min(bond, 2**(k-1)), a fixed heuristic rather than
an estimated support rank. DMRG minimizes the count-derived spectral penalty,
not the original likelihood; its actual sweeps and energies are reported. The
seed fixes the initial product state, not an entire platform's eigensolver.
    """
    bond = _positive_integer(bond, "bond")
    max_sweeps = _positive_integer(max_sweeps, "max_sweeps")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (
        isinstance(energy_tolerance, bool) or not np.isscalar(energy_tolerance)
        or not np.isfinite(energy_tolerance) or energy_tolerance <= 0
    ):
        raise ValueError("energy_tolerance must be finite and positive")
    started = time.monotonic()
    observed, width = _checked_counts(counts)
    rdms, tomography = reconstruct_local_rdms(observed)
    retained_rank = min(bond, 2 ** (width - 1)) if retained_rank is None else retained_rank
    penalties, spectral = _spectral_penalties(rdms, retained_rank)
    # Validate all pure inputs before importing the optional tensor-network dependency.
    import quimb.tensor as qtn

    mpo, mpo_bond = _sum_local_mpo(penalties, width)
    construction_seconds = time.monotonic() - started
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(tomography["qubits"], 2)) + 1j * rng.normal(
        size=(tomography["qubits"], 2)
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    initial = qtn.MPS_product_state(vectors)
    # quimb DMRG aligns its ket to the MPO upper port. Our operator TT uses
    # conventional (matrix-output, matrix-input) axes, so transpose the ports at
    # this interface. A complex product fixture catches the conjugation error
    # that real-only examples would miss.
    dmrg_mpo = mpo.partial_transpose(range(tomography["qubits"]))
    solver = qtn.DMRG2(dmrg_mpo, bond_dims=[bond], cutoffs=1e-12, p0=initial)
    converged = solver.solve(
        tol=float(energy_tolerance), max_sweeps=max_sweeps, verbosity=0
    )
    state = solver.state
    state.normalize()
    tensors = []
    for site in range(state.L):
        indices = ([state.bond(site - 1, site)] if site else []) + [state.site_ind(site)]
        indices += [state.bond(site, site + 1)] if site < state.L - 1 else []
        left = state.bond_size(site - 1, site) if site else 1
        right = state.bond_size(site, site + 1) if site < state.L - 1 else 1
        tensor = np.asarray(state[site].transpose(*indices).data).reshape(left, 2, right)
        if not np.isfinite(tensor).all():
            raise ValueError("Spectral initializer produced a non-finite tensor")
        tensors.append(tensor.copy())
    energies = [float(np.real(value)) for value in solver.energies]
    if not energies or not np.isfinite(energies).all():
        raise ValueError("Spectral initializer produced no finite DMRG endpoint")
    checksum = hashlib.sha256()
    checksum.update(str((observed.shape, observed.dtype.str)).encode())
    checksum.update(observed.tobytes())
    return tensors, {
        "method": "data-derived local-tomography spectral-truncation MPO/DMRG initialization",
        "scope": "Cramer-inspired heuristic; not MPS-SVT, a true-parent proof, or a fidelity certificate",
        "counts_sha256": checksum.hexdigest(),
        "bond_limit": bond, "seed": int(seed), "tomography": tomography, "spectral": spectral,
        "mpo_bond_max": mpo_bond, "max_sweeps": max_sweeps,
        "actual_sweeps": len(energies), "dmrg_energies": energies,
        "dmrg_energy_tolerance_met": bool(converged),
        "dmrg_tolerance_scope": "Energy-change stopping only; neither a gap nor an optimum certificate",
        "construction_wall_seconds": construction_seconds,
        "wall_seconds": time.monotonic() - started,
        "additional_measurement_shots": 0, "referee_calls": 0,
        "physical_hamiltonian_supplied": False,
        "input_scope": "Observed count table only; deterministic options and seed",
        "initialization": "Seeded random product used only as the data-penalty eigensolver start",
        "tensor_shapes": [list(t.shape) for t in tensors],
        "metadata_json_serializable": True,
    }

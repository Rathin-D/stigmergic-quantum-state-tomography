"""Trusted, seeded preparation families for held-out tomography studies.

These functions belong to the lab/referee, never to a learner or selection policy.
The finite-DMRG MPS itself defines Nature; no exact-ground-state claim is made.
"""

import time

import numpy as np

from .physics import MPS, PAULI

KINDS = ("ising_changed", "disordered", "complex_rotation", "complex_mps", "shallow_complex")


def _quimb_arrays(state):
    arrays = []
    for site in range(state.L):
        indices = ([state.bond(site - 1, site)] if site else []) + [state.site_ind(site)]
        indices += [state.bond(site, site + 1)] if site < state.L - 1 else []
        left = state.bond_size(site - 1, site) if site else 1
        right = state.bond_size(site, site + 1) if site < state.L - 1 else 1
        arrays.append(np.asarray(state[site].transpose(*indices).data).reshape(left, 2, right))
    return arrays


def random_mps(n, bond, seed):
    """Seeded normalized complex MPS with capped bonds and no dense N-qubit array."""
    rng = np.random.default_rng(seed)
    tensors, left = [], 1
    for site in range(n - 1):
        right = min(bond, 2 * left, 2 ** min(n - site - 1, 20))
        matrix = rng.normal(size=(2 * left, right)) + 1j * rng.normal(size=(2 * left, right))
        q, _ = np.linalg.qr(matrix)
        tensors.append(q.reshape(left, 2, right))
        left = right
    last = rng.normal(size=(left, 2, 1)) + 1j * rng.normal(size=(left, 2, 1))
    tensors.append(last / np.linalg.norm(last))
    return MPS(tensors)


def rotate_local(state, seed):
    """Complex local unitaries preserve bond capacity and global normalization."""
    rng = np.random.default_rng(seed)
    result, angles = [], []
    for tensor in state.tensors:
        z, y = rng.uniform(-0.75, 0.75, size=2)
        rz = np.cos(z / 2) * PAULI["I"] - 1j * np.sin(z / 2) * PAULI["Z"]
        ry = np.cos(y / 2) * PAULI["I"] - 1j * np.sin(y / 2) * PAULI["Y"]
        result.append(np.einsum("st,atr->asr", rz @ ry, tensor))
        angles.append([float(z), float(y)])
    return MPS(result), angles


def make_transfer_target(kind, n, seed):
    """Return a private reference MPS and honest preparation metadata.

    The study uses independent seeds for Nature, measurement roles and initialization.
    Metadata contains true parameters and therefore stays in the trusted directory.
    """
    if kind not in KINDS or isinstance(n, bool) or not isinstance(n, int) or n < 4:
        raise ValueError("Unknown preparation kind or invalid chain length")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    started = time.perf_counter()
    info = {"kind": kind, "qubits": n, "preparation_seed": seed, "label": "SIMULATED"}
    if kind == "shallow_complex":
        rng = np.random.default_rng(seed)
        tensors = []
        for _ in range(n // 2):
            angle, phase = rng.uniform(0.2, 0.65), rng.uniform(-np.pi, np.pi)
            vector = np.array([np.cos(angle), 0, 0, np.exp(1j * phase) * np.sin(angle)])
            tensors.extend(MPS.from_dense(vector).tensors)
        if n % 2:
            tensors.append(np.array([1, 0], dtype=complex).reshape(1, 2, 1))
        state, info["local_rotation_angles"] = rotate_local(MPS(tensors), seed + 100003)
        info.update(
            reference_definition="disjoint entangled pairs and local complex rotations", bond_cap=2
        )
    elif kind == "complex_mps":
        state = random_mps(n, 4, seed)
        info.update(reference_definition="seeded normalized complex bond-four MPS", bond_cap=4)
    else:
        import quimb.tensor as qtn

        rng = np.random.default_rng(seed)
        builder = qtn.SpinHam1D(S=0.5, cyclic=False)
        fields = np.full(n, 1.35)
        coupling = np.ones(n - 1)
        longitudinal = np.zeros(n)
        if kind == "disordered":
            coupling = rng.uniform(0.8, 1.1, n - 1)
            fields = rng.uniform(1.3, 1.65, n)
            longitudinal = rng.uniform(-0.2, 0.2, n)
        for site in range(n - 1):
            builder[site, site + 1] += -4 * float(coupling[site]), "Z", "Z"
        for site in range(n):
            builder[site] += -2 * float(fields[site]), "X"
            if longitudinal[site] != 0:
                builder[site] += -2 * float(longitudinal[site]), "Z"
        solver = qtn.DMRG2(
            builder.build_mpo(n),
            bond_dims=[4, 8],
            cutoffs=1e-10,
            p0=qtn.MPS_computational_state("0" * n),
        )
        converged = solver.solve(tol=1e-8, max_sweeps=4, verbosity=0)
        solver.state.normalize()
        state = MPS(_quimb_arrays(solver.state))
        info.update(
            reference_definition="bounded DMRG MPS, not asserted exact ground state",
            fields=fields.tolist(),
            coupling=coupling.tolist(),
            longitudinal=longitudinal.tolist(),
            bond_cap=8,
            max_sweeps=4,
            actual_sweeps=len(solver.energies),
            energy_change_tolerance_met=bool(converged),
            energies=[float(np.real(energy)) for energy in solver.energies],
        )
        if kind == "complex_rotation":
            state, info["local_rotation_angles"] = rotate_local(state, seed + 100003)
    info["actual_max_bond"] = max(max(t.shape[0], t.shape[2]) for t in state.tensors)
    info["preparation_wall_seconds"] = time.perf_counter() - started
    return state, info

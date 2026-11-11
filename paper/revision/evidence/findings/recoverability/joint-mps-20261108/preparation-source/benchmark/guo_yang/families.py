"""Hidden states for step 4 (trusted lab side; fitters never import this module's outputs directly).

Families, open chains of N qubits, all returned as lists of (left, 2, right) arrays, normalized:
  ising     ground state of  -sum Z Z + g sum X                       (g = 1 critical; g > 1 less entangled)
  xxz       ground state of   sum (X X + Y Y + Delta Z Z)               (Delta = 1 Heisenberg, < 1 XY-like)
  rfising   ground state of  -sum Z Z + sum h_i X_i,  h_i uniform in [m - w, m + w]   (random fields; m = 1.5
            keeps it on the less-entangled side: centred at 1 the chain is nearly ordered, a cat-like state that
            local data cannot tell from its opposite-sign partner)
  quench    exp(-i H t) |0...0>  with H = -sum Z Z + g sum X              (entanglement grows with t)
Random complex MPS live in comm_test.random_target.

properties(): middle-cut entanglement entropy, target bond sizes, and a correlation length from the decay of
the largest connected two-point function (scoring only).
"""

import numpy as np

PAULI = {"X": np.array([[0, 1], [1, 0]], dtype=complex), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.array([[1, 0], [0, -1]], dtype=complex)}


def _arrays(state, n):
    arrays = []
    for i in range(n):
        idx = ([state.bond(i - 1, i)] if i else []) + [state.site_ind(i)]
        idx += [state.bond(i, i + 1)] if i < n - 1 else []
        left = state.bond_size(i - 1, i) if i else 1
        right = state.bond_size(i, i + 1) if i < n - 1 else 1
        arrays.append(np.asarray(state[i].transpose(*idx).data).reshape(left, 2, right))
    return arrays


def _ground(builder, n, d0, p0):
    import quimb.tensor as qtn

    dmrg = qtn.DMRG2(builder.build_mpo(n), bond_dims=[4, 8, d0], cutoffs=1e-12,
                     p0=qtn.MPS_computational_state(p0))
    converged = dmrg.solve(tol=1e-10, max_sweeps=40, verbosity=0)
    state = dmrg.state
    state.normalize()
    return _arrays(state, n), {"energy": float(np.real(dmrg.energy)), "converged": bool(converged)}


def ising(n, g, d0=32):
    import quimb.tensor as qtn

    b = qtn.SpinHam1D(S=0.5, cyclic=False)          # spin-1/2 operators: S = sigma / 2
    b += -4.0, "Z", "Z"
    b += 2.0 * g, "X"
    return _ground(b, n, d0, "0" * n)


def xxz(n, delta, d0=32):
    import quimb.tensor as qtn

    b = qtn.SpinHam1D(S=0.5, cyclic=False)
    b += 4.0, "X", "X"
    b += 4.0, "Y", "Y"
    b += 4.0 * delta, "Z", "Z"
    return _ground(b, n, d0, "01" * (n // 2) + "0" * (n % 2))


def rfising(n, width, seed, mean=1.5, d0=32):
    import quimb.tensor as qtn

    h = np.random.default_rng([seed, 5150]).uniform(mean - width, mean + width, n)
    b = qtn.SpinHam1D(S=0.5, cyclic=False)
    b += -4.0, "Z", "Z"
    for i, hi in enumerate(h):
        b[i] += 2.0 * hi, "X"
    arrays, info = _ground(b, n, d0, "0" * n)
    return arrays, {**info, "fields": [float(x) for x in h]}


def quench(n, t, g=1.0, max_bond=64, hz=0.0):
    """exp(-iHt)|0...0> with H = -sum Z Z + g sum X + hz sum Z (Pauli units). hz = 0: integrable (free fermions);
    hz != 0: chaotic (e.g. g = 1.05, hz = 0.5)."""
    import quimb.tensor as qtn

    b = qtn.SpinHam1D(S=0.5, cyclic=False)
    b += -4.0, "Z", "Z"
    b += 2.0 * g, "X"
    if hz:
        b += 2.0 * hz, "Z"
    tebd = qtn.TEBD(qtn.MPS_computational_state("0" * n), b.build_local_ham(n), dt=0.01,
                    split_opts={"cutoff": 1e-10, "max_bond": max_bond})
    tebd.update_to(t, order=4, progbar=False)
    state = tebd.pt
    norm_before = float(abs(state.H @ state))
    state.normalize()
    return _arrays(state, n), {"norm_before_renormalising": norm_before, "dt": 0.01, "max_bond_cap": max_bond,
                               "g": g, "hz": hz, "max_bond_used": int(max(state.bond_sizes() or [1]))}


def make(kind, n, a):
    if kind == "ising":
        return ising(n, a.g)
    if kind == "xxz":
        return xxz(n, a.anisotropy)
    if kind == "rfising":
        return rfising(n, a.disorder, a.target_seed, a.field_mean)
    if kind == "quench":
        return quench(n, a.time, g=getattr(a, "g", 1.0), hz=getattr(a, "hz", 0.0),
                      max_bond=getattr(a, "quench_max_bond", 64))
    raise SystemExit(f"Unknown target family: {kind}")


# ---------------------------------------------------------------- target properties (scoring only)

def _left_envs(T):
    envs = [np.ones((1, 1), dtype=complex)]
    for t in T:
        envs.append(np.einsum("ab,asc,bsd->cd", envs[-1], t, t.conj()))
    return envs


def _right_envs(T):
    envs = [np.ones((1, 1), dtype=complex)]
    for t in reversed(T):
        envs.append(np.einsum("asc,bsd,cd->ab", t, t.conj(), envs[-1]))
    return envs[::-1]


def _expect(T, L, R, ops):
    """<prod_i ops[i]> for a dict {site: 2x2 operator}, sites in increasing order."""
    sites = sorted(ops)
    env = L[sites[0]]
    for i in range(sites[0], sites[-1] + 1):
        op = ops.get(i, np.eye(2))
        env = np.einsum("ab,asc,ts,btd->cd", env, T[i], op, T[i].conj())     # ket -> op ket (was op^T before 2026-11-02)
    return complex(np.einsum("ab,ab->", env, R[sites[-1] + 1]))


def properties(tensors, schmidt_weights):
    """Entropy at the middle cut, bond sizes, and a correlation length: the slope of log of the largest connected
    two-point function C(r) = max over P, Q in {X, Y, Z} of |<P_i Q_i+r> - <P_i><Q_i+r>| for r = 1..8,
    from site i = n // 4."""
    T = [np.asarray(t, dtype=complex) for t in tensors]
    n = len(T)
    L, R = _left_envs(T), _right_envs(T)
    norm = _expect(T, L, R, {0: np.eye(2)}).real
    i0 = n // 4
    one = {P: _expect(T, L, R, {j: PAULI[P]}) / norm for P in "XYZ" for j in [i0]}
    cs = []
    rmax = min(8, n - 1 - i0)
    for r in range(1, rmax + 1):
        j = i0 + r
        oj = {Q: _expect(T, L, R, {j: PAULI[Q]}) / norm for Q in "XYZ"}
        cs.append(max(abs(_expect(T, L, R, {i0: PAULI[P], j: PAULI[Q]}) / norm - one[P] * oj[Q])
                      for P in "XYZ" for Q in "XYZ"))
    cs = np.array(cs)
    ok = cs > 1e-12
    xi = None
    xi_status = "insufficient_resolved_correlations"
    if ok.sum() >= 3:
        slope = np.polyfit(np.arange(1, rmax + 1)[ok], np.log(cs[ok]), 1)[0]
        xi = float(-1 / slope) if slope < 0 else None
        xi_status = "estimated_decay" if slope < 0 else "no_decaying_exponential_fit"
    p = np.asarray(schmidt_weights)
    p = p[p > 1e-16]
    return {"entropy_mid": float(-(p * np.log2(p)).sum()), "max_bond": max(t.shape[2] for t in T[:-1]),
            "corr_length": xi, "corr_length_status": xi_status, "corr_1_to_8": [float(c) for c in cs]}

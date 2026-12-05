"""Correctness checks for mixed_fit.py (run: python benchmark/guo_yang/test_mixed_fit.py --hans .).

1. Exact quantities (window density matrices, Born tables, <psi|rho|psi>, purity, correlators) against dense
   linear algebra on a random 6-site mixed chain (partner size 2).
2. Partner size 1 reproduces the pure-state code: loss and gradient against Hans's WindowLikelihood, a full central
   fit against Hans's fit_global, and correlators against hardware_joshi.model_correlators.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402


def random_chain(n, bond, kappa, seed):
    rng = np.random.default_rng(seed)
    dims = [1] + [min(bond, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
    shape = (lambda i: (dims[i], 2, kappa, dims[i + 1])) if kappa else (lambda i: (dims[i], 2, dims[i + 1]))
    return [rng.normal(size=shape(i)) + 1j * rng.normal(size=shape(i)) for i in range(n)]


def dense_rho(T):
    import mixed_fit as M

    T = M.as4(T)
    psi = T[0][0]                                            # (s, k, r)
    for A in T[1:]:
        psi = np.tensordot(psi, A, (psi.ndim - 1, 0))
    psi = psi[..., 0]                                        # (s1, k1, s2, k2, ...)
    n = len(T)
    psi = psi.transpose([2 * i for i in range(n)] + [2 * i + 1 for i in range(n)]).reshape(2**n, -1)
    rho = psi @ psi.conj().T
    return rho / np.trace(rho)


def check(name, a, b, tol):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    print(f"  {'OK  ' if err < tol else 'FAIL'} {name}: max difference {err:.2e}")
    return err < tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        import hardware_joshi as HJ
        import mixed_fit as M

        from quantum_swarms.physics import PAULI, probabilities

        ok = True
        print("1. Exact quantities against dense linear algebra (6 sites, bond 3, partner 2)")
        n = 6
        T = random_chain(n, 3, 2, 1)
        rho = dense_rho(T)
        for k in (2, 3):
            dense = []
            for w in range(n - k + 1):
                r = rho.reshape([2] * (2 * n))
                keep = list(range(w, w + k))
                rest = [i for i in range(n) if i not in keep]
                r = r.transpose(keep + rest + [n + i for i in keep] + [n + i for i in rest]).reshape(2**k, 2**(n - k), 2**k, 2**(n - k))
                dense.append(np.einsum("ajbj->ab", r))
            ok &= check(f"{k}-site density matrices", M.window_rdms(T, k), np.array(dense), 1e-12)
            ok &= check(f"{k}-site Born tables", M.tables(T, k),
                        np.array([[probabilities(d, s) for s in M.settings(k)] for d in dense]), 1e-12)
        psi = random_chain(n, 4, None, 2)
        vec = psi[0][0]
        for B in psi[1:]:
            vec = np.tensordot(vec, B, (vec.ndim - 1, 0))
        vec = vec.reshape(-1)
        vec = vec / np.linalg.norm(vec)
        ok &= check("<psi|rho|psi>", M.fidelity_with_pure(T, psi), np.real(vec.conj() @ rho @ vec), 1e-12)
        ok &= check("purity tr rho^2", M.purity(T), np.real(np.trace(rho @ rho)), 1e-12)
        T2 = random_chain(n, 2, 3, 5)
        ok &= check("tr rho1 rho2 (different chains)", M.overlap(T, T2), np.real(np.trace(rho @ dense_rho(T2))), 1e-12)
        pairs = {(r, P, Q): [(i, 0.0) for i in range(n - r)] for r in (1, 2, 4) for P in range(3) for Q in range(3)}
        mc = M.correlators(T, pairs)
        ops = [PAULI[x] for x in "XYZ"]

        def expect(opdict):
            full = np.array([[1.0 + 0j]])
            for i in range(n):
                full = np.kron(full, opdict.get(i, np.eye(2)))
            return np.real(np.trace(rho @ full))

        dense_c = {key: [(i, expect({i: ops[key[1]], i + key[0]: ops[key[2]]}) - expect({i: ops[key[1]]})
                          * expect({i + key[0]: ops[key[2]]})) for i, _ in vals] for key, vals in pairs.items()}
        ok &= check("connected correlators", [v for key in pairs for _, v in mc[key]],
                    [v for key in pairs for _, v in dense_c[key]], 1e-12)
        pure = M.as4(psi)
        ok &= check("purity of a pure chain is 1", M.purity(pure), 1.0, 1e-12)

        print("2. Partner size 1 reproduces the pure-state code")
        from quantum_swarms.window_fit import WindowLikelihood, fit_global, make_local_packet

        n, k = 10, 3
        truth = random_chain(n, 3, None, 3)
        from quantum_swarms.physics import MPS
        probs = G.exact_tables(MPS([t.copy() for t in truth]), k)[0]
        counts = np.round(probs * 1000)
        start = random_chain(n, 4, None, 4)
        packet = make_local_packet(start, counts, 0, n - 1)
        hans = WindowLikelihood(packet)
        v_h, g_h = hans.value_and_grad(hans.initial_vector)
        import jax.numpy as jnp
        op = M._kernel(tuple(t.shape for t in M.as4(start)), 0, n, tuple(range(n - k + 1)), k)
        flat = M._pack(M.as4(start))
        v_m, g_m = op(flat, tuple(jnp.asarray(t) for t in M.as4(start)), jnp.asarray(counts),
                      jnp.ones((1, 1), complex), jnp.ones((1, 1), complex))
        ok &= check("loss at the start", v_m, v_h, 1e-12)
        ok &= check("gradient at the start", np.asarray(g_m), g_h, 1e-10)
        chain_h, info_h = fit_global([t.copy() for t in start], counts, maxiter=300, maxfun=360)
        chain_m, info_m = M.fit_global_mixed(start, counts, maxiter=300, maxfun=360)
        ok &= check("central fit: final loss", info_m["loss"], info_h["final_training_nll"], 1e-9)
        ok &= check("central fit: final tensors", np.concatenate([t.ravel() for t in chain_m]),
                    np.concatenate([np.asarray(t).ravel() for t in chain_h]), 1e-6)
        pairs = {(r, P, Q): [(i, 0.0) for i in range(n - r)] for r in (1, 3) for P in range(3) for Q in range(3)}
        a1, b1 = M.correlators(truth, pairs), HJ.model_correlators(truth, pairs)
        ok &= check("correlators vs hardware_joshi", [v for key in pairs for _, v in a1[key]],
                    [v for key in pairs for _, v in b1[key]], 1e-12)
        ok &= check("held-out loss vs pure code", M.nll(truth, counts), HJ.nll(probs, counts), 1e-12)
        print("ALL OK" if ok else "SOME CHECKS FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

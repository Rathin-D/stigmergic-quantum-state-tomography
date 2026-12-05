"""Correctness checks for ring_fit.py (python benchmark/guo_yang/test_ring_fit.py --hans .):
dense-matrix checks of window density matrices, expectation values, correlators and <psi|rho|psi> on a random
6-site ring with partner size 2; the JAX loss (central and stitcher form) against the numpy loss."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402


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
        import ring_fit as R

        from quantum_swarms.physics import PAULI, probabilities

        rng = np.random.default_rng(3)
        n, D, kap = 6, 3, 2
        T = [rng.normal(size=(D, 2, kap, D)) + 1j * rng.normal(size=(D, 2, kap, D)) for _ in range(n)]
        rho = R.dense(T)
        ok = True
        for k in (2, 3):
            dense = []
            for w in range(n):
                keep = [(w + i) % n for i in range(k)]
                rest = [i for i in range(n) if i not in keep]
                r = rho.reshape([2] * (2 * n)).transpose(keep + rest + [n + i for i in keep] + [n + i for i in rest])
                dense.append(np.einsum("ajbj->ab", r.reshape(2**k, 2**(n - k), 2**k, 2**(n - k))))
            ok &= check(f"{k}-site ring window density matrices", R.window_rdms(T, k), np.array(dense), 1e-12)
            ok &= check(f"{k}-site Born tables", R.tables(T, k),
                        np.array([[probabilities(d, s) for s in R.settings(k)] for d in dense]), 1e-12)
        ops = [PAULI[x] for x in "XYZ"]

        def full(opdict):
            m = np.array([[1.0 + 0j]])
            for i in range(n):
                m = np.kron(m, opdict.get(i, np.eye(2)))
            return np.real(np.trace(rho @ m))

        ok &= check("expect <Z_0 X_3 Y_5>", R.expect(T, {0: ops[2], 3: ops[0], 5: ops[1]}), full({0: ops[2], 3: ops[0], 5: ops[1]}), 1e-12)
        pairs = {(r, P, Q): [(i, 0.0) for i in range(n - r)] for r in (1, 2, 4) for P in range(3) for Q in range(3)}
        mc = R.correlators(T, pairs)
        dc = {key: [full({i: ops[key[1]], i + key[0]: ops[key[2]]}) - full({i: ops[key[1]]}) * full({i + key[0]: ops[key[2]]})
                    for i, _ in vals] for key, vals in pairs.items()}
        ok &= check("connected correlators", [v for key in pairs for _, v in mc[key]], [v for key in pairs for v in dc[key]], 1e-12)
        psi = [rng.normal(size=(2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2)) for _ in range(n)]
        vec = R.dense([p[:, :, None, :] for p in psi])                      # |psi><psi| normalized
        ok &= check("<psi|rho|psi>", R.fidelity_with_pure(T, psi), np.real(np.trace(vec @ rho)), 1e-12)

        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        k = 3
        counts = R.tables(T, k) * 1000 + rng.random((n, 27, 8))
        op = R._kernel(T[0].shape, n, 0, n, tuple(range(n - k + 1)), tuple(range(n - k + 1, n)), k)
        v, _ = op(R._pack(T), tuple(jnp.asarray(t) for t in T), jnp.asarray(counts), jnp.eye(D * D, dtype=complex))
        ok &= check("JAX central loss vs numpy", float(v), R.nll(T, counts), 1e-10)
        # stitcher form: halo = sites 4, 5, 0, 1 (crosses the seam), message = product over sites 2, 3
        halo, comp = [4, 5, 0, 1], [2, 3]
        M, _ = R._chain_product([R.transfer(T[c]) for c in comp])
        seg = [T[i] for i in halo]
        windows = [0, 1]                                                    # windows starting at sites 4 and 5
        op2 = R._kernel(T[0].shape, len(seg), 1, 3, tuple(windows), (), k)
        sub = counts[[4, 5]]
        v2, _ = op2(R._pack(seg[1:3]), tuple(jnp.asarray(t) for t in seg), jnp.asarray(sub), jnp.asarray(M / np.max(np.abs(M))))
        p = R.tables(T, k)[[4, 5]]
        ok &= check("JAX stitcher loss (halo across the seam) vs numpy", float(v2),
                    float(-(sub * np.log(p)).sum() / sub.sum()), 1e-10)
        print("ALL OK" if ok else "SOME CHECKS FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

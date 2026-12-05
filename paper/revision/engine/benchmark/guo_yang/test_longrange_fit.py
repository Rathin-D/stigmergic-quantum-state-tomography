"""Checks for longrange_fit against dense linear algebra (small random mixed chain).

Usage: python benchmark/guo_yang/test_longrange_fit.py --hans .     (ends with ALL OK)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402


def dense_rho(T):
    """Full density matrix of a mixed chain (left_dim, 2, kappa, r), partners traced out."""
    psi = np.ones((1, 1))                                         # (physical+partner multi-index, right bond)
    for A in T:
        left_dim, d, k, r = A.shape
        psi = np.einsum("Pa,askc->Pskc", psi, A).reshape(-1, r)
    psi = psi[:, 0]
    n, k = len(T), T[0].shape[2]
    psi = psi.reshape([2, k] * n)
    phys = list(range(0, 2 * n, 2))
    part = list(range(1, 2 * n, 2))
    psi = psi.transpose(phys + part).reshape(2 ** n, k ** n)
    rho = psi @ psi.conj().T
    return rho / np.trace(rho)


def reduced(rho, n, keep):
    r = rho.reshape([2] * (2 * n))
    for q in sorted(set(range(n)) - set(keep), reverse=True):
        r = np.trace(r, axis1=q, axis2=q + r.ndim // 2)
    m = len(keep)
    return r.reshape(2 ** m, 2 ** m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    a = ap.parse_args()
    G.use_hans(a.hans)
    import longrange_fit as LR
    import mixed_fit as M

    rng = np.random.default_rng(7)
    n, D, k = 7, 3, 2
    dims = [1] + [min(D, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
    T = [rng.normal(size=(dims[i], 2, k, dims[i + 1])) + 1j * rng.normal(size=(dims[i], 2, k, dims[i + 1]))
         for i in range(n)]
    rho = dense_rho(T)
    pairs = [(0, 2), (0, 6), (1, 4), (2, 5), (3, 6), (1, 2)]
    ok = True

    def check(name, x, y, tol=1e-10):
        nonlocal ok
        d = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        good = d < tol
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {name}: max difference {d:.2e}")

    ref = np.array([reduced(rho, n, [i, j]) for i, j in pairs])
    check("pair density matrices (numpy) vs dense", LR.pair_rdms(T, pairs), ref)
    U = M._rotations(2)
    ref_p = np.real(np.einsum("bij,wjk,bik->wbi", U, ref, U.conj()))
    check("pair Born tables (numpy) vs dense", LR.pair_tables(T, pairs), ref_p)
    win = M.tables(T, 3) * 100.0
    pc = ref_p * 50.0
    v, pw, pp = LR.kernel_loss(T, win, pairs, pc, pair_weight=1.0)
    check("pair Born tables (JAX kernel) vs dense", pp, ref_p, 1e-9)
    check("window Born tables (JAX kernel) vs mixed_fit", pw, M.tables(T, 3), 1e-9)
    expect = (-(win * np.log(M.tables(T, 3))).sum() - (pc * np.log(ref_p)).sum()) / (win.sum() + pc.sum())
    check("loss (windows + pairs) vs direct formula", v, expect, 1e-9)
    v0, _, _ = LR.kernel_loss(T, win, [], np.zeros((0, 9, 4)))
    check("loss with no pairs = mixed_fit window loss", v0, M.nll(T, win), 1e-9)
    import jax.numpy as jnp
    shapes = tuple(t.shape for t in T)
    op, _ = LR._kernel(shapes, 3, int(win.shape[0]), tuple(pairs))
    x = M._pack(T)
    args = (jnp.asarray(win), jnp.asarray(pc), 1.0)
    v1, g = op(jnp.asarray(x), *args)
    g = np.asarray(g)
    finite = bool(np.all(np.isfinite(g)))
    ok &= finite
    print(f"  {'OK  ' if finite else 'FAIL'} gradient is finite")
    d = rng.normal(size=x.shape)
    eps = 1e-6
    fd = (float(op(jnp.asarray(x + eps * d), *args)[0]) - float(op(jnp.asarray(x - eps * d), *args)[0])) / (2 * eps)
    check("gradient vs finite difference (one random direction)", float(g @ d), fd, 1e-6)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

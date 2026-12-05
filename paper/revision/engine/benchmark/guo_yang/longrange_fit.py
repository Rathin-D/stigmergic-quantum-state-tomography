"""Long-range scouts: fit a (mixed) MPS to contiguous k-site windows PLUS pairs of distant sites.

A "pair scout" sees two sites i < j that are not neighbours: its data are the outcome counts of those two sites in
the 9 Pauli settings (XX, XY, ..., ZZ). The model's two-site density matrix of (i, j) is obtained by carrying the
open site i through the identity transfer of every site in between. All pairs are computed in one sweep along the
chain: the sweep carries, for every start site i, the 2x2 block of i (ket index, bra index) times the environment
so far; at each site j it closes every open block against site j and the right environment (giving rho_ij), then
moves every block one site further.

Conventions as in mixed_fit / window_fit: tensors (left, physical, partner, right); counts (pairs, 9, 4) with the
first site most significant in the setting index (XX, XY, XZ, YX, ...) and in the outcome index; bit 0 = eigenvalue
+1. Partner size 1 is the pure-state model.

Functions:
  pair_counts(axes, bits, pairs)      counts (P, 9, 4) from raw settings and shots (pooled over settings)
  pair_rdms(T, pairs)                 numpy, exact two-site density matrices of (i, j) (for tests and scoring)
  pair_tables(T, pairs)               numpy, Born tables (P, 9, 4)
  fit_central(T, win_counts, pairs, pair_counts, pair_weight, maxiter)   L-BFGS on windows + pairs
"""
import time
from functools import lru_cache
from numbers import Integral

import mixed_fit as M
import numpy as np


def checked_pairs(pairs, n):
    """Require unique, ordered physical site pairs; never truncate float indices."""
    out = []
    for pair in pairs:
        if (len(pair) != 2 or any(isinstance(i, bool) or not isinstance(i, Integral) for i in pair)
                or not 0 <= pair[0] < pair[1] < n):
            raise ValueError("Pairs must be integer site indices with 0 <= i < j < n")
        out.append(tuple(int(i) for i in pair))
    if len(set(out)) != len(out):
        raise ValueError("Duplicate pair observations need explicit pooling before fitting")
    return tuple(out)


def _observations(T, win_counts, pairs, pc, pair_weight):
    windows, k = M.checked_counts(win_counts, len(T))
    pairs = checked_pairs(pairs, len(T))
    raw = np.asarray(pc)
    if (raw.dtype.kind not in "iuf" or raw.shape != (len(pairs), 9, 4)
            or not np.isfinite(raw).all() or np.any(raw < 0)
            or (len(pairs) and np.any(raw.sum(axis=(1, 2)) <= 0))):
        raise ValueError("Pair counts must be finite nonnegative (pairs,9,4) tables with positive weight")
    if not np.isfinite(pair_weight) or pair_weight < 0:
        raise ValueError("Pair weight must be finite and nonnegative")
    return windows, k, pairs, np.array(raw, dtype=float, copy=True)


def pair_counts(axes, bits, pairs):
    """axes (settings, n) in 0 = X, 1 = Y, 2 = Z; bits (settings, shots, n), 0 = +1 along the axis."""
    nset, ns, _ = bits.shape
    out = np.zeros((len(pairs), 9, 4), dtype=np.int64)
    for p, (i, j) in enumerate(pairs):
        sett = axes[:, i] * 3 + axes[:, j]
        res = bits[:, :, i] * 2 + bits[:, :, j]
        np.add.at(out[p], (np.repeat(sett, ns), res.ravel()), 1)
    return out


def pair_rdms(T, pairs):
    T = M.as4(T)
    pairs = checked_pairs(pairs, len(T))
    L, R = M.left_envs(T), M.right_envs(T)
    out = []
    for i, j in pairs:
        blk = np.einsum("ab,askc,btkd->stcd", L[i], T[i], T[i].conj(), optimize=True)
        for m in range(i + 1, j):
            blk = np.einsum("stab,aukc,bukd->stcd", blk, T[m], T[m].conj(), optimize=True)
            blk = blk / np.trace(np.einsum("ssab->ab", blk)).real
        rho = np.einsum("stab,aukc,bvkd,cd->sutv", blk, T[j], T[j].conj(), R[j + 1], optimize=True).reshape(4, 4)
        out.append(rho / np.trace(rho))
    return np.array(out)


def pair_tables(T, pairs):
    rho = pair_rdms(T, pairs)
    U = M._rotations(2)
    p = np.clip(np.real(np.einsum("bij,wjk,bik->wbi", U, rho, U.conj())), 0, None)
    return p / p.sum(2, keepdims=True)


def pair_tables_fast(T, pairs):
    """Same as pair_tables, computed with the JAX sweep (all pairs in one pass)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    T = M.as4(T)
    pairs = checked_pairs(pairs, len(T))
    shapes = tuple(t.shape for t in T)
    _, probs = _kernel(shapes, 2, len(T) - 1, tuple((int(i), int(j)) for i, j in pairs))
    _, pp = probs(jnp.asarray(M._pack(T)))
    p = np.clip(np.asarray(pp), 0, None)
    return p / p.sum(2, keepdims=True)


def nll_pairs(T, pairs, counts):
    p = pair_tables_fast(T, pairs)
    return float(-(counts * np.log(np.clip(p, 1e-12, None))).sum() / counts.sum())


@lru_cache(maxsize=16)
def _kernel(shapes, k, n_windows, pairs):
    import jax
    import jax.numpy as jnp

    n = len(shapes)
    bond = max(max(s[0], s[3]) for s in shapes)
    rot_k = jnp.asarray(M._rotations(k))
    rot_2 = jnp.asarray(M._rotations(2))
    windows = jnp.arange(n_windows)
    pi = jnp.asarray([p[0] for p in pairs], dtype=jnp.int32)
    pj = jnp.asarray([p[1] for p in pairs], dtype=jnp.int32)

    def arrays_of(flat):
        arrays = M._unpack(flat, shapes)
        return jnp.stack([jnp.pad(t, ((0, bond - t.shape[0]), (0, 0), (0, 0), (0, bond - t.shape[3])))
                          for t in arrays])

    def envs(arrays):
        one = jnp.zeros((bond, bond), dtype=arrays.dtype).at[0, 0].set(1.0)

        def forward(env, A):
            env = jnp.einsum("ab,askc,bskd->cd", env, A, A.conj())
            env = env / jnp.trace(env)
            return env, env

        def backward(env, A):
            env = jnp.einsum("askc,bskd,cd->ab", A, A.conj(), env)
            env = env / jnp.trace(env)
            return env, env

        _, left = jax.lax.scan(forward, one, arrays)
        _, right = jax.lax.scan(backward, one, arrays[::-1])
        return jnp.concatenate((one[None], left)), jnp.concatenate((right[::-1], one[None]))

    def window_probs(arrays, left, right):
        def patch(w):
            block = left[w][:, :, None, None]
            for offset in range(k):
                A = arrays[w + offset]
                block = jnp.einsum("cdPQ,cske,dtkf->efPsQt", block, A, A.conj())
                e, f, p, s, q, t = block.shape
                block = block.reshape(e, f, p * s, q * t)
            rho = jnp.einsum("efPQ,ef->PQ", block, right[w + k])
            return rho / jnp.trace(rho)

        rho = jax.vmap(patch)(windows)
        return jnp.real(jnp.einsum("bij,wjk,bik->wbi", rot_k, rho, rot_k.conj()))

    def all_pair_rdms(arrays, left, right):
        """rho[j, i] (4 x 4) for all i < j (entries with i >= j are meaningless)."""
        def step(carry, x):
            C, j = carry
            A, Rn, Lj = x
            # close every open block at site j
            rho = jnp.einsum("istab,aukc,bvkd,cd->isutv", C, A, A.conj(), Rn).reshape(n, 4, 4)
            # move every open block across site j (identity on site j)
            C = jnp.einsum("istab,aukc,bukd->istcd", C, A, A.conj())
            # open a block at site j
            new = jnp.einsum("ab,askc,btkd->stcd", Lj, A, A.conj())
            C = C.at[j].set(new)
            tr = jnp.einsum("issaa->i", C)                     # zero for blocks not yet opened
            scale = jnp.sqrt(jnp.real(tr * jnp.conj(tr)) + 1e-200)  # smooth at 0 (abs would give a nan gradient)
            C = C / scale[:, None, None, None, None]
            return (C, j + 1), rho

        C0 = jnp.zeros((n, 2, 2, bond, bond), dtype=arrays.dtype)
        _, rhos = jax.lax.scan(step, (C0, 0), (arrays, right[1:], left[:-1]))
        return rhos

    def pair_probs(arrays, left, right):
        rhos = all_pair_rdms(arrays, left, right)[pj, pi]
        rhos = rhos / jnp.trace(rhos, axis1=1, axis2=2)[:, None, None]
        return jnp.real(jnp.einsum("bij,wjk,bik->wbi", rot_2, rhos, rot_2.conj()))

    def loss(flat, win_counts, pc, pair_weight):
        arrays = arrays_of(flat)
        left, right = envs(arrays)
        pw = window_probs(arrays, left, right)
        lw = -jnp.sum(win_counts * jnp.log(jnp.clip(pw, 1e-12)))
        total = jnp.maximum(win_counts.sum(), 1.0)
        if len(pairs):
            pp = pair_probs(arrays, left, right)
            lw = lw - pair_weight * jnp.sum(pc * jnp.log(jnp.clip(pp, 1e-12)))
            total = total + pair_weight * pc.sum()
        return lw / total

    def probs(flat):
        arrays = arrays_of(flat)
        left, right = envs(arrays)
        return window_probs(arrays, left, right), (pair_probs(arrays, left, right) if len(pairs) else None)

    return jax.jit(jax.value_and_grad(loss)), jax.jit(probs)


def fit_central(T, win_counts, pairs, pc, pair_weight=1.0, maxiter=20000, log=None):
    """L-BFGS over all tensors on contiguous windows (win_counts, (n-k+1, 3^k, 2^k)) plus pair counts pc
    (P, 9, 4) for the list of pairs. Returns (tensors, info)."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    jax.config.update("jax_enable_x64", True)
    T = M.as4(T)
    shapes = tuple(t.shape for t in T)
    win_counts, k, pairs, pc = _observations(T, win_counts, pairs, pc, pair_weight)
    op, _ = _kernel(shapes, k, int(win_counts.shape[0]), pairs)
    wc = jnp.asarray(np.asarray(win_counts, dtype=float))
    pcj = jnp.asarray(np.asarray(pc, dtype=float) if len(pairs) else np.zeros((0, 9, 4)))
    calls, t0, last = [0], time.monotonic(), [time.monotonic()]

    def f(x):
        calls[0] += 1
        v, g = op(jnp.asarray(x), wc, pcj, pair_weight)
        if log and time.monotonic() - last[0] > 300:
            last[0] = time.monotonic()
            log(f"    {calls[0]} evaluations, loss {float(v):.6f}, {time.monotonic() - t0:.0f} s")
        return float(v), np.asarray(g, dtype=float)

    res = minimize(f, M._pack(T), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=maxiter, maxfun=int(1.2 * maxiter), maxls=40, gtol=1e-7, ftol=1e-12))
    out = [np.asarray(t) for t in M._unpack(res.x, shapes)]
    return out, {"nit": int(res.nit), "evaluations": calls[0], "loss": float(res.fun),
                 "cap_reached": int(res.nit) >= maxiter, "seconds": time.monotonic() - t0,
                 "message": str(res.message)}


def kernel_loss(T, win_counts, pairs, pc, pair_weight=1.0):
    """The fit objective at T (for tests)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    T = M.as4(T)
    shapes = tuple(t.shape for t in T)
    win_counts, k, pairs, pc = _observations(T, win_counts, pairs, pc, pair_weight)
    op, probs = _kernel(shapes, k, int(win_counts.shape[0]), pairs)
    v, _ = op(jnp.asarray(M._pack(T)), jnp.asarray(np.asarray(win_counts, float)),
              jnp.asarray(np.asarray(pc, float) if len(pairs) else np.zeros((0, 9, 4))), pair_weight)
    pw, pp = probs(jnp.asarray(M._pack(T)))
    return float(v), np.asarray(pw), (None if pp is None else np.asarray(pp))

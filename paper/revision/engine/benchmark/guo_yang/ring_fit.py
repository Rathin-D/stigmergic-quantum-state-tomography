"""Ring-aware swarm fitter (pure or mixed) for qubits on a closed ring, e.g. the IBM ibm_fez data.

On a ring, windows of k neighbouring qubits also cross the closing link (sites N-1, 0, 1, ...).
Including these windows increases sensitivity to the closing link. Historical open-window fits stalled
near fidelity 1/4 in one benchmark; this is not a universal information-theoretic cap. The finite g=-0.5
example has exact open-window uniqueness but poor conditioning; a related g=-1 ring has true ambiguity.
See benchmark/theory/SUMMARY.md and PAPER_IMPLICATIONS.md for the scoped analysis.
Here the model itself is a ring: site tensors A_i with axes (left bond, qubit, partner, right bond), every bond of
size D including the closing one, and the qubits' state is rho = sum over partners of the ring contraction
(partner size kappa = 1: a pure periodic chain). All N windows of the ring are used.

Window probabilities use transfer matrices T_i = sum_{s,k} A_i[a,s,k,c] conj(A_i[b,s,k,d]) (shape D^2 x D^2). The
environment of a window is the product of the transfer matrices of all other sites, taken around the ring from the
window's right end back to its left end. For the central fit this comes from running products from both sides
(plus a direct product for the k-1 windows that cross the seam); for a stitcher it is
(halo sites after the window) x M x (halo sites before the window), where M, the stitcher's message, is the
product over all sites outside its halo (a D^2 x D^2 matrix).

Dense transfer products use O(D^6) arithmetic and O(D^4) matrix storage per site, so ring fits use a smaller bond (default 4; the exact IBM target has 2).
"""

import time
from functools import lru_cache
from itertools import product

import numpy as np

# ---------------------------------------------------------------- basics (numpy)


def settings(k):
    return tuple("".join(s) for s in product("XYZ", repeat=k))


@lru_cache(maxsize=8)
def rotations(k):
    from quantum_swarms.physics import basis

    return np.stack([basis(name).conj().T for name in settings(k)])


def as4(T):
    from mixed_fit import as4 as checked_chain

    arrays = checked_chain(T)
    if any(t.shape[0] != arrays[0].shape[0] or t.shape[-1] != arrays[0].shape[0] for t in arrays):
        raise ValueError("Ring tensors need equal left/right bond dimensions, including the seam")
    return arrays


def transfer(A, op=None):
    """D^2 x D^2 transfer matrix, rows (a, b) = left bond (ket, bra), columns (c, d) = right bond (ket, bra)."""
    B = A if op is None else np.einsum("ts,askc->atkc", op, A)       # op acts on the ket
    x = np.einsum("askc,bskd->abcd", B, A.conj())
    D1, D2 = A.shape[0], A.shape[3]
    return x.reshape(D1 * D1, D2 * D2)


def window_counts_ring(axes, bits, k):
    """Counts (N, 3^k, 2^k) for ring windows starting at every site (indices taken modulo N)."""
    nset, ns, n = bits.shape
    out = np.zeros((n, 3**k, 2**k), dtype=np.int64)
    w3, w2 = 3 ** np.arange(k)[::-1], 2 ** np.arange(k)[::-1]
    for s in range(n):
        idx = [(s + i) % n for i in range(k)]
        sett = (axes[:, idx] * w3).sum(1)
        res = (bits[:, :, idx] * w2).sum(2)
        np.add.at(out[s], (np.repeat(sett, ns), res.ravel()), 1)
    return out


def _chain_product(mats):
    """Product of matrices in order, rescaled; returns (product, log of the removed scale)."""
    P = np.eye(mats[0].shape[0], dtype=complex)
    log = 0.0
    for m in mats:
        P = P @ m
        s = np.max(np.abs(P))
        if s > 0:
            P, log = P / s, log + np.log(s)
    return P, log


def window_rdms(T, k):
    """Density matrices of all N ring windows of width k (numpy, for scoring)."""
    T = as4(T)
    n = len(T)
    if type(k) is not int or not 1 <= k <= n:
        raise ValueError("Window width must be an integer between one and the ring size")
    TM = [transfer(A) for A in T]
    D = T[0].shape[0]
    out = []
    for w in range(n):
        comp = [TM[(w + k + j) % n] for j in range(n - k)]
        E = _chain_product(comp)[0] if comp else np.eye(D * D, dtype=complex)
        block = E.reshape(D, D, D, D)[:, :, :, :, None, None]          # (c, c', a, a', P, Q)
        for i in range(k):
            A = T[(w + i) % n]
            block = np.einsum("xyabPQ,askc,btkd->xycdPsQt", block, A, A.conj(), optimize=True)
            x, y, c, d, p, s, q, t = block.shape
            block = block.reshape(x, y, c, d, p * s, q * t)
        rho = np.einsum("xyxyPQ->PQ", block)
        out.append(rho / np.trace(rho))
    return np.array(out)


def tables(T, k):
    rho = window_rdms(T, k)
    U = rotations(k)
    p = np.clip(np.real(np.einsum("bij,wjk,bik->wbi", U, rho, U.conj())), 0, None)
    return p / p.sum(2, keepdims=True)


def nll(T, counts):
    k = int(np.log2(counts.shape[2]))
    return float(-(counts * np.log(np.clip(tables(T, k), 1e-12, None))).sum() / counts.sum())


def expect(T, ops):
    """<prod_i ops[i]> on the ring (ops: {site: 2x2 operator})."""
    T = as4(T)
    num, ln = _chain_product([transfer(A, ops.get(i)) for i, A in enumerate(T)])
    den, ld = _chain_product([transfer(A) for A in T])
    return float(np.real(np.trace(num) / np.trace(den)) * np.exp(ln - ld))


def correlators(T, pairs):
    """Connected <P_i Q_j>, keys (r, P, Q) -> [(i, value)] as in hardware_joshi.model_correlators (j = i + r)."""
    from quantum_swarms.physics import PAULI

    T = as4(T)
    n = len(T)
    ops = [PAULI[x] for x in "XYZ"]
    TM = [transfer(A) for A in T]
    TO = [[transfer(A, o) for o in ops] for A in T]
    pre = [np.eye(TM[0].shape[0], dtype=complex)]
    lp = [0.0]
    for m in TM:                                                        # running products from the left, rescaled
        x = pre[-1] @ m
        s = np.max(np.abs(x)) or 1.0
        pre.append(x / s)
        lp.append(lp[-1] + np.log(s))
    suf = [np.eye(TM[0].shape[0], dtype=complex)]
    ls = [0.0]
    for m in reversed(TM):
        x = m @ suf[-1]
        s = np.max(np.abs(x)) or 1.0
        suf.append(x / s)
        ls.append(ls[-1] + np.log(s))
    suf, ls = suf[::-1], ls[::-1]
    Z = np.trace(pre[n])                                                # scale exp(lp[n])

    def ratio(mat, log):
        return float(np.real(np.trace(mat) / Z) * np.exp(log - lp[n]))

    one = {}
    for i in range(n):
        for P in range(3):
            x = pre[i] @ TO[i][P] @ suf[i + 1]
            one[(i, P)] = ratio(x, lp[i] + ls[i + 1])
    rmax = max(r for r, _, _ in pairs)
    two = {}
    for i in range(n - 1):
        for P in range(3):
            left, ll = pre[i] @ TO[i][P], lp[i]
            for r in range(1, min(rmax, n - 1 - i) + 1):
                j = i + r
                for Q in range(3):
                    two[(i, r, P, Q)] = ratio(left @ TO[j][Q] @ suf[j + 1], ll + ls[j + 1])
                left = left @ TM[j]
                s = np.max(np.abs(left)) or 1.0
                left, ll = left / s, ll + np.log(s)
    return {(r, P, Q): [(i, two[(i, r, P, Q)] - one[(i, P)] * one[(i + r, Q)]) for i, _ in vals]
            for (r, P, Q), vals in pairs.items()}


def fidelity_with_pure(T, psi):
    """<psi|rho|psi> for a ring model rho and a pure ring psi (tensors (D, 2, D), periodic); both normalized."""
    T = as4(T)
    mats = []
    for A, B in zip(T, psi, strict=True):
        B = np.asarray(B, dtype=complex)
        x = np.einsum("pse,askc,btkd,qtf->pabqecdf", B.conj(), A, A.conj(), B, optimize=True)
        p, a, b, q, e, c, d, f = x.shape
        mats.append(x.reshape(p * a * b * q, e * c * d * f))
    num, ln = _chain_product(mats)
    den_m, ld = _chain_product([transfer(A) for A in T])
    psi_m, lq = _chain_product([transfer(np.asarray(B, dtype=complex)[:, :, None, :]) for B in psi])
    return float(np.real(np.trace(num) / (np.trace(den_m) * np.trace(psi_m))) * np.exp(ln - ld - lq))


def dense(T):
    """Dense density matrix (small N only): sum over the closing bond of open-chain contractions."""
    T = as4(T)
    D = T[0].shape[0]
    rho = 0
    for a in range(D):
        for b in range(D):
            x = np.zeros((1, 1, D, D), dtype=complex)                    # (row, col, bond, bond')
            x[0, 0, a, b] = 1
            for A in T:
                x = np.einsum("RCab,askc,btkd->RsCtcd", x, A, A.conj(), optimize=True)
                R, s, C, t, c, d = x.shape
                x = x.reshape(R * s, C * t, c, d)
            rho = rho + x[:, :, a, b]
    return rho / np.trace(rho)


# ---------------------------------------------------------------- starts

def ring_start(open_start, D, kappa, seed, eps=1e-2):
    """Embed an open-chain start in a ring of bond D (all bonds, including the closing one) and partner size
    kappa; new entries are small random numbers so that the closing bond and the partners can be used."""
    rng = np.random.default_rng([seed, D, kappa, 777])
    out = []
    for t in as4(open_start):
        left_dim, s, k, r = t.shape
        scale = eps * np.max(np.abs(t))
        x = scale * (rng.normal(size=(D, s, kappa, D)) + 1j * rng.normal(size=(D, s, kappa, D)))
        x[:min(left_dim, D), :, :min(k, kappa), :min(r, D)] = t[:D, :, :kappa, :D]
        out.append(x)
    return out


# ---------------------------------------------------------------- fitting (JAX)

def _pack(tensors):
    return np.concatenate([part.ravel() for t in tensors for part in (t.real, t.imag)])


def _unpack(flat, shapes):
    out, off = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        out.append(flat[off: off + size].reshape(shape) + 1j * flat[off + size: off + 2 * size].reshape(shape))
        off += 2 * size
    return out


@lru_cache(maxsize=32)
def _kernel(shape, h, first, stop, windows, wraps, k):
    """Loss for a segment of h sites (all of shape `shape`) with message M (D^2 x D^2) from the segment's right end
    around to its left start. windows: starts of windows inside the segment; wraps: starts of windows that cross
    the segment's ends (only when the segment is the whole ring and M is the identity). Sites first..stop-1 free."""
    import jax
    import jax.numpy as jnp

    D, _, kap, _ = shape
    rot = jnp.asarray(rotations(k))

    def tm(A):
        return jnp.einsum("askc,bskd->abcd", A, A.conj()).reshape(D * D, D * D)

    def norm(x):
        return x / jnp.max(jnp.abs(x))

    def loss(flat, frozen, counts, M):
        arrays = list(frozen)
        arrays[first:stop] = _unpack(flat, [shape] * (stop - first))
        A = jnp.stack(arrays)                                           # (h, D, 2, kappa, D)
        T = jax.vmap(tm)(A)

        def fwd(c, t):
            c = norm(c @ t)
            return c, c

        def bwd(c, t):
            c = norm(t @ c)
            return c, c

        eye = jnp.eye(D * D, dtype=A.dtype)
        _, pre = jax.lax.scan(fwd, eye, T)
        pre = jnp.concatenate([eye[None], pre])                         # pre[w] = T_0 ... T_{w-1}
        _, suf = jax.lax.scan(bwd, eye, T[::-1])
        suf = jnp.concatenate([suf[::-1], eye[None]])                   # suf[j] = T_j ... T_{h-1}
        envs = [suf[w + k] @ M @ pre[w] for w in windows]
        sites = [[w + i for i in range(k)] for w in windows]
        for w in wraps:                                                 # complement w+k-h .. w-1 inside the segment
            E = eye
            for j in range(w + k - h, w):
                E = norm(E @ T[j])
            envs.append(E)
            sites.append([(w + i) % h for i in range(k)])
        envs = jnp.stack(envs)
        idx = jnp.asarray(np.array(sites))

        def patch(E, ix):
            block = E.reshape(D, D, D, D)[:, :, :, :, None, None]          # (x, y, a, b, P, Q)
            for i in range(k):
                a = A[ix[i]]                                               # (a, s, k, c)
                x1 = jnp.tensordot(block, a, axes=([2], [0]))              # (x, y, b, P, Q, s, k, c)
                x2 = jnp.tensordot(x1, a.conj(), axes=([2, 6], [0, 2]))    # (x, y, P, Q, s, c, t, d)
                x2 = x2.transpose(0, 1, 5, 7, 2, 4, 3, 6)                 # (x, y, c, d, P, s, Q, t)
                X, Y, C, Dd, P, S, Q, Tt = x2.shape
                block = x2.reshape(X, Y, C, Dd, P * S, Q * Tt)
            rho = jnp.einsum("xyxyPQ->PQ", block)
            return rho / jnp.trace(rho)

        rho = jax.vmap(patch)(envs, idx)
        p = jnp.real(jnp.einsum("bij,wjk,bik->wbi", rot, rho, rot.conj()))
        return -jnp.sum(counts * jnp.log(jnp.clip(p, 1e-12))) / jnp.maximum(counts.sum(), 1.0)

    return jax.jit(jax.value_and_grad(loss))


def _fit(segment, free, windows, wraps, counts, M, maxiter, maxfun):
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    jax.config.update("jax_enable_x64", True)
    shape = segment[0].shape
    k = int(np.log2(counts.shape[2]))
    op = _kernel(shape, len(segment), free.start, free.stop, tuple(windows), tuple(wraps), k)
    args = (tuple(jnp.asarray(t) for t in segment), jnp.asarray(counts), jnp.asarray(M / np.max(np.abs(M))))

    def f(x):
        v, g = op(x, *args)
        return float(v), np.asarray(g, dtype=float)

    res = minimize(f, _pack(segment[free]), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=maxiter, maxfun=maxfun, maxls=40, gtol=1e-7, ftol=1e-12))
    return _unpack(res.x, [shape] * (free.stop - free.start)), {"nit": int(res.nit), "loss": float(res.fun),
                                                               "cap_reached": int(res.nit) >= maxiter}


def fit_central(T, counts, maxiter=20000):
    """One fit of all sites on all N ring windows (counts from window_counts_ring)."""
    from mixed_fit import checked_counts

    T = as4(T)
    n = len(T)
    counts, k = checked_counts(counts, n, ring=True)
    D = T[0].shape[0]
    t0 = time.monotonic()
    core, info = _fit(T, slice(0, n), list(range(n - k + 1)), list(range(n - k + 1, n)),
                      np.asarray(counts, dtype=float), np.eye(D * D, dtype=complex), maxiter, int(1.2 * maxiter))
    info["seconds"] = time.monotonic() - t0
    return [np.asarray(t) for t in core], info


def ring_plan(n, width, overlap):
    """Stretches around the ring: start positions every width - overlap sites (cyclic)."""
    if any(type(x) is not int for x in (n, width, overlap)) or not 0 <= overlap < width < n:
        raise ValueError("Need integer ring size/core/overlap with 0 <= overlap < width < n")
    step = width - overlap
    m = max(1, -(-n // step))
    return [(j * step, width) for j in range(m)]


def relay(T, counts, width=12, overlap=2, passes=40, iters=300, tol=1e-6, min_passes=4):
    """Cooperating stitchers on the ring (sequential, alternating direction). Each stitcher fits its core on the
    windows that touch it, with the product over the sites outside its halo as its message."""
    from mixed_fit import checked_counts

    chain = as4(T)
    n = len(chain)
    counts, k = checked_counts(counts, n, ring=True)
    if passes < 1 or iters < 1 or min_passes < 2 or (tol is not None and tol < 0):
        raise ValueError("Need positive passes/iterations, min_passes >= 2 and nonnegative tolerance")
    plan = ring_plan(n, width, overlap)
    if width + 2 * (k - 1) >= n:
        raise ValueError("Stretch plus halo must be shorter than the ring")
    history, t0 = [], time.monotonic()
    stop_reason = "pass_cap"
    for p in range(passes):
        for j in (range(len(plan)) if p % 2 == 0 else reversed(range(len(plan)))):
            s, w = plan[j]
            halo = [(s - (k - 1) + i) % n for i in range(w + 2 * (k - 1))]
            comp = [(halo[-1] + 1 + i) % n for i in range(n - len(halo))]
            M, _ = _chain_product([transfer(chain[c]) for c in comp])
            segment = [chain[i] for i in halo]
            windows = list(range(0, w + k - 1))                         # all windows touching the core
            ring_idx = [halo[x] for x in windows]
            core, _ = _fit(segment, slice(k - 1, k - 1 + w), windows, [], counts[ring_idx], M, iters,
                           int(1.5 * iters))
            for x, t in zip(halo[k - 1:k - 1 + w], core, strict=True):
                chain[x] = np.asarray(t)
        if tol is not None:
            history.append(nll(chain, counts))
            if not np.isfinite(history[-1]):
                raise FloatingPointError("Nonfinite relay training loss")
            if len(history) >= min_passes:
                improvement = history[-2] - history[-1]
                if improvement < 0:
                    stop_reason = "loss_increased"
                    break
                if improvement < tol:
                    stop_reason = "training_loss_tolerance"
                    break
    return chain, {"passes_done": p + 1, "train_loss_per_pass": history,
                   "seconds": time.monotonic() - t0, "stop_reason": stop_reason}

"""Mixed-state version of the swarm fitter: every site carries a qubit and a hidden partner of size kappa.

Model (a locally purified chain): site tensors A[i] with axes (left bond, qubit s, partner k, right bond). The
qubits' density matrix is rho = sum over all partner values of |Psi_k><Psi_k|, where Psi_k is the chain with the
partner indices fixed. kappa = 1 is exactly the pure-state chain used everywhere else (tested in
test_mixed_fit.py); kappa > 1 lets the model be mixed. Measuring only the qubits, a k-site window's probabilities
come from the window's reduced density matrix with every partner summed, so the scouts' window counts, the
stitchers' stretches, the boundary messages (bond x bond matrices, the same size as for pure chains) and the
relay order are unchanged. The loss, optimizer (L-BFGS-B) and tolerances are copied from Hans's window_fit so
that kappa = 1 reproduces it.

Main entry points:
  to_mixed(chain, kappa, seed, eps)      pure (left_dim,2,r) or mixed tensors -> (left_dim,2,kappa,r), new partner entries ~eps
  fit_global_mixed(T, counts, ...)       one block over the whole chain (the central fit)
  relay_mixed(T, counts, width, ...)     cooperating stitchers with exact boundary messages, optional early stop
  window_rdms(T, k), tables(T, k)        exact k-site density matrices / Born tables of a model
  nll(T, counts)                         training or held-out loss per shot
  fidelity_with_pure(T, psi)             <psi|rho|psi> (rho normalized), psi a pure chain (left_dim,2,r)
  purity(T), overlap(T1, T2)             tr rho^2 and tr rho1 rho2 of whole chains
  correlators(T, pairs)                  connected <P_i Q_j>, same format as hardware_joshi.model_correlators
"""

import time
from functools import lru_cache
from itertools import product

import numpy as np


def settings(k):
    return tuple("".join(s) for s in product("XYZ", repeat=k))


def as4(T):
    """Accept pure (left_dim,2,r) or mixed (left_dim,2,kappa,r) tensors; return mixed complex arrays."""
    out = []
    for t in T:
        t = np.asarray(t, dtype=complex)
        if t.ndim not in (3, 4) or t.shape[1] != 2 or min(t.shape) < 1:
            raise ValueError("Expected nonempty qubit tensors (left,2[,partner],right)")
        if not np.isfinite(t).all() or not np.any(t):
            raise ValueError("Model tensors must be finite and nonzero")
        out.append(t[:, :, None, :] if t.ndim == 3 else t)
    if not out or any(a.shape[-1] != b.shape[0] for a, b in zip(out, out[1:], strict=False)):
        raise ValueError("Expected a nonempty chain with matching adjacent bonds")
    return out


def checked_counts(counts, n, *, ring=False):
    """Validate complete two-/three-/four-site tables for these explicit fitters."""
    raw = np.asarray(counts)
    if raw.dtype.kind not in "iuf" or raw.ndim != 3 or raw.shape[0] < 1:
        raise ValueError("Counts must be real tables (windows,3**k,2**k)")
    k = next((k for k in (2, 3, 4) if raw.shape[1:] == (3**k, 2**k)), None)
    if k is None or k > n or raw.shape[0] != (n if ring else n - k + 1):
        raise ValueError("Count dimensions do not match the model and window width")
    observed = np.array(raw, dtype=float, copy=True)
    if (not np.isfinite(observed).all() or np.any(observed < 0)
            or not np.isfinite(observed.sum()) or np.any(observed.sum(axis=(1, 2)) <= 0)):
        raise ValueError("Every window needs finite nonnegative counts and positive weight")
    return observed, k


def to_mixed(chain, kappa, seed=0, eps=1e-2):
    """Embed a chain in partner size kappa. Existing partner slots are kept; new ones get small random entries
    (relative size eps), because an exactly zero partner slot has zero gradient and would never be used."""
    T = as4(chain)
    rng = np.random.default_rng([seed, kappa, 4242])
    out = []
    for t in T:
        left_dim, s, k, r = t.shape
        if k >= kappa:
            out.append(t[:, :, :kappa, :].copy())
            continue
        x = eps * np.max(np.abs(t)) * (rng.normal(size=(left_dim, s, kappa, r)) + 1j * rng.normal(size=(left_dim, s, kappa, r)))
        x[:, :, :k, :] = t
        out.append(x)
    return out


# ---------------------------------------------------------------- environments and exact quantities (numpy)

def _step_left(env, A, op=None):
    x = np.tensordot(env, A, (0, 0))                                 # (b, s, k, c)
    if op is not None:
        x = np.tensordot(x, op, (1, 1)).transpose(0, 3, 1, 2)          # (b, t, k, c): ket -> op ket
    return np.tensordot(x, A.conj(), ((0, 1, 2), (0, 1, 2)))           # (c, d)


def _step_right(env, A):
    x = np.tensordot(A, env, (3, 0))                                  # (a, s, k, d)
    return np.tensordot(x, A.conj(), ((1, 2, 3), (1, 2, 3)))           # (a, b)


def _normalize(m):
    tr = np.trace(m).real
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError("Zero or invalid norm")
    return m / tr


def left_envs(T):
    envs = [np.ones((1, 1), dtype=complex)]
    for A in T:
        envs.append(_normalize(_step_left(envs[-1], A)))
    return envs


def right_envs(T):
    envs = [np.ones((1, 1), dtype=complex)]
    for A in reversed(T):
        envs.append(_normalize(_step_right(envs[-1], A)))
    return envs[::-1]


def boundary_messages(T, a, b):
    """Normalized environment of everything left of site a and right of site b (the stitcher's messages)."""
    left = np.ones((1, 1), dtype=complex)
    for A in T[:a]:
        left = _normalize(_step_left(left, A))
    right = np.ones((1, 1), dtype=complex)
    for A in reversed(T[b + 1:]):
        right = _normalize(_step_right(right, A))
    return left, right


def window_rdms(T, k):
    T = as4(T)
    L, R = left_envs(T), right_envs(T)
    out = []
    for w in range(len(T) - k + 1):
        block = L[w][:, :, None, None]
        for o in range(k):
            A = T[w + o]
            block = np.einsum("cdPQ,cske,dtkf->efPsQt", block, A, A.conj(), optimize=True)
            e, f, p, s, q, t = block.shape
            block = block.reshape(e, f, p * s, q * t)
        rho = np.einsum("efPQ,ef->PQ", block, R[w + k])
        out.append(rho / np.trace(rho))
    return np.array(out)


@lru_cache(maxsize=8)
def _rotations(k):
    from quantum_swarms.physics import basis

    return np.stack([basis(name).conj().T for name in settings(k)])


def tables(T, k):
    rho = window_rdms(T, k)
    U = _rotations(k)
    p = np.real(np.einsum("bij,wjk,bik->wbi", U, rho, U.conj()))
    p = np.clip(p, 0, None)
    return p / p.sum(2, keepdims=True)


def nll(T, counts):
    k = int(np.log2(counts.shape[2]))
    p = tables(T, k)
    return float(-(counts * np.log(np.clip(p, 1e-12, None))).sum() / counts.sum())


def fidelity_with_pure(T, psi):
    """<psi|rho|psi> with rho = model / tr(model) and psi normalized."""
    T, P = as4(T), [np.asarray(t, dtype=complex) for t in psi]
    env = np.ones((1, 1, 1, 1), dtype=complex)                      # (psi*, A, A*, psi)
    norm_m = np.ones((1, 1), dtype=complex)
    norm_p = np.ones((1, 1), dtype=complex)
    for A, B in zip(T, P, strict=True):
        x = np.tensordot(env, B.conj(), (0, 0))                       # (a, a', b', s, c)
        x = np.tensordot(x, A, ((0, 3), (0, 1)))                      # (a', b', c, k, d)
        x = np.tensordot(x, A.conj(), ((0, 3), (0, 2)))               # (b', c, d, t, d')
        x = np.tensordot(x, B, ((0, 3), (0, 1)))                      # (c, d, d', c')
        scale = np.max(np.abs(x))
        env = x / scale
        norm_m = _step_left(norm_m, A)
        norm_p = np.tensordot(np.tensordot(norm_p, B, (0, 0)), B.conj(), ((0, 1), (0, 1)))
        sm, sp = np.trace(norm_m).real, np.trace(norm_p).real
        norm_m, norm_p = norm_m / sm, norm_p / sp
        env = env * scale / (sm * sp)
    return float(np.real(env.ravel()[0]) / (np.trace(norm_m).real * np.trace(norm_p).real))


def overlap(T1, T2):
    """tr(rho1 rho2) with both normalized to trace 1 (cost ~ bond^5 per site)."""
    T1, T2 = as4(T1), as4(T2)
    env = np.ones((1, 1, 1, 1), dtype=complex)        # (ket1, bra1, ket2, bra2)
    n1, n2 = np.ones((1, 1), dtype=complex), np.ones((1, 1), dtype=complex)
    log_total = 0.0
    for A, B in zip(T1, T2, strict=True):
        # rho1[s,t] = sum_k A[s,k] A*[t,k];  rho2[t,s] = sum_m B[t,m] B*[s,m];  tr(rho1 rho2)
        x = np.tensordot(env, A, (0, 0))                          # (b, c, d, s, k, e)
        x = np.tensordot(x, A.conj(), ((0, 4), (0, 2)))           # (c, d, s, e, t, f)
        x = np.tensordot(x, B, ((0, 4), (0, 1)))                  # (d, s, e, f, m, g)
        x = np.tensordot(x, B.conj(), ((0, 1, 4), (0, 1, 2)))     # (e, f, g, h)
        sc = np.max(np.abs(x))
        env = x / sc
        n1, n2 = _step_left(n1, A), _step_left(n2, B)
        a, b = np.trace(n1).real, np.trace(n2).real
        n1, n2 = n1 / a, n2 / b
        log_total += np.log(sc) - np.log(a) - np.log(b)
    return float(np.real(env.ravel()[0]) * np.exp(log_total))


def purity(T):
    """tr rho^2 of the whole chain (rho normalized)."""
    return overlap(T, T)


def correlators(T, pairs):
    """Connected <P_i Q_j>, keys (r, P, Q) -> [(i, value)], exactly as hardware_joshi.model_correlators."""
    from quantum_swarms.physics import PAULI

    T = as4(T)
    n = len(T)
    L, R = left_envs(T), right_envs(T)
    ops = [PAULI[x] for x in "XYZ"]
    rmax = max(r for r, _, _ in pairs)

    def close(env, j):
        return float(np.einsum("ab,ab->", env, R[j + 1]).real)

    norms = [close(_step_left(L[i], T[i]), i) for i in range(n)]
    one = {(i, P): close(_step_left(L[i], T[i], ops[P]), i) / norms[i] for i in range(n) for P in range(3)}
    two = {}
    for i in range(n - 1):
        for P in range(3):
            env, env0 = _step_left(L[i], T[i], ops[P]), _step_left(L[i], T[i])   # with P_i / norm partner
            for r in range(1, min(rmax, n - 1 - i) + 1):
                j = i + r
                den = close(_step_left(env0, T[j]), j)
                for Q in range(3):
                    two[(i, r, P, Q)] = close(_step_left(env, T[j], ops[Q]), j) / den
                env, env0 = _step_left(env, T[j]), _step_left(env0, T[j])
                s = np.trace(env0).real
                env, env0 = env / s, env0 / s
    return {(r, P, Q): [(i, two[(i, r, P, Q)] - one[(i, P)] * one[(i + r, Q)]) for i, _ in vals]
            for (r, P, Q), vals in pairs.items()}


# ---------------------------------------------------------------- the stitcher's local fit (JAX)

def _pack(tensors):
    return np.concatenate([part.ravel() for t in tensors for part in (t.real, t.imag)])


def _unpack(flat, shapes):
    out, off = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        out.append(flat[off: off + size].reshape(shape) + 1j * flat[off + size: off + 2 * size].reshape(shape))
        off += 2 * size
    return out


@lru_cache(maxsize=48)
def _kernel(shapes, first, stop, windows, k):
    import jax
    import jax.numpy as jnp

    bond = max(max(s[0], s[3]) for s in shapes)
    rotations = jnp.asarray(_rotations(k))
    indices = jnp.asarray(windows)

    def loss(flat, frozen, counts, left_boundary, right_boundary):
        arrays = list(frozen)
        arrays[first:stop] = _unpack(flat, shapes[first:stop])
        arrays = jnp.stack([jnp.pad(t, ((0, bond - t.shape[0]), (0, 0), (0, 0), (0, bond - t.shape[3])))
                            for t in arrays])
        lb = jnp.pad(left_boundary, ((0, bond - left_boundary.shape[0]),) * 2)
        rb = jnp.pad(right_boundary, ((0, bond - right_boundary.shape[0]),) * 2)

        def forward(env, A):
            env = jnp.einsum("ab,askc,bskd->cd", env, A, A.conj())
            env = env / jnp.trace(env)
            return env, env

        def backward(env, A):
            env = jnp.einsum("askc,bskd,cd->ab", A, A.conj(), env)
            env = env / jnp.trace(env)
            return env, env

        _, left = jax.lax.scan(forward, lb, arrays)
        _, right = jax.lax.scan(backward, rb, arrays[::-1])
        left = jnp.concatenate((lb[None], left))
        right = jnp.concatenate((right[::-1], rb[None]))

        def patch(window):
            block = left[window][:, :, None, None]
            for offset in range(k):
                A = arrays[window + offset]
                block = jnp.einsum("cdPQ,cske,dtkf->efPsQt", block, A, A.conj())
                e, f, p, s, q, t = block.shape
                block = block.reshape(e, f, p * s, q * t)
            rho = jnp.einsum("efPQ,ef->PQ", block, right[window + k])
            return rho / jnp.trace(rho)

        rho = jax.vmap(patch)(indices)
        p = jnp.real(jnp.einsum("bij,wjk,bik->wbi", rotations, rho, rotations.conj()))
        return -jnp.sum(counts * jnp.log(jnp.clip(p, 1e-12))) / jnp.maximum(counts.sum(), 1.0)

    return jax.jit(jax.value_and_grad(loss))


def fit_block(halo, core, windows, counts, left, right, maxiter, maxfun):
    """Fit the core sites of a halo (list of mixed tensors) on its own window counts, with the two boundary
    messages held fixed. windows are positions relative to the halo start. Returns (core tensors, info)."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    jax.config.update("jax_enable_x64", True)
    shapes = tuple(t.shape for t in halo)
    op = _kernel(shapes, core.start, core.stop, tuple(windows), int(np.log2(counts.shape[2])))
    args = (tuple(jnp.asarray(t) for t in halo), jnp.asarray(counts), jnp.asarray(_normalize(left)),
            jnp.asarray(_normalize(right)))
    calls = [0]

    def f(x):
        calls[0] += 1
        v, g = op(x, *args)
        return float(v), np.asarray(g, dtype=float)

    x0 = _pack(halo[core])
    res = minimize(f, x0, method="L-BFGS-B", jac=True,
                   options=dict(maxiter=maxiter, maxfun=maxfun, maxls=40, gtol=1e-7, ftol=1e-12))
    return _unpack(res.x, shapes[core]), {"nit": int(res.nit), "nfev": int(res.nfev), "loss": float(res.fun),
                                          "cap_reached": int(res.nit) >= maxiter, "evaluations": calls[0]}


def fit_global_mixed(T, counts, maxiter=20000, maxfun=None):
    T = as4(T)
    n = len(T)
    counts, k = checked_counts(counts, n)
    one = np.ones((1, 1), dtype=complex)
    t0 = time.monotonic()
    core, info = fit_block(T, slice(0, n), range(n - k + 1), np.asarray(counts, dtype=float), one, one,
                           maxiter, maxfun or int(1.2 * maxiter))
    info["seconds"] = time.monotonic() - t0
    return [np.asarray(t) for t in core], info


def relay_mixed(T, counts, width, overlap=2, passes=40, iters=300, tol=None, min_passes=4):
    """Cooperating stitchers (same plan and order as comm_test.metered_relay, exact messages)."""
    from quantum_swarms.local_relay import strips

    chain = as4(T)
    n = len(chain)
    counts, k = checked_counts(counts, n)
    if passes < 1 or iters < 1 or min_passes < 2 or (tol is not None and tol < 0):
        raise ValueError("Need positive passes/iterations, min_passes >= 2 and nonnegative tolerance")
    plan = strips(n, width, overlap)
    history, turns, t0 = [], 0, time.monotonic()
    stop_reason = "pass_cap"
    for p in range(passes):
        for w in (range(len(plan)) if p % 2 == 0 else reversed(range(len(plan)))):
            s, e = plan[w]
            a, b = max(0, s - k + 1), min(n - 1, e + k - 1)
            windows = list(range(max(0, s - k + 1), min(e, n - k) + 1))
            left, right = boundary_messages(chain, a, b)
            halo = chain[a: b + 1]
            core, _ = fit_block(halo, slice(s - a, e - a + 1), [x - a for x in windows], counts[windows],
                                left, right, iters, int(1.5 * iters))
            chain[s: e + 1] = [np.asarray(t) for t in core]
            turns += 1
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
    return chain, {"turns": turns, "passes_done": p + 1, "train_loss_per_pass": history,
                   "seconds": time.monotonic() - t0, "stop_reason": stop_reason}

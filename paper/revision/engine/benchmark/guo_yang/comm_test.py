"""Step 1 of the communication study: how much boundary information must relay agents exchange?

Fixed benchmark (Guo-Yang Fig. 1 setting, where the full relay already beats the published Grad-LPDO):
critical Ising chain -sum ZZ + sum X, open, N = 22, target bond 16; exact two-site data; model bond 16;
same start built from the data; stitchers on 6-qubit stretches overlapping by 2; 40 passes; at most
100 iterations per turn. No symmetry assumptions. Only the BOUNDARY MESSAGES are varied:

  rank r       keep the r largest Schmidt weights of each boundary message, at full precision;
               r = 0 sends no weights: the stitcher assumes equal weight on every Schmidt direction
               (a maximally mixed environment in the Schmidt basis it already has from the halo);
  precision b  round every Schmidt weight to a b-bit floating-point number, at full rank.

Gauge (default --gauge original). The shared chain stays in Hans's own gauge. At each outer cut the true
message is split into Schmidt components, only their weights are compressed, and the result is converted
back into the chain's own coordinates; uncompressed, it is exactly Hans's message (checked to 1e-16), and
compressed, the stitcher sees the same local state as with Schmidt-form tensors. --gauge schmidt instead
rewrites the chain into Schmidt form each turn; this matches with exact data but costs about 0.01 fidelity
with shot noise (optimizer path changes), so it is kept only as a variant.

Reference arms: 'full' (this metered relay, nothing compressed) and 'original' (Hans's unmodified
fit_relay in his own gauge, as in --relay-test). They should agree to within seed spread; if they do,
the Schmidt-gauge rewrite itself changes nothing.

Communication is counted per turn, in bits, separately:
  boundary  values sent in the two messages (r values x b bits, plus log2(D) bits per kept index);
  halo      tensors sent to the stitcher (complex128), unchanged in every condition;
  update    updated core tensors sent back (complex128), unchanged in every condition;
  data      each stitcher's local measurement table, charged once (cached afterwards).
Also recorded: gradient work (sites x gradient evaluations) and wall time.

Observable: C_min = the fewest boundary (and total) bits whose mean fidelity stays within
delta = 0.005 of the full-information relay. No scaling law is fitted at this step.

Truth wall: runs read only their data file; the target is opened after every candidate is frozen.

Usage (repo root, Hans's branch at ../hans, see README.md):
  python benchmark/guo_yang/comm_test.py --hans .
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402

RANKS = [0, 1, 2, 3, 4]   # the data-built start settles on bond 3-5 (cap 16), so messages hold <= 5 weights
PRECISIONS = [4, 8, 10, 12, 14, 16, 32, 64]
COMBINED = [(r, b) for r in (3, 4) for b in (8, 12, 16)]   # rank and precision cut together


# ---------------------------------------------------------------- Schmidt gauge (exact)

def right_canonical(tensors):
    T = [np.array(t, dtype=complex, copy=True) for t in tensors]
    for i in range(len(T) - 1, 0, -1):
        left_dim, s, r = T[i].shape
        q, rr = np.linalg.qr(T[i].reshape(left_dim, s * r).conj().T)       # M^dag = Q R  =>  M = R^dag Q^dag
        T[i] = q.conj().T.reshape(q.shape[1], s, r)
        T[i - 1] = np.einsum("xsy,yk->xsk", T[i - 1], rr.conj().T)
    return T


def schmidt_gauge(tensors, a, b, tol=1e-12):
    """Exact rewrite around the halo [a, b]. Returns (left, lam, halo, scale, right, mu) with
    state = left-block . diag(lam) . halo . diag(scale) . right-block, where left/right blocks are
    orthonormal, and the halo's reduced density matrix is E_L = diag(lam^2), halo, E_R = diag(mu)."""
    T = right_canonical(tensors)
    n = len(T)
    left = []
    lam = np.ones(1)
    for i in range(a):                                    # SVD sweep up to the left cut
        left_dim, s, r = T[i].shape
        u, sv, vh = np.linalg.svd(T[i].reshape(left_dim * s, r), full_matrices=False)
        left.append(u.reshape(left_dim, s, -1))
        if i < a - 1:
            T[i + 1] = np.einsum("k,ky,ysz->ksz", sv, vh, T[i + 1])
        else:
            lam = sv
            T[a] = np.einsum("ky,ysz->ksz", vh, T[a])
    if a == 0:
        lam = np.ones(1)
    lam = lam / np.linalg.norm(lam)
    halo = [T[i] for i in range(a, b + 1)]
    right = [T[i] for i in range(b + 1, n)]
    if b == n - 1:
        mu, scale = np.ones(1), np.ones(1)
    else:
        env = np.diag(lam**2).astype(complex)               # Gram matrix of left-side states at bond b
        for t in halo:
            env = np.einsum("xy,xsz,ysw->zw", env, t, t.conj())
        env = (env + env.conj().T) / 2
        mu, w = np.linalg.eigh(env)
        mu, w = np.clip(mu[::-1], 0, None), w[:, ::-1]
        mu = mu / mu.sum()
        halo[-1] = np.einsum("xsy,yk->xsk", halo[-1], w)
        right[0] = np.einsum("ky,ysz->ksz", w.conj().T, right[0])
        scale = np.where(mu > tol, np.sqrt(mu), 1.0)
        halo[-1] = halo[-1] / scale[None, None, :]
    return left, lam, halo, scale, right, mu


def reassemble(left, lam, halo, scale, right):
    halo = [np.array(t, copy=True) for t in halo]
    halo[0] = np.einsum("k,ksz->ksz", lam, halo[0])
    halo[-1] = halo[-1] * scale[None, None, :]
    return left + halo + right


# ---------------------------------------------------------------- message compression

def float_bits(x, bits):
    """Round positive numbers in (0, 1] to a 'bits'-bit float (no sign bit). Below the smallest
    representable value they become 0. bits = 64 keeps float64."""
    if bits >= 64:
        return x
    ebits = 3 if bits <= 5 else 4 if bits <= 10 else 5 if bits <= 24 else 8   # unsigned: 4 -> E3M1, 8 -> E4M4,
                                                                                # 16 -> E5M11, 32 -> E8M24
    m = bits - ebits
    f, e = np.frexp(x)                                     # x = f 2^e, f in [0.5, 1)
    q = np.ldexp(np.round(f * 2 ** (m + 1)) / 2 ** (m + 1), e)
    return np.where(e >= -(2**ebits) + 1, q, 0.0)


def compress(weights, rank, bits):
    """Message actually sent: kept Schmidt weights (diagonal), renormalised; equal weights if rank 0.
    Returns (message, bits sent, message error). Message error = trace distance between the true and
    the sent message (for a rank cut this equals the Schmidt weight dropped)."""
    d = len(weights)
    if d == 1:                                              # chain end: nothing to send
        return np.ones((1, 1)), 0, 0.0, np.ones(1), np.ones(1)
    w = np.clip(weights, 0, None) / np.sum(np.clip(weights, 0, None))
    if rank == 0:
        out, nbits = np.ones(d) / d, 0
    else:
        keep = np.argsort(w)[::-1][: min(rank, d)]
        out = np.zeros(d)
        out[keep] = float_bits(w[keep], bits)
        if out.sum() <= 0:
            out, nbits = np.ones(d) / d, 0
        else:
            out = out / out.sum()
            nbits = len(keep) * (min(bits, 64) + (int(np.ceil(np.log2(d))) if len(keep) < d else 0))
    return np.diag(out), nbits, 0.5 * float(np.abs(out - w).sum()), out, w


def original_gauge_messages(chain, a, b, rank, bits, tol=1e-12):
    """Compressed boundary messages expressed in the chain's own (Hans's) gauge; the chain is not changed.

    With O[x, alpha] = <Schmidt state x | original bond state alpha> at each outer cut, the exact message
    is E = O^T O^* (Hans's environment up to normalisation). Its Schmidt weights w are compressed to w' and
    the message sent is O^T diag(w'/w) O^*: keeping the top r weights restricts the environment to the top
    r Schmidt states; rounding rescales each one. Uncompressed, it equals Hans's message exactly."""
    left, lam, _halo, _scale, right, mu = schmidt_gauge(chain, a, b)
    ol = np.ones((1, 1), dtype=complex)
    for i in range(a):
        ol = np.einsum("xa,xsy,asb->yb", ol, left[i].conj(), chain[i])
    orr = np.ones((1, 1), dtype=complex)
    for i in reversed(range(len(right))):
        orr = np.einsum("ksx,asy,xy->ka", right[i].conj(), chain[b + 1 + i], orr)
    out = []
    for o, weights in ((ol, lam**2), (orr, mu)):
        _, nbits, err, sent, w = compress(weights, rank, bits)
        f = np.where(w > tol, sent / np.where(w > tol, w, 1.0), sent)
        m = np.einsum("xa,x,xb->ab", o, f, o.conj())
        m = (m + m.conj().T) / 2
        out.append((m / np.trace(m).real, nbits, err, len(w)))
    return out


# ---------------------------------------------------------------- relay with metered messages

def chain_nll(chain, counts):
    """Training loss (negative log-likelihood per shot) of an MPS chain on k-site window counts."""
    from itertools import product

    from quantum_swarms.physics import MPS, probabilities

    k = int(np.log2(counts.shape[2]))
    m = MPS([np.asarray(t, dtype=complex) for t in chain])
    sets = ["".join(s) for s in product("XYZ", repeat=k)]
    probs = np.array([[probabilities(m.rdm(w, width=k), s) for s in sets] for w in range(counts.shape[0])])
    probs = probs / probs.sum(2, keepdims=True)
    return float(-(counts * np.log(np.clip(probs, 1e-12, None))).sum() / counts.sum())


def metered_relay(start, counts, rank, bits, args):
    from quantum_swarms.local_relay import strips
    from quantum_swarms.window_fit import WindowPacket, fit_block

    k = int(np.log2(counts.shape[2]))
    n = counts.shape[0] + k - 1
    chain = [np.array(t, dtype=complex, copy=True) for t in start]
    plan = strips(n, args.width, args.overlap)
    order = [w for p in range(args.passes) for w in (range(len(plan)) if p % 2 == 0
                                                         else reversed(range(len(plan))))]
    tol = getattr(args, "tol", None)          # optional early stop: training loss change per pass below tol
    min_passes = getattr(args, "min_passes", 4)
    history = []
    meter = {"boundary_bits": 0, "halo_bits": 0, "update_bits": 0, "data_bits": 0, "work": 0,
             "messages": 0, "msg_error_sum": 0.0, "msg_error_max": 0.0}
    seen = set()
    for worker in order:
        s, e = plan[worker]
        a, b = max(0, s - k + 1), min(n - 1, e + k - 1)
        windows = tuple(range(max(0, s - k + 1), min(e, n - k) + 1))
        if args.gauge == "schmidt":                       # rewrite the shared chain each turn
            left, lam, halo, scale, right, mu = schmidt_gauge(chain, a, b)
            el, bl, xl, *_ = compress(lam**2, rank, bits)
            er, br, xr, *_ = compress(mu, rank, bits)
            dl, dr = len(lam), len(mu)
        else:                                             # Hans's gauge, chain untouched
            halo = [chain[i] for i in range(a, b + 1)]
            (el, bl, xl, dl), (er, br, xr, dr) = original_gauge_messages(chain, a, b, rank, bits)
        for d, x, cut in ((dl, xl, a), (dr, xr, b + 1)):
            if d > 1:
                ce = meter.setdefault("cut_err", {}).setdefault(str(cut), [0.0, 0])
                ce[0] += x
                ce[1] += 1
                meter["messages"] += 1
                meter["msg_error_sum"] += x
                meter["msg_error_max"] = max(meter["msg_error_max"], x)
        packet = WindowPacket(n, s, e, a, tuple(halo), windows, counts[list(windows)], el, er)
        core, work = fit_block(packet, maxiter=args.iters, maxfun=int(1.5 * args.iters))
        if args.gauge == "schmidt":
            new_halo = list(halo)
            new_halo[s - a: e - a + 1] = core
            chain = reassemble(left, lam, new_halo, scale, right)
        else:
            chain[s: e + 1] = [np.array(t, dtype=complex) for t in core]
        meter["boundary_bits"] += bl + br
        meter["halo_bits"] += sum(t.size for t in halo) * 128
        meter["update_bits"] += sum(np.asarray(t).size for t in core) * 128
        meter["work"] += work["site_gradient_proxy"]
        if worker not in seen:
            meter["data_bits"] += counts[list(windows)].size * 64
            seen.add(worker)
        turn = meter.get("turns_done", 0) + 1
        meter["turns_done"] = turn
        if tol is not None and turn % len(plan) == 0:
            history.append(chain_nll(chain, counts))
            if len(history) >= min_passes and history[-2] - history[-1] < tol:
                break
    if history:
        meter["passes_done"] = meter["turns_done"] // len(plan)
        meter["train_loss_per_pass"] = history
    meter["total_bits"] = sum(meter[x] for x in ("boundary_bits", "halo_bits", "update_bits", "data_bits"))
    meter["turns"] = meter.pop("turns_done", len(order))
    meter["cut_errors"] = {c: v[0] / v[1] for c, v in sorted(meter.pop("cut_err", {}).items(), key=lambda x: int(x[0]))}
    meter["msg_error_cutsum"] = float(sum(meter["cut_errors"].values()))
    return chain, meter


def data_bits(counts, args):
    """Each stitcher's local table, charged once (float64 per entry)."""
    from quantum_swarms.local_relay import strips

    k = int(np.log2(counts.shape[2]))
    n = counts.shape[0] + k - 1
    return sum(counts[max(0, s - k + 1): min(e, n - k) + 1].size * 64
               for s, e in strips(n, args.width, args.overlap))


def grow_bonds(tensors, bond, seed, scale=1e-3):
    """Pad every bond to min(bond, 2^distance-to-edge) with small random entries (the state changes by
    about scale^2), so the fit can use more Schmidt directions than the data-built start chose."""
    rng = np.random.default_rng([seed, 4242])
    n = len(tensors)
    dims = [1] + [min(bond, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
    out = []
    for i, t in enumerate(tensors):
        left_dim, s, r = t.shape
        L, R = max(left_dim, dims[i]), max(r, dims[i + 1])
        x = scale * (rng.normal(size=(L, s, R)) + 1j * rng.normal(size=(L, s, R))) / np.sqrt(2)
        x[:left_dim, :, :r] = t
        out.append(x)
    return out


def truncate_mps(tensors, bonds):
    """Best (sequential SVD) approximation of an MPS with the given bond sizes. Scoring only."""
    T = right_canonical(tensors)
    for i in range(len(T) - 1):
        left_dim, s, r = T[i].shape
        u, sv, vh = np.linalg.svd(T[i].reshape(left_dim * s, r), full_matrices=False)
        keep = min(bonds[i], len(sv))
        T[i] = u[:, :keep].reshape(left_dim, s, keep)
        T[i + 1] = np.einsum("k,ky,ysz->ksz", sv[:keep], vh[:keep], T[i + 1])
    return T


def random_target(n, bond, seed):
    """Random complex MPS (Gaussian entries) with bond 'bond', in right-canonical form, normalized."""
    rng = np.random.default_rng([seed, 9091])
    dims = [1] + [min(bond, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
    T = [(rng.normal(size=(dims[i], 2, dims[i + 1])) + 1j * rng.normal(size=(dims[i], 2, dims[i + 1])))
         / np.sqrt(2) for i in range(n)]
    T = right_canonical(T)
    T[0] = T[0] / np.linalg.norm(T[0])
    return T


# ---------------------------------------------------------------- one run (no target access)

def run_one(out, cond, seed, args):
    from quantum_swarms.constructive_init import initialize_from_counts

    folder = out / "runs" / f"{cond['name']}-s{seed}"
    if (folder / "fixed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(out / f"N{args.n}" / f"data-{args.data}-L{args.L}-s0.npz") as d:
        counts = d["counts"].copy()
    k = int(np.log2(counts.shape[2]))
    start, _ = initialize_from_counts(counts, bond=args.bond, seed=seed,
                                      retained_rank=4 if k >= 3 else None, max_sweeps=4)
    if args.grow:
        start = grow_bonds(start, args.grow, seed)
    t0 = time.monotonic()
    if cond["name"] in ("central", "central-long"):         # control: one fit on all data, same start
        from quantum_swarms.window_fit import fit_global
        iters = args.central_iters * (10 if cond["name"] == "central-long" else 1)
        chain, info = fit_global([np.array(t, copy=True) for t in start], counts,
                                 maxiter=iters, maxfun=int(1.2 * iters))
        chain = list(chain)
        meter = {"boundary_bits": 0, "halo_bits": 0, "update_bits": 0, "data_bits": counts.size * 64,
                 "work": info.get("site_gradient_proxy", 0), "turns": 1, "nit": info.get("nit"),
                 "cap_reached": info.get("iteration_cap_reached")}
        meter["total_bits"] = meter["data_bits"]
    elif cond["name"] == "original":
        from quantum_swarms.window_fit import fit_relay
        chain, info = fit_relay([np.array(t, copy=True) for t in start], counts, width=args.width,
                                overlap=args.overlap, passes=args.passes, maxiter=args.iters,
                                maxfun=int(1.5 * args.iters))
        chain = list(chain)
        meter = {"boundary_bits": info["boundary_payload_bytes"] * 8,
                 "halo_bits": info["input_tensor_payload_bytes"] * 8,
                 "update_bits": info["output_tensor_payload_bytes"] * 8,
                 "data_bits": data_bits(counts, args), "work": info["site_gradient_proxy"],
                 "turns": len(info["turns"])}
        meter["total_bits"] = sum(meter[x] for x in ("boundary_bits", "halo_bits", "update_bits", "data_bits"))
    else:
        chain, meter = metered_relay(start, counts, cond["rank"], cond["bits"], args)
    meter["seconds"] = time.monotonic() - t0
    G.save_mps(folder / "candidate.npz", chain)
    G.save_mps(folder / "start.npz", start)
    G.write_json(folder / "fixed.json", {**cond, "seed": seed, **meter,
                                         "sha256": G.sha(folder / "candidate.npz"),
                                         "target_accessed": False})
    print(f"{cond['name']} s{seed}: done", flush=True)


REFERENCES = ("original", "full", "central", "central-long")


def conditions(args):
    """Arms. 'full' always runs; 'original' and 'central' run by default or when listed in --only;
    'central-long' (10x the central iterations) only when listed."""
    only = getattr(args, "only", None)
    out = [{"name": "original", "rank": 16, "bits": 64}, {"name": "full", "rank": 16, "bits": 64},
           {"name": "central", "rank": 16, "bits": 64}, {"name": "central-long", "rank": 16, "bits": 64}]
    out += [{"name": f"rank{r}", "rank": r, "bits": 64} for r in args.ranks]
    out += [{"name": f"bits{b}", "rank": 16, "bits": b} for b in PRECISIONS if b != 64]
    out += [{"name": f"rank{r}-bits{b}", "rank": r, "bits": b} for r, b in COMBINED]
    if only:
        unknown = set(only) - {c["name"] for c in out}
        if unknown:
            raise SystemExit(f"Unknown conditions: {sorted(unknown)}")
        out = [c for c in out if c["name"] in set(only) | ({"full"} if not getattr(args, "skip_full", False) else set())]
    else:
        out = [c for c in out if c["name"] != "central-long"]
    return out


# ---------------------------------------------------------------- scoring (after freeze)

def _nll(probs, counts):
    return float(-(counts * np.log(np.clip(probs, 1e-12, None))).sum() / counts.sum())


def _kl(p_true, p_fit):
    """Mean over windows and settings of KL(true || fit) for one-setting outcome distributions."""
    p, q = np.clip(p_true, 1e-15, None), np.clip(p_fit, 1e-15, None)
    return float(np.mean(np.sum(p_true * (np.log(p) - np.log(q)), axis=-1)))


def score(out, args):
    target = G.load_mps(out / f"N{args.n}" / "trusted-target.npz")
    rows = []
    diag = None
    if args.diagnose:                                      # after freezing: loss of the truth on the same data
        with np.load(out / f"N{args.n}" / f"data-{args.data}-L{args.L}-s0.npz") as d:
            counts = d["counts"].astype(float)
        diag = {"counts": counts, "nll_truth": _nll(G.exact_tables(target, args.L)[0], counts),
                "next_truth": G.exact_tables(target, args.L + 1)[0]}
    for cond in conditions(args):
        for seed in args.seeds:
            folder = out / "runs" / f"{cond['name']}-s{seed}"
            fixed = json.loads((folder / "fixed.json").read_text())
            if G.sha(folder / "candidate.npz") != fixed["sha256"]:
                raise ValueError(f"Frozen candidate changed: {folder}")
            rows.append({**{k: fixed[k] for k in ("name", "rank", "bits", "seed", "boundary_bits",
                                                  "halo_bits", "update_bits", "data_bits",
                                                  "total_bits", "work", "turns", "seconds")},
                         "msg_error_mean": fixed.get("msg_error_sum", 0.0) / max(1, fixed.get("messages", 0)),
                         "msg_error_max": fixed.get("msg_error_max", 0.0),
                         "msg_error_cutsum": fixed["msg_error_cutsum"],
                         "fidelity": target.fidelity(G.load_mps(folder / "candidate.npz")),
                         "per_site_fidelity": float(max(target.fidelity(G.load_mps(folder / "candidate.npz")), 1e-300)
                                                    ** (1 / args.n)),
                         "start_fidelity": target.fidelity(G.load_mps(folder / "start.npz"))})
            if diag:
                cand = G.load_mps(folder / "candidate.npz")
                rows[-1]["excess_train_loss"] = _nll(G.exact_tables(cand, args.L)[0], diag["counts"]) - diag["nll_truth"]
                rows[-1]["heldout_kl"] = _kl(diag["next_truth"], G.exact_tables(cand, args.L + 1)[0])
    with open(out / "comm-results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    ref = "full" if "full" in by else conditions(args)[0]["name"]     # --skip-full: first arm is the reference
    full = np.mean([r["fidelity"] for r in by[ref]])
    full_by_seed = {r["seed"]: r["fidelity"] for r in by[ref]}
    lines = ["| condition | rank | bits/value | fidelity mean (min-max) | median | per-site fidelity | paired loss mean (worst) | "
             "seeds lost > delta | mean message error | boundary bits | total bits | seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ok, robust, stats = [], [], []
    for cond in conditions(args):
        rs = by[cond["name"]]
        f = [r["fidelity"] for r in rs]
        loss = [full_by_seed[r["seed"]] - r["fidelity"] for r in rs]     # same seed = same start
        bb, tb = np.mean([r["boundary_bits"] for r in rs]), np.mean([r["total_bits"] for r in rs])
        me = np.mean([r["msg_error_mean"] for r in rs])
        stats.append((cond, np.mean(loss), np.mean([r["msg_error_cutsum"] for r in rs])))
        lines.append(f"| {cond['name']} | {cond['rank'] if cond['rank'] < 16 else ('-' if cond['name'].startswith('central') else 'all')} | {cond['bits']} | {np.mean(f):.4f} "
                     f"({min(f):.4f}-{max(f):.4f}) | {np.median(f):.4f} | "
                     f"{np.mean([r['per_site_fidelity'] for r in rs]):.5f} | {np.mean(loss):.4f} ({max(loss):.4f}) | "
                     f"{sum(x > args.delta for x in loss)}/{len(loss)} | {me:.2e} | "
                     f"{bb:,.0f} | {tb:,.0f} | {np.mean([r['seconds'] for r in rs]):.0f} |")
        if cond["name"] in REFERENCES:
            continue
        if np.mean(loss) <= args.delta:
            ok.append((bb, tb, cond["name"]))
        if max(loss) <= args.delta:
            robust.append((bb, tb, cond["name"]))
    cut_f = []
    for seed in args.seeds:                                # best possible at the relay's own bond sizes
        cand = G.load_mps(out / "runs" / f"{ref}-s{seed}" / "candidate.npz")
        cut_f.append(target.fidelity(type(target)(truncate_mps(target.tensors,
                                                                [t.shape[2] for t in cand.tensors[:-1]]))))
    lines.append(f"| truth cut to the {ref} fit's bonds | - | - | {np.mean(cut_f):.4f} ({min(cut_f):.4f}-"
                 f"{max(cut_f):.4f}) | {np.median(cut_f):.4f} | {np.mean(cut_f) ** (1 / args.n):.5f} | - | - | - | - | - | - |")
    if diag:
        lines += ["", "Diagnostics (after freezing). Excess training loss = fit's objective minus the true state's, on the "
                  "same data (exact data: > 0 means the optimizer stopped short of the truth; about 0 with low fidelity "
                  f"means the data do not single out the state). Held-out = mean KL on {args.L + 1}-site data never used.",
                  "", "| condition | fidelity mean | excess training loss mean (min-max) | held-out KL mean |", "|---|---|---|---|"]
        for cond in conditions(args):
            rs = by[cond["name"]]
            x = [r["excess_train_loss"] for r in rs]
            lines.append(f"| {cond['name']} | {np.mean([r['fidelity'] for r in rs]):.4f} | {np.mean(x):.2e} "
                         f"({min(x):.1e} to {max(x):.1e}) | {np.mean([r['heldout_kl'] for r in rs]):.2e} |")
        lines.append(f"| truth | 1 | 0 (truth's own loss {diag['nll_truth']:.6f}) | 0 |")
    cmin = min(ok) if ok else None
    rmin = min(robust) if robust else None
    # Exact Schmidt spectrum of the target at the middle cut (privileged; context for step 3)
    from quantum_swarms.local_relay import strips
    k = args.L
    cuts = sorted({c for s0, e0 in strips(args.n, args.width, args.overlap)
                   for c in (max(0, s0 - k + 1), min(args.n - 1, e0 + k - 1) + 1) if 0 < c < args.n})
    cut_tail = {}
    for c in cuts:                                         # target Schmidt weights at each message cut
        _, lam, *_ = schmidt_gauge(target.tensors, c, c)
        q = np.sort(lam**2)[::-1]
        cut_tail[c] = {r: float(q[r:].sum()) for r in args.ranks if 0 < r < len(q)}
    left, lam, *_ = schmidt_gauge(target.tensors, args.n // 2, args.n // 2)
    p = np.sort(lam**2)[::-1]
    import families
    props = families.properties(target.tensors, p)
    G.write_json(out / "target-properties.json", props)
    tail = {r: float(p[r:].sum()) for r in args.ranks if 0 < r < len(p)}
    fold = out / "runs" / f"{ref}-s{args.seeds[0]}"
    bonds = [t.shape[2] for t in G.load_mps(fold / "candidate.npz").tensors[:-1]]
    kind = "exact" if args.data == "exact" else f"finite-shot ({args.copies} copies per pattern)"
    kind += (f"; target {args.target}" + {"ising": f" g={args.g:g}", "xxz": f" Delta={args.anisotropy:g}",
                                          "rfising": f" m={args.field_mean:g} w={args.disorder:g} seed {args.target_seed}",
                                          "quench": f" t={args.time:g}",
                                          "random": f" bond {args.target_bond} seed {args.target_seed}"}[args.target]
             + f" (entropy at middle cut {props['entropy_mid']:.3f} bits, correlation length "
             + f"{format(props['corr_length'], '.2f') if props['corr_length'] is not None else 'not estimated'} sites, target max bond {props['max_bond']})")
    text = (f"SIMULATED. Fidelity = whole-state |<target|fit>|^2; per-site fidelity = fidelity^(1/N). N = {args.n}, {kind} {args.L}-site data, bond {args.bond}, stretches "
            f"{args.width}/{args.overlap}, {args.passes} passes, seeds {args.seeds}, {args.gauge} gauge. "
            f"Only boundary messages vary. Bond cap {args.bond}; bonds actually used by the fitted chain (seed "
            f"{args.seeds[0]}): {bonds}.\n\n" + "\n".join(lines) +
            f"\n\nFull-information relay: mean fidelity {full:.4f}. Within delta = {args.delta}: "
            + (f"fewest boundary bits {cmin[0]:,.0f} ({cmin[2]}); total bits then {cmin[1]:,.0f}."
               if cmin else "no compressed condition stays within delta.")
            + " Every seed within delta (paired): "
            + (f"fewest boundary bits {rmin[0]:,.0f} ({rmin[2]}); total bits then {rmin[1]:,.0f}."
               if rmin else "none.")
            + " Bits are a modelled payload (values x bits + kept indices), not serialized bytes."
            + "\n\nTarget Schmidt weights discarded at the middle cut if only the top r are kept: "
            + ", ".join(f"r={r}: {v:.2e}" for r, v in tail.items())
            + "\n\nTarget weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), "
            + "summed over those cuts: "
            + ", ".join(f"r={r}: {sum(cut_tail[c].get(r, 0.0) for c in cuts):.2e}" for r in args.ranks if r > 0)
            + "\nPer cut: " + "; ".join(f"c={c}: " + ", ".join(f"r{r} {v:.1e}" for r, v in cut_tail[c].items())
                                         for c in cuts)
            + f"\n\nLaw check: {len(cuts)} message cuts {cuts}. For rank cuts (full precision), "
            + "paired loss / (sum over cuts of the mean message error at that cut): "
            + ", ".join(f"{c['name']} {left_dim / m:.2f} (sum {m:.1e})" for c, left_dim, m in stats
                        if 0 < c["rank"] < 16 and c["bits"] == 64 and m > 1e-12)
            + ". A value that stays the same across ranks, data and settings supports loss ~ constant x (sum "
            + "over cuts of the weight dropped); the analogous bound for cutting an MPS would allow at most 2."
            + "\n\nMessage error = trace distance between the true and the sent message, averaged over all "
            + "messages of all turns (for a rank cut, the model's own Schmidt weight dropped).\n")
    (out / "comm-summary.md").write_text(text)
    print("\n" + text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_run"))
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--out", type=Path, help="default experiments/runs/benchmark-comm-step1-<data>")
    ap.add_argument("--data", choices=("exact", "shots"), default="exact",
                    help="exact two-site probabilities, or simulated shots (data seed 0)")
    ap.add_argument("--gauge", choices=("original", "schmidt"), default="original",
                    help="original: messages converted into Hans's gauge, chain untouched (default); "
                         "schmidt: chain rewritten into Schmidt form each turn")
    ap.add_argument("--copies", type=int, default=1000,
                    help="shots: copies per periodic Pauli pattern (9 patterns for L=2)")
    ap.add_argument("--n", type=int, default=22)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--bond", type=int, default=16)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--ranks", default="0,1,2,3,4", help="boundary ranks to test")
    ap.add_argument("--grow", type=int, default=0, help="pad the data-built start to this bond (0: off)")
    ap.add_argument("--central-iters", type=int, default=2000, help="iterations of the central control fit")
    ap.add_argument("--target", choices=("ising", "random", "xxz", "rfising", "quench"), default="ising")
    ap.add_argument("--g", type=float, default=1.0, help="ising / quench: transverse field (1 = critical)")
    ap.add_argument("--anisotropy", type=float, default=1.0, help="xxz: ZZ anisotropy Delta")
    ap.add_argument("--disorder", type=float, default=0.5, help="rfising: fields uniform in [m-w, m+w]")
    ap.add_argument("--field-mean", type=float, default=1.5, help="rfising: mean field m")
    ap.add_argument("--time", type=float, default=1.0, help="quench: evolution time")
    ap.add_argument("--hz", type=float, default=0.0, help="quench: longitudinal field (0 = integrable)")
    ap.add_argument("--quench-max-bond", type=int, default=64, help="quench: bond cap of the exact time evolution")
    ap.add_argument("--target-bond", type=int, default=4, help="random target: bond size")
    ap.add_argument("--target-seed", type=int, default=0, help="random target: seed")
    ap.add_argument("--runs-root", default=str(Path("experiments") / "runs"))
    ap.add_argument("--diagnose", action="store_true", help="score excess training loss and held-out KL")
    ap.add_argument("--skip-full", action="store_true", help="do not run the full relay (needs --only)")
    ap.add_argument("--only", help="comma list of conditions to run (original and full always run)")
    ap.add_argument("--cond")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.only = [x for x in a.only.split(",") if x] if a.only else None
        a.ranks = [int(x) for x in a.ranks.split(",")]
        if a.out is None:
            tag = ("exact" if a.data == "exact" else f"shots{a.copies}") + ("-schmidt" if a.gauge == "schmidt" else "")
            extra = [f"{name}{getattr(a, name)}" for name, default in (("n", 22), ("width", 6), ("overlap", 2),
                     ("passes", 40), ("iters", 100), ("bond", 16), ("L", 2)) if getattr(a, name) != default]
            tag += "".join("-" + x for x in extra)
            if a.grow:
                tag += f"-grow{a.grow}"
            prefix = {"random": f"random{a.target_bond}s{a.target_seed}", "xxz": f"xxz-d{a.anisotropy:g}",
                      "rfising": f"rfising-m{a.field_mean:g}w{a.disorder:g}s{a.target_seed}", "quench": f"quench-t{a.time:g}" + (f"-g{a.g:g}" if a.g != 1.0 else "") + (f"-hz{a.hz:g}" if a.hz else "")
                      + (f"-tb{a.quench_max_bond}" if a.quench_max_bond != 64 else ""),
                      "ising": f"ising-g{a.g:g}" if a.g != 1.0 else ""}[a.target]
            tag = f"{prefix}-{tag}" if prefix else tag
            a.out = Path(a.runs_root) / f"benchmark-comm-{tag}"
        a.out = a.out.resolve()
        a.seeds = [int(x) for x in a.seeds.split(",")]
        if a.action == "_run":
            return run_one(a.out, json.loads(a.cond), a.seed, a)
        a.out.mkdir(parents=True, exist_ok=True)
        G.write_json(a.out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
        t0 = time.monotonic()
        tdir = a.out / f"N{a.n}"                               # trusted lab step: make the hidden state
        if not (a.target == "ising" and a.g == 1.0) and not (tdir / "trusted-target.npz").exists():
            tdir.mkdir(parents=True, exist_ok=True)
            if a.target == "random":
                arrays, info = random_target(a.n, a.target_bond, a.target_seed), {"bond": a.target_bond}
            else:
                import families
                arrays, info = families.make(a.target, a.n, a)
            G.save_mps(tdir / "trusted-target.npz", arrays)
            G.write_json(tdir / "trusted-target.json", {**info, "kind": a.target, "n": a.n, "g": a.g,
                                                        "anisotropy": a.anisotropy, "disorder": a.disorder, "field_mean": a.field_mean, "time": a.time, "hz": a.hz,
                                                        "seed": a.target_seed})
        G.prepare(a.out, a.n, 1.0, 16, [a.data], [a.L], [0], 4000 if a.data == "exact" else a.copies)
        common = ["--hans", str(a.hans), "--out", str(a.out), "--n", str(a.n), "--L", str(a.L),
                  "--data", a.data, "--copies", str(a.copies), "--gauge", a.gauge,
                  "--bond", str(a.bond), "--width", str(a.width), "--overlap", str(a.overlap),
                  "--passes", str(a.passes), "--iters", str(a.iters), "--ranks", ",".join(map(str, a.ranks)),
                  "--grow", str(a.grow), "--central-iters", str(a.central_iters), "--target", a.target,
                  "--target-bond", str(a.target_bond), "--target-seed", str(a.target_seed),
                  *(["--skip-full"] if a.skip_full else []),
                  "--g", str(a.g), "--anisotropy", str(a.anisotropy), "--disorder", str(a.disorder), "--field-mean", str(a.field_mean), "--time", str(a.time),
                  "--hz", str(a.hz), "--quench-max-bond", str(a.quench_max_bond)]
        cmds = [(f"{c['name']}-s{s}", [sys.executable, str(Path(__file__).resolve()), "_run", *common,
                                       "--cond", json.dumps(c), "--seed", str(s)])
                for c in conditions(a) for s in a.seeds
                if not (a.out / "runs" / f"{c['name']}-s{s}" / "fixed.json").exists()]
        print(f"{len(cmds)} relay runs, {a.jobs} at a time", flush=True)
        G.launch(cmds, a.jobs, 1, a.out / "logs")
        score(a.out, a)
        print(f"total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


if __name__ == "__main__":
    main()

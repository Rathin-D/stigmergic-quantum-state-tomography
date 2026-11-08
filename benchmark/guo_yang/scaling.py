"""Scaling of the swarm relay with chain length and with the number of stitchers working at the same time
(SIMULATED). For the Brev runs (500-1,000 qubits) and a first check on a laptop.

For each N: build the target (Ising, XXZ or random MPS), its k-site window tables (exact, or multinomial shots per
window and setting), the usual data-built start, then
  central      one fit on all windows (JAX may use every core: the "one big machine" baseline);
  relay-P      the relay with P stitchers working at the same time (P = 1, 2, 4, ...). Each pass updates the even
               stretches together, then the odd stretches together (red-black order, as in parallel DMRG); each
               stitcher gets exact boundary messages computed from the current chain and fits only its own
               windows, single-threaded, in its own process. Early stop when a full pass lowers the training loss
               by less than --tol per shot.
Reported (frozen before scoring): whole-state and per-site fidelity with the target, training loss minus the
target's, held-out KL on (k+1)-site windows, wall time, passes, and for the relay the time spent inside stitchers.

Usage (repo root):
  python benchmark/guo_yang/scaling.py --hans ../hans --target ising --g 1.5 --L 2 --ns 64,128 --workers 1,2,4
Output: experiments/runs/scaling/<label>/summary.md and results.json (finished (N, method) pairs are reused).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gy_benchmark as G  # noqa: E402

_HANS = None


def _init_worker(hans):
    """Each stitcher process: single-threaded JAX on the CPU, Hans's package on the path."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, str(HERE))
    G.use_hans(Path(hans))
    G.enable_two_site_windows()


def _fit(packet, iters):
    from quantum_swarms.window_fit import fit_block

    t0 = time.monotonic()
    core, work = fit_block(packet, maxiter=iters, maxfun=int(1.5 * iters))
    return [np.asarray(t) for t in core], time.monotonic() - t0, work.get("nit", 0)


def envs(chain):
    """Normalized left and right environments of the chain (the same normalization as Hans's boundary messages)."""
    import mixed_fit as M

    T = M.as4(chain)
    return M.left_envs(T), M.right_envs(T)


def parallel_relay(start, counts, width, overlap, passes, iters, tol, pool, workers, min_passes=4):
    """Red-black relay: all even stretches in parallel, then all odd stretches; returns (chain, info)."""
    from quantum_swarms.local_relay import strips
    from quantum_swarms.window_fit import WindowPacket

    chain = [np.array(t, dtype=complex, copy=True) for t in start]
    k = int(np.log2(counts.shape[2]))
    n = len(chain)
    plan = strips(n, width, overlap)
    colours = [list(range(0, len(plan), 2)), list(range(1, len(plan), 2))]
    history, inside, t0 = [], 0.0, time.monotonic()
    for p in range(passes):
        for colour in colours:
            L, R = envs(chain)
            jobs = []
            for w in colour:
                s, e = plan[w]
                a, b = max(0, s - k + 1), min(n - 1, e + k - 1)
                windows = tuple(range(max(0, s - k + 1), min(e, n - k) + 1))
                packet = WindowPacket(n, s, e, a, tuple(chain[a:b + 1]), windows, counts[list(windows)],
                                      L[a], R[b + 1])
                jobs.append((s, e, pool.submit(_fit, packet, iters) if pool else None, packet))
            for s, e, fut, packet in jobs:
                core, sec, _ = fut.result() if fut else _fit(packet, iters)
                inside += sec
                chain[s:e + 1] = [np.array(t, dtype=complex) for t in core]
        history.append(nll(chain, counts))
        if tol is not None and len(history) >= min_passes and history[-2] - history[-1] < tol:
            break
    return chain, {"passes_done": p + 1, "stretches": len(plan), "train_loss_per_pass": history,
                   "seconds": time.monotonic() - t0, "seconds_inside_stitchers": inside, "workers": workers}


def nll(chain, counts):
    import mixed_fit as M

    p = M.tables(chain, int(np.log2(counts.shape[2])))
    return float(-(counts * np.log(np.clip(p, 1e-12, None))).sum() / counts.sum())


def build(a, n):
    """Target, training tables, held-out tables (k+1), start; cached per N."""
    import comm_test as C
    import families
    import mixed_fit as M
    from quantum_swarms.constructive_init import initialize_from_counts

    d = a.out / f"N{n}"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "data.npz").exists():
        t0 = time.monotonic()
        if a.target == "random":
            target = C.random_target(n, a.target_bond, a.target_seed)
        elif a.target == "ising":
            target, _ = families.ising(n, a.g)
        else:
            target, _ = families.xxz(n, a.anisotropy)
        target = [np.asarray(t, dtype=complex) for t in target]
        probs = M.tables(target, a.L)
        held = M.tables(target, a.L + 1)
        if a.data == "exact":
            counts = probs * a.copies
        elif a.data == "register":
            # whole-register shots (as on hardware): every copy measures ALL qubits in one of the 3^L periodic Pauli
            # patterns; every window's counts come from those same shots (overlapping windows share shots)
            from quantum_swarms.parallel_readout import FullRegisterLab, marginal_counts, periodic_patterns
            patterns = periodic_patterns(n, a.L)
            lab = FullRegisterLab(target, len(patterns) * int(a.copies),
                                  int(np.random.SeedSequence([a.data_seed, n, 4471]).generate_state(1)[0]))
            counts = np.zeros(probs.shape, dtype=float)
            for pattern in patterns:
                counts += marginal_counts(lab.measure(pattern, int(a.copies))["bits"], pattern, a.L)
        else:
            rng = np.random.default_rng([a.data_seed, n])
            counts = np.array([[rng.multinomial(a.copies, p / p.sum()) for p in row] for row in probs], dtype=float)
        start, _ = initialize_from_counts(counts, bond=a.bond, seed=0, retained_rank=4 if a.L >= 3 else None,
                                          max_sweeps=4)
        from joshi_sweep import pad_bond
        start = pad_bond(start, a.bond, 0)        # the data-built start can have bonds well below --bond
        G.save_mps(d / "target.npz", target)
        G.save_mps(d / "start.npz", start)
        np.savez_compressed(d / "data.npz", counts=counts, held=held)
        G.write_json(d / "build.json", {"n": n, "seconds": time.monotonic() - t0})
    with np.load(d / "data.npz") as z:
        counts, held = z["counts"], z["held"]
    return [np.asarray(t) for t in G.load_mps(d / "target.npz").tensors], counts, held, \
        [np.asarray(t) for t in G.load_mps(d / "start.npz").tensors]


def score(target, chain, counts, held):
    import mixed_fit as M

    f = M.fidelity_with_pure(chain, target)        # scaled site by site: no overflow at large N
    n = len(target)
    p_fit = M.tables(chain, int(np.log2(held.shape[2])))
    kl = float(np.mean(np.sum(held * (np.log(np.clip(held, 1e-300, None)) - np.log(np.clip(p_fit, 1e-12, None))), axis=2)))
    return {"fidelity": float(f), "per_site": float(max(f, 1e-300) ** (1 / n)),
            "excess_train_loss": nll(chain, counts) - nll(target, counts), "heldout_kl": kl}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=Path("../hans"))
    ap.add_argument("--target", choices=("ising", "xxz", "random"), default="ising")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--anisotropy", type=float, default=1.0)
    ap.add_argument("--target-bond", type=int, default=4)
    ap.add_argument("--target-seed", type=int, default=0)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--ns", default="64,128")
    ap.add_argument("--workers", default="1,2,4", help="numbers of stitchers working at the same time")
    ap.add_argument("--data", choices=("exact", "shots", "register"), default="exact",
                    help="shots: each window sampled on its own; register: whole-register shots shared by all windows")
    ap.add_argument("--copies", type=float, default=1e6, help="shots per window and setting (exact: weight)")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--bond", type=int, default=16)
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--central-iters", type=int, default=20000)
    ap.add_argument("--skip-central", action="store_true")
    ap.add_argument("--skip-relay", action="store_true", help="central fit only (used by frozen_speedup.py)")
    ap.add_argument("--central-max-n", type=int, default=100000, help="skip the central fit above this N")
    ap.add_argument("--build-only", action="store_true",
                    help="only build and save targets, data and starts (e.g. on a laptop before renting a machine)")
    ap.add_argument("--rescore", action="store_true", help="recompute the scores of finished fits from saved chains")
    ap.add_argument("--label")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    G.use_hans(a.hans)
    G.enable_two_site_windows()
    label = a.label or (f"{a.target}" + (f"-g{a.g:g}" if a.target == "ising" else "")
                        + (f"-d{a.anisotropy:g}" if a.target == "xxz" else "")
                        + (f"-b{a.target_bond}s{a.target_seed}" if a.target == "random" else "")
                        + f"-L{a.L}-{a.data}-w{a.width}")
    a.out = (a.out or Path("experiments") / "runs" / "scaling" / label).resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    res_file = a.out / "results.json"
    rows = json.loads(res_file.read_text()) if res_file.exists() else []
    if a.rescore:
        for r in rows:
            d = a.out / f"N{r['n']}"
            target = [np.asarray(x) for x in G.load_mps(d / "target.npz").tensors]
            with np.load(d / "data.npz") as z:
                counts, held = z["counts"], z["held"]
            r.update(score(target, [np.asarray(x) for x in G.load_mps(d / f"{r['method']}.npz").tensors], counts, held))
        res_file.write_text(json.dumps(rows, indent=1))
    done = {(r["n"], r["method"]) for r in rows}
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    workers = [int(x) for x in a.workers.split(",")]
    pools = {}
    for n in [int(x) for x in a.ns.split(",")]:
        target, counts, held, start = build(a, n)
        if a.build_only:
            print(f"N={n}: built ({json.loads((a.out / f'N{n}' / 'build.json').read_text())['seconds']:.0f} s)", flush=True)
            continue
        methods = ([] if a.skip_central or n > a.central_max_n else ["central"]) + ([] if a.skip_relay else [f"relay-{w}" for w in workers])
        for m in methods:
            if (n, m) in done:
                continue
            t0 = time.monotonic()
            if m == "central":
                from quantum_swarms.window_fit import fit_global
                chain, info = fit_global([np.array(t, copy=True) for t in start], counts,
                                         maxiter=a.central_iters, maxfun=int(1.2 * a.central_iters))
                info = {"nit": info.get("nit"), "cap_reached": info.get("iteration_cap_reached")}
            else:
                w = int(m.split("-")[1])
                if w not in pools:                     # relay-1 also runs in a single-threaded worker process
                    pools[w] = ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn"),
                                                   initializer=_init_worker, initargs=(str(a.hans.resolve()),))
                chain, info = parallel_relay(start, counts, a.width, a.overlap, a.passes, a.iters, a.tol,
                                             pools.get(w), w)
            sec = time.monotonic() - t0
            G.save_mps(a.out / f"N{n}" / f"{m}.npz", chain)
            r = {"n": n, "method": m, "seconds": sec, **info,
                 **score(target, chain, counts, held)}
            rows.append(r)
            res_file.write_text(json.dumps(rows, indent=1))
            print(f"N={n} {m}: per-site {r['per_site']:.6f}, fidelity {r['fidelity']:.4f}, held-out KL "
                  f"{r['heldout_kl']:.2e}, {sec:.0f} s", flush=True)
    for p in pools.values():
        p.shutdown()
    if a.build_only:
        return
    lines = [f"SIMULATED scaling: target {label}; exact = Born tables, shots = multinomial per window and setting "
             f"({a.copies:g} shots). Bond {a.bond}, stretches {a.width}/{a.overlap}, relay early stop {a.tol:g} per "
             "shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all "
             f"threads. Machine: {os.uname().sysname} {os.uname().machine}, {os.cpu_count()} logical cores.", "",
             "| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    base = {r["n"]: r["seconds"] for r in rows if r["method"] == "relay-1"}
    for r in sorted(rows, key=lambda r: (r["n"], r["method"] != "central", int(r["method"].split("-")[1]) if "-" in r["method"] else 0)):
        sp = f"{base[r['n']] / r['seconds']:.2f}" if r["method"].startswith("relay") and r["n"] in base else "-"
        lines.append(f"| {r['n']} | {r['method']} | {r['per_site']:.6f} | {r['fidelity']:.4f} | {r['excess_train_loss']:.1e} | "
                     f"{r['heldout_kl']:.1e} | {r.get('passes_done', '-')} | {r['seconds']:.0f} | "
                     f"{r.get('seconds_inside_stitchers', 0):.0f} | {sp} |")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

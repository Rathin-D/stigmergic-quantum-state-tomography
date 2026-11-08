"""Time to equal accuracy on the critical XXZ chain (SIMULATED): is the relay really faster at the SAME accuracy?

Uses a finished scaling.py run folder (default: XXZ Delta = 0.5, N = 1,024, where the relay took about 2 minutes
and the central fit 2.2 hours but ended more accurate). Nothing is rebuilt: the same target, data and start.

  central   the central fit again from the usual start, with its accuracy recorded along the way;
  polish    the central fit started from the relay's answer (relay + short global fit).

Both use the same optimizer and settings as scaling.py's central fit (L-BFGS-B, 20,000 iterations max, all
threads). Every iteration the training loss is logged; at checkpoints (5, 10, 20, 40 ... s of fit time, then every
--every s) the chain is scored: per-site fidelity, excess training loss, held-out KL. The scoring only watches the
fit (it never feeds back into it) and its time is taken off the clock.

Reported: the time each fit needs to reach (a) the relay's accuracy and (b) the old central fit's final accuracy,
measured two ways: per-site fidelity (needs the true state) and excess training loss (needs only the data).

Usage (repo root, Mac):
  python benchmark/guo_yang/time_to_accuracy.py --hans ../hans
Output: experiments/runs/scaling/<run>/time-to-accuracy/{curve-<mode>.json, summary.md}
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gy_benchmark as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=Path("../hans"))
    ap.add_argument("--run", type=Path, default=Path("experiments/runs/scaling/xxz-d0.5-L2-exact-w12"))
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--relay", default="relay-12", help="which relay result to start the polish from")
    ap.add_argument("--modes", default="relay,polish,central",
                    help="relay = time the same relay again in this session (same machine load as the others)")
    ap.add_argument("--maxiter", type=int, default=20000)
    ap.add_argument("--every", type=float, default=60.0, help="seconds of fit time between checkpoints (late)")
    a = ap.parse_args()
    G.use_hans(a.hans)
    G.enable_two_site_windows()
    import scaling as S
    from quantum_swarms import window_fit as W
    from scipy.optimize import minimize

    run = a.run.resolve()
    d = run / f"N{a.n}"
    rows = json.loads((run / "results.json").read_text())
    old = {r["method"]: r for r in rows if r["n"] == a.n}
    if a.relay not in old or "central" not in old:
        sys.exit(f"need finished '{a.relay}' and 'central' rows for N = {a.n} in {run / 'results.json'}")
    relay, central_old = old[a.relay], old["central"]
    target = [np.asarray(t) for t in G.load_mps(d / "target.npz").tensors]
    with np.load(d / "data.npz") as z:
        counts, held = z["counts"], z["held"]
    starts = {"central": [np.asarray(t) for t in G.load_mps(d / "start.npz").tensors],
              "polish": [np.asarray(t) for t in G.load_mps(d / f"{a.relay}.npz").tensors]}
    out = run / "time-to-accuracy"
    out.mkdir(exist_ok=True)
    goals = {"relay": (relay["per_site"], relay["excess_train_loss"]),
             "old central": (central_old["per_site"], central_old["excess_train_loss"])}
    print(f"relay ({a.relay}): per-site {relay['per_site']:.6f}, excess loss {relay['excess_train_loss']:.2e}, "
          f"{relay['seconds']:.0f} s; old central: per-site {central_old['per_site']:.6f}, excess loss "
          f"{central_old['excess_train_loss']:.2e}, {central_old['seconds']:.0f} s", flush=True)

    results = {}
    for mode in a.modes.split(","):
        f = out / f"curve-{mode}.json"
        if f.exists():
            results[mode] = json.loads(f.read_text())
            print(f"{mode}: already done, reusing {f}", flush=True)
            continue
        if mode == "relay":
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            w = int(a.relay.split("-")[1])
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn"), initializer=S._init_worker,
                                     initargs=(str(a.hans.resolve()),)) as pool:
                t0 = time.perf_counter()
                chain, info = S.parallel_relay(starts["central"], counts, 12, 2, 40, 300, 1e-7, pool, w)
                sec = time.perf_counter() - t0
            sc = S.score(target, chain, counts, held)
            log = {"mode": "relay", "seconds": sec, "passes": info.get("passes_done"), **sc}
            f.write_text(json.dumps(log))
            results["relay"] = log
            print(f"relay again: {sec:.0f} s (old {relay['seconds']:.0f} s), per-site {sc['per_site']:.6f}", flush=True)
            continue
        arrays = W._chain([np.array(t, copy=True) for t in starts[mode]], open_boundary=True)
        c, _ = W.checked_counts(counts, len(arrays), positive=True)
        packet = W.make_local_packet(arrays, c, 0, len(arrays) - 1)
        problem = W.WindowLikelihood(packet)
        log = {"mode": mode, "iters": [], "checkpoints": []}
        clock = {"t0": time.perf_counter(), "paused": 0.0, "next": 5.0, "it": 0}

        def fit_time():
            return time.perf_counter() - clock["t0"] - clock["paused"]

        def checkpoint(x, it, final=False):
            t = fit_time()
            p0 = time.perf_counter()
            sc = S.score(target, list(problem.tensors(x)), counts, held)
            clock["paused"] += time.perf_counter() - p0
            log["checkpoints"].append({"fit_s": t, "iteration": it, "final": final, **sc})
            print(f"  {mode} {t:7.0f} s  it {it:5d}  per-site {sc['per_site']:.6f}  excess loss "
                  f"{sc['excess_train_loss']:.2e}  held-out KL {sc['heldout_kl']:.2e}", flush=True)
            f.write_text(json.dumps(log))

        def callback(intermediate_result):
            clock["it"] += 1
            log["iters"].append([fit_time(), float(intermediate_result.fun)])
            if fit_time() >= clock["next"]:
                checkpoint(intermediate_result.x, clock["it"])
                clock["next"] = min(2 * clock["next"], clock["next"] + a.every)

        print(f"{mode}: start (score of the start below)", flush=True)
        checkpoint(problem.initial_vector, 0)
        clock["t0"], clock["paused"] = time.perf_counter(), 0.0
        res = minimize(problem.value_and_grad, problem.initial_vector, method="L-BFGS-B", jac=True,
                       callback=callback, options=W._limits(a.maxiter, int(1.2 * a.maxiter)))
        log.update(total_fit_s=fit_time(), nit=int(res.nit), message=str(res.message),
                   cap_reached=int(res.nit) >= a.maxiter)
        checkpoint(res.x, int(res.nit), final=True)
        G.save_mps(out / f"{mode}.npz", list(problem.tensors(res.x)))
        results[mode] = log

    def first(log, key, goal, higher):
        for cp in log["checkpoints"]:
            if (cp[key] >= goal) if higher else (cp[key] <= goal):
                return cp["fit_s"]
        return None

    relay_s = results["relay"]["seconds"] if "relay" in results else relay["seconds"]

    def s(x):
        return "not reached" if x is None else f"{x:.0f} s"

    L = [f"# Time to equal accuracy (SIMULATED), {run.name}, N = {a.n}", "",
         f"Relay ({a.relay}): per-site {relay['per_site']:.6f}, excess training loss "
         f"{relay['excess_train_loss']:.2e}, {relay['seconds']:.0f} s. Old central fit: per-site "
         f"{central_old['per_site']:.6f}, excess training loss {central_old['excess_train_loss']:.2e}, "
         f"{central_old['seconds']:.0f} s. Times below are fit times (scoring excluded, compile included); a time "
         "is the first checkpoint at or past the goal, so it is accurate to the checkpoint spacing.", "",
         "| fit | goal | by per-site fidelity (uses the true state) | by excess training loss (data only) | "
         "final per-site | final excess loss | total fit s | iterations |", "|---|---|---|---|---|---|---|---|"]
    for mode, log in results.items():
        if mode == "relay":
            L.append(f"| relay timed again here | - | - | - | {log['per_site']:.6f} | {log['excess_train_loss']:.2e} | "
                     f"{log['seconds']:.0f} | {log['passes']} passes |")
            continue
        fin = log["checkpoints"][-1]
        for g, (ps, ex) in goals.items():
            L.append(f"| {mode} | reach {g} | {s(first(log, 'per_site', ps, True))} | "
                     f"{s(first(log, 'excess_train_loss', ex, False))} | {fin['per_site']:.6f} | "
                     f"{fin['excess_train_loss']:.2e} | {log['total_fit_s']:.0f} | {log['nit']} |")
    L += ["", "Reading:"]
    if "central" in results:
        t = first(results["central"], "per_site", goals["relay"][0], True)
        L.append(f"- Speed-up at the relay's accuracy: central needs {s(t)} to reach what the relay reached in "
                 f"{relay_s:.0f} s" + (f" -> {t / relay_s:.1f}x." if t else "."))
    if "polish" in results:
        t = first(results["polish"], "per_site", goals["old central"][0], True)
        tot = None if t is None else relay_s + t
        cen = results["central"]["total_fit_s"] if "central" in results else central_old["seconds"]
        L.append(f"- Relay + polish to the old central fit's accuracy: {relay_s:.0f} s + {s(t)}"
                 + (f" = {tot:.0f} s vs {cen:.0f} s for the central fit alone -> {cen / tot:.1f}x." if tot else "."))
    L.append("- All times in this table come from one session on one machine (keep it otherwise idle).")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

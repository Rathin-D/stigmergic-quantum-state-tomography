"""Large-system central/relay comparison with frozen inputs and charged CPU work."""
# isort: skip_file

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from integrated_screen import ENGINE, ENGINE_COMMIT, ROOT, Limit, load, optimize, save, sha, write

import numpy as np
from dense_block_fit import DenseObjective, SweepCache, WindowLikelihood
from quantum_swarms._window_widths import allow_two_site_windows
from quantum_swarms.constructive_init import initialize_from_counts
from quantum_swarms.local_relay import strips

METHODS = ("whole", "full_blocks", "live_blocks", "serial_relay", "parallel_relay")
STOP = None
LOCAL_ITERS, PASS_LIMIT, WHOLE_ITERS = 30, 4, 4000


def provenance():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True).strip()
    if commit != ENGINE_COMMIT:
        raise RuntimeError("Use the frozen numerical dependency")
    names = ["paper/revision/scripts/large_block_benchmark.py", "paper/revision/scripts/dense_block_fit.py",
             "paper/revision/scripts/integrated_screen.py", "paper/revision/LARGE_BLOCK_PROTOCOL.md",
             "benchmark/guo_yang/families.py", "benchmark/guo_yang/mixed_fit.py",
             "benchmark/guo_yang/joshi_sweep.py"]
    return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "engine_commit": commit, "source_sha256": {name: sha(ROOT / name) for name in names},
            "engine_source_sha256": {str(p.relative_to(ENGINE)): sha(p)
                                      for p in (ENGINE / "src/quantum_swarms").glob("*.py")},
            "affinity": sorted(os.sched_getaffinity(0)), "load": os.getloadavg()}


def prepare(folder, family, n):
    folder.mkdir(parents=True, exist_ok=False)
    source = provenance()
    cpu, wall = time.process_time(), time.monotonic()
    sys.path.insert(1, str(ROOT / "benchmark/guo_yang"))
    import families
    import mixed_fit as M
    from joshi_sweep import pad_bond

    target, info = families.ising(n, 1.5) if family == "ising" else families.xxz(n, 1.5)
    counts = M.tables(target, 2) * 1e6
    held = M.tables(target, 3)
    save(folder / "trusted-reference.npz", target)
    np.savez_compressed(folder / "counts.npz", counts=counts)
    np.savez_compressed(folder / "trusted-evaluation.npz", probabilities=held)
    with allow_two_site_windows():
        start, init = initialize_from_counts(counts, bond=16, retained_rank=None, seed=0, max_sweeps=4)
    seed = int(np.random.SeedSequence([20261110, 4, n, int(family == "xxz")]).generate_state(1)[0])
    start = pad_bond(start, 16, seed)
    save(folder / "initial.npz", start)
    write(folder / "preparation.json", {"kind": "SIMULATED_EXACT_PROBABILITY", "physical_copies": 0,
          "family": family, "n": n, "measurement_window": 2, "model_cap": 16,
          "target_preparation": info, "initialization": init, "padding_seed": seed,
          "rng_scheme": "split_v1", "data_weight_per_basis": 1e6,
          "actual_target_max_bond": max(t.shape[-1] for t in target),
          "actual_start_shapes": [list(t.shape) for t in start],
          "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.monotonic() - wall,
          "source": source, "input_sha256": {name: sha(folder / name) for name in
              ("counts.npz", "initial.npz", "trusted-reference.npz", "trusted-evaluation.npz")}})


def proc(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split(') ', 1)[1].split()
        seconds = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        rss = int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        return seconds, rss
    except (FileNotFoundError, ProcessLookupError):
        return 0., 0


class Meter:
    def __init__(self, limit):
        self.cpu, self.wall = time.process_time(), time.monotonic()
        self.limit, self.pids = limit, []
        self.peak_rss_sum = self.peak_worker_rss_sum = 0
        self.samples, self.last_sample = [], -1

    def used(self):
        children = [proc(pid) for pid in self.pids]
        own = time.process_time() - self.cpu
        _, own_rss = proc(os.getpid())
        workers_rss = sum(row[1] for row in children)
        self.peak_worker_rss_sum = max(self.peak_worker_rss_sum, workers_rss)
        self.peak_rss_sum = max(self.peak_rss_sum, own_rss + workers_rss)
        elapsed = time.monotonic() - self.wall
        if elapsed - self.last_sample >= 2:
            self.samples.append({"wall_seconds": elapsed, "parent_cpu_seconds": own,
                                 "workers_cpu_seconds": sum(row[0] for row in children),
                                 "rss_sum_bytes": own_rss + workers_rss, "load": list(os.getloadavg())})
            self.last_sample = elapsed
        return own + sum(row[0] for row in children)

    def exhausted(self):
        return self.used() >= self.limit


class Guard:
    def __init__(self, problem, check):
        self.problem, self.check = problem, check
        self.initial_vector = problem.initial_vector

    def value_and_grad(self, x):
        self.check()
        result = self.problem.value_and_grad(x)
        self.check()
        return result


def worker_init(cores, stop):
    global STOP
    STOP = stop
    os.sched_setaffinity(0, {cores.get()})


def local_fit(packet, iters):
    cpu, wall = time.process_time(), time.monotonic()
    with allow_two_site_windows():
        problem = WindowLikelihood(packet, eta=1e-9)

        def check():
            if STOP is not None and STOP.is_set():
                raise Limit

        guarded = Guard(problem, check)
        x, info = optimize(guarded, 1e6, maxiter=iters)
    return problem.tensors(x), {**info, "pid": os.getpid(), "total_cpu_seconds": time.process_time() - cpu,
          "total_wall_seconds": time.monotonic() - wall, "scope_sites": len(packet.tensors),
          "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def observed(chain, counts):
    p = DenseObjective(chain, counts).probabilities()
    return float(-np.sum(counts * np.log(p)) / counts.sum())


def fit(folder, method, cores, smoke=False):
    out = folder / method
    out.mkdir(exist_ok=False)
    source = provenance()
    prep = json.loads((folder / "preparation.json").read_text())
    n = prep["n"]
    limit = 90 if smoke else 60 * n / 256
    local_iters, passes, whole_iters = (2, 1, 2) if smoke else (LOCAL_ITERS, PASS_LIMIT, WHOLE_ITERS)
    meter = Meter(limit)
    chain = load(folder / "initial.npz")
    with np.load(folder / "counts.npz") as z:
        counts = z["counts"]
    initial_loss = observed(chain, counts)
    best_loss, best = initial_loss, [t.copy() for t in chain]
    history = [{"pass": 0, "training_nll": initial_loss, "cpu_seconds": meter.used(),
                "wall_seconds": time.monotonic() - meter.wall}]
    turns, payloads = [], []
    pool = None
    final_children_cpu = 0.
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    plan = strips(n, 12, 2)

    def check():
        if meter.exhausted():
            stop.set()
            raise Limit

    try:
        if method == "whole":
            problem = DenseObjective(chain, counts)
            x, info = optimize(Guard(problem, check), max(.001, limit - meter.used()), maxiter=whole_iters)
            chain = problem.tensors(x)
            turns.append(info)
            loss = observed(chain, counts)
            if loss < best_loss:
                best_loss, best = loss, chain
            history.append({"pass": 1, "training_nll": loss, "cpu_seconds": meter.used(),
                            "wall_seconds": time.monotonic() - meter.wall})
        else:
            if method == "parallel_relay":
                queue = ctx.Queue()
                for core in cores:
                    queue.put(core)
                pool = cf.ProcessPoolExecutor(max_workers=len(cores), mp_context=ctx,
                                             initializer=worker_init, initargs=(queue, stop))
            for sweep in range(passes):
                cache = SweepCache(chain)
                if method in ("live_blocks", "full_blocks"):
                    order = range(len(plan)) if sweep % 2 == 0 else reversed(range(len(plan)))
                    for block in order:
                        if meter.exhausted():
                            break
                        first, last = plan[block]
                        if method == "full_blocks":
                            problem = DenseObjective(chain, counts, first, last)
                            x, info = optimize(Guard(problem, check), max(.001, limit - meter.used()), maxiter=local_iters)
                            core = problem.tensors(x)
                            info.update(scope_sites=n)
                        else:
                            with allow_two_site_windows():
                                packet = cache.packet(chain, counts, first, last)
                                problem = WindowLikelihood(packet, eta=1e-9)
                            payloads.append(packet.payload)
                            x, info = optimize(Guard(problem, check), max(.001, limit - meter.used()), maxiter=local_iters)
                            core = problem.tensors(x)
                            info.update(scope_sites=len(packet.tensors))
                        chain[first:last + 1] = core
                        cache.changed(first, last)
                        turns.append({"pass": sweep + 1, "block": block, **info})
                else:
                    for parity in (0, 1):
                        cache = SweepCache(chain)
                        tasks = []
                        with allow_two_site_windows():
                            for block in range(parity, len(plan), 2):
                                first, last = plan[block]
                                packet = cache.packet(chain, counts, first, last)
                                tasks.append((block, first, last, packet))
                                payloads.append(packet.payload)
                        updates = []
                        if pool:
                            pending, cursor = {}, 0
                            while pending or cursor < len(tasks):
                                while cursor < len(tasks) and len(pending) < len(cores) and not meter.exhausted():
                                    task = tasks[cursor]
                                    future = pool.submit(local_fit, task[3], local_iters)
                                    pending[future] = task[:3]
                                    cursor += 1
                                meter.pids = [p.pid for p in pool._processes.values()]
                                if meter.exhausted():
                                    stop.set()
                                if not pending:
                                    break
                                done, _ = cf.wait(pending, timeout=.1, return_when=cf.FIRST_COMPLETED)
                                for future in done:
                                    block, first, last = pending.pop(future)
                                    core, info = future.result()
                                    updates.append((block, first, last, core))
                                    turns.append({"pass": sweep + 1, "block": block, **info})
                        else:
                            for block, first, last, packet in tasks:
                                if meter.exhausted():
                                    break
                                with allow_two_site_windows():
                                    problem = WindowLikelihood(packet, eta=1e-9)
                                x, info = optimize(Guard(problem, check), max(.001, limit - meter.used()), maxiter=local_iters)
                                updates.append((block, first, last, problem.tensors(x)))
                                turns.append({"pass": sweep + 1, "block": block,
                                              "scope_sites": len(packet.tensors), **info})
                        for _, first, last, core in sorted(updates):
                            chain[first:last + 1] = core
                        if meter.exhausted():
                            break
                loss = observed(chain, counts)
                if loss < best_loss:
                    best_loss, best = loss, [t.copy() for t in chain]
                history.append({"pass": sweep + 1, "training_nll": loss,
                                "cpu_seconds": meter.used(), "wall_seconds": time.monotonic() - meter.wall})
                save(out / f"pass-{sweep + 1}.npz", chain)
                print(json.dumps(history[-1]), flush=True)
                if meter.exhausted() or (sweep >= 1 and history[-2]["training_nll"] - loss < 1e-7):
                    break
    finally:
        if pool:
            meter.used()
            pool.shutdown(wait=True)
            children = resource.getrusage(resource.RUSAGE_CHILDREN)
            final_children_cpu = children.ru_utime + children.ru_stime
    save(out / "candidate.npz", best)
    own_cpu = time.process_time() - meter.cpu
    write(out / "fixed.json", {"method": method, "n": n, "family": prep["family"],
          "kind": "SIMULATED_EXACT_PROBABILITY", "physical_copies": 0,
          "smoke_fixture": smoke, "local_maxiter": local_iters, "max_sweeps": passes,
          "candidate_sha256": sha(out / "candidate.npz"), "source": source,
          "initial_sha256": sha(folder / "initial.npz"), "counts_sha256": sha(folder / "counts.npz"),
          "cpu_limit_seconds": limit, "parent_cpu_seconds": own_cpu,
          "children_cpu_seconds": final_children_cpu, "total_cpu_seconds": own_cpu + final_children_cpu,
          "wall_seconds": time.monotonic() - meter.wall, "history": history,
          "turns": turns, "blocks": len(plan), "completed_updates": len(turns),
          "initial_training_nll": initial_loss, "best_training_nll": best_loss,
          "peak_parent_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          "peak_aggregate_rss_bytes": meter.peak_rss_sum,
          "peak_workers_rss_bytes": meter.peak_worker_rss_sum,
          "packet_payloads": payloads, "host_samples": meter.samples,
          "logical_cpus_allowed": cores, "worker_count": len(cores) if pool else 0})


def score(folder):
    methods = [p for p in folder.iterdir() if p.is_dir() and (p / "fixed.json").exists()]
    frozen = {p.name: json.loads((p / "fixed.json").read_text()) for p in methods}
    for name, row in frozen.items():
        assert sha(folder / name / "candidate.npz") == row["candidate_sha256"]
    write(folder / "freeze.json", {"methods": {k: v["candidate_sha256"] for k, v in frozen.items()}})
    # Scoring begins only after every endpoint in the panel is frozen by the launcher.
    sys.path.insert(1, str(ROOT / "benchmark/guo_yang"))
    target = load(folder / "trusted-reference.npz")
    with np.load(folder / "trusted-evaluation.npz") as z:
        truth = z["probabilities"]
    from quantum_swarms.parallel_readout import _canonical_tensors

    rows = []
    for method, info in frozen.items():
        state = load(folder / method / "candidate.npz")
        p = DenseObjective(state, np.ones_like(truth)).probabilities()
        kl = float(np.sum(truth * (np.log(np.maximum(truth, 1e-300)) - np.log(p)), axis=2).mean())
        import quimb.tensor as qtn

        def qm(arrays):
            values = list(_canonical_tensors(arrays))
            return qtn.MatrixProductState([values[0][0], *values[1:-1], values[-1][:, :, 0]], shape='lpr')

        a, b = qm(target), qm(state)
        fidelity = float(abs(a.H @ b)**2 / ((a.H @ a).real * (b.H @ b).real))
        rows.append({"method": method, "whole_state_fidelity": fidelity,
                     "per_site_fidelity": fidelity**(1 / len(state)), "heldout_three_site_kl": kl,
                     "total_cpu_seconds": info["total_cpu_seconds"], "wall_seconds": info["wall_seconds"],
                     "best_training_nll": info["best_training_nll"],
                     "peak_aggregate_rss_bytes": info["peak_aggregate_rss_bytes"],
                     "completed_updates": info["completed_updates"], "candidate_sha256": info["candidate_sha256"]})
    write(folder / "results.json", {"kind": "SIMULATED_EXACT_PROBABILITY", "results": rows})
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fit", "score"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--family", choices=("ising", "xxz"))
    parser.add_argument("--n", type=int)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--cores", default="0,2")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cores = [int(c) for c in args.cores.split(',')]
    os.sched_setaffinity(0, set(cores))
    if args.mode == "prepare":
        if args.family is None or args.n is None:
            parser.error("prepare requires --family and --n")
        prepare(args.folder, args.family, args.n)
    elif args.mode == "fit":
        if args.method is None:
            parser.error("fit requires --method")
        fit(args.folder, args.method, cores, args.smoke)
    else:
        score(args.folder)

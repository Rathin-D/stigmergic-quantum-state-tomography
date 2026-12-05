"""Scaling of the swarm relay with chain length and with the number of stitchers working at the same time
(SIMULATED). For the Brev runs (500-1,000 qubits) and a first check on a laptop.

For each N: build the target (Ising, XXZ or random MPS), its k-site window tables (exact, or multinomial shots per
window and setting), the usual data-built start, then
  central      one fit on all windows (JAX may use every core: the "one big machine" baseline);
  relay-P      the relay with P stitchers working at the same time (P = 1, 2, 4, ...). Each pass updates the even
               stretches together, then the odd stretches together (red-black order, as in parallel DMRG); each
               stitcher gets exact boundary messages computed from the current chain and fits only its own
               windows in a process with configured one-thread library caps. Early stop when a full pass lowers the training loss
               by less than --tol without increasing it. The lowest training-loss checkpoint is retained.
Reported (frozen before scoring): whole-state and per-site fidelity with the target, training loss minus the
target's, held-out KL on (k+1)-site windows, wall time, passes, and for the relay the time spent inside stitchers.

Usage (repo root):
  python benchmark/guo_yang/scaling.py --target ising --g 1.5 --L 2 --ns 64,128 --workers 1,2,4
Output: experiments/runs/scaling/<label>/summary.md and results.json (finished (N, method) pairs are reused).
"""

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import sys
import tarfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gy_benchmark as G  # noqa: E402

CACHE_SCHEMA = 2
INPUT_FILES = ("target.npz", "start.npz", "data.npz")
_WORKER_RUNTIME = None
THREAD_ENV = ("JAX_PLATFORMS", "JAX_PLATFORM_NAME", "XLA_FLAGS", "OMP_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
WORKER_ENV = {"JAX_PLATFORMS": "cpu", "JAX_PLATFORM_NAME": "cpu",
              "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
              **{name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                        "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
CONFIG_FIELDS = (
    "target", "g", "anisotropy", "target_bond", "target_seed", "L", "data", "copies",
    "data_seed", "bond", "width", "overlap", "passes", "iters", "tol", "min_passes",
    "central_iters", "skip_central", "central_max_n",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text())
    # json.loads accepts NaN/Infinity by default; cached scientific records may not.
    json.dumps(value, allow_nan=False)
    return value


def source_files(hans):
    hans = Path(hans).resolve()
    files = {"benchmark/guo_yang/" + p.name: p for p in sorted(HERE.glob("*.py"))}
    package = hans / "src/quantum_swarms"
    if not package.is_dir():
        raise ValueError("--hans must identify a source checkout containing src/quantum_swarms")
    files.update({"hans/src/quantum_swarms/" + p.name: p for p in sorted(package.glob("*.py"))})
    model = hans / "legacy/original/model.py"
    if not model.is_file():
        model = hans / "model.py"
    if not model.is_file():
        raise ValueError("Cannot identify the original numerical model in --hans checkout")
    files["hans/original/model.py"] = model
    return files


def effective_config(a):
    config = {name: getattr(a, name) for name in CONFIG_FIELDS}
    config.update(
        central_maxfun=int(1.2 * a.central_iters),
        block_maxfun=int(1.5 * a.iters),
        worker_thread_policy="configured CPU/BLAS/VECLIB/XLA caps; not a measured thread-count guarantee",
        worker_pool_lifetime="one spawn pool per fit; creation/shutdown charged; parent environment restored",
        ns=[int(x) for x in a.ns.split(",")],
        workers=[int(x) for x in a.workers.split(",")],
        initialization={"seed": 0, "max_sweeps": 4, "pad_seed": 0,
                        "retained_rank": 4 if a.L >= 3 else None},
        checkpoint_policy="lowest observed training NLL including initializer",
        timing_policy="fit stage; data/initializer construction recorded separately; scoring/export excluded",
    )
    return config


def runtime():
    versions = {}
    for name in ("numpy", "scipy", "jax", "optax", "quimb"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return {"python": platform.python_version(), "packages": versions,
            "system": platform.system(), "machine": platform.machine(),
            "logical_cpus": os.cpu_count(), "cpu_affinity": affinity,
            "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV}}


def prepare_campaign(a):
    files = source_files(a.hans)
    identity = {"schema_version": CACHE_SCHEMA, "config": effective_config(a),
                "source_sha256": {name: sha(path) for name, path in files.items()},
                "runtime": runtime()}
    path = a.out / "campaign.json"
    if path.exists():
        saved = read_json(path)
        if saved.get("identity") != identity or saved.get("identity_sha256") != json_digest(identity):
            raise ValueError("Scaling cache configuration/source/runtime mismatch; use a fresh --out")
        for name, digest in identity["source_sha256"].items():
            snapshot = a.out / "source" / name
            if not snapshot.is_file() or sha(snapshot) != digest:
                raise ValueError(f"Changed or missing campaign source snapshot: {name}")
        return saved
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("Unverified legacy or partial scaling cache; preserve it and use a fresh --out")
    a.out.mkdir(parents=True, exist_ok=True)
    for name, original in files.items():
        destination = a.out / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(original.read_bytes())
    saved = {"identity": identity, "identity_sha256": json_digest(identity),
             "created_at_utc": datetime.now(UTC).isoformat(),
             "machine": {"system": platform.system(), "machine": platform.machine(),
                         "logical_cpus": os.cpu_count()},
             "source_checkout": str(Path(a.hans).resolve())}
    G.write_json(path, saved)
    return saved


def dataset_identity(a, n):
    return {"campaign_sha256": a.campaign["identity_sha256"], "n": n}


def checked_build(a, n):
    directory = a.out / f"N{n}"
    record = read_json(directory / "build.json")
    if record.get("identity") != dataset_identity(a, n):
        raise ValueError(f"Dataset configuration/source mismatch: N{n}")
    hashes = record.get("input_sha256", {})
    if set(hashes) != set(INPUT_FILES):
        raise ValueError(f"Incomplete dataset manifest: N{n}")
    for name, digest in hashes.items():
        path = directory / name
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Changed or missing input: N{n}/{name}")
    return record


def fit_identity(a, n, method, inputs):
    return {"campaign_sha256": a.campaign["identity_sha256"], "n": n,
            "method": method, "input_sha256": inputs}


def validate_result(a, row):
    n, method = row["n"], row["method"]
    config = a.campaign["identity"]["config"]
    methods = {f"relay-{worker}" for worker in config["workers"]}
    if not config["skip_central"] and n <= config["central_max_n"]:
        methods.add("central")
    if n not in config["ns"] or method not in methods:
        raise ValueError("Cached result lies outside the configured size/method inventory")
    build_record = checked_build(a, n)
    expected = fit_identity(a, n, method, build_record["input_sha256"])
    if row.get("run_identity") != expected:
        raise ValueError(f"Result configuration/input mismatch: N{n}/{method}")
    receipt_path = a.out / f"N{n}/{method}-selection.json"
    if not receipt_path.is_file() or sha(receipt_path) != row.get("selection_sha256"):
        raise ValueError(f"Missing or changed selection receipt: N{n}/{method}")
    receipt = read_json(receipt_path)
    if receipt.get("run_identity") != expected:
        raise ValueError(f"Selection identity mismatch: N{n}/{method}")
    for name, digest in receipt["checkpoint_sha256"].items():
        path = a.out / f"N{n}" / name
        if Path(name).name != name or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or changed checkpoint: N{n}/{method}/{name}")
    return receipt


def bundle_checksums(output):
    output = Path(output).resolve()
    entries = {}
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "checksums.json" or "__pycache__" in path.parts:
            continue
        if not path.resolve().is_relative_to(output):
            raise ValueError("Bundle contains an external symlink")
        entries[path.relative_to(output).as_posix()] = sha(path)
    G.write_json(output / "checksums.json", entries)
    return entries


def export_bundle(output, destination):
    output, destination = Path(output).resolve(), Path(destination).resolve()
    if destination.is_relative_to(output):
        raise ValueError("Export must be outside the run directory")
    entries = read_json(output / "checksums.json")
    for name, digest in entries.items():
        path = (output / name).resolve()
        if not path.is_relative_to(output) or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|") as archive:
            for name in sorted([*entries, "checksums.json"]):
                data = (output / name).read_bytes()
                member = tarfile.TarInfo(name)
                member.size, member.mode, member.mtime = len(data), 0o644, 0
                archive.addfile(member, io.BytesIO(data))
    return {"path": str(destination), "sha256": sha(destination), "bytes": destination.stat().st_size}


@contextmanager
def worker_thread_environment():
    """Children inherit caps before Python imports NumPy; restore the parent's settings."""
    previous = {name: os.environ.get(name) for name in WORKER_ENV}
    os.environ.update(WORKER_ENV)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _init_worker(hans):
    """Record configured worker caps; environment was also set before process spawn."""
    os.environ.update(WORKER_ENV)
    sys.path.insert(0, str(HERE))
    G.use_hans(Path(hans))
    global _WORKER_RUNTIME
    _WORKER_RUNTIME = runtime()


def _fit(packet, iters):
    from quantum_swarms.window_fit import fit_block

    t0 = time.monotonic()
    with G.two_site_windows():
        core, work = fit_block(packet, maxiter=iters, maxfun=int(1.5 * iters))
    return [np.asarray(t) for t in core], time.monotonic() - t0, {
        "nit": work.get("nit", 0), "runtime": _WORKER_RUNTIME or runtime()}


def envs(chain):
    """Normalized left and right environments of the chain (the same normalization as Hans's boundary messages)."""
    import mixed_fit as M

    T = M.as4(chain)
    return M.left_envs(T), M.right_envs(T)


def parallel_relay(start, counts, width, overlap, passes, iters, tol, pool, workers,
                   min_passes=4, terminal_sink=None):
    """Red-black relay; retain the lowest training-NLL checkpoint, including the start.

    A loss increase is a stop reason, never convergence. With tol=None, all passes
    run and any increases remain in the trace. No hidden score selects a checkpoint.
    """
    from quantum_swarms.local_relay import strips
    from quantum_swarms.window_fit import WindowPacket

    if overlap < 0 or 2 * overlap > width:
        raise ValueError("Red-black relay requires 0 <= 2*overlap <= width")
    chain = [np.array(t, dtype=complex, copy=True) for t in start]
    k, n = int(np.log2(counts.shape[2])), len(chain)
    plan = strips(n, width, overlap)
    colours = [list(range(0, len(plan), 2)), list(range(1, len(plan), 2))]
    initial_loss = nll(chain, counts)
    if not np.isfinite(initial_loss):
        raise ValueError("Initializer has nonfinite training loss")
    best_loss, best_pass = initial_loss, 0
    best_chain = [t.copy() for t in chain]
    history, increases, worker_contexts = [], [], {}
    inside, iterations, fits, t0 = 0.0, 0, 0, time.monotonic()
    reason, terminal_loss = "pass_cap", initial_loss
    for p in range(passes):
        for colour in colours:
            left, right = envs(chain)
            jobs = []
            for w in colour:
                s, e = plan[w]
                a, b = max(0, s - k + 1), min(n - 1, e + k - 1)
                windows = tuple(range(max(0, s - k + 1), min(e, n - k) + 1))
                packet = WindowPacket(n, s, e, a, tuple(chain[a:b + 1]), windows,
                                      counts[list(windows)], left[a], right[b + 1])
                jobs.append((s, e, pool.submit(_fit, packet, iters) if pool else None, packet))
            for s, e, future, packet in jobs:
                core, seconds, work = future.result() if future else _fit(packet, iters)
                inside += seconds
                if isinstance(work, dict):
                    worker_contexts[json_digest(work["runtime"])] = work["runtime"]
                    nit = work.get("nit", 0)
                else:
                    nit = work  # numerical test fixtures do not initialize worker processes
                iterations += int(nit or 0)
                fits += 1
                chain[s:e + 1] = [np.array(t, dtype=complex) for t in core]
        terminal_loss = nll(chain, counts)
        if not np.isfinite(terminal_loss):
            history.append(None)
            terminal_loss, reason = None, "nonfinite_training_loss"
            break
        previous = history[-1] if history else initial_loss
        history.append(float(terminal_loss))
        if terminal_loss < best_loss:
            best_loss, best_pass = float(terminal_loss), p + 1
            best_chain = [t.copy() for t in chain]
        improvement = previous - terminal_loss
        if improvement < 0:
            increases.append(p + 1)
        if tol is not None and len(history) >= min_passes:
            if improvement < 0:
                reason = "loss_increased"
                break
            if improvement < tol:
                reason = "training_loss_plateau"
                break
    if terminal_sink is not None:
        terminal_sink["chain"] = [t.copy() for t in chain]
    return best_chain, {
        "passes_done": p + 1, "stretches": len(plan), "train_loss_per_pass": history,
        "initial_training_loss": float(initial_loss), "terminal_training_loss": terminal_loss,
        "selected_training_loss": float(best_loss), "selected_pass": best_pass,
        "checkpoint_selection": "lowest observed training NLL including initializer",
        "loss_increase_passes": increases, "stop_reason": reason,
        "training_loss_stop_satisfied": reason == "training_loss_plateau",
        "relay_seconds": time.monotonic() - t0, "seconds_inside_stitchers": inside,
        "worker_optimizer_iterations": iterations, "block_fit_count": fits, "workers": workers,
        "worker_runtime_contexts": list(worker_contexts.values()),
    }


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
    if (d / "build.json").exists():
        checked_build(a, n)
    else:
        if d.exists() and any(d.iterdir()):
            raise ValueError(f"Unverified or partial dataset cache: N{n}; use a fresh output")
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        if a.target == "random":
            target = C.random_target(n, a.target_bond, a.target_seed)
            preparation = {"family": "random_complex_mps", "bond": a.target_bond, "seed": a.target_seed}
        elif a.target == "ising":
            target, preparation = families.ising(n, a.g)
        else:
            target, preparation = families.xxz(n, a.anisotropy)
        preparation = {"family": a.target, "n": n, "g": a.g if a.target == "ising" else None,
                       "anisotropy": a.anisotropy if a.target == "xxz" else None,
                       "details": preparation}
        if preparation["details"].get("converged") is False:
            G.save_mps(d / "target-unconverged.npz", target)
            G.write_json(d / "preparation-failure.json", {
                "status": "REFERENCE_PREPARATION_NOT_CONVERGED", "identity": dataset_identity(a, n),
                "preparation": preparation, "seconds": time.monotonic() - t0,
                "checkpoint_sha256": sha(d / "target-unconverged.npz")})
            raise ValueError("Reference target preparation did not converge; no fit started")
        target = [np.asarray(t, dtype=complex) for t in target]
        probs, held = M.tables(target, a.L), M.tables(target, a.L + 1)
        if a.data == "exact":
            counts = probs * a.copies
        else:
            rng = np.random.default_rng([a.data_seed, n])
            counts = np.array([[rng.multinomial(int(a.copies), p / p.sum()) for p in row]
                               for row in probs], dtype=float)
        start, _ = initialize_from_counts(counts, bond=a.bond, seed=0,
                                          retained_rank=4 if a.L >= 3 else None, max_sweeps=4)
        from joshi_sweep import pad_bond
        start = pad_bond(start, a.bond, 0)
        G.save_mps(d / "target.npz", target)
        G.save_mps(d / "start.npz", start)
        np.savez_compressed(d / "data.npz", counts=counts, held=held)
        G.write_json(d / "build.json", {
            "identity": dataset_identity(a, n), "seconds": time.monotonic() - t0,
            "target_preparation": preparation,
            "input_sha256": {name: sha(d / name) for name in INPUT_FILES},
            "physical_training_copies": int((n - a.L + 1) * 3**a.L * a.copies)
                                        if a.data == "shots" else 0,
            "exact_weight_per_window_setting": a.copies if a.data == "exact" else None,
            "cost_model": "independent local windows and settings; exact weights are not shots",
            "heldout_scope": "exact (L+1)-site reference tables; privileged post-fit diagnostic",
        })
    with np.load(d / "data.npz", allow_pickle=False) as z:
        counts, held = z["counts"], z["held"]
    return [np.asarray(t) for t in G.load_mps(d / "target.npz").tensors], counts, held, \
        [np.asarray(t) for t in G.load_mps(d / "start.npz").tensors]


def score(target, chain, counts, held):
    import mixed_fit as M

    f = M.fidelity_with_pure(chain, target)        # scaled site by site: no overflow at large N
    n = len(target)
    p_fit = M.tables(chain, int(np.log2(held.shape[2])))
    kl = float(np.mean(np.sum(held * (np.log(np.clip(held, 1e-300, None)) - np.log(np.clip(p_fit, 1e-12, None))), axis=2)))
    metrics = {"fidelity": float(f), "per_site": float(max(f, 1e-300) ** (1 / n)),
               "excess_train_loss": nll(chain, counts) - nll(target, counts), "heldout_kl": kl}
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Nonfinite referee metric; preserve the frozen checkpoint and investigate")
    return metrics


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--target", choices=("ising", "xxz", "random"), default="ising")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--anisotropy", type=float, default=1.0)
    ap.add_argument("--target-bond", type=int, default=4)
    ap.add_argument("--target-seed", type=int, default=0)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--ns", default="64,128")
    ap.add_argument("--workers", default="1,2,4")
    ap.add_argument("--data", choices=("exact", "shots"), default="exact")
    ap.add_argument("--copies", type=float, default=1e6,
                    help="shots per independent window/setting, or exact-data weight")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--bond", type=int, default=16)
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-7,
                    help="nonnegative training-loss plateau tolerance; negative disables early stopping")
    ap.add_argument("--min-passes", type=int, default=4)
    ap.add_argument("--central-iters", type=int, default=20000)
    ap.add_argument("--skip-central", action="store_true")
    ap.add_argument("--central-max-n", type=int, default=100000)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="rescore identity-verified checkpoints; cannot adopt legacy unmanifested caches")
    ap.add_argument("--export-bundle", type=Path,
                    help="new .tar.gz outside --out containing source, inputs, checkpoints and checksums")
    ap.add_argument("--export-only", action="store_true",
                    help="verify/export existing campaign without building data or fitting")
    ap.add_argument("--label")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    try:
        ns = [int(x) for x in a.ns.split(",")]
        workers = [int(x) for x in a.workers.split(",")]
    except ValueError:
        ap.error("--ns and --workers require comma-separated integers")
    if not ns or len(set(ns)) != len(ns) or any(n < a.L + 1 for n in ns):
        ap.error("--ns must contain distinct sizes >= L+1")
    if not workers or len(set(workers)) != len(workers) or min(workers) < 1:
        ap.error("--workers must contain distinct positive integers")
    if a.L not in (2, 3, 4) or any(getattr(a, name) < 1 for name in
                                  ("bond", "target_bond", "width", "passes", "iters",
                                   "min_passes", "central_iters", "central_max_n")):
        ap.error("invalid window width or nonpositive fit size/cap")
    if not 0 <= a.overlap < a.width or 2 * a.overlap > a.width or min(a.target_seed, a.data_seed) < 0:
        ap.error("red-black relay requires 0 <= 2*overlap <= width and nonnegative seeds")
    if not all(np.isfinite(x) for x in (a.copies, a.tol, a.g, a.anisotropy)) or a.copies <= 0:
        ap.error("copies must be positive and numerical settings finite")
    if a.data == "shots" and a.copies != int(a.copies):
        ap.error("shot copies must be an integer")
    if a.export_only and (a.export_bundle is None or a.build_only):
        ap.error("--export-only requires --export-bundle and cannot combine with --build-only")
    a.tol = None if a.tol < 0 else a.tol
    label = a.label or (f"{a.target}" + (f"-g{a.g:g}" if a.target == "ising" else "")
                        + (f"-d{a.anisotropy:g}" if a.target == "xxz" else "")
                        + (f"-b{a.target_bond}s{a.target_seed}" if a.target == "random" else "")
                        + f"-L{a.L}-{a.data}-w{a.width}")
    a.out = (a.out or Path("experiments/runs/scaling") / label).resolve()
    return a


def write_summary(a, rows):
    config = a.campaign["identity"]["config"]
    lines = [
        "# SIMULATED scaling campaign",
        "",
        f"Configuration/source identity: `{a.campaign['identity_sha256']}`.",
        f"Data: {config['data']}; copies/weight per independent window and setting: {config['copies']:g}.",
        "Exact-data weights are not physical shots. Held-out KL uses exact reference windows.",
        "Times cover fitting; target/data/initializer build, scoring and export are separate.",
        "Relay checkpoint selection uses training NLL only; all executed passes are charged.",
        "Serial/parallel relay speedups and central/global comparisons are different comparisons.",
        "",
        "| N | method | per-site fidelity | whole-state fidelity | excess training loss | held-out KL | passes | selected pass | stop reason | wall s | summed worker wall s | speedup vs relay-1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    baseline = {r["n"]: r["seconds"] for r in rows if r["method"] == "relay-1"}
    for r in sorted(rows, key=lambda r: (r["n"], r["method"])):
        speedup = (f"{baseline[r['n']] / r['seconds']:.2f}"
                   if r["method"].startswith("relay-") and r["n"] in baseline and r["seconds"] > 0 else "-")
        lines.append(
            f"| {r['n']} | {r['method']} | {r['per_site']:.6f} | {r['fidelity']:.6f} | "
            f"{r['excess_train_loss']:.2e} | {r['heldout_kl']:.2e} | {r.get('passes_done', '-')} | "
            f"{r.get('selected_pass', '-')} | {r.get('stop_reason', '-')} | {r['seconds']:.3f} | "
            f"{r.get('seconds_inside_stitchers', 0):.3f} | {speedup} |"
        )
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")


def run_campaign(a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    a.campaign = prepare_campaign(a)
    res_file = a.out / "results.json"
    rows = read_json(res_file) if res_file.exists() else []
    if not isinstance(rows, list):
        raise ValueError("Result cache must be a list")
    done = set()
    for row in rows:
        key = row["n"], row["method"]
        if key in done:
            raise ValueError("Duplicate completed result in cache")
        validate_result(a, row)
        done.add(key)
    if a.rescore:
        for row in rows:
            d = a.out / f"N{row['n']}"
            target = G.load_mps(d / "target.npz").tensors
            chain = G.load_mps(d / f"{row['method']}.npz").tensors
            with np.load(d / "data.npz", allow_pickle=False) as data:
                row.update(score(target, chain, data["counts"], data["held"]))
        G.write_json(res_file, rows)
    workers = [int(x) for x in a.workers.split(",")]
    for n in ([] if a.export_only else [int(x) for x in a.ns.split(",")]):
        target, counts, held, start = build(a, n)
        build_record = checked_build(a, n)
        if a.build_only:
            print(f"N={n}: verified inputs; original build {build_record['seconds']:.3f} s", flush=True)
            continue
        methods = ([] if a.skip_central or n > a.central_max_n else ["central"])
        methods += [f"relay-{w}" for w in workers]
        for method in methods:
            if (n, method) in done:
                continue
            directory = a.out / f"N{n}"
            if any((directory / (method + suffix)).exists()
                   for suffix in (".npz", "-terminal.npz", "-selection.json")):
                raise ValueError(f"Partial fit artifacts exist for N{n}/{method}; preserve and investigate")
            terminal = {}
            t0 = time.monotonic()
            if method == "central":
                from quantum_swarms.window_fit import fit_global
                chain, raw_info = fit_global([np.array(t, copy=True) for t in start], counts,
                                             maxiter=a.central_iters, maxfun=int(1.2 * a.central_iters))
                info = {"nit": raw_info.get("nit"),
                        "cap_reached": raw_info.get("iteration_cap_reached"),
                        "checkpoint_selection": "terminal global optimizer output",
                        "stop_reason": "global_optimizer_returned"}
            else:
                worker_count = int(method.split("-")[1])
                # Scope the whole pool lifecycle: spawn imports inherit caps, and
                # later central fits retain the parent's original environment.
                with worker_thread_environment(), ProcessPoolExecutor(
                    max_workers=worker_count, mp_context=mp.get_context("spawn"),
                    initializer=_init_worker, initargs=(str(a.hans.resolve()),)
                ) as pool:
                    chain, info = parallel_relay(
                        start, counts, a.width, a.overlap, a.passes, a.iters, a.tol,
                        pool, worker_count, min_passes=a.min_passes, terminal_sink=terminal)
            seconds = time.monotonic() - t0
            G.save_mps(directory / f"{method}.npz", chain)
            checkpoint_names = [f"{method}.npz"]
            if "chain" in terminal:
                G.save_mps(directory / f"{method}-terminal.npz", terminal["chain"])
                checkpoint_names.append(f"{method}-terminal.npz")
            identity = fit_identity(a, n, method, build_record["input_sha256"])
            receipt = {"status": "SELECTED_BEFORE_REFEREE", "run_identity": identity,
                       "frozen_at_utc": datetime.now(UTC).isoformat(),
                       "checkpoint_sha256": {name: sha(directory / name) for name in checkpoint_names},
                       "selection_and_training": info}
            receipt_path = directory / f"{method}-selection.json"
            G.write_json(receipt_path, receipt)
            # Referee reads the persisted selected candidate after the selection receipt.
            fixed = G.load_mps(directory / f"{method}.npz").tensors
            row = {"n": n, "method": method, "seconds": seconds, **info,
                   "run_identity": identity, "selection_sha256": sha(receipt_path),
                   "common_build_seconds": build_record["seconds"],
                   "execution_runtime": runtime(),
                   **score(target, fixed, counts, held)}
            rows.append(row)
            G.write_json(res_file, rows)
            done.add((n, method))
            print(f"N={n} {method}: F={row['fidelity']:.6f}, {seconds:.3f} s, "
                  f"stop={row['stop_reason']}", flush=True)
    write_summary(a, rows)
    bundle_checksums(a.out)
    if a.export_bundle:
        print(json.dumps(export_bundle(a.out, a.export_bundle), allow_nan=False), flush=True)


def main(argv=None):
    a = parse_args(argv)
    G.use_hans(a.hans)
    with G.two_site_windows():
        run_campaign(a)


if __name__ == "__main__":
    main()

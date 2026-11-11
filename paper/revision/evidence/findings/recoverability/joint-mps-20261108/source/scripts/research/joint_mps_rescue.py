"""Prepare, fit, freeze-select, then referee the declared N32 rescue screen.

Stages deliberately open different artifacts. This is capability discipline, not
a security sandbox: fitting opens neither validation, final test nor target.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from quantum_swarms import bitstring_fit as B  # noqa: E402
from quantum_swarms.constructive_init import initialize_from_counts  # noqa: E402
from quantum_swarms.joint_mps import JointLikelihood  # noqa: E402
from quantum_swarms.parallel_readout import (  # noqa: E402
    FullRegisterLab,
    _canonical_tensors,
    joint_log_probabilities,
    periodic_patterns,
)
from quantum_swarms.physics import MPS  # noqa: E402
from quantum_swarms.window_fit import WindowLikelihood, make_local_packet  # noqa: E402

SOURCES = ("src/quantum_swarms/joint_mps.py", "src/quantum_swarms/window_fit.py",
           "src/quantum_swarms/parallel_readout.py", "src/quantum_swarms/constructive_init.py",
           "src/quantum_swarms/bitstring_fit.py", "scripts/research/joint_mps_rescue.py",
           "scripts/research/run_joint_mps_rescue.py", "research/recoverability/JOINT_MPS_PROTOCOL.md")
OPTIONS = {"maxiter": 4000, "maxfun": 5000, "maxls": 40, "maxcor": 20,
           "gtol": 1e-7, "ftol": 1e-12}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_mps(path):
    with np.load(path) as saved:
        return [saved[k].copy() for k in saved.files]


def save_mps(path, tensors):
    np.savez_compressed(path, *tensors)


def provenance():
    return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": {name: sha(ROOT / name) for name in SOURCES},
            "python": platform.python_version(),
            "versions": {name: importlib.metadata.version(name)
                         for name in ("numpy", "scipy", "jax", "quimb")},
            "affinity": sorted(os.sched_getaffinity(0)), "load": os.getloadavg(),
            "threads": {key: os.environ[key] for key in
                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}


def prepare(folder, family):
    folder.mkdir(parents=True, exist_ok=False)
    cpu, wall = time.process_time(), time.monotonic()
    family_index = ("integrable", "chaotic").index(family)
    source = ROOT / "findings/recoverability/20261104" / f"production-{family}"
    shutil.copyfile(source / "truth.npz", folder / "trusted-reference.npz")
    shutil.copyfile(source / "metadata.json", folder / "preparation-source.json")
    # Only trusted acquisition holds this checkpoint; never pass it to a fitter.
    target = load_mps(folder / "trusted-reference.npz")
    patterns, axes = periodic_patterns(32, 4), B.patterns(32, 4)
    ledger = {"kind": "SIMULATED_FINITE_SHOT", "family": family,
              "rng_scheme": "split_v1", "qubits": 32, "patterns": patterns,
              "target_sha256": sha(folder / "trusted-reference.npz"),
              "phases": {}, "all_methods_share_acquisitions": True}
    for purpose, label, shots in ((1, "train", 2048), (2, "validation", 256), (3, "test", 256)):
        seed = [20261108, purpose, family_index, 0]
        lab = FullRegisterLab(target, len(patterns) * shots, np.random.SeedSequence(seed))
        bits = np.stack([lab.measure(setting, shots)["bits"] for setting in patterns])
        name = f"{'trusted-' if label == 'test' else ''}{label}.npz"
        np.savez_compressed(folder / name, axes=axes, bits=bits)
        packed = np.packbits(bits, axis=-1).tobytes()
        import zlib

        ledger["phases"][label] = {"copies": lab.shots_used, "seed": seed,
                                    "shots_per_pattern": shots, "file": name,
                                    "sha256": sha(folder / name), "packed_bytes": len(packed),
                                    "zlib_packed_bytes": len(zlib.compress(packed, level=9))}
        if label == "train":
            train = bits
        print(json.dumps({"stage": "acquire", "phase": label, "copies": lab.shots_used}), flush=True)
    ledger["total_physical_copies"] = sum(row["copies"] for row in ledger["phases"].values())
    write(folder / "ledger.json", ledger)
    counts = B.local_counts(train, axes)
    np.savez_compressed(folder / "local-counts.npz", counts=counts)
    init_cpu, init_wall = time.process_time(), time.monotonic()
    first, info = initialize_from_counts(counts, bond=16, seed=0, retained_rank=4, max_sweeps=4)
    first = _canonical_tensors(first)
    rng = np.random.default_rng(np.random.SeedSequence([20261108, 4, family_index, 0]))
    perturbed = [a + 0.02 * np.linalg.norm(a) / np.sqrt(2 * a.size)
                 * (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)) for a in first]
    second = _canonical_tensors(perturbed)
    if [a.shape for a in first] != [a.shape for a in second]:
        raise ValueError("Shared initializations must have identical actual shapes")
    for i, tensors in enumerate((first, second)):
        save_mps(folder / f"start-{i}.npz", tensors)
    write(folder / "initialization.json", {**info, "perturbation": "2% relative per-tensor complex",
          "common_cpu_seconds": time.process_time() - init_cpu,
          "common_wall_seconds": time.monotonic() - init_wall,
          "actual_shapes": [list(a.shape) for a in first],
          "starts_sha256": [sha(folder / f"start-{i}.npz") for i in range(2)]})
    write(folder / "metadata.json", {**provenance(), "family": family,
          "total_preparation_cpu_seconds": time.process_time() - cpu,
          "total_preparation_wall_seconds": time.monotonic() - wall})
    print(json.dumps({"stage": "prepared", "folder": str(folder)}), flush=True)


class FitBudget(Exception):
    pass


def fit(folder, method, start_id, out, seconds):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(folder / "train.npz") as records:
        axes, bits = records["axes"], records["bits"]
    tensors = load_mps(folder / f"start-{start_id}.npz")
    cpu, wall = time.process_time(), time.monotonic()
    load_start = os.getloadavg()
    if method == "joint":
        problem = JointLikelihood(tensors, axes, bits, batch_size=8192, eta=B.HEDGE)
    else:
        with np.load(folder / "local-counts.npz") as saved:
            counts = saved["counts"]
        problem = WindowLikelihood(make_local_packet(tensors, counts, 0, len(tensors) - 1), eta=B.HEDGE)
    last = {"x": problem.initial_vector.copy(), "nll": None, "iterations": 0}
    work = {"attempted": 0, "completed": 0}
    history = []

    def check():
        if time.process_time() - cpu >= seconds:
            raise FitBudget

    def objective(x):
        check()
        work["attempted"] += 1
        value, gradient = (problem.value_and_grad(x, check=check) if method == "joint"
                           else problem.value_and_grad(x))
        work["completed"] += 1
        check()
        return value, gradient

    def accepted(intermediate_result):
        last.update(x=intermediate_result.x.copy(), nll=float(intermediate_result.fun),
                    iterations=last["iterations"] + 1)
        row = {"iteration": last["iterations"], "nll": last["nll"],
               "cpu_seconds": time.process_time() - cpu,
               "wall_seconds": time.monotonic() - wall, "evaluations": work["completed"]}
        history.append(row)
        if len(history) == 1 or row["cpu_seconds"] - last.get("saved_cpu", 0) >= 20:
            save_mps(out / "progress.npz", problem.tensors(last["x"]))
            write(out / "progress.json", row)
            last["saved_cpu"] = row["cpu_seconds"]
            print(json.dumps({"method": method, "start": start_id, **row}), flush=True)
        check()

    try:
        result = minimize(objective, last["x"], jac=True, method="L-BFGS-B",
                          callback=accepted, options=OPTIONS)
        # Successful/finite scipy return is an accepted endpoint, including zero
        # iterations at a converged initial state. Budget exceptions never use it.
        last.update(x=result.x.copy(), nll=float(result.fun))
        status = {"reason": "scipy_return", "success": bool(result.success),
                  "message": str(result.message), "nfev": int(result.nfev), "nit": int(result.nit)}
    except FitBudget:
        status = {"reason": "cpu_limit", "success": False,
                  "message": "Saved last accepted iterate; unfinished line search discarded"}
    elapsed_cpu, elapsed_wall = time.process_time() - cpu, time.monotonic() - wall
    save_mps(out / "candidate.npz", problem.tensors(last["x"]))
    write(out / "history.json", history)
    info = {**status, "method": method, "start": start_id, "options": OPTIONS,
            "eta": B.HEDGE, "cpu_limit_seconds": seconds, "cpu_seconds": elapsed_cpu,
            "wall_seconds": elapsed_wall, "cpu_overrun_seconds": max(0, elapsed_cpu - seconds),
            "accepted_iterations": last["iterations"], "last_training_nll": last["nll"],
            "work": work, "examples_processed": getattr(problem, "examples", None),
            "candidate_sha256": sha(out / "candidate.npz"),
            "start_sha256": sha(folder / f"start-{start_id}.npz"),
            "train_sha256": sha(folder / "train.npz"),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "load_start": load_start, "load_end": os.getloadavg(), **provenance()}
    write(out / "fit.json", info)
    print(json.dumps({"stage": "fit_complete", "method": method, "start": start_id,
                      "reason": status["reason"], "cpu_seconds": elapsed_cpu}), flush=True)


def shot_logs(tensors, axes, bits):
    raw = np.stack([joint_log_probabilities(tensors, "".join("XYZ"[a] for a in setting), rows)
                    for setting, rows in zip(axes, bits, strict=True)])
    return np.logaddexp(np.log1p(-B.HEDGE) + raw, np.log(B.HEDGE) - bits.shape[-1] * np.log(2))


def select(folder):
    destination = folder / "selection.json"
    if destination.exists():
        raise FileExistsError(destination)
    cpu, wall = time.process_time(), time.monotonic()
    with np.load(folder / "validation.npz") as saved:
        axes, bits = saved["axes"], saved["bits"]
    rows, chosen = [], {}
    for method in ("local", "joint"):
        candidates = [f"{method}-{i}/candidate.npz" for i in range(2)] + [f"start-{i}.npz" for i in range(2)]
        candidates_rows = []
        for name in candidates:
            path = folder / name
            nll = float(-shot_logs(load_mps(path), axes, bits).mean())
            row = {"method": method, "candidate": name, "sha256": sha(path), "validation_nll": nll}
            candidates_rows.append(row)
            rows.append(row)
        chosen[method] = min(candidates_rows, key=lambda row: row["validation_nll"])
    write(destination, {"chosen": chosen, "all_candidates": rows,
                        "rule": "Minimum joint validation NLL; stable candidate order for ties",
                        "validation_sha256": sha(folder / "validation.npz"),
                        "cpu_seconds": time.process_time() - cpu,
                        "wall_seconds": time.monotonic() - wall, **provenance()})
    print(json.dumps({"stage": "selection_frozen", "sha256": sha(destination)}), flush=True)


def score(folder):
    if (folder / "results.json").exists():
        raise FileExistsError(folder / "results.json")
    cpu, wall = time.process_time(), time.monotonic()
    selection = json.loads((folder / "selection.json").read_text())
    # Check every selected/read candidate against the pre-test frozen hashes.
    for row in selection["all_candidates"]:
        if sha(folder / row["candidate"]) != row["sha256"]:
            raise ValueError("Candidate changed after selection freeze")
    target = MPS(load_mps(folder / "trusted-reference.npz"))
    with np.load(folder / "trusted-test.npz") as saved:
        axes, bits = saved["axes"], saved["bits"]
    scored = {}
    logs = {}
    for name in dict.fromkeys(row["candidate"] for row in selection["all_candidates"]):
        state = load_mps(folder / name)
        logs[name] = shot_logs(state, axes, bits)
        scored[name] = {"fidelity": target.fidelity(MPS(state)),
                        "test_nll": float(-logs[name].mean()), "sha256": sha(folder / name)}
    selected = {method: {**row, **scored[row["candidate"]]}
                for method, row in selection["chosen"].items()}
    difference = logs[selected["joint"]["candidate"]] - logs[selected["local"]["candidate"]]
    paired = {"local_minus_joint_test_nll": float(difference.mean()),
              "stratified_paired_se": float(np.sqrt(np.var(difference, axis=1, ddof=1).sum()
                                                   / (len(axes)**2 * bits.shape[1]))),
              "scope": "Conditional descriptive uncertainty over whole shots, fixed basis strata"}
    result = {"kind": "SIMULATED_FINITE_SHOT_DEVELOPMENT", "selected": selected,
              "all_candidates": scored, "paired_prediction": paired,
              "joint_minus_local_fidelity": selected["joint"]["fidelity"] - selected["local"]["fidelity"],
              "selection_sha256": sha(folder / "selection.json"),
              "ledger": json.loads((folder / "ledger.json").read_text()),
              "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.monotonic() - wall,
              **provenance()}
    write(folder / "results.json", result)
    print(json.dumps(result["selected"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "select", "score"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--family", choices=("integrable", "chaotic"), default="integrable")
    parser.add_argument("--method", choices=("local", "joint"))
    parser.add_argument("--start", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.folder, args.family)
    elif args.stage == "fit":
        if args.method is None or not np.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("fit requires --method and a positive finite --seconds")
        fit(args.folder, args.method, args.start, args.folder / f"{args.method}-{args.start}", args.seconds)
    elif args.stage == "select":
        select(args.folder)
    else:
        score(args.folder)


if __name__ == "__main__":
    main()

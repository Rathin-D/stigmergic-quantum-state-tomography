"""Ordered manuscript development screen; target access is confined to prepare/score."""

import argparse
import hashlib
import json
import os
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

ROOT = Path(__file__).resolve().parents[3]
ENGINE = Path(os.environ.get("QS_ENGINE_ROOT", "/home/aihans/worktrees/quantumSwarms-bitstrings"))
ENGINE_COMMIT = "ff56fb9a6f53d027f373ec1c319afce36c967815"
sys.path.insert(0, str(ENGINE / "src"))

import numpy as np  # noqa: E402
from quantum_swarms.bitstring_fit import local_counts, rotate_batch, shot_histograms  # noqa: E402
from quantum_swarms.constructive_init import initialize_from_counts  # noqa: E402
from quantum_swarms.joint_mps import JointLikelihood  # noqa: E402
from quantum_swarms.parallel_readout import (  # noqa: E402
    FullRegisterLab,
    _canonical_tensors,
    joint_log_probabilities,
    periodic_patterns,
)
from quantum_swarms.physics import MPS  # noqa: E402
from quantum_swarms.transfer_targets import make_transfer_target  # noqa: E402
from quantum_swarms.window_fit import WindowLikelihood, make_local_packet  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

CASES = ("integrable", "chaotic", "gapped_complex")
ARMS = ("central_block", "fixed_relay", "joint", "adaptive")
OPTIONS = dict(maxiter=4000, maxfun=5000, maxls=40, maxcor=20, gtol=1e-7, ftol=1e-12)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        return [saved[k] for k in saved.files]


def save(path, tensors):
    temporary = Path(path).with_suffix(".partial.npz")
    np.savez_compressed(temporary, *tensors)
    temporary.replace(path)


def provenance():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True).strip()
    if commit != ENGINE_COMMIT:
        raise RuntimeError(f"Expected numerical dependency {ENGINE_COMMIT}; got {commit}")
    return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "engine_commit": commit, "script_sha256": sha(__file__),
            "protocol_sha256": sha(ROOT / "paper/revision/INTEGRATED_PROTOCOL.md"),
            "engine_source_sha256": {str(p.relative_to(ENGINE)): sha(p)
                                      for p in (ENGINE / "src/quantum_swarms").glob("*.py")},
            "affinity": sorted(os.sched_getaffinity(0)), "load": os.getloadavg()}


def prepare(folder, case):
    folder.mkdir(parents=True, exist_ok=False)
    source = provenance()
    cpu, wall = time.process_time(), time.monotonic()
    index = CASES.index(case)
    axes = np.array([["XYZ".index(a) for a in word] for word in periodic_patterns(32, 4)])
    if case == "gapped_complex":
        target, info = make_transfer_target("complex_rotation", 32, 20261110)
        tensors = target.tensors
        write(folder / "trusted-preparation.json", info)
    else:
        old = ENGINE / f"findings/recoverability/joint-mps-20261108/{case}"
        tensors = load(old / "trusted-reference.npz")
        shutil.copyfile(old / "train.npz", folder / "train.npz")
    save(folder / "trusted-reference.npz", tensors)
    ledger = {"kind": "SIMULATED_DEVELOPMENT", "case": case, "rng_scheme": "split_v1",
              "training_copies_replayed": 0 if case == "gapped_complex" else 165888,
              "phases": {}, "all_arms_share_acquisitions": True}
    for purpose, label, rows in ((1, "train", 2048), (2, "validation", 256), (3, "test", 256)):
        name = "trusted-test.npz" if label == "test" else f"{label}.npz"
        if label != "train" or case == "gapped_complex":
            seed = [20261110, purpose, index, 0]
            lab = FullRegisterLab(tensors, 81 * rows, np.random.SeedSequence(seed))
            bits = np.stack([lab.measure(word, rows)["bits"] for word in periodic_patterns(32, 4)])
            np.savez_compressed(folder / name, axes=axes, bits=bits)
        else:
            seed = "replayed original November 8 training stream"
        ledger["phases"][label] = {"copies": 81 * rows, "seed": seed, "sha256": sha(folder / name)}
    with np.load(folder / "train.npz") as saved:
        counts = local_counts(saved["bits"], saved["axes"], 4)
    np.savez_compressed(folder / "counts.npz", counts=counts)
    start, info = initialize_from_counts(counts, bond=8, retained_rank=4, seed=0, max_sweeps=4)
    start = _canonical_tensors(start)
    assert max(t.shape[-1] for t in start) <= 8
    save(folder / "initial.npz", start)
    write(folder / "initialization.json", {**info, "actual_shapes": [list(t.shape) for t in start]})
    ledger.update(allocation_copies=207360,
                  new_copies=207360 - ledger["training_copies_replayed"],
                  cpu_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - wall)
    write(folder / "ledger.json", ledger)
    write(folder / "source.json", source)


class Limit(Exception):
    pass


def optimize(problem, seconds, maxiter=4000):
    cpu, wall = time.process_time(), time.monotonic()
    state = {"x": problem.initial_vector.copy(), "nll": None, "iterations": 0, "evaluations": 0}

    def check():
        if time.process_time() - cpu >= seconds:
            raise Limit

    def objective(x):
        check()
        value = (problem.value_and_grad(x, check=check) if isinstance(problem, JointLikelihood)
                 else problem.value_and_grad(x))
        state["evaluations"] += 1
        check()
        return value

    def callback(intermediate_result):
        state.update(x=intermediate_result.x.copy(), nll=float(intermediate_result.fun),
                     iterations=state["iterations"] + 1)
        if time.process_time() - cpu - state.get("printed_cpu", 0) >= 30:
            print(json.dumps({"optimizer_cpu_seconds": time.process_time() - cpu,
                              "training_nll": state["nll"], "iterations": state["iterations"]}), flush=True)
            state["printed_cpu"] = time.process_time() - cpu
        check()

    try:
        result = minimize(objective, state["x"], jac=True, method="L-BFGS-B",
                          options={**OPTIONS, "maxiter": maxiter}, callback=callback)
        state.update(x=result.x.copy(), nll=float(result.fun))
        reason, success, message = "scipy_return", bool(result.success), str(result.message)
    except Limit:
        reason, success, message = "cpu_limit", False, "Last accepted iterate; interrupted trial discarded"
    return state.pop("x"), {**state, "reason": reason, "success": success, "message": message,
                           "cpu_seconds": time.process_time() - cpu,
                           "wall_seconds": time.monotonic() - wall}


class MaskedProblem:
    """Exact full-observation likelihood restricted to a contiguous tensor block."""

    def __init__(self, full, start, end):
        self.full = full
        offsets = np.cumsum([0] + [2 * int(np.prod(shape)) for shape in full.shapes])
        self.slice = slice(offsets[start], offsets[end + 1])
        self.background = full.initial_vector.copy()
        self.initial_vector = self.background[self.slice].copy()

    def vector(self, x):
        result = self.background.copy()
        result[self.slice] = x
        return result

    def value_and_grad(self, x):
        value, grad = self.full.value_and_grad(self.vector(x))
        return value, grad[self.slice]


def local_stage(start, counts, seconds, *, central=False, prefix_callback=None):
    cpu, wall = time.process_time(), time.monotonic()
    chain = [t.copy() for t in start]
    plan = [(first, min(first + 7, len(chain) - 1)) for first in range(0, len(chain), 8)]
    history, turns = [], []
    best, best_loss = chain, float("inf")
    prefix_done = False
    payload = 0
    for sweep in range(40):
        colours = ([list(range(len(plan)))[::(-1 if sweep % 2 else 1)]] if central
                   else [list(range(0, len(plan), 2)), list(range(1, len(plan), 2))])
        for colour in colours:
            proposals = []
            for block in colour:
                remaining = seconds - (time.process_time() - cpu)
                if remaining <= 0:
                    break
                first, last = plan[block]
                if central:
                    full = WindowLikelihood(make_local_packet(chain, counts, 0, len(chain) - 1), eta=1e-9)
                    problem = MaskedProblem(full, first, last)
                    x, info = optimize(problem, max(.001, min(12., remaining)), 150)
                    chain = list(full.tensors(problem.vector(x)))
                else:
                    packet = make_local_packet(chain, counts, first, last)
                    payload += sum(packet.payload[k] for k in
                                   ("input_tensor_payload_bytes", "boundary_payload_bytes", "count_payload_bytes"))
                    problem = WindowLikelihood(packet, eta=1e-9)
                    x, info = optimize(problem, max(.001, min(12., remaining)), 150)
                    proposals.append((first, last, problem.tensors(x)))
                turns.append({"sweep": sweep, "block": block, **info})
            for first, last, core in proposals:
                chain[first:last + 1] = core
            if time.process_time() - cpu >= seconds:
                break
        full = WindowLikelihood(make_local_packet(chain, counts, 0, len(chain) - 1), eta=1e-9)
        loss = full.value_and_grad(full.initial_vector)[0]
        history.append({"sweep": sweep, "global_training_nll": loss,
                        "cpu_seconds": time.process_time() - cpu})
        print(json.dumps(history[-1]), flush=True)
        if loss < best_loss:
            best_loss, best = loss, [t.copy() for t in chain]
        if prefix_callback and not prefix_done and time.process_time() - cpu >= 45:
            prefix_callback(best, time.process_time() - cpu)
            prefix_done = True
        if time.process_time() - cpu >= seconds:
            break
        if len(history) >= 2 and history[-2]["global_training_nll"] - loss < 1e-8:
            break
    elapsed = time.process_time() - cpu
    if prefix_callback and not prefix_done:
        prefix_callback(best, elapsed)
    return best, {"cpu_seconds": time.process_time() - cpu, "wall_seconds": time.monotonic() - wall,
                  "history": history, "turns": turns, "packet_array_content_bytes": payload,
                  "stop": "cpu_limit" if elapsed >= seconds else "training_stall_or_sweep_limit"}


def marginal_probabilities(tensors, first, axes):
    rho = MPS(tensors).rdm(first, 8)
    values, vectors = np.linalg.eigh(rho)
    keep = values > 1e-13
    factor = vectors[:, keep] * np.sqrt(values[keep])
    amplitude = rotate_batch(np.broadcast_to(factor, (len(axes), 256, factor.shape[-1])), axes)
    return (1 - 1e-9) * np.sum(np.abs(amplitude)**2, axis=-1) + 1e-9 / 256


def gate_gain(delta):
    settings, shots = delta.shape
    mean = float(delta.mean())
    se = float(np.sqrt(delta.var(axis=1, ddof=1).sum() / (settings**2 * shots)))
    return {"gain": mean, "paired_stratified_se": se,
            "escalate": bool(mean > .005 and mean > 3 * se)}


def gate(tensors, axes, train, validation):
    differences = []
    for first in range(0, 32, 8):
        hist = shot_histograms(train[:, :, first:first + 8])
        p_hist = (hist + .5) / (hist.sum(axis=1, keepdims=True) + 128)
        p_model = marginal_probabilities(tensors, first, axes[:, first:first + 8])
        ids = validation[:, :, first:first + 8] @ (2 ** np.arange(7, -1, -1))
        differences.append(np.log(np.take_along_axis(p_hist, ids, axis=1))
                           - np.log(np.take_along_axis(p_model, ids, axis=1)))
    return gate_gain(sum(differences) / 4)


def fit(folder, arm):
    out = folder / arm
    out.mkdir(exist_ok=False)
    source = provenance()
    began, wall = time.process_time(), time.monotonic()
    initial = load(folder / "initial.npz")
    with np.load(folder / "counts.npz") as saved:
        counts = saved["counts"]
    charged_prefix = 0.
    gate_info = None
    if arm in ("fixed_relay", "central_block"):
        prefix_info = None
        if arm == "fixed_relay":
            initial, prefix_info = local_stage(initial, counts,
                                               max(.001, 45 - (time.process_time() - began)))
            save(out / "prefix.npz", initial)
            write(out / "prefix-work.json", {"cpu_seconds": time.process_time() - began})
        candidate, info = local_stage(initial, counts, max(.001, 240 - (time.process_time() - began)),
                                      central=arm == "central_block")
        if prefix_info is not None:
            info = {"prefix": prefix_info, "continuation": info}
    else:
        if arm == "adaptive":
            if not (folder / "fixed_relay/fit.json").exists():
                raise RuntimeError("Complete stage2 baseline before adaptive fitting")
            initial = load(folder / "fixed_relay/prefix.npz")
            charged_prefix = json.loads((folder / "fixed_relay/prefix-work.json").read_text())["cpu_seconds"]
            save(out / "prefix.npz", initial)
        with np.load(folder / "train.npz") as saved:
            axes, train = saved["axes"], saved["bits"]
        if arm == "adaptive":
            with np.load(folder / "validation.npz") as saved:
                validation = saved["bits"][:, :128]
            gate_info = gate(initial, axes, train, validation)
            write(out / "gate.json", {**gate_info, "recorded_before_fallback": True,
                  "prefix_sha256": sha(out / "prefix.npz")})
        if gate_info is not None and not gate_info["escalate"]:
            candidate, info = initial, {"stop": "observed_gate_did_not_escalate"}
        else:
            problem = JointLikelihood(initial, axes, train, batch_size=8192)
            remaining = max(.001, 240 - charged_prefix - (time.process_time() - began))
            x, info = optimize(problem, remaining)
            candidate = problem.tensors(x)
    save(out / "candidate.npz", candidate)
    write(out / "fit.json", {"arm": arm, "info": info, "gate": gate_info,
          "charged_prefix_cpu_seconds": charged_prefix,
          "own_cpu_seconds": time.process_time() - began,
          "attributed_cpu_seconds": time.process_time() - began + charged_prefix,
          "wall_seconds": time.monotonic() - wall,
          "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          "full_record_training_access": arm == "joint" or bool(gate_info and gate_info["escalate"]),
          "global_training_bitpacked_bytes": 663552 if arm == "joint" or bool(gate_info and gate_info["escalate"]) else 0,
          "source": source, "candidate_sha256": sha(out / "candidate.npz")})


def logs(tensors, axes, bits):
    raw = np.stack([joint_log_probabilities(tensors, ''.join('XYZ'[a] for a in row), values)
                    for row, values in zip(axes, bits, strict=True)])
    return np.logaddexp(np.log1p(-1e-9) + raw, np.log(1e-9) - bits.shape[-1] * np.log(2))


def freeze(folder):
    cpu = time.process_time()
    with np.load(folder / "validation.npz") as saved:
        axes, bits = saved["axes"], saved["bits"][:, 128:]
    rows, chosen = [], {}
    for arm in ARMS:
        if not (folder / arm / "fit.json").exists():
            raise RuntimeError(f"Unfinished arm {arm}")
        paths = [folder / "initial.npz", folder / arm / "candidate.npz"]
        if (folder / arm / "prefix.npz").exists():
            paths.append(folder / arm / "prefix.npz")
        options = []
        for path in paths:
            row = {"arm": arm, "path": str(path.relative_to(folder)), "sha256": sha(path),
                   "validation_nll": float(-logs(load(path), axes, bits).mean())}
            rows.append(row)
            options.append(row)
        chosen[arm] = min(options, key=lambda r: r["validation_nll"])
    write(folder / "selection.json", {"chosen": chosen, "all_candidates": rows,
                                       "cpu_seconds": time.process_time() - cpu})


def score(folder):
    selection = json.loads((folder / "selection.json").read_text())
    for row in selection["all_candidates"]:
        assert sha(folder / row["path"]) == row["sha256"]
    target = MPS(load(folder / "trusted-reference.npz"))
    with np.load(folder / "trusted-test.npz") as saved:
        axes, bits = saved["axes"], saved["bits"]
    results = {}
    for arm, row in selection["chosen"].items():
        candidate = load(folder / row["path"])
        fit_info = json.loads((folder / arm / "fit.json").read_text())
        results[arm] = {**row, "whole_state_fidelity": target.fidelity(MPS(candidate)),
                        "test_nll": float(-logs(candidate, axes, bits).mean()), "work": fit_info}
    write(folder / "results.json", {"kind": "SIMULATED_DEVELOPMENT_SCREEN",
          "selected": results, "ledger": json.loads((folder / "ledger.json").read_text()),
          "selection_sha256": sha(folder / "selection.json"),
          "no_topology_or_controlled_wall_time_claim": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fit", "freeze", "score"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.case is None:
            parser.error("prepare requires --case")
        prepare(args.folder, args.case)
    elif args.mode == "fit":
        if args.arm is None:
            parser.error("fit requires --arm")
        fit(args.folder, args.arm)
    elif args.mode == "freeze":
        freeze(args.folder)
    else:
        score(args.folder)

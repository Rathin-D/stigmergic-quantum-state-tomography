"""Run the predeclared small recoverability audit, one independently saved task."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "JAX_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
                 "TF_NUM_INTEROP_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark/guo_yang"))

import numpy as np  # noqa: E402
from scipy.optimize import least_squares, minimize  # noqa: E402

from quantum_swarms import recoverability as R  # noqa: E402


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_state(path, state):
    np.savez_compressed(path, state=state)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optimizer_info(result):
    return {"success": bool(result.success), "message": str(result.message),
            "nfev": int(result.nfev), "iterations": int(getattr(result, "nit", 0))}


def dense_task(folder, family, t):
    import families

    g, hz = (1.0, 0.0) if family == "integrable" else (1.05, 0.5)
    n = 8
    truth = R.quench_exact(n, t, g, hz)
    tensors, tebd_info = families.quench(n, t, g=g, hz=hz)
    value = tensors[0].reshape(2, -1)
    for tensor in tensors[1:]:
        value = np.einsum("xa,asb->xsb", value, tensor).reshape(-1, tensor.shape[-1])
    tebd = R.normalized(value.ravel())
    comparison = {"fidelity": float(abs(np.vdot(truth, tebd))**2),
                  "max_four_site_frobenius": float(np.max(np.linalg.norm(
                      R.windows(truth, 4) - R.windows(tebd, 4), axis=(1, 2)))), **tebd_info}
    save_state(folder / "truth.npz", truth)
    rows = []
    rng = np.random.default_rng(np.random.SeedSequence([710, 0]))
    start = R.normalized(rng.normal(size=2**n) + 1j * rng.normal(size=2**n))
    x0 = np.concatenate((start.real, start.imag))
    for width in (3, 4):
        targets = R.windows(truth, width)
        result = minimize(R.dense_objective, x0.copy(), args=(targets, width), jac=True,
                          method="L-BFGS-B", options={"maxiter": 1500, "maxcor": 40,
                                                     "ftol": 1e-25, "gtol": 1e-12})
        candidates = [("lbfgs", result.x, optimizer_info(result))]
        if width == 4:
            least = least_squares(
                lambda x, targets=targets, width=width: R.residual(x[:2**n] + 1j * x[2**n:], targets, width),
                result.x, jac=lambda x, width=width: R.dense_residual_jacobian(x, width),
                max_nfev=120, ftol=1e-13, xtol=1e-13, gtol=1e-13,
            )
            candidates.append(("gauss_newton_continuation", least.x, optimizer_info(least)))
        # Each fixed candidate is saved before privileged truth-overlap scoring.
        for method, x, info in candidates:
            state = R.normalized(x[:2**n] + 1j * x[2**n:])
            digest = save_state(folder / f"candidate-L{width}-{method}.npz", state)
            rows.append({"width": width, "method": method, "sha256": digest,
                         "training_squared_frobenius": float(np.sum(R.residual(state, targets, width)**2)),
                         "fidelity": float(abs(np.vdot(truth, state))**2), **info})
        singular, weakest, ranks = R.tangent_spectrum(truth, width)
        np.savez_compressed(folder / f"spectrum-L{width}.npz", singular=singular, weakest=weakest)
        perturbations = []
        for angle in (0.1, 0.03, 0.01, 0.003):
            perturbed = np.cos(angle) * truth + np.sin(angle) * weakest
            perturbations.append({"angle": angle,
                                  "infidelity": float(1 - abs(np.vdot(truth, perturbed))**2),
                                  "marginal_frobenius": float(np.linalg.norm(R.residual(perturbed, targets, width)))})
        write(folder / f"geometry-L{width}.json", {
            "physical_real_dimension": len(singular), "ranks": ranks,
            "largest_sv": float(singular[0]), "smallest_sv": float(singular[-1]),
            "perturbations": perturbations,
            "scope": "privileged local Frobenius sensitivity; no independent-shot Fisher claim",
        })
    return {"family": family, "time": t, "qubits": n, "tebd_check": comparison, "fits": rows}


def hermitian_basis(d):
    out = [np.diag(np.eye(d)[i]).astype(complex) for i in range(d)]
    for i in range(d):
        for j in range(i + 1, d):
            e = np.outer(np.eye(d)[i], np.eye(d)[j])
            out.extend(((e + e.T) / np.sqrt(2), 1j * (e - e.T) / np.sqrt(2)))
    return np.array(out)


def ring_task(folder):
    rows = []
    for g in (-1.0, -0.5):
        n, width = 10, 4
        sectors, target = R.ring_sectors(n, g)
        np.savez_compressed(folder / f"ring-g{g}.npz", sectors=sectors, target=target)
        coeff = sectors.conj().T @ target
        truth_sector = np.outer(coeff, coeff.conj())
        for cyclic in (False, True):
            blocks, errors = [], []
            for start in range(n if cyclic else n - width + 1):
                sites = [(start + j) % n for j in range(width)]
                rest = [s for s in range(n) if s not in sites]
                v = sectors.reshape((2,) * n + (4,)).transpose(sites + rest + [n])
                v = v.reshape(2**width, -1, 4)
                mapping = np.einsum("xak,yal->xykl", v, v.conj())
                images = np.einsum("xykl,ikl->xyi", mapping, hermitian_basis(4)).reshape(-1, 16)
                blocks.extend((images.real, images.imag))
                difference = np.einsum("xykl,kl->xy", mapping, truth_sector - np.eye(4) / 4)
                errors.append(float(np.linalg.norm(difference)))
            singular = np.linalg.svd(np.vstack(blocks), compute_uv=False)
            rows.append({"g": g, "cyclic": cyclic, "fidelity_with_uniform_mixture": 0.25,
                         "max_window_frobenius": max(errors),
                         "ranks": {str(tol): int(np.sum(singular > tol * singular[0]))
                                   for tol in (1e-7, 1e-9, 1e-11)},
                         "singular_values": singular.tolist(),
                         "rank_scope": "16-dimensional Hermitian boundary sector, including trace"})
        p = R.periodic_probabilities(target, width)
        q = sum(R.periodic_probabilities(sectors[:, i], width) for i in range(4)) / 4
        tv = np.abs(p - q).sum(axis=1) / 2
        # q is a four-sector mixture containing the target's support; floor is roundoff only.
        kl = np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(q, 1e-300)), axis=1)
        rows.append({"g": g, "full_register_periodic_settings": 81,
                     "mean_joint_kl": float(kl.mean()), "max_joint_tv": float(tv.max()),
                     "best_periodic_pattern_index": int(tv.argmax()),
                     "scope": "exact distributions; uniform settings; no sampled-shot performance"})
    return {"qubits": 10, "width": 4, "rows": rows}


def production_task(folder, family, prepared_from=None, phase_seconds=180):
    import families
    import gy_benchmark as G

    from quantum_swarms.constructive_init import initialize_from_counts
    from quantum_swarms.physics import MPS
    from quantum_swarms.window_fit import WindowLikelihood, make_local_packet

    g, hz = (1.0, 0.0) if family == "integrable" else (1.05, 0.5)
    if prepared_from is None:
        tensors, target_info = families.quench(32, 2.0, g=g, hz=hz)
        target = MPS(tensors)
        G.save_mps(folder / "truth.npz", tensors)
        counts, _ = G.exact_tables(target, 4)
        np.savez_compressed(folder / "observed.npz", counts=counts)
        start, init_info = initialize_from_counts(counts, bond=16, seed=0, retained_rank=4, max_sweeps=4)
        G.save_mps(folder / "start.npz", start)
        write(folder / "initialization.json", init_info)
    else:
        original = json.loads((prepared_from / "metadata.json").read_text())
        if original["arguments"]["task"] != "production" or original["arguments"]["family"] != family:
            raise ValueError("Prepared input belongs to a different task")
        hashes = {}
        for name in ("truth.npz", "observed.npz", "start.npz", "initialization.json"):
            shutil.copyfile(prepared_from / name, folder / name)
            hashes[name] = G.sha(folder / name)
        target = G.load_mps(folder / "truth.npz")
        with np.load(folder / "observed.npz") as saved:
            counts = saved["counts"].copy()
        start = list(G.load_mps(folder / "start.npz").tensors)
        target_info = {"reused_from": str(prepared_from), "hashes": hashes}
    shapes = [list(t.shape) for t in start]
    problem = WindowLikelihood(make_local_packet(start, counts, 0, 31))
    options = {"maxiter": 4000, "maxfun": 5000, "maxls": 40, "gtol": 1e-7, "ftol": 1e-12}
    candidates = []
    phase_times = {}

    def fit_phase(name, initial, limits):
        started, saved_at = time.monotonic(), [0.0]

        def callback(intermediate_result):
            elapsed = time.monotonic() - started
            if elapsed - saved_at[0] >= 30:
                G.save_mps(folder / f"progress-{name}.npz", problem.tensors(intermediate_result.x))
                write(folder / f"progress-{name}.json", {"nll": float(intermediate_result.fun),
                                                       "seconds": elapsed, **problem.work})
                saved_at[0] = elapsed
            if elapsed >= phase_seconds:
                raise StopIteration

        result = minimize(problem.value_and_grad, initial, method="L-BFGS-B", jac=True,
                          options=limits, callback=callback)
        phase_times[name] = time.monotonic() - started
        return result

    ordinary = fit_phase("ordinary", problem.initial_vector, options)
    G.save_mps(folder / "ordinary.npz", problem.tensors(ordinary.x))
    write(folder / "ordinary-exit.json", {**optimizer_info(ordinary), "nll": float(ordinary.fun),
                                          "options": options, "gradient_inf": float(np.max(np.abs(ordinary.jac)))})
    tight_options = {**options, "gtol": 1e-12, "ftol": 1e-20, "maxcor": 40}
    tighter = fit_phase("tighter", ordinary.x, tight_options)
    G.save_mps(folder / "tighter.npz", problem.tensors(tighter.x))
    write(folder / "tighter-exit.json", {**optimizer_info(tighter), "nll": float(tighter.fun),
                                         "options": tight_options, "gradient_inf": float(np.max(np.abs(tighter.jac)))})
    write(folder / "training-history.json", problem.history)
    # Freeze both candidates before any truth overlap or larger-window diagnostic.
    p = counts / counts.sum(axis=-1, keepdims=True)
    truth_nll = float(-np.sum(counts * np.log(np.maximum(p, 1e-12))) / counts.sum())
    for name, result in (("ordinary", ordinary), ("tighter", tighter)):
        candidate = G.load_mps(folder / f"{name}.npz")
        probability, _ = G.exact_tables(candidate, 4)
        q = probability / probability.sum(axis=-1, keepdims=True)
        # This scorer matches the probability-floor convention of the production kernel.
        scored_nll = float(-np.sum(counts * np.log(np.maximum(q, 1e-12))) / counts.sum())
        candidates.append({"method": name, "nll": float(result.fun), "scored_nll": scored_nll,
                           "excess_training_nll": scored_nll - truth_nll,
                           "fidelity": float(target.fidelity(candidate)),
                           "sha256": G.sha(folder / f"{name}.npz"), **optimizer_info(result)})
    return {"family": family, "qubits": 32, "time": 2.0, "width": 4,
            "target": target_info, "actual_shapes": shapes, "requested_cap": 16,
            "work": problem.work, "phase_seconds_limit": phase_seconds,
            "phase_wall_seconds": phase_times, "fits": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("dense", "ring", "production"), required=True)
    parser.add_argument("--family", choices=("integrable", "chaotic"), default="integrable")
    parser.add_argument("--time", type=float, default=2.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared-from", type=Path)
    parser.add_argument("--phase-seconds", type=float, default=180)
    args = parser.parse_args()
    if not np.isfinite(args.phase_seconds) or args.phase_seconds <= 0:
        parser.error("Phase seconds must be finite and positive")
    args.out.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), ROOT / "src/quantum_swarms/recoverability.py",
             ROOT / "src/quantum_swarms/window_fit.py", ROOT / "src/quantum_swarms/constructive_init.py",
             ROOT / "benchmark/guo_yang/families.py"]
    metadata = {"kind": "SIMULATED_EXACT_PROBABILITY_DIAGNOSTIC", "physical_copies": 0,
                "arguments": {**vars(args), "out": str(args.out),
                              "prepared_from": str(args.prepared_from) if args.prepared_from else None},
                "python": sys.version,
                "platform": platform.platform(), "load_start": list(os.getloadavg()),
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_hashes": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                "libraries": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "quimb", "jax")},
                "thread_environment": {k: v for k, v in os.environ.items() if k.endswith("NUM_THREADS")},
                "scope": "Truth-based diagnostics, not a blind adaptive learner or finite-shot certificate"}
    write(args.out / "metadata.json", metadata)
    wall, cpu = time.monotonic(), time.process_time()
    try:
        if args.task == "ring":
            result = ring_task(args.out)
        elif args.task == "dense":
            result = dense_task(args.out, args.family, args.time)
        else:
            result = production_task(args.out, args.family, args.prepared_from, args.phase_seconds)
    except Exception as error:
        write(args.out / "failure.json", {"error": repr(error), "wall_seconds": time.monotonic() - wall})
        raise
    result.update(wall_seconds=time.monotonic() - wall, cpu_seconds=time.process_time() - cpu,
                  load_end=list(os.getloadavg()))
    write(args.out / "results.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

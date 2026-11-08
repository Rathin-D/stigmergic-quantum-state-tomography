"""Fit unchanged observations under an explicitly declared real pure-MPS prior."""

import argparse
import importlib.util
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from quantum_swarms.mps_backend import GlobalMPSModel
from quantum_swarms.physics import MPS
from quantum_swarms.provenance import finish_run, start_run, write_json

CONDITIONED_PATH = Path(__file__).with_name("conditioned_fit.py")
SPEC = importlib.util.spec_from_file_location("hans_real_conditioned_helpers", CONDITIONED_PATH)
conditioned = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(conditioned)
helpers = conditioned.helpers


def self_contraction(tensors, conjugate=True):
    """Contract <psi|psi> or sum(psi**2), without constructing a statevector."""
    env = np.ones((1, 1), dtype=np.complex128)
    for tensor in tensors:
        env = np.einsum(
            "ab,air,bis->rs", env, tensor, tensor.conj() if conjugate else tensor, optimize=True
        )
    return complex(env[0, 0])


def real_projection(tensors):
    """Exact Re(exp(i theta) psi), using at most twice each learned bond size."""
    arrays = [np.array(tensor, dtype=np.complex128, copy=True) for tensor in tensors]
    if not arrays or any(
        array.ndim != 3 or array.shape[1] != 2 or not np.all(np.isfinite(array)) for array in arrays
    ):
        raise ValueError("Expected finite MPS tensors")
    if (
        arrays[0].shape[0] != 1
        or arrays[-1].shape[2] != 1
        or any(a.shape[-1] != b.shape[0] for a, b in zip(arrays[:-1], arrays[1:], strict=True))
    ):
        raise ValueError("MPS boundary or adjacent bonds do not match")
    norm = self_contraction(arrays).real
    bilinear = self_contraction(arrays, conjugate=False)
    if not math.isfinite(norm) or norm <= 0 or not np.isfinite(bilinear):
        raise ValueError("Learned warm state has zero or non-finite norm")
    tiny = abs(bilinear) <= 1e-14 * norm
    theta = 0.0 if tiny else -0.5 * float(np.angle(bilinear))
    arrays[0] *= np.exp(1j * theta)
    if len(arrays) == 1:
        projected = [arrays[0].real.copy()]
    else:
        projected = [np.concatenate((arrays[0].real, -arrays[0].imag), axis=2)]
        for tensor in arrays[1:-1]:
            top = np.concatenate((tensor.real, -tensor.imag), axis=2)
            bottom = np.concatenate((tensor.imag, tensor.real), axis=2)
            projected.append(np.concatenate((top, bottom), axis=0))
        projected.append(np.concatenate((arrays[-1].real, arrays[-1].imag), axis=0))
    projected_norm = self_contraction(projected).real
    expected = 0.5 * (norm + np.real(np.exp(2j * theta) * bilinear))
    if (
        not np.isfinite(projected_norm)
        or projected_norm <= 0
        or not np.isclose(projected_norm, expected, rtol=1e-10, atol=1e-12 * norm)
    ):
        raise ValueError("Real block-MPS projection failed its norm identity")
    stats = {
        "warm_norm_squared": norm,
        "warm_bilinear_overlap": {"real": bilinear.real, "imag": bilinear.imag},
        "warm_vs_conjugate_fidelity": abs(bilinear / norm) ** 2,
        "phase_radians": theta,
        "phase_zero_tie": tiny,
        "phase_zero_relative_threshold": 1e-14,
        "exact_real_projection_norm_squared": projected_norm,
        "projection_norm_fraction": projected_norm / norm,
        "optimal_unrestricted_real_norm_fraction": 0.5 * (1 + abs(bilinear) / norm),
        "warm_vs_exact_real_projection_fidelity": MPS(tensors).fidelity(MPS(projected)),
    }
    return projected, stats


def compress_real(tensors, bond):
    """Learned-state TT-SVD approximation, followed by exact-shape zero padding."""
    if type(bond) is not int or bond < 1:
        raise ValueError("Bond dimension must be a positive integer")
    if any(np.iscomplexobj(tensor) and np.any(np.imag(tensor) != 0) for tensor in tensors):
        raise ValueError("Compression requires real tensors")
    arrays = [np.asarray(tensor).real.astype(np.float64, copy=True) for tensor in tensors]
    norm = self_contraction(arrays).real
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Cannot compress a zero or non-finite real projection")
    arrays[0] /= np.sqrt(norm)
    n = len(arrays)
    dimensions = [1] + [min(bond, 2**site, 2 ** (n - site)) for site in range(1, n)] + [1]
    # Left orthonormalization may reduce oversized 2*chi boundary bonds without truncation.
    for site in range(n - 1):
        left, physical, right = arrays[site].shape
        q, r = np.linalg.qr(arrays[site].reshape(left * physical, right), mode="reduced")
        arrays[site] = q.reshape(left, physical, q.shape[1])
        arrays[site + 1] = np.einsum("ab,bsd->asd", r, arrays[site + 1])
    discarded = 0.0
    for site in range(n - 1, 0, -1):
        left, physical, right = arrays[site].shape
        u, singular, vh = np.linalg.svd(
            arrays[site].reshape(left, physical * right), full_matrices=False
        )
        rank = min(dimensions[site], singular.size)
        discarded += float(np.sum(singular[rank:] ** 2))
        arrays[site] = vh[:rank].reshape(rank, physical, right)
        arrays[site - 1] = np.einsum("lpa,ab->lpb", arrays[site - 1], u[:, :rank] * singular[:rank])
    retained_norm = self_contraction(arrays).real
    if not math.isfinite(retained_norm) or retained_norm <= 0:
        raise ValueError("Real compression produced a zero or non-finite state")
    arrays[0] /= np.sqrt(retained_norm)
    padded = []
    for site, tensor in enumerate(arrays):
        target = np.zeros((dimensions[site], 2, dimensions[site + 1]), dtype=np.float64)
        target[: tensor.shape[0], :, : tensor.shape[2]] = tensor
        padded.append(target)
    overlap = MPS(tensors).fidelity(MPS(padded))
    return padded, {
        "compression_method": "Left QR then right TT-SVD; not globally optimal real bond-chi fitting",
        "compression_retained_norm_squared": retained_norm,
        "discarded_singular_weight_sum": discarded,
        "exact_projection_vs_initial_fidelity": overlap,
        "compression_infidelity": 1 - overlap,
        "initial_norm_squared": self_contraction(padded).real,
        "zero_padding_limitation": "Rank-deficient padding can leave inactive gradient directions",
    }


def make_real_objective(model, history):
    """Differentiate real tensor leaves only; count data is the sole training input."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree

    if any(np.any(np.asarray(imag) != 0) for _, imag in model.params):
        raise ValueError("Real-only optimization requires exactly zero imaginary parameters")
    initial, unravel_real = ravel_pytree([real for real, _ in model.params])
    counts = jnp.asarray(model.counts.copy())

    def unpack(vector):
        return [(real, jnp.zeros_like(real)) for real in unravel_real(vector)]

    @jax.jit
    def value_gradient(vector):
        return jax.value_and_grad(
            lambda flat: model.model.nll(
                unpack(flat), windows=list(range(model.n - 2)), counts=counts
            )
        )(vector)

    calls = {"gradient_evaluations": 0}

    def objective(vector):
        calls["gradient_evaluations"] += 1
        value, gradient = value_gradient(jnp.asarray(vector, dtype=initial.dtype))
        value, gradient = float(value), np.asarray(gradient, dtype=float)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise ValueError("Non-finite real observed-data loss or gradient")
        history.append(
            {
                "evaluation": calls["gradient_evaluations"],
                "nll": value,
                "gradient_inf_norm": float(np.max(np.abs(gradient))),
            }
        )
        return value, gradient

    return np.asarray(initial, dtype=float), unpack, objective, calls


def optimize_real_model(model, options, history):
    flat, unpack, objective, calls = make_real_objective(model, history)
    optimized = minimize(objective, flat, method="L-BFGS-B", jac=True, options=options)
    if (
        not np.all(np.isfinite(optimized.x))
        or not np.all(np.isfinite(optimized.jac))
        or not np.isfinite(optimized.fun)
    ):
        raise ValueError("Optimizer returned non-finite parameters, objective or gradient")
    model.params, model._cache = unpack(optimized.x), None
    return {
        "method": "L-BFGS-B",
        "options": options,
        "real_parameter_count": int(flat.size),
        "imaginary_parameter_count_optimized": 0,
        "nfev": int(optimized.nfev),
        "njev": int(optimized.njev),
        "nit": int(optimized.nit),
        "success": bool(optimized.success),
        "status": int(optimized.status),
        "message": str(optimized.message),
        "gradient_inf_norm": float(np.max(np.abs(optimized.jac))),
        "gradient_l2_norm": float(np.linalg.norm(optimized.jac)),
        "optimizer_final_objective": float(optimized.fun),
        "actual_full_likelihood_gradient_evaluations": calls["gradient_evaluations"],
        "tensor_blocks_differentiated": calls["gradient_evaluations"] * model.n,
    }


def save_candidate(path, tensors):
    np.savez_compressed(path, **{f"site_{site}": tensor for site, tensor in enumerate(tensors)})


def run(source, output, maxiter=15000, maxfun=18000):
    if any(type(value) is not int or value < 1 for value in (maxiter, maxfun)):
        raise ValueError("Optimizer limits must be positive integers")
    source, manifest, config, observations, shots = helpers.verified_input(source)
    warm = helpers.load_warm_candidate(source, manifest, config)
    counts = conditioned.observed_counts(config, observations)
    options = {"maxiter": maxiter, "maxfun": maxfun, "gtol": 1e-7, "ftol": 1e-12, "maxls": 40}
    evidence = {
        "kind": "SIMULATED_REPLAY",
        "protocol": "hard_real_pure_mps_observed_fit",
        "prior": "DECLARED REAL PURE-MPS PRIOR",
        "scope": "Real pure states up to global phase in the computational basis; invalid for general complex states",
        "original_measured_shots": shots,
        "additional_measurement_shots": 0,
        "training_data": "Unchanged observed counts; no empirical outcome pooling",
        "initialization": "Phase-optimal learned real component, then learned-state TT-SVD to declared bond",
        "selection": "Final optimizer endpoint; observed NLL/gradient and fixed limits only",
        "evaluation": "Privileged referee only after endpoint persisted; no uniqueness certificate",
        "limitations": "One deterministic initialization; real-state restriction and TT-SVD imply no promised advantage",
    }
    output = Path(output)
    start_run(
        output,
        {"base": config, "kind": "real_mps_fit", "optimizer": options, "prior": evidence["prior"]},
    )
    history, started = [], time.perf_counter()
    try:
        write_json(output / "evidence.json", evidence)
        inputs = output / "input"
        inputs.mkdir()
        for name in (
            "checksums.json",
            "config.json",
            "provenance.json",
            "events.jsonl",
            "evidence.json",
            "candidate-shared.npz",
        ):
            shutil.copyfile(source / name, inputs / name)
        provenance = json.loads((output / "provenance.json").read_text())
        for path in (
            Path(__file__),
            CONDITIONED_PATH,
            conditioned.LBFGS_PATH,
            conditioned.lbfgs.HELPER_PATH,
        ):
            target = output / "source/hans" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
            provenance.setdefault("source_sha256", {})[str(target.relative_to(output))] = (
                helpers.digest(target)
            )
        write_json(output / "provenance.json", provenance)
        write_json(
            output / "input-manifest.json",
            {
                "source_path": str(source),
                "manifest_sha256": helpers.digest(source / "checksums.json"),
                "original_artifact_sha256": manifest,
                "input_candidate_artifact_sha256": manifest["candidate-shared.npz"],
                "input_candidate_tensor_sha256": helpers.tensor_digest(MPS(warm)),
                "raw_counts_sha256": conditioned.array_digest(counts),
                "acquisition_rng_scheme": config.get("rng_scheme", "legacy_unrecorded"),
            },
        )
        projected, projection = real_projection(warm)
        initial, compression = compress_real(projected, config["bond_dimension"])
        initialization = {
            **projection,
            **compression,
            "warm_vs_initial_fidelity": MPS(warm).fidelity(MPS(initial)),
            "initial_candidate_sha256": helpers.tensor_digest(MPS(initial)),
            "warm_candidate_sha256": helpers.tensor_digest(MPS(warm)),
            "optimizer_state": "Fresh L-BFGS-B; imaginary leaves fixed exactly zero",
        }
        write_json(output / "initialization.json", initialization)
        save_candidate(output / "candidate-exact-real-projection.npz", projected)
        save_candidate(output / "candidate-initial.npz", initial)
        np.savez_compressed(output / "counts.npz", original_observed=counts, training=counts)
        model = GlobalMPSModel(
            config["qubits"], config["bond_dimension"], config["seed"], config["learning_rate"]
        )
        helpers.install_warm_candidate(model, initial)
        model.counts = counts.copy()
        initial_nll = conditioned.nll_for_counts(model, counts)
        if not math.isfinite(initial_nll):
            raise ValueError("Non-finite initial observed-data likelihood")
        statistics = optimize_real_model(model, options, history)
        candidate = model.candidate()
        if any(np.any(tensor.imag != 0) for tensor in candidate.tensors):
            raise ValueError("Hard real-MPS constraint was violated")
        final_nll = conditioned.nll_for_counts(model, counts)
        if not math.isfinite(final_nll):
            raise ValueError("Non-finite final observed-data likelihood")
        save_candidate(output / "candidate-shared.npz", candidate.tensors)
        statistics.update(
            {
                "initial_original_observed_nll": initial_nll,
                "final_original_observed_nll": final_nll,
                "raw_counts_sha256": conditioned.array_digest(counts),
                "training_counts_sha256": conditioned.array_digest(model.counts),
                "candidate_sha256": helpers.tensor_digest(candidate),
                "candidate_artifact_sha256": helpers.digest(output / "candidate-shared.npz"),
                "fit_wall_seconds": time.perf_counter() - started,
            }
        )
        if not np.array_equal(model.counts, counts):
            raise ValueError("Observed training counts were mutated")
        write_json(output / "training-history.json", history)
        write_json(output / "fixed-candidate.json", statistics)
        # First access to Nature is after the hard-real endpoint is saved and fixed.
        target = conditioned.trusted_target(config)
        result = {
            **evidence,
            "qubits": config["qubits"],
            "seed": config["seed"],
            "initialization": initialization,
            "optimizer": statistics,
            **conditioned.score_candidate(model, target),
            "wall_seconds": time.perf_counter() - started,
            "verdict": "INCONCLUSIVE: numerical fit does not establish capacity, uniqueness or generic recovery",
            "isolation_limit": "In-process discipline; not a security boundary",
        }
        write_json(output / "result.json", result)
    except Exception as error:
        write_json(output / "training-history.json", history)
        write_json(
            output / "failure.json",
            {
                "kind": evidence["kind"],
                "prior": evidence["prior"],
                "type": type(error).__name__,
                "message": str(error),
                "recorded_gradient_evaluations": len(history),
            },
        )
        finish_run(output)
        raise
    finish_run(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maxiter", type=int, default=15000)
    parser.add_argument("--maxfun", type=int, default=18000)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.maxiter, args.maxfun), indent=2))


if __name__ == "__main__":
    main()

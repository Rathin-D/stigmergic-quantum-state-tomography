"""Verify frozen artifacts and independently contract selected-state fidelities."""
# isort: skip_file

import argparse
import json
from pathlib import Path

from integrated_screen import load, sha, write

import numpy as np
from quantum_swarms.parallel_readout import _canonical_tensors
from quantum_swarms.physics import MPS


def scaled_fidelity(a, b):
    """Scale every overlap step; retain log F when float64 F underflows."""
    def log_inner(x, y):
        env, scale = np.ones((1, 1), dtype=complex), 0.
        for u, v in zip(x.tensors, y.tensors, strict=True):
            env = np.einsum("ab,air,bis->rs", env, u, v.conj(), optimize=True)
            magnitude = float(np.max(np.abs(env)))
            if magnitude == 0:
                return -np.inf
            env /= magnitude
            scale += np.log(magnitude)
        return float(scale + np.log(abs(env[0, 0])))

    value = 2 * log_inner(a, b) - log_inner(a, a) - log_inner(b, b)
    if np.isnan(value) or value == np.inf:
        raise FloatingPointError("Undefined state overlap")
    value = min(0., value)
    return {"whole_state_fidelity": float(np.exp(value)),
            "log_whole_state_fidelity": value if np.isfinite(value) else None,
            "per_site_fidelity": float(np.exp(value / a.n))}


def verify(root, output, summary=None):
    frozen = json.loads((root / "panel-freeze.json").read_text())
    for name, expected in frozen.items():
        assert sha(root / name) == expected, name
    checks, starts, references = [], [], {}
    for path in sorted(root.glob("*/results.json")):
        folder = path.parent
        prep = json.loads((folder / "preparation.json").read_text())
        for name, expected in prep["input_sha256"].items():
            assert sha(folder / name) == expected, name
        reference = MPS(list(_canonical_tensors(load(folder / "trusted-reference.npz"))))
        references[folder.name] = reference
        initial = MPS(list(_canonical_tensors(load(folder / "initial.npz"))))
        initial_score = scaled_fidelity(reference, initial)
        starts.append({"case": folder.name, "initial_whole_state_fidelity": initial_score["whole_state_fidelity"],
                       "initial_log_whole_state_fidelity": initial_score["log_whole_state_fidelity"],
                       "initial_per_site_fidelity": initial_score["per_site_fidelity"],
                       "initial_actual_max_bond": max(t.shape[2] for t in initial.tensors)})
        result = json.loads(path.read_text())
        for row in result["results"]:
            fixed = json.loads((folder / row["method"] / "fixed.json").read_text())
            assert fixed["initial_sha256"] == prep["input_sha256"]["initial.npz"]
            assert fixed["counts_sha256"] == prep["input_sha256"]["counts.npz"]
            candidate = MPS(list(_canonical_tensors(load(folder / row["method"] / "candidate.npz"))))
            stable = scaled_fidelity(reference, candidate)
            value = stable["whole_state_fidelity"]
            error = abs(value - row["whole_state_fidelity"])
            assert np.isfinite(value) and error < 1e-9, (folder.name, row["method"], error)
            checks.append({"case": folder.name, "method": row["method"],
                           "independent_fidelity": value, "absolute_error": error,
                           "log_whole_state_fidelity": stable["log_whole_state_fidelity"],
                           "stable_per_site_fidelity": stable["per_site_fidelity"],
                           "actual_selected_max_bond": max(t.shape[2] for t in candidate.tensors)})
    paired = []
    if summary is not None:
        panel = json.loads(summary.read_text())
        for pair in panel["controlled_pairs"]:
            prefix = pair["matching_completed_prefix"]
            if prefix:
                name = f"pass-{prefix['pass']}.npz"
                path = root / pair["case"] / "serial_relay" / name
                assert sha(path) == prefix["sha256"]
                assert sha(root / pair["case"] / "parallel_relay" / name) == prefix["sha256"]
                assert sha(summary.parent / prefix["checkpoint"]) == prefix["sha256"]
                candidate = MPS(list(_canonical_tensors(load(path))))
                stable = scaled_fidelity(references[pair["case"]], candidate)
                paired.append({"case": pair["case"], "pass": prefix["pass"],
                               **stable,
                               "sha256": prefix["sha256"]})
    value = {"frozen_checkpoint_hashes_verified": len(frozen), "input_hashes_verified": True,
             "selected_fidelity_checks": checks, "initial_states": starts,
             "maximum_absolute_error": max(c["absolute_error"] for c in checks),
             "matched_schedule_checkpoints": paired,
             "fitting_or_additional_acquisitions": False,
             "method": "Scaled NumPy overlap contraction versus primary quimb contraction; normalized canonical inputs. Per-site values use log F to preserve underflowed global overlaps."}
    write(output, value)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    verify(args.root, args.output, args.summary)

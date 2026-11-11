"""Verify the archived quench audit, rescue scores and two-core panel without fitting."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np


REVISION = Path(__file__).resolve().parent
ROOT = REVISION.parents[1]
EVIDENCE = REVISION / "evidence"
RECOVERABILITY = EVIDENCE / "findings/recoverability"
RESCUE = RECOVERABILITY / "joint-mps-20261108"
LARGE = REVISION / "results/large-blocks-20261110"
LARGE_SOURCE = LARGE / "source_versions/0c6f2c5d93dda9f88d87ea6a750193056e72bb19"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_audit():
    audit = read(RECOVERABILITY / "20261104/historical-audit.json")
    source = ROOT / audit["source"]
    assert digest(source) == audit["sha256"]
    blocks = re.split(r"^## (Q .+)$", source.read_text(), flags=re.M)
    summaries = dict(zip(blocks[1::2], blocks[2::2], strict=True))
    assert {row["name"] for row in audit["rows"]} == summaries.keys()
    for row in audit["rows"]:
        block = summaries[row["name"]]
        cap, bonds = re.search(
            r"Bond cap (\d+); bonds actually used by the fitted chain \(seed 0\): (\[[^\]]+\])",
            block,
        ).groups()
        assert int(cap) == row["requested_cap"]
        assert json.loads(bonds) == row["actual_bonds"]
        assert max(row["actual_bonds"]) == row["actual_max_bond"]
    omitted = [row for row in audit["rows"] if row["requested_cap"] == 32]
    assert len(omitted) == 18 and max(row["actual_max_bond"] for row in omitted) == 16
    print(f"Quench audit: {len(omitted)} nominal cap-32 jobs, maximum actual bond 16.")


def load_mps(path):
    with np.load(path) as arrays:
        return [arrays[key] for key in arrays.files]


def overlap(left, right):
    environment = np.ones((1, 1), dtype=complex)
    for a, b in zip(left, right, strict=True):
        environment = np.einsum("ab,asc,bsd->cd", environment, a.conj(), b, optimize=True)
    return environment.item()


def verify_rescue():
    for name, expected in read(EVIDENCE / "IMPORT.json")["files"].items():
        assert digest(EVIDENCE / name) == expected, name
    for name, record in read(RESCUE / "manifest.json").items():
        file = RESCUE / name
        if file.is_file():
            assert file.stat().st_size == record["bytes"] and digest(file) == record["sha256"], name
    for family in ("integrable", "chaotic"):
        folder = RESCUE / family
        ledger = read(folder / "ledger.json")
        assert ledger["kind"] == "SIMULATED_FINITE_SHOT"
        assert ledger["qubits"] == 32 and len(ledger["patterns"]) == 81
        assert ledger["total_physical_copies"] == sum(row["copies"] for row in ledger["phases"].values()) == 207360
        for phase in ledger["phases"].values():
            record = folder / phase["file"]
            assert digest(record) == phase["sha256"]
            with np.load(record) as arrays:
                assert arrays["bits"].shape == (81, phase["shots_per_pattern"], 32)
            assert phase["copies"] == 81 * phase["shots_per_pattern"]
        reference = folder / "trusted-reference.npz"
        assert digest(reference) == ledger["target_sha256"]
        target = load_mps(reference)
        results = read(folder / "results.json")
        selection = read(folder / "selection.json")
        assert digest(folder / "selection.json") == results["selection_sha256"]
        assert digest(folder / "validation.npz") == selection["validation_sha256"]
        for name, expected in results["source_sha256"].items():
            assert digest(RESCUE / "source" / name) == expected, name
        initialization = read(folder / "initialization.json")
        shapes = initialization["actual_shapes"]
        assert max(max(shape[0], shape[-1]) for shape in shapes) == 16
        for index, expected in enumerate(initialization["starts_sha256"]):
            start = folder / f"start-{index}.npz"
            assert digest(start) == expected
            assert [list(tensor.shape) for tensor in load_mps(start)] == shapes
        for fit_file in folder.glob("*/fit.json"):
            fit = read(fit_file)
            assert fit["reason"] == "cpu_limit" and fit["cpu_limit_seconds"] == 600
        for method, row in results["selected"].items():
            choice = selection["chosen"][method]
            assert all(row[key] == choice[key] for key in choice)
            candidate_file = folder / row["candidate"]
            assert digest(candidate_file) == row["sha256"]
            candidate = load_mps(candidate_file)
            assert [list(tensor.shape) for tensor in candidate] == shapes
            fidelity = abs(overlap(target, candidate)) ** 2 / (
                overlap(target, target).real * overlap(candidate, candidate).real
            )
            assert math.isclose(fidelity, row["fidelity"], rel_tol=0, abs_tol=1e-12)
            print(f"Rescue {family}, {method}: whole-state F = {fidelity:.6f}.")


def verify_large_panel():
    for name, expected in read(LARGE / "checksums.json").items():
        file = LARGE / name
        if file.is_file():
            assert digest(file) == expected, name
    data = read(LARGE / "summary.json")
    plan = read(LARGE / "run-plan.json")
    freeze = read(LARGE / "panel-freeze.json")
    checks = read(LARGE / "crosschecks.json")
    assert digest(LARGE_SOURCE / "paper/revision/scripts/large_block_benchmark.py") == plan["script_sha256"]
    assert data["physical_copies"] == 0
    assert len(data["rows"]) == len(plan["fitting_order"]) == 18
    assert checks["frozen_checkpoint_hashes_verified"] == len(freeze)
    with (LARGE / "trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    assert len(trials) == len(data["rows"])
    fits = {}
    for row, trial in zip(data["rows"], trials, strict=True):
        assert all(str(value) == trial[key] for key, value in row.items())
        case = f"{row['family']}-{row['n']}"
        method = row["method"]
        assert row["candidate_sha256"] == freeze[f"{case}/{method}/candidate.npz"]
        fits[case, method] = row
    for pair in data["controlled_pairs"]:
        case = pair["case"]
        serial, parallel = (fits[case, method] for method in ("serial_relay", "parallel_relay"))
        for key in ("candidate_sha256", "gradient_evaluations", "completed_updates"):
            assert serial[key] == parallel[key]
        ratio = serial["wall_seconds"] / parallel["wall_seconds"]
        assert math.isclose(ratio, pair["serial_over_parallel_wall"])
        print(f"Two-core {case}: {ratio:.2f}x wall-time ratio at identical candidate hashes.")


if __name__ == "__main__":
    verify_audit()
    verify_rescue()
    verify_large_panel()

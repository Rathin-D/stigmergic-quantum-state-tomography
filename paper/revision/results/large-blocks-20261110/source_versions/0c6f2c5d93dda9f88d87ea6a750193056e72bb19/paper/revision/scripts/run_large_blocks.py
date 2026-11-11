"""Run the frozen large-chain panel, sequential timing jobs and final scoring."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).with_name("large_block_benchmark.py")
CASES = [("ising", 256), ("ising", 512), ("ising", 1024), ("xxz", 1024)]


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    jobs = []
    for family, n in CASES:
        methods = ["whole", "full_blocks", "live_blocks", "parallel_relay"]
        if n == 1024:
            methods.append("serial_relay")
        rng = np.random.default_rng(np.random.SeedSequence([20261110, 5, n, int(family == "xxz")]))
        rng.shuffle(methods)
        jobs.extend((family, n, method) for method in methods)
    plan = {"cases": CASES, "fitting_order": jobs, "cores": [0, 2],
            "order_rng_scheme": "split_v1, SeedSequence([20261110,5,N,family_index])",
            "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            "written_before_primary_preparation": True}
    (root / "run-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    records = []

    def execute(mode, family, n, method=None):
        folder = root / f"{family}-{n}"
        command = [sys.executable, str(SCRIPT), mode, "--folder", str(folder), "--cores", "0,2"]
        if mode == "prepare":
            command += ["--family", family, "--n", str(n)]
        if method:
            command += ["--method", method]
        tag = f"{family}-{n}-{mode}" + (f"-{method}" if method else "")
        start, load = time.monotonic(), list(os.getloadavg())
        with (root / f"{tag}.log").open("w") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
        row = {"mode": mode, "family": family, "n": n, "method": method,
               "command": command, "returncode": result.returncode,
               "wall_seconds": time.monotonic() - start, "host_load_before": load,
               "host_load_after": list(os.getloadavg())}
        records.append(row)
        (root / "executed.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if result.returncode:
            raise RuntimeError(f"Technical failure: inspect {tag}.log")

    for family, n in CASES:
        execute("prepare", family, n)
    for family, n, method in jobs:
        execute("fit", family, n, method)
    # Entire panel is immutable before the first privileged target/table is read.
    frozen = {}
    for family, n, method in jobs:
        folder = root / f"{family}-{n}" / method
        for p in folder.glob("*.npz"):
            frozen[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (root / "panel-freeze.json").write_text(json.dumps(frozen, indent=2) + "\n")
    for family, n in CASES:
        execute("score", family, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)

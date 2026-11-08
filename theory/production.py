"""Run the unchanged benchmark and keep compact, per-seed evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import itertools
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / "guo_yang"
ROOT = BENCH.parents[1]
DATA = HERE / "data"
sys.path.insert(0, str(BENCH))
import comm_test as C


def grid(task):
    if task.startswith("A"):
        n = int(task[1:])
        for width, bonds in ((3, (3, 4, 5, 6) if n != 64 else (5, 6)),
                             (4, (6, 7, 8) if n != 64 else ())):
            for chi, seed in itertools.product(bonds, range(3)):
                yield n, width, chi, seed, chi, 2000, 0
    elif task == "B":
        for width, chi in ((3, 4), (3, 5)):
            for seed, bond in itertools.product(range(3), (chi-1, chi, chi+1, chi+2, 16)):
                yield 24, width, chi, seed, bond, 2000, 0
    elif task == "C":
        for n, width, chi in ((32, 3, 4), (24, 3, 5)):
            for seed, cap in itertools.product(range(3), (50, 200, 2000)):
                yield n, width, chi, seed, 16, cap, 0
    elif task == "D":
        for seed, bond, copies in itertools.product(range(3), (3, 8), (0, 10000)):
            yield 12, 3, 3, seed, bond, 2000, copies
    elif task == "I":
        for seed, bond, copies in itertools.product(range(3), (3, 8), (1000, 100000)):
            yield 12, 3, 3, seed, bond, 2000, copies


def case(task, parameters, deadline):
    n, width, chi, seed, bond, cap, copies = parameters
    name = f"n{n}-l{width}-chi{chi}-t{seed}-b{bond}-i{10*cap}-shots{copies}"
    source = "A24" if task == "B" and bond == chi else task
    if task == "C" and n == 24 and cap == 2000 and (DATA / "raw" / "B" / name / "comm-results.csv").exists():
        source = "B"
    out = DATA / "raw" / source / name
    out.mkdir(parents=True, exist_ok=True)
    relative = str(out.relative_to(ROOT))
    cmd = [sys.executable, "benchmark/guo_yang/comm_test.py", "--hans", "../hans",
           "--out", relative, "--data", "shots" if copies else "exact",
           "--n", str(n), "--L", str(width), "--bond", str(bond), "--target", "random",
           "--target-bond", str(chi), "--target-seed", str(seed), "--seeds", "0",
           "--only", "central-long", "--skip-full", "--passes", "1", "--iters", "10",
           "--diagnose", "--jobs", "2"]
    if cap != 2000:
        cmd += ["--central-iters", str(cap)]
    if copies:
        cmd += ["--copies", str(copies)]
    row = dict(task=task, n=n, L=width, chi=chi, target_seed=seed, bond_cap=bond,
               start_seed=0, shot_seed=0 if copies else "", copies=copies,
               iter_cap=10*cap, command=shlex.join(["python", *cmd[1:]]))
    result = out / "comm-results.csv"
    if not result.exists():
        if time.monotonic() >= deadline:
            return {**row, 'status': 'batch deadline', 'error': 'case not started'}
        with (out / "driver.log").open("w") as log:
            with subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True) as proc:
                try:
                    rc = proc.wait(timeout=min(2700, max(0, deadline-time.monotonic())))
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    rc = proc.wait()
        if rc:
            details = "\n".join((out / "driver.log").read_text().splitlines()[-14:])
            for child in sorted((out / "logs").glob("*.log")):
                details += "\n" + "\n".join(child.read_text().splitlines()[-14:])
            return {**row, "status": f"failed ({rc})", "error": details}
    with result.open(newline="") as f:
        metrics, = csv.DictReader(f)
    folder = out / "runs" / "central-long-s0"
    fixed = json.loads((folder / "fixed.json").read_text())
    candidate = C.G.load_mps(folder / "candidate.npz")
    actual = max(t.shape[2] for t in candidate.tensors)
    row.update(status="ok", actual_bond=actual, nit=fixed["nit"],
               cap_reached=fixed["cap_reached"], **{key: metrics[key] for key in
               ("fidelity", "per_site_fidelity", "start_fidelity", "excess_train_loss",
                "heldout_kl", "seconds")})
    if task == "B":
        target = C.G.load_mps(out / f"N{n}" / "trusted-target.npz")
        p, _ = C.G.exact_tables(target, width + 1)
        q, _ = C.G.exact_tables(candidate, width + 1)
        kl = (p * (np.log(np.clip(p, 1e-15, None)) -
                   np.log(np.clip(q, 1e-15, None)))).sum(axis=-1).mean(axis=-1)
        row["validation_windows"] = json.dumps(kl.tolist(), separators=(",", ":"))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("A24", "A48", "A64", "B", "C", "D", "I"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    C.G.use_hans(ROOT.parent / "hans")
    C.G.enable_two_site_windows()
    pending = list(grid(args.task))
    rows = []
    deadline = time.monotonic() + 90*60
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda p: case(args.task, p, deadline), pending):
            rows.append(row)
            keys = list(dict.fromkeys(key for entry in rows for key in entry))
            output = DATA / f"{args.task}.csv"
            with output.with_suffix(".tmp").open("w", newline="") as f:
                writer = csv.DictWriter(f, keys, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            output.with_suffix(".tmp").replace(output)
            print(args.task, len(rows), len(pending), row["n"], row["L"], row["chi"],
                  row["target_seed"], row["bond_cap"], row["iter_cap"], row["status"],
                  row.get("fidelity", row.get("error")), flush=True)


if __name__ == "__main__":
    main()

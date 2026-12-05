"""Run a fixed four-fit comparison with pinned cores, RSS and wall safeguards."""

import argparse
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cpus", default="0,1,2")
    args = parser.parse_args()
    core_ids = [int(c) for c in args.cpus.split(",")]
    if not 1 <= len(core_ids) <= 3 or len(set(core_ids)) != len(core_ids):
        parser.error("Choose one to three distinct cores")
    if not set(core_ids) <= os.sched_getaffinity(0):
        parser.error("Requested cores are unavailable")
    cores = queue.Queue()
    for cpu in core_ids:
        cores.put(cpu)
    tasks = [(method, start) for start in range(2) for method in ("joint", "local")]

    def run(task):
        method, start = task
        cpu, began = cores.get(), time.monotonic()
        command = ["taskset", "-c", str(cpu), sys.executable,
                   str(Path(__file__).with_name("joint_mps_rescue.py")), "fit",
                   "--folder", str(args.folder), "--method", method, "--start", str(start)]
        result = {"method": method, "start": start, "cpu": cpu, "command": command,
                  "peak_observed_rss_kib": 0}
        try:
            with (args.folder / f"{method}-{start}.log").open("x") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                while process.poll() is None:
                    try:
                        status = Path(f"/proc/{process.pid}/status").read_text()
                        rss = next(int(line.split()[1]) for line in status.splitlines()
                                   if line.startswith("VmRSS:"))
                    except (OSError, StopIteration):
                        rss = 0
                    result["peak_observed_rss_kib"] = max(result["peak_observed_rss_kib"], rss)
                    reason = ("rss_limit" if rss > 4 * 1024**2 else
                              "wall_limit" if time.monotonic() - began > 1800 else None)
                    if reason:
                        result["failure"] = reason
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        break
                    time.sleep(0.5)
                result["exit_code"] = process.wait()
        finally:
            cores.put(cpu)
        result["wall_seconds"] = time.monotonic() - began
        print(json.dumps(result), flush=True)
        return result

    wall = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(core_ids)) as pool:
        results = [future.result() for future in as_completed([pool.submit(run, task) for task in tasks])]
    output = {"tasks": results, "wall_seconds": time.monotonic() - wall}
    (args.folder / "batch.json").write_text(json.dumps(output, indent=2) + "\n")
    return int(any(row.get("exit_code") != 0 or row.get("failure") for row in results))


if __name__ == "__main__":
    raise SystemExit(main())

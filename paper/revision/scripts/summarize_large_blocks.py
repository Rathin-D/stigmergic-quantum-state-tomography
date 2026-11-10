"""Curate frozen large-chain endpoints and render quality/resource comparisons."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from integrated_screen import ROOT, sha, write  # noqa: E402

LABELS = {"whole": "Whole chain", "full_blocks": "Full-objective blocks",
          "live_blocks": "Cached live blocks", "serial_relay": "Serial frozen relay",
          "parallel_relay": "Parallel frozen relay (2)"}
COLORS = {"whole": "#777777", "full_blocks": "#8758a3", "live_blocks": "#bd7b17",
          "serial_relay": "#b46046", "parallel_relay": "#167b85"}


def summarize(root, out):
    out.mkdir(parents=True, exist_ok=False)
    executions = json.loads((root / "executed.json").read_text())
    checks = json.loads((root / "crosschecks.json").read_text())
    stable = {(r["case"], r["method"]): r for r in checks["selected_fidelity_checks"]}
    launched = {(r["family"], r["n"], r["method"]): r for r in executions if r["mode"] == "fit"}
    rows, pairs, launches = [], [], []
    for case in sorted(root.glob('*/preparation.json')):
        folder = case.parent
        prep = json.loads(case.read_text())
        result = json.loads((folder / "results.json").read_text())
        with np.load(folder / "counts.npz") as z:
            global_count_bytes = z["counts"].nbytes
        with np.load(folder / "initial.npz") as z:
            global_tensor_bytes = sum(z[k].nbytes for k in z.files)
        for row in result["results"]:
            independent = stable[(folder.name, row["method"])]
            row["per_site_fidelity"] = independent["stable_per_site_fidelity"]
            row["log_whole_state_fidelity"] = independent["log_whole_state_fidelity"]
            fixed = json.loads((folder / row["method"] / "fixed.json").read_text())
            assert sha(folder / row["method"] / "candidate.npz") == row["candidate_sha256"]
            payloads = fixed["packet_payloads"]
            payload = max((sum(p[k] for k in ("input_tensor_payload_bytes", "boundary_payload_bytes",
                                            "count_payload_bytes")) for p in payloads), default=0)
            row.update(family=prep["family"], n=prep["n"],
                       launch_wall_seconds=launched[(prep["family"], prep["n"], row["method"])]["wall_seconds"],
                       cpu_limit_seconds=fixed["cpu_limit_seconds"],
                       parent_cpu_seconds=fixed["parent_cpu_seconds"],
                       children_cpu_seconds=fixed["children_cpu_seconds"],
                       peak_parent_rss_bytes=fixed["peak_parent_rss_kib"] * 1024,
                       max_regional_packet_bytes=payload,
                       global_count_bytes=global_count_bytes, global_initial_tensor_bytes=global_tensor_bytes,
                       max_boundary_bytes=max((p["boundary_payload_bytes"] for p in payloads), default=0),
                       peak_worker_process_rss_bytes=max((t.get("peak_process_rss_kib", 0) * 1024
                                                         for t in fixed["turns"]), default=0),
                       selected_pass=min(fixed["history"], key=lambda h: h["training_nll"])["pass"],
                       gradient_evaluations=sum(t.get("evaluations", 0) for t in fixed["turns"]),
                       recorded_passes=len(fixed["history"]) - 1,
                       complete_block_schedules=sum(sum(t.get("pass") == h["pass"] for t in fixed["turns"]) == fixed["blocks"]
                                                    for h in fixed["history"][1:]) if row["method"] != "whole" else 0)
            rows.append(row)
            launches.append(fixed["source"])
        lookup = {r["method"]: r for r in result["results"]}
        if "serial_relay" in lookup:
            serial, parallel = lookup["serial_relay"], lookup["parallel_relay"]
            pair = {"case": folder.name, "byte_identical_candidates": serial["candidate_sha256"] == parallel["candidate_sha256"],
                          "same_gradient_evaluations": serial["gradient_evaluations"] == parallel["gradient_evaluations"],
                          "same_updates": serial["completed_updates"] == parallel["completed_updates"],
                          "serial_over_parallel_wall": serial["wall_seconds"] / parallel["wall_seconds"],
                          "parallel_over_serial_cpu": parallel["total_cpu_seconds"] / serial["total_cpu_seconds"],
                          "whole_fidelity_difference": parallel["whole_state_fidelity"] - serial["whole_state_fidelity"],
                          "matching_completed_prefix": None}
            fs, fp = [json.loads((folder / method / "fixed.json").read_text())
                      for method in ("serial_relay", "parallel_relay")]
            for hs, hp in zip(fs["history"][1:], fp["history"][1:], strict=False):
                number = hs["pass"]
                assert number == hp["pass"]
                ts = [t for t in fs["turns"] if t["pass"] == number]
                tp = [t for t in fp["turns"] if t["pass"] == number]
                name = f"pass-{number}.npz"
                if len(ts) != fs["blocks"] or len(tp) != fp["blocks"]:
                    break
                ss = sorted((t["block"], t["evaluations"], t["iterations"], t["reason"]) for t in ts)
                sp = sorted((t["block"], t["evaluations"], t["iterations"], t["reason"]) for t in tp)
                if ss != sp or sha(folder / "serial_relay" / name) != sha(folder / "parallel_relay" / name):
                    break
                pair["matching_completed_prefix"] = {
                    "pass": number, "sha256": sha(folder / "serial_relay" / name),
                    "checkpoint": f"{folder.name}/matched-relay-{name}",
                    "block_turns": number * fs["blocks"],
                    "gradient_evaluations": sum(t["evaluations"] for t in fs["turns"] if t["pass"] <= number),
                    "serial_wall_seconds": hs["wall_seconds"], "parallel_wall_seconds": hp["wall_seconds"],
                    "serial_over_parallel_wall": hs["wall_seconds"] / hp["wall_seconds"],
                    "serial_meter_cpu_seconds": hs["cpu_seconds"], "parallel_meter_cpu_seconds": hp["cpu_seconds"],
                    "parallel_over_serial_cpu": hp["cpu_seconds"] / hs["cpu_seconds"],
                    "byte_identical_models_and_matching_optimizer_work": True}
            pairs.append(pair)
        dest = out / folder.name
        dest.mkdir()
        if "serial_relay" in lookup and pair["matching_completed_prefix"]:
            prefix = pair["matching_completed_prefix"]
            shutil.copyfile(folder / "serial_relay" / f"pass-{prefix['pass']}.npz", out / prefix["checkpoint"])
        for name in ("preparation.json", "initial.npz", "counts.npz", "trusted-reference.npz",
                     "trusted-evaluation.npz", "freeze.json", "results.json"):
            shutil.copyfile(folder / name, dest / name)
        for row in result["results"]:
            sub = dest / row["method"]
            sub.mkdir()
            for name in ("fixed.json", "candidate.npz"):
                shutil.copyfile(folder / row["method"] / name, sub / name)
    for p in root.iterdir():
        if p.is_file():
            shutil.copyfile(p, out / p.name)
    write(out / "summary.json", {"kind": "SIMULATED_EXACT_PROBABILITY", "physical_copies": 0,
          "rows": rows, "controlled_pairs": pairs,
          "actual_fitting_cpu_seconds": sum(r["total_cpu_seconds"] for r in rows),
          "pass_checkpoints_preserved_in_ignored_run_directory": str(root)})
    with (out / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
    fields = [("total_cpu_seconds", "Total fitting CPU seconds"), ("wall_seconds", "Fitting wall seconds"),
              ("whole_state_fidelity", "Whole-state squared fidelity"),
              ("peak_aggregate_rss_bytes", "Sampled aggregate RSS (GiB)")]
    for method, label in LABELS.items():
        selected = sorted((r for r in rows if r["family"] == "ising" and r["method"] == method), key=lambda r: r["n"])
        for ax, (field, ylabel) in zip(axes.ravel(), fields, strict=True):
            y = [r[field] / (2**30 if field.endswith("bytes") else 1) for r in selected]
            ax.plot([r["n"] for r in selected], y, marker='o', color=COLORS[method], label=label)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Qubits")
            ax.set_xticks([256, 512, 1024])
            ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].set_ylim(-.02, 1.02)
    fig.suptitle("SIMULATED gapped Ising: central blocks and regional execution\n"
                 "Matched inputs, fit cap16, two-core allocation", fontsize=12)
    fig.savefig(out / "large-system-comparison.png", dpi=170)
    fig.savefig(out / "large-system-comparison.pdf")
    plt.close(fig)
    source_dir = out / "source_versions"
    seen = set()
    for info in launches:
        for name, expected in info["source_sha256"].items():
            key = (info["commit"], name)
            if key in seen:
                continue
            data = subprocess.check_output(["git", "show", info["commit"] + ':' + name], cwd=ROOT)
            assert hashlib.sha256(data).hexdigest() == expected
            destination = source_dir / info["commit"] / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            seen.add(key)
    write(out / "ENVIRONMENT.json", {"python": platform.python_version(), "platform": platform.platform(),
          "packages": {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'jax', 'quimb')},
          "hardware": "AMD Ryzen7 PRO6850U,8 physical cores,16 logical; per-job affinity0,2",
          "sampling": "CPU includes parent and workers; RSS aggregate is sampled; per-process peaks also retained",
          "clock_scope": "Fit clock starts after parent imports and source hashing; includes input loading, JIT and worker startup. launch_wall_seconds also includes CLI bootstrap.",
          "repeat_count_per_primary_cell": 1})
    write(out / "checksums.json", {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()})
    print(json.dumps({"rows": rows, "pairs": pairs}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root, args.out)

"""Curate all frozen outcomes, work and source pins from the integrated screen."""

import argparse
import csv
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from integrated_screen import ARMS, CASES, ENGINE, ROOT, sha, write  # noqa: E402


def summarize(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in CASES:
        selected = json.loads((folder / case / "results.json").read_text())["selected"]
        for arm in ARMS:
            item = selected[arm]
            rows.append({"case": case, "arm": arm, "fidelity": item["whole_state_fidelity"],
                         "test_nll": item["test_nll"], "validation_nll": item["validation_nll"],
                         "cpu_seconds": item["work"]["attributed_cpu_seconds"],
                         "own_cpu_seconds": item["work"]["own_cpu_seconds"],
                         "selected_path": item["path"], "sha256": item["sha256"],
                         "escalated": bool(item["work"]["gate"] and item["work"]["gate"]["escalate"])})
    # Preserve every raw input, candidate, selection, failure/work record and log.
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix in {".npz", ".json", ".log"}:
            destination = out / p.relative_to(folder)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, destination)
    with (out / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(out / "summary.json", {"kind": "SIMULATED_DEVELOPMENT_SCREEN", "trials": rows,
          "imported_quench_training": True, "fresh_validation_test": True,
          "controlled_wall_time_or_N1024_replication": False,
          "new_copies": sum(json.loads((folder / c / "ledger.json").read_text())["new_copies"] for c in CASES),
          "allocation_copies": 622080})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    colors = {"central_block": "#8758a3", "fixed_relay": "#b46046", "joint": "#167b85", "adaptive": "#286bb5"}
    labels = {"central_block": "Central blocks", "fixed_relay": "Fixed local relay",
              "joint": "Always full-record", "adaptive": "Observed gate"}
    markers = {"central_block": "s", "fixed_relay": "o", "joint": "D", "adaptive": "^"}
    for ax, case in zip(axes, CASES, strict=True):
        for row in (r for r in rows if r["case"] == case):
            ax.scatter(row["cpu_seconds"], row["fidelity"], s=65, color=colors[row["arm"]],
                       marker=markers[row["arm"]], label=labels[row["arm"]], alpha=.9)
        ax.set_title(case.replace("_", " "))
        ax.set_ylim(-.04, 1.08)
        ax.set_xlim(0, max(265, max(r["cpu_seconds"] for r in rows) + 10))
        ax.set_xlabel("Attributed CPU seconds")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Whole-state squared fidelity")
    axes[0].legend(loc="center left", fontsize=8)
    fig.suptitle("SIMULATED development: quality versus charged computation\n"
                 "One acquisition per preparation; serial schedule replay; shared host", fontsize=11)
    fig.savefig(out / "quality-cost.png", dpi=170)
    fig.savefig(out / "quality-cost.pdf")
    plt.close(fig)
    source = out / "source/paper/revision"
    source.mkdir(parents=True)
    for p in (ROOT / "paper/revision/scripts").glob("*.py"):
        dest = source / "scripts" / p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, dest)
    shutil.copyfile(ROOT / "paper/revision/INTEGRATED_PROTOCOL.md", source / "INTEGRATED_PROTOCOL.md")
    write(out / "ENVIRONMENT.json", {"python": platform.python_version(), "platform": platform.platform(),
          "packages": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "jax", "quimb", "matplotlib")},
          "engine_repository": "https://github.com/hcekne/quantumSwarms",
          "engine_path_at_execution": str(ENGINE), "engine_commit": "ff56fb9a6f53d027f373ec1c319afce36c967815",
          "fit_affinity": [0, 1, 2], "max_concurrent_runs": 3, "blas_threads": 1,
          "no_provider_calls": True})
    for p in (out / "source").rglob("*.py"):
        assert sha(p) == sha(ROOT / p.relative_to(out / "source"))
    # Fit launches precede a heldout-API fix; preserve their exact code versions.
    launch_sources = []
    for case in CASES:
        launch_sources.append(json.loads((folder / case / "source.json").read_text()))
        launch_sources.extend(json.loads((folder / case / arm / "fit.json").read_text())["source"]
                              for arm in ARMS)
    checked = set()
    for record in launch_sources:
        for name, expected in (("paper/revision/scripts/integrated_screen.py", record["script_sha256"]),
                               ("paper/revision/INTEGRATED_PROTOCOL.md", record["protocol_sha256"])):
            key = (record["commit"], name)
            if key in checked:
                continue
            blob = subprocess.check_output(["git", "show", record["commit"] + ":" + name], cwd=ROOT)
            import hashlib

            assert hashlib.sha256(blob).hexdigest() == expected
            dest = out / "source_versions" / record["commit"] / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            checked.add(key)
    for name, expected in launch_sources[0]["engine_source_sha256"].items():
        assert sha(ENGINE / name) == expected
    write(out / "checksums.json", {str(p.relative_to(out)): sha(p) for p in out.rglob("*")
                                   if p.is_file() and p.name != "checksums.json"})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.folder, args.out)

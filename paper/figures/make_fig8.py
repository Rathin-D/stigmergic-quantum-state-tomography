"""Regenerate supplemental Fig. S4 from the frozen large-system results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

OUTPUT = Path(__file__).resolve().with_name("fig8")
DATA = OUTPUT.parents[2] / "paper/revision/results/large-blocks-20261110/summary.json"
METHODS = (
    ("whole", "Whole chain", "#777777"),
    ("full_blocks", "Full-objective blocks", "#8758a3"),
    ("live_blocks", "Cached live blocks", "#bd7b17"),
    ("serial_relay", "Serial frozen relay", "#b46046"),
    ("parallel_relay", "Parallel frozen relay (2)", "#167b85"),
)
FIELDS = (
    ("total_cpu_seconds", "Total fitting CPU seconds", 1),
    ("wall_seconds", "Fitting wall seconds", 1),
    ("whole_state_fidelity", "Whole-state squared fidelity", 1),
    ("peak_aggregate_rss_bytes", "Sampled aggregate RSS (GiB)", 2**30),
)
SIZE = (10.5, 7.2)
QUBITS = (256, 512, 1024)
FIDELITY_LIMITS = (-0.02, 1.02)
TITLE = "SIMULATED gapped Ising: central blocks and regional execution\nMatched inputs, fit cap16, two-core allocation"


def main():
    rows = [row for row in json.loads(DATA.read_text())["rows"] if row["family"] == "ising"]
    fig, axes = plt.subplots(2, 2, figsize=SIZE, layout="constrained")
    for method, label, color in METHODS:
        selected = sorted((row for row in rows if row["method"] == method), key=lambda row: row["n"])
        for ax, (field, ylabel, scale) in zip(axes.ravel(), FIELDS, strict=True):
            ax.plot([row["n"] for row in selected], [row[field] / scale for row in selected],
                    marker="o", color=color, label=label)
            ax.set(xlabel="Qubits", ylabel=ylabel, xticks=QUBITS)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].set_ylim(FIDELITY_LIMITS)
    fig.suptitle(TITLE, fontsize=12)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

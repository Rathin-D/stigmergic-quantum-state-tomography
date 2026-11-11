"""Regenerate supplemental Fig. S3 from the frozen matched-record results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

OUTPUT = Path(__file__).resolve().with_name("fig7")
DATA = OUTPUT.parents[2] / "paper/revision/evidence/findings/recoverability/joint-mps-20261108"
FAMILIES = ("integrable", "chaotic")
PREPARATIONS = ("Integrable quench", "Nonintegrable-field contrast")
ARMS = (
    ("local", -0.18, "#b46046", "Four-site marginal fit"),
    ("joint", 0.18, "#167b85", "Full-record likelihood"),
)
SIZE = (6.5, 3.8)
BAR_WIDTH = 0.34
FIDELITY_LIMITS = (0, 1.15)
TITLE = (
    "SIMULATED: matched records, models and fitting ceilings\n"
    "N = 32; 207,360 copies per preparation; work-capped fits"
)


def main():
    results = [json.loads((DATA / family / "results.json").read_text()) for family in FAMILIES]
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    for method, offset, color, label in ARMS:
        values = [result["selected"][method]["fidelity"] for result in results]
        bars = ax.bar([i + offset for i in range(len(results))], values, BAR_WIDTH, color=color, label=label)
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xticks(range(len(PREPARATIONS)), PREPARATIONS)
    ax.set(ylim=FIDELITY_LIMITS, ylabel="Whole-state squared fidelity")
    ax.set_title(TITLE, fontsize=10)
    ax.legend(loc="upper center", ncol=2, fontsize=8)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

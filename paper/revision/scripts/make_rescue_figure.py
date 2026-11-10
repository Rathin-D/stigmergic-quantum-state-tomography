"""Plot imported, frozen estimator comparison without running or selecting fits."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "paper/revision/evidence/findings/recoverability/joint-mps-20261108"
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
for arm, offset, color, label in (("local", -.18, "#b46046", "Four-site marginal fit"),
                                  ("joint", .18, "#167b85", "Full-record likelihood")):
    values = [json.loads((DATA / family / "results.json").read_text())["selected"][arm]["fidelity"]
              for family in ("integrable", "chaotic")]
    bars = ax.bar(np.arange(2) + offset, values, .34, color=color, label=label)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
ax.set_xticks([0, 1], ["Integrable quench", "Nonintegrable-field contrast"])
ax.set_ylim(0, 1.15)
ax.set_ylabel("Whole-state squared fidelity")
ax.set_title("SIMULATED: matched records, models and fitting ceilings\n"
             "N = 32; 207,360 copies per preparation; work-capped fits", fontsize=10)
ax.legend(loc="upper center", ncol=2, fontsize=8)
ax.spines[["right", "top"]].set_visible(False)
destination = ROOT / "manuscript/figures/fig7.pdf"
fig.savefig(destination)
fig.savefig(ROOT / "paper/revision/rescue.png", dpi=180)
plt.close(fig)

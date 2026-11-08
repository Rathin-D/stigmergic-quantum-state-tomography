"""Build supplemental Fig. S2. Run python paper/figures/make_fig6.py."""

import re
from collections import defaultdict
from decimal import Decimal

from matplotlib.lines import Line2D

from figure_style import BLUE, BRICK, GREY, INK, RESULTS, finish, plt, scaled_ticks, tables

# EDIT HERE
SOURCE = RESULTS / "hardware-ibm-ring-20261103/scaling.md"
SIZE = (3.4, 2.15)
PREVIEW_DPI = 300
METHOD_KEY = "lower left"
LABEL_OFFSETS = ((5, -3), (5, -6), (5, 1))
PARTNER = 2
REFERENCE_PARTNER = 1
COUPLINGS = {-0.9: "s", -0.5: "o", 0.9: "^"}
METHODS = {"central": (BLUE, "-", "Central"), "relay": (BRICK, "--", "Ring relay")}
POINT_SIZE = 3.6
QUBITS_LABEL = r"Qubits $N$"
QUBITS_TICKS = (16, 32, 48, 64, 80)
QUBITS_LIMITS = (12, 96)
LOSS_LABEL = "Final test loss difference"
LOSS_POWER = -3
LOSS_TICKS = (-10, -8, -6, -4, -2, 0)
LOSS_LIMITS = (-0.011, 0.001)


def ring_rows():
    text = SOURCE.read_text().replace("<target|rho|target> per qubit", "ideal overlap per qubit")
    rows, = tables(text)
    groups = defaultdict(dict)
    for row in rows:
        partner, method = re.fullmatch(r"kappa (\d+) (central|relay\d+)", row["method"]).groups()
        groups[float(row["g"]), method.rstrip("0123456789"), int(row["N"])][int(partner)] = row
    return groups


def method_handles():
    return [Line2D([], [], color=color, linestyle=style, marker="o", markersize=POINT_SIZE,
                   markerfacecolor="white" if method == "relay" else color, label=label)
            for method, (color, style, label) in METHODS.items()]


def main():
    rows = ring_rows()
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    for index, (g, marker) in enumerate(COUPLINGS.items()):
        for method, (color, style, _) in METHODS.items():
            selected = sorted((n, fits) for (coupling, arm, n), fits in rows.items()
                              if coupling == g and arm == method)
            sizes, fits = zip(*selected)
            difference = [float(Decimal(fit[PARTNER]["held-out excess (L+1)"])
                                - Decimal(fit[REFERENCE_PARTNER]["held-out excess (L+1)"]))
                          for fit in fits]
            ax.plot(sizes, difference, color=color, linestyle=style, marker=marker,
                    markersize=POINT_SIZE, markerfacecolor=color if method == "central" else "white")
            if method == "central":
                ax.annotate(rf"$g={g:g}$", (sizes[-1], difference[-1]),
                            xytext=LABEL_OFFSETS[index], textcoords="offset points",
                            va="center", color=INK)
    ax.axhline(0, color=GREY, linewidth=0.6, linestyle=":", zorder=0)
    scaled_ticks(ax, "y", LOSS_LABEL, LOSS_POWER, LOSS_TICKS, "nats/outcome")
    ax.set(xlabel=QUBITS_LABEL, xticks=QUBITS_TICKS, xlim=QUBITS_LIMITS, ylim=LOSS_LIMITS)
    ax.legend(handles=method_handles(), loc=METHOD_KEY)
    finish(fig, 6, PREVIEW_DPI)


if __name__ == "__main__":
    main()

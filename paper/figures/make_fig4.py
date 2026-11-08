"""Build the IBM prediction and simulated limits figure. Run python paper/figures/make_fig4.py."""

from collections import defaultdict
from math import log10, nan
import re

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, NullLocator
import numpy as np

from figure_style import (BLUE, BRICK, INK, LIGHT_BLUE, MID_BLUE, RESULTS, SAGE,
                          finish, panel, plt, read_table, scaled_ticks, tables)

# EDIT HERE
SOURCE = RESULTS / "hardware-ibm-ring-20261103/scaling.md"
QUENCH_DATA = RESULTS / "quench-20261104/overnight-summary.md"
QUENCH_NOTES = RESULTS / "quench-20261104/FINDINGS.md"
TIMING_SOURCE = RESULTS / "scaling-brev-20261103/time-to-accuracy/summary.md"
TIMING_NOTES = RESULTS / "scaling-brev-20261103/FINDINGS.md"
SIZE = (7.0, 2.55)
PREVIEW_DPI = 300
WIDTHS = (1.04, 1.08, 1.15, 1.03)
METHOD_KEY = "lower left"
OVERLAP_LABEL_OFFSETS = {0.9: (4, 0), -0.5: (4, 6), -0.9: (4, -2)}
RMS_COLORS = ("#F2F6FC", LIGHT_BLUE, MID_BLUE, BLUE)
RMS_BOUNDS = (11.2, 13.0)
RMS_TICKS = (11.5, 12, 12.5, 13)
RMS_LABEL = r"Correlator RMS error ($10^{-3}$)"
CELL_FONT = 6.4
DARK_CELL_START = 12.35
PARTNER = 2
COUPLINGS = {-0.9: "s", -0.5: "o", 0.9: "^"}
METHODS = {"central": (BLUE, "-", "Central"), "relay": (BRICK, "--", "Ring relay")}
POINT_SIZE = 3.6
QUBITS_LABEL = r"Qubits $N$"
QUBITS_TICKS = (16, 32, 48, 64, 80)
QUBITS_LIMITS = (12, 113)
OVERLAP_LABEL = "Fitted ideal overlap per qubit"
OVERLAP_TICKS = (0.84, 0.86, 0.88, 0.90, 0.92, 0.94)
OVERLAP_LIMITS = (0.828, 0.951)
QUENCH_SIZE = 32
FIT_BOND = 16
WINDOWS = {2: BLUE, 3: BRICK, 4: SAGE}
DYNAMICS = {"integrable": ("-", "Integrable"), "chaotic": ("--", "Chaotic")}
TIME_LABEL = "Time (inverse coupling)"
TIME_TICKS = (0.5, 1, 1.5, 2, 2.5, 3)
TIME_LIMITS = (0.14, 3.15)
FIDELITY_LABEL = "Whole-state fidelity"
FIDELITY_TICKS = (0, 0.25, 0.5, 0.75, 1)
FIDELITY_LIMITS = (-0.06, 1.07)
KL_LABEL = r"$\log_{10}(\mathrm{KL}/\mathrm{nat})$"
KL_TICKS = (-18, -14, -10, -6, -2)
KL_LIMITS = (-19.3, -1.1)
WINDOW_KEY = "upper right"
DYNAMICS_KEY = "lower right"
POINT_SIZE = 3
CROSSING_MARK_SIZE = 4.5
CROSSING_WIDTH = 1.5


FIT_TIME_LABEL = "Fit time"
FIT_TIME_POWER = 2
FIT_TIME_TICKS = (1, 5, 20, 70)
FIT_TIME_LIMITS = (36, 1.12e4)
TIMING_FIDELITY_LABEL = "Per-qubit fidelity"
TIMING_FIDELITY_TICKS = (0.990, 0.992, 0.994, 0.996)
TIMING_FIDELITY_LIMITS = (0.989, 0.997)
TIMING_CASES = {
    "central": (BLUE, "s", "Central", (-4, -10)),
    "relay timed again here": (BRICK, "o", "Relay", (5, 0)),
    "polish": (SAGE, "D", "Relay + refinement", (-4, 6)),
}
TIMING_POINT_SIZE = 4
TIMING_CAP_SIZE = 2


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


def quench_data():
    blocks = re.split(r"^## Q (.+)$", QUENCH_DATA.read_text(), flags=re.M)
    groups = defaultdict(list)
    heading = rf"(\w+) t([\d.]+) L(\d+) bond{FIT_BOND} N{QUENCH_SIZE}"
    for title, block in zip(blocks[1::2], blocks[2::2], strict=True):
        match = re.fullmatch(heading, title)
        if not match:
            continue
        family, time, window = match.groups()
        if family not in DYNAMICS or int(window) not in WINDOWS:
            continue
        diagnostics, = [rows for rows in tables(block) if "held-out KL mean" in rows[0]]
        row, = [row for row in diagnostics if row["condition"] == "central-long"]
        groups[family, int(window)].append(
            (float(time), float(row["fidelity mean"]), float(row["held-out KL mean"]))
        )
    return groups


def quench_panels(fidelity, kl):
    # c. Match line styles across fidelity and KL; omit zeros on the log scale.
    groups = quench_data()
    for (family, window), points in sorted(groups.items()):
        t, f, loss = zip(*sorted(points))
        style, _ = DYNAMICS[family]
        color = WINDOWS[window]
        options = dict(color=color, linestyle=style, marker="o", markersize=POINT_SIZE,
                       markerfacecolor="white" if color == BRICK else color)
        fidelity.plot(t, f, **options)
        kl.plot(t, [log10(value) if value > 0 else nan for value in loss], **options)

    threshold = float(re.search(r"fidelity crossing ([\d.]+)", QUENCH_NOTES.read_text()).group(1))
    for window, color in WINDOWS.items():
        points = sorted(groups["integrable", window])
        start, stop = next((a[0], b[0]) for a, b in zip(points, points[1:])
                           if a[1] >= threshold > b[1])
        fidelity.plot([start, stop], [threshold, threshold], color=color, marker="|",
                      linewidth=CROSSING_WIDTH, markersize=CROSSING_MARK_SIZE, zorder=4)

    kl.set(xlabel=TIME_LABEL, xticks=TIME_TICKS, xlim=TIME_LIMITS)
    fidelity.set(ylabel=FIDELITY_LABEL, ylim=FIDELITY_LIMITS)
    fidelity.set_yticks(FIDELITY_TICKS, [f"{value:g}" for value in FIDELITY_TICKS])
    kl.set(ylabel=KL_LABEL, ylim=KL_LIMITS, yticks=KL_TICKS)
    windows = [Line2D([], [], color=color, label=rf"$L={window}$") for window, color in WINDOWS.items()]
    dynamics = [Line2D([], [], color=INK, linestyle=style, label=label)
                for style, label in DYNAMICS.values()]
    fidelity.legend(handles=windows, loc=WINDOW_KEY)
    kl.legend(handles=dynamics, loc=DYNAMICS_KEY)
    fidelity.set_xlabel("")
    fidelity.tick_params(labelbottom=False)
    panel(fidelity, "c")


def rms_map(ax, rows):
    # a. Use the full central grid so every cell corresponds to an archived score.
    couplings = sorted(COUPLINGS)
    sizes = sorted({n for _, method, n in rows if method == "central"})
    scores = np.array([[1e3 * float(rows[g, "central", n][PARTNER]["correlator RMS"])
                        for n in sizes] for g in couplings])
    cmap = LinearSegmentedColormap.from_list("rms", RMS_COLORS)
    mesh = ax.pcolormesh(np.arange(len(sizes) + 1) - 0.5, np.arange(len(couplings) + 1) - 0.5,
                         scores, cmap=cmap, norm=Normalize(*RMS_BOUNDS), shading="flat")
    for (row, col), score in np.ndenumerate(scores):
        ax.text(col, row, f"{score:.1f}", ha="center", va="center", fontsize=CELL_FONT,
                color="white" if score >= DARK_CELL_START else INK)
    ax.set(xlabel=QUBITS_LABEL, ylabel=r"Coupling $g$", xticks=range(len(sizes)),
           xticklabels=sizes, yticks=range(len(couplings)),
           yticklabels=[f"{g:g}" for g in couplings])
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    panel(ax, "a")
    return mesh


def overlap_panel(ax, rows):
    # b. Plot the estimated overlap with the ideal ring for each available fit.
    for g, marker in COUPLINGS.items():
        for method, (color, style, _) in METHODS.items():
            selected = sorted((n, float(fits[PARTNER]["ideal overlap per qubit"]))
                              for (coupling, arm, n), fits in rows.items()
                              if coupling == g and arm == method)
            sizes, overlap = zip(*selected)
            ax.plot(sizes, overlap, color=color, linestyle=style, marker=marker, markersize=POINT_SIZE,
                    markerfacecolor=color if method == "central" else "white")
            if method == "central":
                ax.annotate(rf"$g={g:g}$", (sizes[-1], overlap[-1]),
                            xytext=OVERLAP_LABEL_OFFSETS[g], textcoords="offset points", va="center")
    ax.set(xlabel=QUBITS_LABEL, ylabel=OVERLAP_LABEL, xticks=QUBITS_TICKS,
           xlim=QUBITS_LIMITS, ylim=OVERLAP_LIMITS)
    ax.set_yticks(OVERLAP_TICKS, [f"{value:g}" for value in OVERLAP_TICKS])
    ax.legend(handles=method_handles(), loc=METHOD_KEY)
    panel(ax, "b")


def timing_panel(ax):
    # d. Show archived endpoints and the central crossing bracket.
    rows = read_table(TIMING_SOURCE, "fit", "goal", "final per-site", "total fit s")
    endpoints = {row["fit"]: (float(row["total fit s"]), float(row["final per-site"]))
                 for row in rows if row["goal"] in {"-", "reach relay"}}
    relay_time, relay_fidelity = endpoints["relay timed again here"]
    part5 = TIMING_NOTES.read_text().split("## Part 5 ", 1)[1]
    bounds = re.search(r"fidelity at the \d+ s checkpoint \(between (\d+) and (\d+) s\)", part5)
    low, high = map(float, bounds.groups())
    ax.plot([low, high], [relay_fidelity, relay_fidelity], color=BLUE, marker="|",
            markersize=TIMING_CAP_SIZE * 2)
    for fit, (color, marker, label, offset) in TIMING_CASES.items():
        elapsed, fidelity = endpoints[fit]
        if fit == "polish":
            elapsed += relay_time
        ax.plot(elapsed, fidelity, color=color, marker=marker, linestyle="none",
                markerfacecolor="white" if color == BRICK else color, markersize=TIMING_POINT_SIZE)
        ax.annotate(label, (elapsed, fidelity), xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", va="center", color=color)

    ax.set(xscale="log", ylabel=TIMING_FIDELITY_LABEL, ylim=TIMING_FIDELITY_LIMITS)
    ax.set_yticks(TIMING_FIDELITY_TICKS, [f"{value:.3f}" for value in TIMING_FIDELITY_TICKS])
    scaled_ticks(ax, "x", FIT_TIME_LABEL, FIT_TIME_POWER, FIT_TIME_TICKS, "s")
    ax.set_xlim(FIT_TIME_LIMITS)
    panel(ax, "d")


def main():
    rows = ring_rows()
    fig = plt.figure(figsize=SIZE, layout="constrained")
    grid = fig.add_gridspec(1, len(WIDTHS), width_ratios=WIDTHS)
    rms = fig.add_subplot(grid[0, 0])
    overlap_panel(fig.add_subplot(grid[0, 1]), rows)
    quench = grid[0, 2].subgridspec(2, 1, hspace=0.07)
    fidelity = fig.add_subplot(quench[0])
    kl = fig.add_subplot(quench[1], sharex=fidelity)
    quench_panels(fidelity, kl)
    timing_panel(fig.add_subplot(grid[0, 3]))
    bar = fig.colorbar(rms_map(rms, rows), ax=rms, location="bottom", pad=0.17,
                       fraction=0.06, ticks=RMS_TICKS, label=RMS_LABEL)
    bar.ax.xaxis.set_minor_locator(NullLocator())
    bar.solids.set_rasterized(False)
    finish(fig, 4, PREVIEW_DPI)


if __name__ == "__main__":
    main()

"""Build the scaling, timing and mixed-state comparisons. Run python paper/figures/make_fig3.py."""

import json
import re
from collections import defaultdict
from statistics import median

from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from figure_style import (BLUE, BRICK, GREY, INK, LIGHT_BLUE, MID_BLUE, OCHRE, RESULTS,
                          SAGE, finish, panel, plt, read_table, scaled_ticks)

# EDIT HERE
SIZE = (7.0, 4.2)
ROW_HEIGHTS = (1, 1)
TIMING_WIDTHS = (5.3, 1)
PREVIEW_DPI = 300
PUBLISHED_NOISY = RESULTS / "gy-noisy-20261103/FINDINGS.md"
NOISY = RESULTS / "gy-noisy-20261103/summary.md"
TIMING_SOURCE = RESULTS / "frozen-speedup-20261105/results.json"
PUBLISHED_COLOR = OCHRE
EXACT_SOURCE = RESULTS / "scaling-mac-ising-g1.5-20261103/results.json"
EXACT_RESCORE = RESULTS / "scaling-mac-ising-g1.5-20261103/FINDINGS.md"
SHOT_INPUTS = {
    "Independent windows": (RESULTS / "scaling-mac-ising-shots-20261103", "shots", BLUE, "s"),
    "Whole register": (RESULTS / "scaling-mac-ising-register-20261104", "register", SAGE, "o"),
}
SIZES = (64, 256, 1024)
SHOT_LEVELS = {1000: LIGHT_BLUE, 10000: MID_BLUE, 100000: BLUE}
CENTRAL_METHOD = "central"
RELAY_METHOD = "relay-1"
RELAY_COLOR = BRICK
CENTRAL_COLOR = BLUE
EXACT_COLOR = GREY
METHOD_LABELS = ("Central", "Relay")
EXACT_LABEL = "Exact"
BUDGET_SUFFIX = "shots"
END_LABEL_OFFSET = (6, 0)
FIXED_N_LABEL_POSITION = (0.06, 0.10)
FAMILY_KEYS = ("Independent windows", "Whole register")
QUBIT_LABEL = r"Qubits $N$"
SHOT_LABEL = "Shots per window and basis"
ERROR_LABEL = "Per-qubit infidelity"
ERROR_POWER = -4
ERROR_TICKS = (0.5, 1, 2, 5, 10, 20, 50)
ERROR_LIMITS = (4.7e-5, 8.8e-3)
QUBIT_LIMITS = (47, 4300)
SHOT_LIMITS = (640, 9.0e5)
SHOT_POWER = 3
SHOT_TICKS = (1, 10, 100)
FIXED_N = 1024
RESCORED_N = 1024
POINT_SIZE = 3.5
RELAY_MARKER = "o"
METHOD_KEY = "upper right"
READOUT_LABELS = {"Independent windows": ("Window", (5, 5)),
                  "Whole register": ("Register", (5, -6))}
NOISY_CASE = {"N": "20", "L": "4", "eps": "0.01", "method": "central"}
MATCHED_PARTNER = "2"
DEPOLARIZING_PARTNER = "4"
CHANNELS = (("BF", "Bit flip"), ("AD", "Amplitude\ndamping"),
            ("PD", "Phase\ndamping"), ("DP", "Depolarizing"))
NOISY_YLABEL = r"Whole-state infidelity $1-f_{\mathrm{HS}}$"
NOISY_YPOWER = -3
NOISY_YTICKS = (1, 2, 5, 10, 20)
NOISY_XLIMITS = (-0.42, 3.44)
NOISY_YLIMITS = (6.5e-4, 0.033)
NOISY_KEY = "upper left"
CAP_SIZE = 2
POINT_OFFSET = 0.15

TIMING_TARGETS = {
    "ising-g1.5": ("Ising", "o", "-", -3),
    "xxz-d1.5": ("XXZ", "s", "--", 4),
}
TIMING_METHODS = {"central": (CENTRAL_COLOR, "Central"), "relay": (RELAY_COLOR, "Relay")}
TIMING_CORES = (1, 4, 8, 16, 32, 64)
TIMING_XLIMITS = (0.86, 126)
TIMING_YLIMITS = (36, 9200)
TIMING_POWER = 2
TIMING_YTICKS = (0.5, 1, 3, 10, 30, 80)
TIMING_XLABEL = "Physical cores"
TIMING_YLABEL = "Fit wall time"
TIMING_KEY = "upper right"
UNPINNED = "all"
UNPINNED_LABEL = "Unpinned"
UNPINNED_MARKER = "D"
UNPINNED_MARKER_SIZE = 4


def data(path):
    return {(int(row["N"]), row["method"]): float(row["per-site fidelity"])
            for row in read_table(path, "N", "method", "per-site fidelity")}


def shot_tables():
    return {
        label: {shots: data(directory / f"{prefix}{shots}.md") for shots in SHOT_LEVELS}
        for label, (directory, prefix, _, _) in SHOT_INPUTS.items()
    }


def accuracy_panel(ax, independent):
    # a. Show central curves and place open relay markers on the same error scale.
    exact = {(row["n"], row["method"]): row["per_site"] for row in json.loads(EXACT_SOURCE.read_text())}
    # The original large-N relay row overflowed. Use its committed correction.
    correction = re.search(r"relay [\d.]+ \(([\d.]+) per\s+site\), central", EXACT_RESCORE.read_text())
    exact[RESCORED_N, RELAY_METHOD] = float(correction.group(1))
    series = [(EXACT_LABEL, exact, EXACT_COLOR)]
    for index, (shots, color) in enumerate(SHOT_LEVELS.items()):
        power = len(str(shots)) - 1
        label = rf"$10^{{{power}}}$" if shots == 10**power else str(shots)
        if index == 0:
            label += f" {BUDGET_SUFFIX}"
        series.append((label, independent[shots], color))
    for label, rows, color in series:
        central = [1 - rows[n, CENTRAL_METHOD] for n in SIZES]
        relay = [1 - rows[n, RELAY_METHOD] for n in SIZES]
        ax.plot(SIZES, central, color=color)
        ax.plot(SIZES, relay, marker=RELAY_MARKER, color=RELAY_COLOR, linestyle="none",
                markersize=POINT_SIZE, markerfacecolor="white")
        ax.annotate(label, (SIZES[-1], central[-1]), xytext=END_LABEL_OFFSET, textcoords="offset points",
                    va="center", color=INK if color == LIGHT_BLUE else color)
    ax.set(xscale="log", yscale="log", xlabel=QUBIT_LABEL, xlim=QUBIT_LIMITS)
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.xaxis.set_minor_formatter(NullFormatter())
    scaled_ticks(ax, "y", ERROR_LABEL, ERROR_POWER, ERROR_TICKS)
    ax.set_ylim(ERROR_LIMITS)
    handles = [
        Line2D([], [], color=CENTRAL_COLOR, label=METHOD_LABELS[0]),
        Line2D([], [], color=RELAY_COLOR, marker=RELAY_MARKER, markerfacecolor="white",
               linestyle="none", markersize=POINT_SIZE, label=METHOD_LABELS[1]),
    ]
    ax.legend(handles=handles, loc=METHOD_KEY, ncols=2, columnspacing=0.75)
    panel(ax, "a")


def shot_panel(ax, all_shots):
    # a. Use the same y-axis to show the two acquisition designs at fixed N.
    budgets = sorted(SHOT_LEVELS)
    for label in FAMILY_KEYS:
        _, _, color, marker = SHOT_INPUTS[label]
        rows = all_shots[label]
        central = [1 - rows[budget][FIXED_N, CENTRAL_METHOD] for budget in budgets]
        relay = [1 - rows[budget][FIXED_N, RELAY_METHOD] for budget in budgets]
        ax.plot(budgets, central, color=color, marker=marker, markersize=POINT_SIZE)
        ax.plot(budgets, relay, color=RELAY_COLOR, marker=marker, markersize=POINT_SIZE,
                linestyle="none", markerfacecolor="white")
        text, offset = READOUT_LABELS[label]
        ax.annotate(text, (budgets[-1], central[-1]), xytext=offset,
                    textcoords="offset points", va="center", color=color)
    ax.set(xscale="log", xlim=SHOT_LIMITS)
    scaled_ticks(ax, "x", SHOT_LABEL, SHOT_POWER, SHOT_TICKS)
    ax.tick_params(labelleft=False)
    ax.text(*FIXED_N_LABEL_POSITION, rf"$N={FIXED_N}$", transform=ax.transAxes, color=INK)


def timing_panels(ax, unpinned):
    # b. Plot the median of successful fit-wall times at each pinned core count.
    groups = defaultdict(list)
    for row in json.loads(TIMING_SOURCE.read_text()):
        if row["status"] == "ok" and row["n"] == FIXED_N:
            groups[row["target"], row["method"], row["k"]].append(row["seconds"])

    for target, (label, marker, style, label_y) in TIMING_TARGETS.items():
        for method, (color, _) in TIMING_METHODS.items():
            times = [median(groups[target, method, k]) for k in TIMING_CORES]
            ax.plot(TIMING_CORES, times, color=color, linestyle=style, marker=marker,
                    markerfacecolor="white" if method == "relay" else color)
            ax.annotate(label, (TIMING_CORES[-1], times[-1]), xytext=(4, label_y),
                        textcoords="offset points", va="center", color=color)
        unpinned.plot(0, median(groups[target, "central", UNPINNED]), color=CENTRAL_COLOR,
                      marker=UNPINNED_MARKER, markerfacecolor="white",
                      markersize=UNPINNED_MARKER_SIZE, linestyle="none")

    ax.set(xscale="log", yscale="log", xlabel=TIMING_XLABEL)
    ax.set_xticks(TIMING_CORES, [str(k) for k in TIMING_CORES])
    ax.xaxis.set_minor_locator(LogLocator(base=2))
    ax.xaxis.set_minor_formatter(NullFormatter())
    scaled_ticks(ax, "y", TIMING_YLABEL, TIMING_POWER, TIMING_YTICKS, "s")
    ax.set(xlim=TIMING_XLIMITS, ylim=TIMING_YLIMITS)
    unpinned.set(xticks=[0], xticklabels=[UNPINNED_LABEL], xlim=(-0.5, 0.5))
    unpinned.tick_params(labelleft=False)
    ax.legend(handles=[Line2D([], [], color=color, label=label)
                       for color, label in TIMING_METHODS.values()],
              loc=TIMING_KEY, ncols=2, columnspacing=0.8)
    panel(ax, "b")


def read_off_uncertainty(path):
    return float(re.search(r"(?:\+/-|\+-)\s*([0-9.]+)", path.read_text()).group(1))


def mixed_panel(ax):
    # c. Compare the same partner size, then show the four-operator fit separately.
    published = read_table(PUBLISHED_NOISY, "Guo-Yang f", "ours f (best)")
    raw = read_table(NOISY, "method", "f", "Uhlmann")
    our_errors, their_errors = [], []
    for code, _ in CHANNELS:
        case = dict(NOISY_CASE, kappa=MATCHED_PARTNER, noise=code)
        ours, = [row for row in raw if all(row[key] == val for key, val in case.items())]
        theirs, = [row for row in published if (row["N"], row["L"], row["kappa"], row["noise"])
                   == (case["N"], case["L"], case["kappa"], code)]
        our_errors.append(1 - float(ours["f"]))
        their_errors.append(1 - float(theirs["Guo-Yang f"]))
    ticks = range(len(CHANNELS))
    ax.errorbar([x - POINT_OFFSET for x in ticks], their_errors,
                yerr=read_off_uncertainty(PUBLISHED_NOISY), color=PUBLISHED_COLOR, marker="o",
                markersize=POINT_SIZE, linestyle="none", capsize=CAP_SIZE,
                label=rf"Guo–Yang, $\kappa={MATCHED_PARTNER}$")
    ax.plot(ticks, our_errors, color=BLUE, marker="s", markersize=POINT_SIZE, linestyle="none",
            label=rf"Central, $\kappa={MATCHED_PARTNER}$")
    case = dict(NOISY_CASE, kappa=DEPOLARIZING_PARTNER, noise="DP")
    dp, = [row for row in raw if all(row[key] == val for key, val in case.items())]
    dp_x = [code for code, _ in CHANNELS].index("DP") + POINT_OFFSET
    ax.plot(dp_x, 1 - float(dp["f"]), color=BLUE, marker="D", markersize=POINT_SIZE,
            markerfacecolor="white", linestyle="none", label=rf"Central, $\kappa={DEPOLARIZING_PARTNER}$")
    ax.set(yscale="log", xticks=list(ticks), xticklabels=[label for _, label in CHANNELS])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    scaled_ticks(ax, "y", NOISY_YLABEL, NOISY_YPOWER, NOISY_YTICKS)
    ax.set(xlim=NOISY_XLIMITS, ylim=NOISY_YLIMITS)
    ax.legend(loc=NOISY_KEY)
    panel(ax, "c")


def main():
    shots = shot_tables()
    fig = plt.figure(figsize=SIZE, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=ROW_HEIGHTS, wspace=0.10, hspace=0.08)
    accuracy = fig.add_subplot(grid[0, 0])
    shot = fig.add_subplot(grid[0, 1], sharey=accuracy)
    accuracy_panel(accuracy, shots[FAMILY_KEYS[0]])
    shot_panel(shot, shots)
    timing_grid = grid[1, 0].subgridspec(1, 2, width_ratios=TIMING_WIDTHS, wspace=0.06)
    timing = fig.add_subplot(timing_grid[0, 0])
    unpinned = fig.add_subplot(timing_grid[0, 1], sharey=timing)
    timing_panels(timing, unpinned)
    mixed_panel(fig.add_subplot(grid[1, 1]))

    # Keep the bottom panels' spacing and join the shared-y plots at one spine.
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    left, right = accuracy.get_position(), shot.get_position()
    seam = (left.x1 + right.x0) / 2
    accuracy.set_position((left.x0, left.y0, seam - left.x0, left.height))
    shot.set_position((seam, right.y0, right.x1 - seam, right.height))
    finish(fig, 3, PREVIEW_DPI)


if __name__ == "__main__":
    main()

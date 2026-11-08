"""Build supplemental Fig. S1. Run python paper/figures/make_fig5.py."""

import re

from matplotlib.ticker import NullFormatter

from figure_style import BLUE, BRICK, GREY, OCHRE, RESULTS, finish, panel, plt, read_table, scaled_ticks

# EDIT HERE
SIZE = (7.0, 2.24)
PREVIEW_DPI = 300
CRITICAL_NOTES = RESULTS / "scaling-brev-20261103/FINDINGS.md"
POINT_SIZE = 3.4
CAP_SIZE = 2
CHECKPOINT_SIZE = 4
PUBLISHED_PURE = RESULTS / "paper-fig1-exact-L2-D16/paper-fig1-comparison.md"
PAIRED = RESULTS / "relay-vs-central-exact-L2-D16/summary.md"
REPRODUCTION = RESULTS / "reproduction-L2-D16-exact/summary.md"
PURE_SERIES = (("central", BLUE, "s", "Central"), ("relay", BRICK, "o", "Relay"))
PUBLISHED_COLOR = OCHRE
REPRODUCTION_COLOR = GREY
PUBLISHED_LABEL = "Guo–Yang, published"
REPRODUCTION_LABEL = "In-house Grad-LPDO"
PURE_X = (10, 12, 14, 16, 18, 20, 22)
PURE_XLABEL = r"Qubits $N$"
PURE_YLABEL = r"Whole-state infidelity $1-F$"
PURE_YPOWER = -3
PURE_YTICKS = (1, 3, 10, 30, 100)
PURE_XLIMITS = (9.4, 22.6)
PURE_YLIMITS = (5e-4, 0.12)
PURE_KEY = "lower right"
PASS_LABEL = "Relay pass"
PASS_LIMITS = (0.88, 46)
LOSS_BASELINE = 1.32
LOSS_LABEL = f"Training loss above {LOSS_BASELINE:g}"
LOSS_POWER = -3
LOSS_TICKS = (5, 6, 7, 8, 9, 10)
LOSS_LIMITS = (0.0046, 0.0103)


def read_off_uncertainty(path):
    return float(re.search(r"(?:\+/-|\+-)\s*([0-9.]+)", path.read_text()).group(1))


def pure_panel(ax):
    # a. Published read-offs, frozen matched endpoints, and the in-house check.
    published = read_table(PUBLISHED_PURE, "Grad-LPDO, published (Fig. 1d)")
    ax.errorbar([int(row["N"]) for row in published],
                [1 - float(row["Grad-LPDO, published (Fig. 1d)"]) for row in published],
                yerr=read_off_uncertainty(PUBLISHED_PURE), color=PUBLISHED_COLOR, marker="o",
                markersize=POINT_SIZE, label=PUBLISHED_LABEL, capsize=CAP_SIZE)
    rows = read_table(PAIRED, "method", "fidelity (mean, min-max)")
    for method, color, marker, label in PURE_SERIES:
        group = [row for row in rows if row["method"] == f"pair-noprior:{method}"]
        ax.plot([int(row["N"]) for row in group],
                [1 - float(row["fidelity (mean, min-max)"].split()[0]) for row in group],
                color=color, marker=marker, markersize=POINT_SIZE, label=label,
                markerfacecolor="white" if method == "relay" else color)
    control = read_table(REPRODUCTION, "method", "fidelity (mean, min-max)")
    ax.plot([int(row["N"]) for row in control],
            [1 - float(row["fidelity (mean, min-max)"].split()[0]) for row in control],
            color=REPRODUCTION_COLOR, marker="x", markersize=POINT_SIZE,
            linestyle="none", label=REPRODUCTION_LABEL)
    ax.set(xlabel=PURE_XLABEL, yscale="log", xticks=PURE_X)
    scaled_ticks(ax, "y", PURE_YLABEL, PURE_YPOWER, PURE_YTICKS)
    ax.set(xlim=PURE_XLIMITS, ylim=PURE_YLIMITS)
    ax.legend(loc=PURE_KEY, ncols=2, columnspacing=0.9)
    panel(ax, "a")


def critical_panel(ax):
    # b. Plot only checkpoints whose pass numbers are recorded.
    trace = re.search(r"Training loss per shot: (.+?)\. So the relay", CRITICAL_NOTES.read_text(), re.S).group(1)
    early = re.search(r"([\d.]+) \(pass 1\), ([\d.]+), ([\d.]+) \(pass 3,", trace)
    later = re.findall(r"([\d.]+) \(pass (9|40)\)", trace)
    points = [(i, float(value)) for i, value in enumerate(early.groups(), 1)]
    points.extend((int(pass_number), float(loss)) for loss, pass_number in later)
    passes, losses = zip(*points)
    ax.plot(passes, [loss - LOSS_BASELINE for loss in losses], color=BRICK, marker="o",
            linestyle="none", markerfacecolor="white", markersize=CHECKPOINT_SIZE)
    ax.set(xscale="log", xlabel=PASS_LABEL, xlim=PASS_LIMITS)
    ax.set_xticks(passes, [str(pass_number) for pass_number in passes])
    scaled_ticks(ax, "y", LOSS_LABEL, LOSS_POWER, LOSS_TICKS, "nats/shot")
    ax.set_ylim(LOSS_LIMITS)
    ax.xaxis.set_minor_formatter(NullFormatter())
    panel(ax, "b")


def main():
    fig, (pure, critical) = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
    pure_panel(pure)
    critical_panel(critical)
    finish(fig, 5, PREVIEW_DPI)


if __name__ == "__main__":
    main()

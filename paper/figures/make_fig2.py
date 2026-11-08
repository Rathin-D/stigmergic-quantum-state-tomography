"""Build the recovery maps and diagnostic plane. Run python paper/figures/make_fig2.py."""

from collections import defaultdict
import re
from statistics import mean

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter, NullLocator
import numpy as np

from figure_style import BLUE, INK, LIGHT_BLUE, MID_BLUE, RESULTS, finish, panel, plt, scaled_ticks, tables

# EDIT HERE
ZONE_SOURCE = RESULTS / "zone-20261103/overnight-summary.md"
FIT_CONDITION = "central-long"
SIZE = (7.0, 2.60)
PREVIEW_DPI = 300
WINDOWS = {3: ("o", range(2, 6)), 4: ("^", range(4, 9))}
FIDELITY_COLORS = ("#F2F6FC", LIGHT_BLUE, MID_BLUE, BLUE)
FIDELITY_TICKS = (0, 0.25, 0.5, 0.75, 1)
COLORBAR_LABEL = "Whole-state fidelity"
MAP_LEFT = (0.073, 0.333)
MAP_TOP = 0.90
MAP_WIDTH = 0.196
CELL_HEIGHT = 0.118
COLORBAR_RECT = (0.115, 0.105, 0.39, 0.038)
DIAGNOSTIC_RECT = (0.635, 0.31, 0.348, 0.59)
FLOOR_RECT = (0.635, 0.215, 0.348, 0.075)
QUBITS_LABEL = r"Qubits $N$"
BOND_LABEL = r"Target bond $\chi$"
CELL_FORMAT = ".3f"
CELL_FONT = 6
DARK_CELL_START = 0.68
TRAIN_LABEL = "Excess training loss"
TRAIN_POWER = -8
HOLDOUT_LABEL = "Held-out error (nats)"
TRAIN_TICKS = (0, 2, 4, 6, 8, 10)
TRAIN_LIMITS = (-0.45e-8, 10.6e-8)
HOLDOUT_LIMITS = (3e-9, 7e-3)
HOLDOUT_TICKS = (1e-8, 1e-6, 1e-4)
FLOOR_LIMITS = (1e-19, 1e-14)
POINT_AREA = 13
POINT_EDGE = "#3C4D64"
POINT_EDGE_WIDTH = 0.4
KEY_LOCATION = "upper right"


def zone_data():
    blocks = re.split(r"^## Z (.+)$", ZONE_SOURCE.read_text(), flags=re.M)
    fits = []
    for title, block in zip(blocks[1::2], blocks[2::2], strict=True):
        size, window, bond = map(int, re.fullmatch(
            r"N(\d+) L(\d+) random bond(\d+) target \d+", title
        ).groups())
        if window not in WINDOWS:
            continue
        diagnostics, = [group for group in tables(block) if "held-out KL mean" in group[0]]
        row, = [row for row in diagnostics if row["condition"] == FIT_CONDITION]
        fits.append((window, size, bond, float(row["fidelity mean"]),
                     float(row["excess training loss mean (min-max)"].split()[0]),
                     float(row["held-out KL mean"])))
    return fits


def recovery_panel(ax, fits, window, cmap, norm):
    values = defaultdict(list)
    for length, size, bond, fidelity, _, _ in fits:
        if length == window:
            values[size, bond].append(fidelity)
    sizes = sorted({size for size, _ in values})
    _, bonds = WINDOWS[window]
    grid = np.array([[mean(values[size, bond]) for size in sizes] for bond in bonds])
    image = ax.pcolormesh(np.arange(len(sizes) + 1) - 0.5,
                          np.arange(bonds.start, bonds.stop + 1) - 0.5,
                          grid, cmap=cmap, norm=norm, shading="flat")
    for (row, col), value in np.ndenumerate(grid):
        ax.text(col, bonds[row], f"{value:{CELL_FORMAT}}", ha="center", va="center",
                fontsize=CELL_FONT, color="white" if value > DARK_CELL_START else INK)
    ax.set(xticks=range(len(sizes)), xticklabels=sizes, yticks=bonds,
           xlabel=rf"{QUBITS_LABEL}, $L={window}$", ylabel=BOND_LABEL)
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    return image


def diagnostic_panel(ax, floor, fits, cmap, norm):
    for window, (marker, _) in WINDOWS.items():
        for target, bounds in ((ax, HOLDOUT_LIMITS), (floor, FLOOR_LIMITS)):
            points = sorted((fidelity, train, test) for l, _, _, fidelity, train, test in fits
                            if l == window and bounds[0] <= test <= bounds[1])
            if not points:
                continue
            fidelity, train, test = zip(*points)
            target.scatter(train, test, c=fidelity, cmap=cmap, norm=norm, s=POINT_AREA,
                           marker=marker, edgecolors=POINT_EDGE, linewidths=POINT_EDGE_WIDTH)
        ax.plot([], [], marker, color=POINT_EDGE, markerfacecolor="white",
                label=rf"$L={window}$", markersize=3.5)
    scaled_ticks(floor, "x", TRAIN_LABEL, TRAIN_POWER, TRAIN_TICKS, "nats")
    ax.set(yscale="log", ylabel=HOLDOUT_LABEL, xlim=TRAIN_LIMITS)
    ax.set_yticks(HOLDOUT_TICKS)
    ax.set_ylim(HOLDOUT_LIMITS)
    ax.yaxis.set_minor_locator(LogLocator(subs=(2, 5)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelbottom=False)
    floor.set(yscale="log", ylim=FLOOR_LIMITS)
    floor.yaxis.set_major_locator(NullLocator())
    floor.yaxis.set_minor_locator(NullLocator())
    floor.set_ylabel("exact", rotation=0, labelpad=11, va="center")
    ax.legend(loc=KEY_LOCATION, ncols=2, columnspacing=0.8)
    panel(ax, "c")


def main():
    fits = zone_data()
    cmap = LinearSegmentedColormap.from_list("recovery", FIDELITY_COLORS)
    norm = Normalize(0, 1)
    fig = plt.figure(figsize=SIZE)
    for x, letter, (window, (_, bonds)) in zip(MAP_LEFT, "ab", WINDOWS.items(), strict=True):
        ax = fig.add_axes((x, MAP_TOP - CELL_HEIGHT * len(bonds), MAP_WIDTH, CELL_HEIGHT * len(bonds)))
        image = recovery_panel(ax, fits, window, cmap, norm)
        panel(ax, letter)
    right = fig.add_axes(DIAGNOSTIC_RECT)
    floor = fig.add_axes(FLOOR_RECT, sharex=right)
    diagnostic_panel(right, floor, fits, cmap, norm)
    bar = fig.colorbar(image, cax=fig.add_axes(COLORBAR_RECT), ticks=FIDELITY_TICKS,
                       label=COLORBAR_LABEL, orientation="horizontal")
    bar.ax.xaxis.set_minor_locator(NullLocator())
    bar.solids.set_rasterized(False)
    finish(fig, 2, PREVIEW_DPI)


if __name__ == "__main__":
    main()

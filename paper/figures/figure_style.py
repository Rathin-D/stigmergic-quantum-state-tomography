"""Common paths, table reader, and journal styling for the paper figures."""

from itertools import groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter

FIGURES = Path(__file__).resolve().parent
ROOT = FIGURES.parents[1]
RESULTS = ROOT / "benchmark" / "guo_yang" / "results"
STYLE = ROOT / "benchmark" / "paper_assets" / "style" / "qs.mplstyle"
plt.style.use(STYLE)

BLUE = "#22396A"
MID_BLUE = "#5B7BAE"
LIGHT_BLUE = "#A9BCDB"
BRICK = "#C8553D"
SAGE = "#6A994E"
OCHRE = "#E0A458"
GREY = "#8C8C8C"
INK = "#222222"


def tables(text):
    """Yield the committed pipe tables in a Markdown string."""
    for is_table, lines in groupby(text.splitlines(), key=lambda line: line.startswith("|")):
        if not is_table:
            continue
        cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
        if len(cells) < 3 or not all(set(cell) <= {"-", ":"} for cell in cells[1]):
            continue
        header = cells[0]
        yield [dict(zip(header, row, strict=True)) for row in cells[2:]]


def read_table(path, *columns):
    """Select the table with the given columns."""
    matches = [rows for rows in tables(path.read_text()) if set(columns) <= rows[0].keys()]
    if len(matches) != 1:
        raise ValueError(f"Expected one table with columns {columns} in {path}, got {len(matches)}")
    return matches[0]


def panel(ax, letter):
    """Place the panel letter just outside the upper-left corner."""
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-4, 3),
                textcoords="offset points", ha="right", va="bottom",
                fontweight="bold", fontsize=8, annotation_clip=False)


def scaled_ticks(ax, axis, label, power, ticks, unit=""):
    """Keep values in physical units and print only the coefficients on ticks."""
    scale = rf"$10^{{{power}}}$"
    if unit:
        scale += f" {unit}"
    ax.set(**{f"{axis}label": f"{label} ({scale})"})
    setter = getattr(ax, f"set_{axis}ticks")
    setter([value * 10.0**power for value in ticks], [f"{value:g}" for value in ticks])
    getattr(ax, f"{axis}axis").set_minor_formatter(NullFormatter())


def finish(fig, number, preview_dpi=300):
    """Save vector PDF and PNG at the configured physical size."""
    output = FIGURES / f"fig{number}"
    # The reference style crops by default. Preserve the publication-size canvas.
    with plt.rc_context({"savefig.bbox": None}):
        fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(output.with_suffix(".png"), dpi=preview_dpi)
    plt.close(fig)

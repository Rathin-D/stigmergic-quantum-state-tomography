"""Reference look for every data figure (reads committed results; edit paths only).
Run from repo root: python benchmark/paper_assets/style/example_panel.py  -> example_panel.pdf/png here."""
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "guo_yang" / "results"
plt.style.use(HERE / "qs.mplstyle")
C = {"central": "#2C4A7C", "relay": "#C8553D", "register": "#6A994E", "ref": "#8C8C8C"}


def rows(md):
    out = {}
    for line in Path(md).read_text().splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|\s*(central|relay-\d+)\s*\|\s*([\d.]+)", line)
        if m:
            out[(int(m[1]), m[2])] = float(m[3])
    return out


shots = [1000, 10000, 100000]
ind = [rows(R / "scaling-mac-ising-shots-20261103" / f"shots{s}.md") for s in shots]
reg = [rows(R / "scaling-mac-ising-register-20261104" / f"register{s}.md") for s in shots]
ns = [64, 256, 1024]

from matplotlib.ticker import LogLocator, NullFormatter
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.5), sharey=True, gridspec_kw={"wspace": 0.08})
shade = ["#A9BCDB", "#5B7BAE", "#22396A"]
for s, t, col in zip(shots, reg, shade):
    a.plot(ns, [1 - t[(n, "central")] for n in ns], "-", color=col, lw=1.0, zorder=1)
    a.plot(ns, [1 - t[(n, "relay-12")] for n in ns], "o", color=C["relay"], mfc="white", ms=3, zorder=2)
    a.text(1250, 1 - t[(1024, "central")], f"$10^{{{int(np.log10(s))}}}$", fontsize=6, color=col, va="center")
a.set(xscale="log", yscale="log", xlabel="Qubits $N$", ylabel=r"Per-qubit infidelity ($10^{-4}$)", xlim=(45, 2300), ylim=(1.6e-4, 9e-3))
a.set_xticks(ns, ["64", "256", "1024"])
a.xaxis.set_minor_formatter(NullFormatter())
a.plot([], [], "-", color="#22396A", label="central"); a.plot([], [], "o", color=C["relay"], mfc="white", label="relay")
a.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.1)
a.text(1080, 1.95e-4, "shots", fontsize=5.5, color="#444444", va="center")
x = np.array(shots)
yi = np.array([1 - t[(1024, "central")] for t in ind])
yr = np.array([1 - t[(1024, "central")] for t in reg])
b.plot(x, yi, "s-", color="#22396A", mfc="white", label="independent windows")
b.plot(x, yr, "o-", color=C["register"], ms=3, label="whole register")
k = np.polyfit(np.log(x), np.log(yr), 1)[0]
b.text(1.6e4, 2.0e-3, f"$\\propto$ shots$^{{{k:.2f}}}$", fontsize=6, color="#444444")
b.set(xscale="log", xlabel="Shots per window and basis", xlim=(6e2, 1.7e5))
b.legend(loc="lower left")
b.text(0.97, 0.9, "$N = 1024$", transform=b.transAxes, ha="right", fontsize=6, color="#444444")
for ax in (a, b):
    ax.set_yticks([2e-4, 5e-4, 1e-3, 2e-3, 5e-3], ["2", "5", "10", "20", "50"])
    ax.yaxis.set_minor_formatter(NullFormatter())
for ax, lab in ((a, "a"), (b, "b")):
    ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontweight="bold", fontsize=8, ha="right", va="bottom")
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"example_panel.{ext}")

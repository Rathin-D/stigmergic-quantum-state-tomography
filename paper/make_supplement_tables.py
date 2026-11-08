"""Build the supplemental tables from the committed evidence, without refitting."""

import csv
import json
import math
import re
import subprocess
from pathlib import Path

from figures.figure_style import RESULTS, ROOT, read_table, tables

OUTPUT = Path(__file__).with_name("supplement_tables.tex")
ESCAPES = {
    "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}", "<": r"\textless{}", ">": r"\textgreater{}",
    "±": r"\(\pm\)", "×": r"\(\times\)", "≤": r"\(\leq\)", "−": "-",
}


def escape(value):
    value = str(value)
    if value.lower() in {"nan", "none", "-"}:
        return "--"
    return "".join(ESCAPES.get(c, c) for c in value)


def long_table(title, columns, rows):
    headings = " & ".join(label for _, label in columns) + r" \\"
    align = "@{}" + "r" * len(columns) + "@{}"
    body = [
        r"\begin{longtable}{" + align + "}",
        r"\caption{" + title + r"}\\",
        r"\toprule", headings, r"\midrule", r"\endfirsthead",
        r"\toprule", headings, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    body.extend(" & ".join(escape(row[key]) for key, _ in columns) + r" \\" for row in rows)
    body.append(r"\end{longtable}")
    return "\n".join(body)


SCALING_COLUMNS = [
    ("N", "$N$"), ("method", "Fit"), ("per-site fidelity", "$F^{1/N}$"),
    ("fidelity", "$F$"), ("excess training loss", "Train excess"), ("held-out KL", "Test KL"),
    ("passes", "Passes"), ("wall s", "Wall s"), ("s inside stitchers", "Worker s"),
    ("speed-up vs relay-1", "Relay-1 ratio"),
]


def scaling_rows(path):
    rows = read_table(path, "N", "method", "per-site fidelity")
    return [row for row in rows if int(row["N"]) <= 1024]


def frozen_timing_tables():
    path = RESULTS / "frozen-speedup-20261105/summary.md"
    names = {"ising-g1.5": r"Ising ($g=1.5$)", "xxz-d1.5": r"XXZ ($\Delta=1.5$)"}
    blocks = re.split(r"^### ([\w.-]+), N = \d+$", path.read_text(), flags=re.M)
    columns = [
        ("cores K", "$K$"), ("central s", "Central s"), ("relay s", "Relay s"),
        ("central / relay (same K)", "Central / relay"),
        ("relay speed-up vs relay-1", "Relay-1 ratio"),
        ("per-site central", "Central $F^{1/N}$"), ("per-site relay", "Relay $F^{1/N}$"),
        ("runs (c / r)", "Runs C / R"),
    ]
    for target, block in zip(blocks[1::2], blocks[2::2], strict=True):
        rows, = tables(block)
        for row in rows:
            if row["cores K"].startswith("all"):
                row["cores K"], row["runs (c / r)"] = "Unpinned", "1 / 0"
            else:
                row["runs (c / r)"] = row["runs (c / r)"].removesuffix(" failed-rc1")
        yield long_table(
            rf"Frozen fit-wall times and per-qubit fidelities for simulated {names[target]} at $N=1{{,}}024$. "
            r"Pinned values are medians of successful repeats. The unpinned row is a single central run "
            r"with default threading. The repeat counts list central and relay runs.",
            columns, rows,
        )


def scaling_tables():
    yield from frozen_timing_tables()
    brev = RESULTS / "scaling-brev-20261103"
    for family, name in [
        ("xxz-d0.5-L2-exact-w12", r"XXZ, $\Delta=0.5$"),
        ("xxz-d1-L2-exact-w12", r"XXZ, $\Delta=1$"),
        ("xxz-d1.5-L2-exact-w12", r"XXZ, $\Delta=1.5$"),
        ("ising-g1.5-L2-exact-w12", r"Ising, $g=1.5$"),
        ("xxz-d0.5-tol1e-9", r"XXZ, $\Delta=0.5$, tighter stopping"),
    ]:
        yield long_table(f"Simulated {name} on Brev, exact two-site data and pure cap-16 fits.",
                         SCALING_COLUMNS, scaling_rows(brev / family / "summary.md"))
    part4 = read_table(brev / "FINDINGS.md", "N", "machine", "per-site fidelity")
    columns = [(key, label) for key, label in SCALING_COLUMNS if key in part4[0]]
    columns.insert(2, ("machine", "Machine"))
    yield long_table(r"Simulated critical XXZ at $N=1{,}024$ with exact two-site data and pure cap-16 fits. Fit times are for different fidelities.",
                     columns, part4)
    timing = read_table(brev / "time-to-accuracy/summary.md", "fit", "goal", "total fit s")
    fit_names = {"relay timed again here": "Relay", "polish": "Central refinement", "central": "Central"}
    rows = [{**row, "fit": fit_names[row["fit"]]} for row in timing if row["goal"] in {"-", "reach relay"}]
    yield long_table(
        r"Time to equal accuracy on the simulated critical XXZ chain at $\Delta=0.5$ and $N=1{,}024$. "
        r"All fits were timed in one session on the same Mac. Times include compilation and exclude scoring. "
        r"The central fit reaches the relay's accuracy between $440$ and $500$ s by per-qubit fidelity "
        r"and between $140$ and $200$ s by training loss. The refinement times start at the relay endpoint "
        r"and exclude the preceding $62$ s relay fit.",
        [("fit", "Fit"), ("by per-site fidelity (uses the true state)", "To relay fidelity"),
         ("by excess training loss (data only)", "To relay loss"), ("final per-site", "Final $F^{1/N}$"),
         ("final excess loss", "Final excess"), ("total fit s", "Fit s"), ("iterations", "Iterations")],
        rows,
    )
    mac = RESULTS / "scaling-mac-ising-g1.5-20261103"
    exact = json.loads((mac / "results.json").read_text())
    columns = [("n", "$N$"), ("method", "Fit"), ("per_site", "$F^{1/N}$"),
               ("fidelity", "$F$"), ("excess_train_loss", "Train excess"),
               ("heldout_kl", "Test KL"), ("seconds", "Wall s")]
    for row in exact:
        for key in ("per_site", "fidelity", "excess_train_loss", "heldout_kl", "seconds"):
            row[key] = f"{row[key]:.7g}" if math.isfinite(row[key]) else "nan"
    findings = (mac / "FINDINGS.md").read_text()
    scored = re.search(r"relay ([\d.]+) \(([\d.]+) per\s+site\), central", findings)
    for row in exact:
        if row["n"] == 1024 and row["method"].startswith("relay-"):
            row["fidelity"], row["per_site"] = scored.groups()
    yield long_table(r"Simulated Ising on the Mac, $g=1.5$, exact two-site data and pure cap-16 fits. The largest relay score uses the committed rescore.",
                     columns, exact)
    for path in sorted((RESULTS / "scaling-mac-ising-gscan-20261103").glob("g*.md")):
        label = path.stem.removeprefix("g").replace("-rescored", "")
        yield long_table(rf"Simulated Ising scan, $g={label}$, exact two-site data and pure cap-16 fits.",
                         SCALING_COLUMNS, scaling_rows(path))
    for directory, prefix, acquisition in [
        ("scaling-mac-ising-shots-20261103", "shots", "independent windows"),
        ("scaling-mac-ising-register-20261104", "register", "periodic whole-register readout"),
    ]:
        for path in sorted((RESULTS / directory).glob(f"{prefix}[0-9]*.md")):
            budget = int(path.stem.removeprefix(prefix))
            yield long_table(
                rf"Simulated Ising $g=1.5$, {acquisition}, {budget:,} shots per two-site window and basis, pure fit cap 16.",
                SCALING_COLUMNS, scaling_rows(path),
            )


def benchmark_tables():
    noisy = RESULTS / "gy-noisy-20261103"
    compare = read_table(noisy / "FINDINGS.md", "Guo-Yang f", "ours f (best)")
    matched = {(row["N"], row["noise"]): row["Guo-Yang f"] for row in compare
               if row["L"] == "4" and row["kappa"] == "2" and row["N"] in {"10", "20"}}
    raw = read_table(noisy / "summary.md", "method", "kappa", "Uhlmann")
    four_site = []
    for row in raw:
        if (row["L"], row["eps"], row["method"]) != ("4", "0.01", "central"):
            continue
        case = row["N"], row["noise"]
        if case not in matched:
            continue
        four_site.append({**row, "published": matched[case] if row["kappa"] == "2" else "-"})
    yield long_table(r"Four-site central fits with exact simulated data, noise strength $0.01$ and bond cap $16$. Published points were read off Fig.~3 of Guo and Yang with uncertainty about $\pm0.002$. Their Fig.~3(d) shows partner sizes $1$--$3$.",
                     [("N", "$N$"), ("noise", "Noise"), ("kappa", r"$\kappa$"),
                      ("f", "Central $f_{\rm HS}$"), ("published", "Published $f_{\rm HS}$"),
                      ("held-out KL", "Test KL")], four_site)
    columns = [("N", "$N$"), ("noise", "Noise"), ("eps", "Strength"), ("kappa", r"$\kappa$"),
               ("method", "Fit"), ("f", "$f_{\\rm HS}$"), ("Uhlmann", "Uhlmann"),
               ("f with ideal state", "Ideal $f_{\\rm HS}$"),
               ("purity fit / truth", "Purity fit/true"), ("held-out KL", "Test KL"),
               ("iterations / passes", "Steps"), ("s", "Wall s")]
    rows = read_table(noisy / "summary-20261104.md", "method", "kappa", "Uhlmann")
    yield long_table(r"Simulated noisy Heisenberg benchmark with exact two-site data, mixed fit cap 16. The $\kappa=1$ rows are pure. Central3 keeps the fit with lowest training loss.",
                     columns, [row for row in rows if row["L"] == "2"])
    yield long_table(r"Earlier two-site comparison with exact simulated data, noise strength $0.01$ and bond cap 16. Published overlaps were read off Fig.~3 of Guo and Yang with about $\pm0.002$ uncertainty.",
                     [("N", "$N$"), ("noise", "Noise"), ("kappa", r"$\kappa$"),
                      ("Guo-Yang f", "Published $f_{\\rm HS}$"), ("ours f (best)", "This fit")],
                     [row for row in compare if row["L"] == "2"])
    study = RESULTS / "gy-l2-starts-20261104/FINDINGS.md"
    starts = read_table(study, "chosen by training loss", "highest f (uses truth)")
    yield long_table(r"Two-site start and loss study with exact data, noise strength $0.01$, fit bond cap 16 and partner size 2. The held-out selection uses three-site data. Published overlaps were read off Fig.~3 of Guo and Yang with about $\pm0.002$ uncertainty.",
                     [("N", "$N$"), ("noise", "Noise"), ("chosen by training loss", "Training choice"),
                      ("chosen by held-out 3-site KL", "Held-out choice"),
                      ("f range over the 7 variants", "$f_{\\rm HS}$ range"),
                      ("highest f (uses truth)", "Best by truth"),
                      ("Guo-Yang f (read off)", "Published")], starts)
    averages = read_table(study, "f of the average, all fits", "f, average of non-data starts")
    yield long_table(r"Equal-weight averages of the saved two-site fits, exact data, noise strength $0.01$, fit bond cap 16 and partner size 2 for each constituent. Each score is whole-state $f_{\rm HS}$. The non-data-start average is secondary. Published overlaps were read off Fig.~3 of Guo and Yang with about $\pm0.002$ uncertainty.",
                     [("N", "$N$"), ("noise", "Noise"), ("fits", "Saved fits"),
                      ("f of each fit (min - max)", "Single-fit range"),
                      ("f of the average, all fits", "Average, all"),
                      ("f, average of non-data starts", "Average, non-data"),
                      ("purity avg / truth", "Purity avg/true"),
                      ("Guo-Yang f", "Published")], averages)


def other_tables():
    paired = read_table(RESULTS / "diagnose-20261102/FINDINGS.md", "data", "method",
                        "held-out KL mean")
    yield long_table(r"Central and relay diagnostics for random pure bond-$4$ targets with exact data at $N=22$ and fit cap $16$.",
                     [("data", "Training windows"), ("method", "Fit"),
                      ("fidelity mean (min-max)", "$F$ mean (range)"),
                      ("excess training loss (max)", "Max train excess"),
                      ("held-out KL mean", "Mean test KL")], paired)
    text = (ROOT / "theory" / "data" / "b-selection.csv").read_text()   # theory check B (bond-cap selection)
    selection = list(csv.DictReader(text.splitlines()))
    yield long_table(r"Pure bond-cap scan with exact simulated data. Selection uses held-out $L+1$ windows.",
                     [("case", "Case"), ("fit_cap", "Fit cap"), ("heldout_kl", "Test KL"),
                      ("selected", "Selected"), ("fidelity", "Whole-state $F$"),
                      ("excess_train_loss", "Train excess")], selection)
    path = RESULTS / "hardware-ibm-ring-20261103/scaling.md"
    text = path.read_text().replace("<target|rho|target> per qubit", "ideal overlap per qubit")
    all_rows, = tables(text)
    yield long_table(r"Aggregate fits to measured IBM ring data for four-site windows and fit bond cap 4. Local measured-state and central--relay agreement scores refer to five-site windows.",
                     [("g", "$g$"), ("N", "$N$"), ("chosen kappa", r"Chosen $\kappa$"),
                      ("method", "Fit"), ("held-out excess (L+1)", "Test excess"),
                      ("correlator RMS", "RMS"), ("ideal overlap per qubit", "Ideal / qubit"),
                      ("energy (device)", "Energy (dev.)"),
                      ("5-qubit fidelity with measured", "Local meas."),
                      ("local agreement central vs relay", "Fit agree"), ("fit s", "Fit s")],
                     all_rows)



def quench_table():
    path = RESULTS / "quench-20261104/overnight-summary.md"
    blocks = re.split(r"^## Q (.+)$", path.read_text(), flags=re.M)
    rows = []
    for label, block in zip(blocks[1::2], blocks[2::2], strict=True):
        match = re.fullmatch(r"(integrable|chaotic) t([\d.]+) L(\d+) bond(\d+) N(\d+)", label)
        if not match:
            continue
        family, time, window, cap, size = match.groups()
        diagnostics, = [group for group in tables(block) if "held-out KL mean" in group[0]]
        fit, = [row for row in diagnostics if row["condition"] == "central-long"]
        scores, = [group for group in tables(block) if "per-site fidelity" in group[0]]
        score, = [row for row in scores if row["condition"] == "central-long"]
        rows.append({**fit, "family": family, "t": time, "L": window, "cap": cap, "N": size,
                     "per-site": score["per-site fidelity"]})
    rows.sort(key=lambda row: (int(row["N"]), int(row["cap"]), row["family"],
                              int(row["L"]), float(row["t"])))
    columns = [("family", "Dynamics"), ("N", "$N$"), ("L", "$L$"), ("cap", "Cap"), ("t", "$t$"),
               ("fidelity mean", "$F$"), ("per-site", "$F^{1/N}$"),
               ("excess training loss mean (min-max)", "Train excess (range)"),
               ("held-out KL mean", "Test KL")]
    return long_table("Simulated quench diagnostics with exact data for the pure central fit.", columns, rows)


def communication_tables():
    columns = [("condition", "Variant"), ("rank", "Rank"), ("bits/value", "Bits/value"),
               ("fidelity mean (min-max)", "$F$ (range)"), ("paired loss mean (worst)", "Loss (worst)"),
               ("mean message error", "Boundary error"), ("boundary bits", "Boundary bits"),
               ("total bits", "Total bits")]
    for folder, setting in [
        ("comm-exact", "exact probabilities"),
        ("comm-shots1000", "1,000 independent shots per window and basis"),
        ("comm-shots100000", "100,000 independent shots per window and basis"),
    ]:
        path = RESULTS / folder / "comm-summary.md"
        rows = read_table(path, "condition", "mean message error", "fidelity mean (min-max)")
        yield long_table(
            rf"Boundary compression on critical Ising, $N=22$, $L=2$, pure cap-16 model, {setting}.",
            columns, rows,
        )
    path = RESULTS / "comm-lawtest/comm-summary.md"
    blocks = re.split(r"^## N(\d+)-width(\d+)(?:-\d+seeds)?[ \t]*$", path.read_text(), flags=re.M)
    for size, width, block in zip(blocks[1::3], blocks[2::3], blocks[3::3], strict=True):
        rows, = [group for group in tables(block) if "mean message error" in group[0]]
        yield long_table(
            rf"Exact two-site cut-count control with $N={size}$, stretch width {width}, pure cap-16 fit.",
            columns, rows,
        )


def main():
    parts = [r"% Generated by make_supplement_tables.py from the cited result tables.",
             r"\subsection*{Guo--Yang comparisons}", *benchmark_tables(),
             r"\subsection*{Exact and finite-shot scaling}", *scaling_tables(),
             r"\subsection*{Identifiability and IBM results}", *other_tables(),
             r"\subsection*{Quench and communication controls}", quench_table(), *communication_tables()]
    OUTPUT.write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()

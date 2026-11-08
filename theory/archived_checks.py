"""Recompute descriptive statistics from frozen shared benchmark tables."""
import argparse
import csv
import re

import numpy as np

from compare_a import DATA, ZONE, dimension


RESULTS = ZONE.parents[1]


def table(path):
    for line in path.read_text().splitlines():
        if line.startswith("|"):
            yield [field.strip() for field in line.strip("|").split("|")]


def shot_exponents():
    folder = RESULTS / "scaling-mac-ising-shots-20261103"
    groups = {}
    for shots in (1000, 10000, 100000):
        for row in table(folder / f"shots{shots}.md"):
            if row[0].isdigit() and row[1] in ("central", "relay-12"):
                groups.setdefault((int(row[0]), row[1]), []).append(-np.log(float(row[2])))
    for (n, method), y in sorted(groups.items()):
        print(n, method, "negative_log_f_site", *y, "adjacent_exponents",
              *(-np.diff(np.log10(y))), "combined", (np.log10(y[0])-np.log10(y[-1]))/2)
    path = DATA / "I.csv"
    if path.exists():
        rows = [row for name in ("D", "I") for row in csv.DictReader((DATA / f"{name}.csv").open())
                if row["status"] == "ok"]
        for seed in range(3):
            for bond in (3, 8):
                scores = {int(r["copies"]): -np.log(float(r["per_site_fidelity"]))
                          for r in rows if int(r["target_seed"]) == seed and int(r["bond_cap"]) == bond}
                powers = [np.log10(scores[a]/scores[b]) for a, b in ((1000, 10000), (10000, 100000))
                          if a in scores and b in scores]
                print("random_target", seed, "cap", bond, "error_per_site", scores,
                      "adjacent_exponents", powers)


def zone_ratios():
    source = (ZONE.parent / "FINDINGS.md").read_text().split("## Per-site infidelity")[1]
    vals = {}
    for line in source.splitlines():
        if re.match(r"\| [34] \|", line):
            fields = [x.strip() for x in line.strip("|").split("|")]
            vals[tuple(map(int, fields[:2]))] = np.array([float(x) for x in fields[2:]])
    for (width, chi), y in vals.items():
        print("width", width, "chi", chi, "per_site_x1e4", y,
              "late_size_ratio", y[-1]/y[-2] if y[-2] else None,
              "adjacent_bond_ratio_at_N64",
              y[-1]/vals[(width, chi-1)][-1] if (width, chi-1) in vals and vals[(width, chi-1)][-1] else None)


def hardware():
    src = RESULTS / "hardware-ibm-ring-20261103/scaling.md"
    groups = {}
    for row in table(src):
        if row[3] == "kappa 2 central":
            g, n, f = float(row[0]), int(row[1]), float(row[6])
            groups.setdefault(g, []).append((n, f))
            print("g", g, "N", n, "per_qubit", f, "rate", -np.log(f),
                  "correlator_rms", row[5], "local_fidelity", row[8])
    for g, points in sorted(groups.items()):
        n, f = np.array(points).T
        coeff = np.polyfit(n, -n*np.log(f), 1)
        print("g", g, "rate_delta", np.log(f[0]/f[-1]),
              "constant_rate_plus_offset_coefficients", coeff,
              "max_abs_log_residual", max(abs(np.polyval(coeff, n)+n*np.log(f))))


def noisy_dimensions():
    for n in (10, 20, 40):
        for width in (2, 4):
            physical, paulis, _ = dimension(n, width, 16)
            d = [min(16, 4**min(i, n-i)) for i in range(n+1)]
            purification = 2*sum(4*a*b for a,b in zip(d,d[1:])) - 2*sum(x*x for x in d[1:-1]) - 2
            print("N", n, "L", width, "Paulis", paulis, "pure_immersion_lower_bound", physical,
                  "purification_upper_bound", purification,
                  "generic_physical_fibre_lower_bound", max(0, physical-paulis))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("E", "H", "I", "J", "K", "L"))
    a = parser.parse_args()
    if a.task == "E":
        zone_ratios()
    elif a.task == "I":
        shot_exponents()
    elif a.task == "K":
        hardware()
    elif a.task == "L":
        noisy_dimensions()
        print((RESULTS / "gy-noisy-20261103/FINDINGS.md").read_text().rstrip())
    elif a.task == "H":
        for file in ("paper-20261102", "step4-20261102"):
            print((RESULTS / file / "FINDINGS.md").read_text().rstrip())
    elif a.task == "J":
        text = (RESULTS / "scaling-brev-20261103/FINDINGS.md").read_text()
        print(text.split("## Part 2", 1)[1].strip())


if __name__ == "__main__":
    main()

"""Join Task A to the historical zone map and compute the dimension bounds."""
import csv
import itertools
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ZONE = HERE.parents[2] / "guo_yang/results/zone-20261103/overnight-summary.md"


def dimension(n, width, chi):
    d = [min(chi, 2**min(i, n-i)) for i in range(n+1)]
    physical = 2 * sum(2*a*b for a, b in zip(d, d[1:])) - 2 * sum(x*x for x in d[1:-1]) - 2
    paulis = (n-width+1) * 3 * 4**(width-1) + 4**(width-1) - 1
    # Two disjoint end windows. The other window ranks are not used in this bound.
    assert n >= 2*width
    edge_deficit = sum(max(0, 2**width-r)**2 for r in (d[width], d[n-width]))
    return physical, paulis, paulis-edge_deficit


def baseline():
    """Historical values have the rounding of the archived text, not raw precision."""
    heading = re.compile(r"^Z N(\d+) L(\d+) random bond(\d+) target (\d+)$")
    detail = ZONE.read_text().split("\n## ")[1:]
    for block in detail:
        match = heading.fullmatch(block.splitlines()[0])
        if not match:
            continue
        fit, diag = [line.strip("| ").split(" | ") for line in block.splitlines()
                     if line.startswith("| central-long |")]
        bonds = re.search(r"bonds actually used by the fitted chain \(seed 0\): \[([^]]+)\]", block)
        assert bonds
        yield tuple(map(int, match.groups())), (diag[1], diag[2].split()[0], diag[3],
                                               max(map(int, bonds[1].split(", "))), fit[11])


def main():
    columns = ["n", "L", "chi", "target_seed", "status", "actual_bond", "fidelity", "excess_train_loss",
               "heldout_kl", "zone_fidelity", "zone_excess", "zone_heldout", "zone_actual_bond", "zone_seconds",
               "physical_dim", "pauli_budget", "budget_with_edges", "nullity_lower_bound"]
    zone = dict(baseline())
    with (DATA / "A-comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        for size in (24, 48, 64):
            with (DATA / f"A{size}.csv").open(newline="") as source:
                for row in csv.DictReader(source):
                    key = tuple(int(row[k]) for k in columns[:4])
                    p, m, e = dimension(*key[:3])
                    z = zone.get(key, ("",)*5)
                    values = [row[k] for k in columns[:9]] + list(z) + [p, m, e, max(0, p-e)]
                    writer.writerow(dict(zip(columns, values)))
    with (DATA / "A-comparison.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    print("| N | L | Target bond | Matched F, seeds 0 / 1 / 2 | Zone cap-16 F, seeds 0 / 1 / 2 |")
    print("|---:|---:|---:|---|---|")
    for key, group in itertools.groupby(rows, key=lambda row: (row["n"], row["L"], row["chi"])):
        cases = list(group)
        matched = " / ".join(f"{float(r['fidelity']):.6f}" if r["fidelity"] else r["status"] for r in cases)
        archived = " / ".join(r["zone_fidelity"] or "—" for r in cases)
        print(f"| {' | '.join(key)} | {matched} | {archived} |")
    print()
    for n in (24, 46, 47, 48, 55, 56, 64):
        p, m, e = dimension(n, 3, 5)
        print(f"N={n}: physical={p} Pauli={m} edge-corrected={e} p-m={p-m} p-edge={p-e}")


if __name__ == "__main__":
    main()

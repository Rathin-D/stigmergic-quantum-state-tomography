"""Summarize fidelity and exact-data excess along each optimization run."""
import csv
from collections import defaultdict

from production import DATA


def main():
    by_case = defaultdict(list)
    with (DATA / "C.csv").open() as f:
        for row in csv.DictReader(f):
            by_case[int(row["n"]), int(row["target_seed"])].append(row)
    print("| N | Seed | Cap 500 | Cap 2,000 | Cap 20,000 | Tight restart |")
    print("|---:|---:|---|---|---|---|")
    for (n, seed), rows in sorted(by_case.items()):
        with (DATA / f"C-tight-n{n}-t{seed}.csv").open() as f:
            tight, = csv.DictReader(f)
        assert len({r["start_fidelity"] for r in rows}) == 1
        assert abs(float(tight["prior_fidelity"])-float(rows[-1]["fidelity"])) < 1e-12
        point = lambda f, kl: f"{float(f):.5f}, {float(kl):.2e}"
        points = [point(row["fidelity"], row["excess_train_loss"]) for row in rows]
        points.append(point(tight["fidelity"], tight["excess"]))
        print(f"| {n} | {seed} | {' | '.join(points)} |")


if __name__ == "__main__":
    main()

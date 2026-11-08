"""Exact homogeneous noise control for the ring overlap size trend."""
import csv

from production import DATA

import ring_fit as R
import ring_sim_test as S


def main():
    rows = []
    for g in (-0.5, 0.9, -0.9):
        for n in (16, 32, 48, 64, 80):
            ideal = S.wolf_ring(n, g)
            for p in (0.05, 0.12):
                f = R.fidelity_with_pure(S.noisy(ideal, p), ideal)
                rows.append(dict(g=g, N=n, depolarization=p, fidelity=f,
                                 overlap_per_qubit=f**(1/n)))
    with (DATA / "K-uniform-noise.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

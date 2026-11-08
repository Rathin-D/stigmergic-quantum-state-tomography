"""Repeat the mixed-fit simulation recipe for exact, random pure targets."""
import argparse
import csv
import time

from production import C, DATA, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    a = parser.parse_args()
    C.G.use_hans(ROOT.parent / "hans")
    C.G.enable_two_site_windows()
    from quantum_swarms.constructive_init import initialize_from_counts
    import mixed_fit as M

    n, width, chi, start_seed = 16, 4, 4, 0
    truth = C.random_target(n, chi, a.seed)
    train = M.tables(truth, width)
    hold = M.tables(truth, width+1)
    counts = 1e6*train
    start, _ = initialize_from_counts(counts, bond=chi, seed=start_seed,
                                      retained_rank=4, max_sweeps=4)
    rows = []
    for partner in (1, 2):
        start_mixed = M.to_mixed(start, partner, seed=start_seed)
        t = time.monotonic()
        fit, info = M.fit_global_mixed(start_mixed, counts, maxiter=20000)
        rows.append(dict(n=n, L=width, target_bond=chi, target_seed=a.seed, start_seed=start_seed,
                         actual_bond=max(t.shape[-1] for t in fit), partner=partner,
                         fidelity=M.fidelity_with_pure(fit, truth), purity=M.purity(fit),
                         excess_train=C._kl(train, M.tables(fit, width)),
                         heldout_kl=C._kl(hold, M.tables(fit, width+1)),
                         iterations=info["nit"], cap=info["cap_reached"], seconds=time.monotonic()-t))
        print(rows[-1], flush=True)
    with (DATA / f"G-purity-t{a.seed}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

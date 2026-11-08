"""Continue each frozen production endpoint with stricter L-BFGS-B tolerances."""
import argparse
import csv
import time

import numpy as np

from production import C, DATA, ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n", type=int, choices=(24, 32))
    ap.add_argument("seed", type=int, choices=range(3))
    args = ap.parse_args()
    n, seed = args.n, args.seed
    C.G.use_hans(ROOT.parent / "hans")
    C.G.enable_two_site_windows()
    from quantum_swarms import window_fit as W

    chi = 4 if n == 32 else 5
    name = f"n{n}-l3-chi{chi}-t{seed}-b16-i20000-shots0"
    reused = DATA / "raw" / "B" / name
    raw = reused if n == 24 and (reused / "comm-results.csv").exists() else DATA / "raw" / "C" / name
    start = C.G.load_mps(raw / "runs/central-long-s0/candidate.npz")
    target = C.G.load_mps(raw / f"N{n}/trusted-target.npz")
    with np.load(raw / f"N{n}/data-exact-L3-s0.npz") as data:
        counts = data["counts"]
    cls = type(start)
    old_limits = W._limits

    def tight_options(maxiter, maxfun):
        return dict(old_limits(maxiter, maxfun), gtol=1e-10, ftol=1e-15)

    W._limits = tight_options
    t = time.monotonic()
    fit, info = W.fit_global(start.tensors, counts, maxiter=12000, maxfun=14400)
    fit = cls(fit)
    f = target.fidelity(fit)
    row = dict(n=n, L=3, chi=chi, seed=seed, start_seed=0, requested_bond=16,
               actual_bond=max(a.shape[-1] for a in fit.tensors),
               iterations=info["nit"], status=info["status"], cap=info["iteration_cap_reached"],
               fidelity=f, per_site_fidelity=f**(1/n), prior_fidelity=target.fidelity(start),
               excess=C._nll(C.G.exact_tables(fit, 3)[0], counts)
               - C._nll(C.G.exact_tables(target, 3)[0], counts),
               heldout_kl=C._kl(C.G.exact_tables(target, 4)[0], C.G.exact_tables(fit, 4)[0]),
               seconds=time.monotonic()-t)
    with (DATA / f"C-tight-n{n}-t{seed}.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, row, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    main()

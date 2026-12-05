"""SIMULATED test of the ring-aware fitter on the IBM-like ring state (does using the windows across the closing
link improve on the near-1/4 endpoints observed with open-window fits in results/mixed-sim-ibm-20261103?).

Truth: N-qubit ring state of Wolf et al. (hardware_ibm.py) at g, as a periodic chain of bond 2, without noise and
with local depolarizing noise p (partner size 4). Data: all N ring windows of L sites, exact or sampled with
--shots per window and setting. Fits: ring model of bond --bond, partner size kappa, two start seeds, central fit
and ring relay. Scores against the known truth (dense matrices): Uhlmann fidelity, <ideal|rho|ideal> (fit vs
truth), and fit-to-fit agreement (Uhlmann between seeds).

Usage: python benchmark/guo_yang/ring_sim_test.py --hans . [--n 10 --noise 0,0.12 --data exact,shots]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402


def wolf_ring(n, g):
    A = np.array([[[0, 0], [1, 1.]], [[1, g], [0, 0.]]])            # A[s][a][b]
    return [np.asarray(A.transpose(1, 0, 2), dtype=complex) for _ in range(n)]


def noisy(psi, p):
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    K = np.stack([np.sqrt(1 - 3 * p / 4) * P[0]] + [np.sqrt(p / 4) * x for x in P[1:]], axis=1).astype(complex)
    return [np.einsum("sjt,atc->asjc", K, A) for A in psi] if p > 0 else [A[:, :, None, :] for A in psi]


def uhlmann(r, s):
    w, v = np.linalg.eigh((r + r.conj().T) / 2)
    sq = (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T
    ev = np.linalg.eigvalsh(sq @ s @ sq)
    return float(np.sum(np.sqrt(np.clip(ev, 0, None))) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--g", type=float, default=-0.5)
    ap.add_argument("--noise", default="0,0.12")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--data", default="exact,shots")
    ap.add_argument("--shots", type=int, default=1618)
    ap.add_argument("--bond", type=int, default=4)
    ap.add_argument("--kappas", default="1,2,4")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--relay-width", type=int, default=3)
    ap.add_argument("--relay-overlap", type=int, default=1)
    ap.add_argument("--relay-passes", type=int, default=40)
    ap.add_argument("--no-relay", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments") / "runs" / "ring-sim-test")
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        import ring_fit as R
        from joshi_sweep import pad_bond

        from quantum_swarms.constructive_init import initialize_from_counts

        a.out.mkdir(parents=True, exist_ok=True)
        rows = []
        ideal = wolf_ring(a.n, a.g)
        for p in [float(x) for x in a.noise.split(",")]:
            truth = noisy(ideal, p)
            rho_t = R.dense(truth)
            f_true = R.fidelity_with_pure(truth, ideal)
            probs = R.tables(truth, a.L)
            for kind in a.data.split(","):
                if kind == "exact":
                    counts = probs * 1e6
                else:
                    rng = np.random.default_rng([7, a.L, int(p * 1000)])
                    counts = np.array([[rng.multinomial(a.shots, q / q.sum()) for q in row] for row in probs], dtype=float)
                fits = {}
                for seed in [int(x) for x in a.seeds.split(",")]:
                    open_start, _ = initialize_from_counts(counts[:a.n - a.L + 1], bond=a.bond, seed=seed,
                                                           retained_rank=4, max_sweeps=4)
                    open_start = pad_bond(open_start, a.bond, seed)
                    for kappa in [int(x) for x in a.kappas.split(",")]:
                        T0 = R.ring_start(open_start, a.bond, kappa, seed)
                        arms = [("central", lambda T0=T0, counts=counts: R.fit_central(T0, counts, maxiter=a.iters))]
                        if not a.no_relay:
                            arms.append((f"relay{a.relay_width}", lambda T0=T0, counts=counts: R.relay(T0, counts, a.relay_width, a.relay_overlap,
                                                                                 a.relay_passes, 300, tol=1e-8)))
                        for arm, run in arms:
                            t0 = time.monotonic()
                            fit, info = run()
                            rho_f = R.dense(fit)
                            fits[(arm, kappa, seed)] = rho_f
                            F = uhlmann(rho_t, rho_f)
                            row = {"noise": p, "data": kind, "kappa": kappa, "arm": arm, "seed": seed, "fidelity": F,
                                   "per_site": F ** (1 / a.n), "ideal_overlap_fit": R.fidelity_with_pure(fit, ideal),
                                   "ideal_overlap_true": f_true, "excess_loss": R.nll(fit, counts) - R.nll(truth, counts),
                                   "seconds": time.monotonic() - t0, "nit": info.get("nit", info.get("passes_done"))}
                            rows.append(row)
                            print(f"p={p} {kind:5s} kappa{kappa} {arm} s{seed}: F {F:.4f}, <ideal|rho|ideal> "
                                  f"{row['ideal_overlap_fit']:.4f} (truth {f_true:.4f}), excess {row['excess_loss']:.1e}, "
                                  f"{row['seconds']:.0f} s", flush=True)
                seeds = sorted({x[2] for x in fits})
                for (arm, kappa, s0) in [x for x in fits if x[2] == seeds[0]]:
                    for s1 in seeds[1:]:
                        if (arm, kappa, s1) in fits:
                            ag = uhlmann(fits[(arm, kappa, s0)], fits[(arm, kappa, s1)])
                            rows.append({"noise": p, "data": kind, "kappa": kappa, "arm": f"{arm} seed {s0} vs {s1}",
                                         "agreement": ag})
                            print(f"    agreement {arm} kappa{kappa}: {ag:.4f}", flush=True)
                G.write_json(a.out / "results.json", rows)
        lines = [f"SIMULATED: {a.n}-qubit IBM-like ring state (g = {a.g:g}), local depolarizing noise p, RING fits (all "
                 f"{a.n} windows of {a.L} sites, bond {a.bond}). Fidelity = Uhlmann with the true state.", "",
                 "| noise p | data | kappa | arm | seed | fidelity | per site | <ideal|rho|ideal> fit / truth | excess training loss | s |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if "agreement" in r:
                lines.append(f"| {r['noise']} | {r['data']} | {r['kappa']} | {r['arm']} | - | agreement {r['agreement']:.4f} | | | | |")
            else:
                lines.append(f"| {r['noise']} | {r['data']} | {r['kappa']} | {r['arm']} | {r['seed']} | {r['fidelity']:.4f} | "
                             f"{r['per_site']:.4f} | {r['ideal_overlap_fit']:.4f} / {r['ideal_overlap_true']:.4f} | "
                             f"{r['excess_loss']:.1e} | {r['seconds']:.0f} |")
        (a.out / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()

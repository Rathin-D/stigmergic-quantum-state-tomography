"""SIMULATED test of the mixed-state fitter on a known noisy state, before using it on hardware data.

Truth: the 10-site XXZ (Delta = 1) ground state with local depolarizing noise of strength p on every site
(written exactly as a chain with partner size 4: Kraus operators sqrt(1 - 3p/4) I, sqrt(p/4) X, Y, Z).
p = 0 is the pure ground state, the case where a mixed model should not lose anything.
Data: Born tables of k-site windows, either exact (no shot noise) or sampled with the 51-ion data's shot numbers
(100 shots per global setting, 243 settings: 900 shots per 3-site pattern, 300 per 4-site pattern).
Fits: central fits with partner size 1 (the pure code), 2 and 4, bond 8 and 16, from the usual data-built start.
The relay is checked against the central fit for partner size 2.
Scores, all against the known truth (dense 1024 x 1024 matrices):
  Uhlmann fidelity F(rho_true, rho_fit), and per site F^(1/10);
  held-out loss on (k+1)-site windows, relative to the truth's own loss (excess, per shot);
  <ideal|rho|ideal> for fit and truth (what a hardware analysis would report as the state-preparation fidelity);
  whole-chain purity tr rho^2 for fit and truth.

Usage: python benchmark/guo_yang/mixed_sim_test.py --hans . [--quick]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402
from joshi_sweep import pad_bond  # noqa: E402

N = 10


def noisy_truth(p, truth="xxz", g=-0.5):
    """(ideal pure chain, noisy chain with partner size 4) for the 10-site XXZ (Delta = 1) ground state or the
    IBM-like ring state of hardware_ibm.wolf_ring_mps (open-chain form of the ring), with depolarizing noise p."""
    if truth == "xxz":
        import families
        psi, _ = families.xxz(N, 1.0)
    else:
        import hardware_ibm as HI
        psi = HI.wolf_ring_mps(N, g)
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    kraus = [np.sqrt(1 - 3 * p / 4) * P[0]] + [np.sqrt(p / 4) * x for x in P[1:]]
    K = np.stack(kraus, axis=1).astype(complex)               # K[s, j, t]
    mixed = [np.einsum("sjt,atc->asjc", K, np.asarray(A, dtype=complex)) for A in psi]
    return [np.asarray(A, dtype=complex) for A in psi], (mixed if p > 0 else [np.asarray(A)[:, :, None, :] for A in psi])


def dense(T):
    """Dense density matrix of the qubits, contracting site by site (partners summed at each site)."""
    import mixed_fit as M

    T = M.as4(T)
    rho = np.ones((1, 1, 1, 1), dtype=complex)                 # (row, col, bond, bond')
    for A in T:
        x = np.einsum("RCab,askc,btkd->RsCtcd", rho, A, A.conj(), optimize=True)
        R, s, C, t, c, d = x.shape
        rho = x.reshape(R * s, C * t, c, d)
    rho = rho[:, :, 0, 0]
    return rho / np.trace(rho)


def uhlmann(r, s):
    w, v = np.linalg.eigh(r)
    sq = (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T
    m = sq @ s @ sq
    ev = np.linalg.eigvalsh((m + m.conj().T) / 2)
    return float(np.sum(np.sqrt(np.clip(ev, 0, None))) ** 2)


def sample(probs, shots, seed):
    rng = np.random.default_rng(seed)
    return np.array([[rng.multinomial(shots, p / p.sum()) for p in row] for row in probs]).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--noise", default="0,0.05,0.15")
    ap.add_argument("--L", default="3,4")
    ap.add_argument("--bonds", default="8,16")
    ap.add_argument("--kappas", default="1,2,4")
    ap.add_argument("--data", default="exact,shots")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--relay", action="store_true", help="also run the relay (see --relay-kappas, --relay-width)")
    ap.add_argument("--relay-kappas", default="2", help="partner sizes for which the relay is run")
    ap.add_argument("--relay-width", type=int, default=4)
    ap.add_argument("--relay-passes", type=int, default=20)
    ap.add_argument("--truth", choices=("xxz", "wolf"), default="xxz")
    ap.add_argument("--g", type=float, default=-0.5, help="ring-state parameter for --truth wolf")
    ap.add_argument("--shots", type=int, default=0,
                    help="training shots per window pattern (default: the 51-ion numbers, 100 x 243 / 3^L)")
    ap.add_argument("--seeds", default="0", help="start seeds; with two or more, fit-to-fit agreement is reported")
    ap.add_argument("--out", type=Path, default=Path("experiments") / "runs" / "mixed-sim-test")
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        import mixed_fit as M

        from quantum_swarms.constructive_init import initialize_from_counts

        a.out.mkdir(parents=True, exist_ok=True)
        rows = []
        for p in [float(x) for x in a.noise.split(",")]:
            ideal, truth = noisy_truth(p, a.truth, a.g)
            rho_t = dense(truth)
            f_true_ideal = M.fidelity_with_pure(truth, ideal)
            pur_true = M.purity(truth)
            for L in [int(x) for x in a.L.split(",")]:
                exact = M.tables(truth, L)
                held = M.tables(truth, L + 1)
                shots = a.shots or 100 * 243 // 3**L
                for kind in a.data.split(","):
                    counts = exact * 1e6 if kind == "exact" else sample(exact, shots, 7 + L)
                    held_counts = held * 1e6                               # held-out loss on exact larger windows
                    truth_held = M.nll(truth, held_counts)
                    for bond in [int(x) for x in a.bonds.split(",")]:
                        fits = {}
                        for seed in [int(x) for x in a.seeds.split(",")]:
                            start, _ = initialize_from_counts(counts, bond=bond, seed=seed, retained_rank=4, max_sweeps=4)
                            start = pad_bond(start, bond, seed)        # the data-built start can have tiny bonds here
                            for kappa in [int(x) for x in a.kappas.split(",")]:
                                T0 = M.to_mixed(start, kappa, seed=seed)
                                t0 = time.monotonic()
                                fit, info = M.fit_global_mixed(T0, counts, maxiter=a.iters)
                                sec = time.monotonic() - t0
                                rho_f = dense(fit)
                                F = uhlmann(rho_t, rho_f)
                                row = {"noise": p, "L": L, "data": kind, "bond": bond, "kappa": kappa, "arm": "central",
                                       "seed": seed, "fidelity": F, "per_site": F ** (1 / N), "train_loss": info["loss"],
                                       "heldout_excess": M.nll(fit, held_counts) - truth_held,
                                       "ideal_overlap_fit": M.fidelity_with_pure(fit, ideal), "ideal_overlap_true": f_true_ideal,
                                       "purity_fit": M.purity(fit), "purity_true": pur_true, "nit": info["nit"],
                                       "cap": info["cap_reached"], "seconds": sec}
                                rows.append(row)
                                fits[("central", kappa, seed)] = rho_f
                                print(f"p={p} L{L} {kind:5s} b{bond} kappa{kappa} s{seed}: F {F:.4f} (per site {F ** (1 / N):.4f}), "
                                      f"held-out excess {row['heldout_excess']:.2e}, <ideal|rho|ideal> {row['ideal_overlap_fit']:.4f}"
                                      f" (truth {f_true_ideal:.4f}), purity {row['purity_fit']:.4f} (truth {pur_true:.4f}), "
                                      f"{info['nit']} it, {sec:.0f} s", flush=True)
                                if a.relay and str(kappa) in a.relay_kappas.split(","):
                                    t0 = time.monotonic()
                                    rel, meta = M.relay_mixed(T0, counts, width=a.relay_width, overlap=2,
                                                              passes=a.relay_passes, iters=300)
                                    rho_r = dense(rel)
                                    F = uhlmann(rho_t, rho_r)
                                    r2 = dict(row, arm=f"relay{a.relay_width}", fidelity=F, per_site=F ** (1 / N),
                                              heldout_excess=M.nll(rel, held_counts) - truth_held,
                                              ideal_overlap_fit=M.fidelity_with_pure(rel, ideal), purity_fit=M.purity(rel),
                                              nit=meta["passes_done"], seconds=time.monotonic() - t0,
                                              relay_vs_central=uhlmann(rho_f, rho_r))
                                    rows.append(r2)
                                    fits[("relay", kappa, seed)] = rho_r
                                    print(f"    relay (width {a.relay_width}, {meta['passes_done']} passes): F {F:.4f}, "
                                          f"held-out excess {r2['heldout_excess']:.2e}, F(relay, central) "
                                          f"{r2['relay_vs_central']:.4f}", flush=True)
                        seeds = sorted({k[2] for k in fits})
                        for (arm, kappa, s0) in [k for k in fits if k[2] == seeds[0]]:
                            for s1 in seeds[1:]:
                                if (arm, kappa, s1) in fits:
                                    agree = uhlmann(fits[(arm, kappa, s0)], fits[(arm, kappa, s1)])
                                    rows.append({"noise": p, "L": L, "data": kind, "bond": bond, "kappa": kappa,
                                                 "arm": f"{arm} seed {s0} vs {s1}", "agreement": agree})
                                    print(f"    agreement {arm} kappa{kappa} seed {s0} vs {s1}: {agree:.4f}", flush=True)
                G.write_json(a.out / "results.json", rows)
        state = "10-site XXZ ground state" if a.truth == "xxz" else f"10-site IBM-like ring state (g = {a.g:g})"
        lines = [f"SIMULATED: {state} with local depolarizing noise p, fits with partner size kappa (kappa = 1 is the "
                 "pure-state code). Fidelity = Uhlmann fidelity with the true mixed state. Agreement = Uhlmann fidelity "
                 "between two fits from different start seeds.", "",
                 "| noise p | L | data | bond | kappa | arm | seed | fidelity | per site | held-out excess | <ideal|rho|ideal> fit / truth | purity fit / truth | iterations | s |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if "agreement" in r:
                lines.append(f"| {r['noise']} | {r['L']} | {r['data']} | {r['bond']} | {r['kappa']} | {r['arm']} | - | "
                             f"agreement {r['agreement']:.4f} | | | | | | |")
                continue
            lines.append(f"| {r['noise']} | {r['L']} | {r['data']} | {r['bond']} | {r['kappa']} | {r['arm']} | {r['seed']} | {r['fidelity']:.4f} | "
                         f"{r['per_site']:.4f} | {r['heldout_excess']:.2e} | {r['ideal_overlap_fit']:.4f} / {r['ideal_overlap_true']:.4f} | "
                         f"{r['purity_fit']:.4f} / {r['purity_true']:.4f} | {r['nit']} | {r['seconds']:.0f} |")
        (a.out / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()

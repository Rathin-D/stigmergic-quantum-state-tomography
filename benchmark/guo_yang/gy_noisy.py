"""Noisy (mixed) states in Guo and Yang's setting (Commun. Phys. 7, 322 (2024), Fig. 3). SIMULATED.

Their setting (from the paper): ground state of the 1D Heisenberg chain H = sum S_i . S_{i+1} (open), MPS with
D0 = 16; one single-qubit noise channel with error rate eps = 0.01 applied to every qubit:
  DP  (1 - eps) rho + eps/3 (X rho X + Y rho Y + Z rho Z)
  BF  (1 - eps) rho + eps X rho X
  AD  Kraus |0><0| + sqrt(1-eps)|1><1|,  sqrt(eps)|0><1|
  PD  Kraus |0><0| + sqrt(1-eps)|1><1|,  sqrt(eps)|1><1|
data: exact local reduced density matrices of L = 2 neighbouring qubits (also larger L); their model is an LPDO
with Kraus dimension 2; their figure of merit is the normalized Hilbert-Schmidt fidelity
  f = tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2)  (f0 = Uhlmann fidelity also shown).
Their text states: with 4-site windows the fidelity exceeds 0.985 even for depolarizing noise up to N = 20.

Here: the same targets and data (exact Born tables of every Pauli setting on every L-site window, equivalent to
the exact reduced density matrices), our mixed model (hidden partner of size kappa, bond 16), data-built start,
central fit; relay checks at L = 2. Sizes N = 10 and 20 (theirs) and 40 (beyond). Scores against the known truth:
f, Uhlmann fidelity (N = 10 only, dense matrices), purity of fit and truth, held-out KL on (L+1)-site windows.

Usage (repo root, Hans's checkout at ../hans):
  python benchmark/guo_yang/gy_noisy.py --hans ../hans --jobs 3
Restartable. Output: experiments/runs/gy-noisy/summary.md
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gy_benchmark as G  # noqa: E402

EPS = 0.01
PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]


def kraus(channel, eps):
    if channel == "DP":
        return [np.sqrt(1 - eps) * PAULI[0]] + [np.sqrt(eps / 3) * P for P in PAULI[1:]]
    if channel == "BF":
        return [np.sqrt(1 - eps) * PAULI[0], np.sqrt(eps) * PAULI[1]]
    E0 = np.diag([1.0, np.sqrt(1 - eps)])
    if channel == "AD":
        return [E0, np.sqrt(eps) * np.array([[0, 1], [0, 0]])]
    if channel == "PD":
        return [E0, np.sqrt(eps) * np.array([[0, 0], [0, 1]])]
    raise SystemExit(f"Unknown channel {channel}")


def jobs():
    """(name, N, channel, eps, L, kappa, method)."""
    out = []
    for n in (10, 20, 40):
        for L in (2, 4):
            for ch in ("BF", "AD", "PD"):
                out.append((n, ch, EPS, L, 2, "central"))
            for eps in (EPS, 0.05):
                for kappa in (2, 4):
                    out.append((n, "DP", eps, L, kappa, "central"))
        out.append((n, "DP", EPS, 2, 1, "central"))            # pure model on noisy data (control)
    for n in (20, 40):
        out.append((n, "DP", EPS, 2, 2, "relay"))
    for n in (10, 20, 40):                                     # 2-site windows: best of 3 starts (added 2026-11-04)
        for ch in ("BF", "AD", "PD"):
            out.append((n, ch, EPS, 2, 2, "central3"))
        for eps in (EPS, 0.05):
            for kappa in (2, 4):
                out.append((n, "DP", eps, 2, kappa, "central3"))
    return [(f"N{n}-{ch}{eps:g}-L{L}-k{kappa}-{m}", n, ch, eps, L, kappa, m) for n, ch, eps, L, kappa, m in out]


def target_dir(out, n, ch, eps):
    return out / "targets" / f"N{n}-{ch}{eps:g}"


def build_target(out, n, ch, eps):
    d = target_dir(out, n, ch, eps)
    if (d / "noisy.npz").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    import families
    import mixed_fit as M

    psi, info = families.xxz(n, 1.0, d0=16)
    K = np.stack(kraus(ch, eps), axis=1).astype(complex)                 # K[s, j, t]
    noisy = [np.einsum("sjt,atc->asjc", K, np.asarray(A, dtype=complex)) for A in psi]
    G.save_mps(d / "ideal.npz", psi)
    G.save_mps(d / "noisy.npz", noisy)
    for L in (2, 3, 4, 5):
        np.save(d / f"tables-L{L}.npy", M.tables(noisy, L))
    G.write_json(d / "info.json", {"n": n, "channel": ch, "eps": eps, "ideal": info,
                                   "purity": M.purity(noisy), "partner_size": len(kraus(ch, eps))})
    return d


def run_one(a, out, name):
    import mixed_fit as M
    from quantum_swarms.constructive_init import initialize_from_counts
    from joshi_sweep import pad_bond

    job = {j[0]: j for j in jobs()}[name]
    _, n, ch, eps, L, kappa, method = job
    folder = out / "runs" / name
    if (folder / "info.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    d = build_target(out, n, ch, eps)
    counts = np.load(d / f"tables-L{L}.npy") * 1e6                       # exact data, weight as in scaling.py

    def start_from(seed):
        st, _ = initialize_from_counts(counts, bond=16, seed=seed, retained_rank=4 if L >= 3 else None, max_sweeps=4)
        return M.to_mixed(pad_bond(st, 16, seed), kappa, seed)

    t0 = time.monotonic()
    if method == "central3":
        # three data-built starts; keep the fit with the lowest TRAINING loss (no use of the truth)
        best, tried = None, []
        for seed in (0, 1, 2):
            try:
                ch_, inf_ = M.fit_global_mixed(start_from(seed), counts, maxiter=a.iters)
            except Exception as e:                                       # e.g. ARPACK failing in the start
                tried.append({"seed": seed, "error": repr(e)[:200]})
                continue
            tried.append({"seed": seed, "loss": inf_["loss"], "nit": inf_["nit"]})
            if best is None or inf_["loss"] < best[1]["loss"]:
                best = (ch_, inf_, seed)
        if best is None:
            raise SystemExit(f"all starts failed: {tried}")
        chain, info = best[0], {**best[1], "chosen_seed": best[2], "starts": tried}
        G.save_mps(folder / "chain.npz", chain)
        G.write_json(folder / "info.json", {**info, "seconds": time.monotonic() - t0, "job": list(job)})
        return
    start = None
    for seed in (0, 1, 2):                                               # retry if the start-up fails
        try:
            start = start_from(seed)
            break
        except Exception as e:
            print(f"start seed {seed} failed: {e!r}", flush=True)
    if start is None:
        raise SystemExit("no start could be built")
    if method == "central":
        chain, info = M.fit_global_mixed(start, counts, maxiter=a.iters)
    else:
        chain, info = M.relay_mixed(start, counts, width=8, overlap=2, passes=40, iters=300, tol=1e-7)
        info = {k: v for k, v in info.items() if k != "train_loss_per_pass"}
    G.save_mps(folder / "chain.npz", chain)
    G.write_json(folder / "info.json", {**info, "seconds": time.monotonic() - t0, "job": list(job)})


def score(out):
    import mixed_fit as M
    import mixed_sim_test as S

    rows = []
    for name, n, ch, eps, L, kappa, method in jobs():
        f = out / "runs" / name / "chain.npz"
        if not f.exists():
            continue
        d = target_dir(out, n, ch, eps)
        truth = [np.asarray(t) for t in G.load_mps(d / "noisy.npz").tensors]
        ideal = [np.asarray(t) for t in G.load_mps(d / "ideal.npz").tensors]
        fit = [np.asarray(t) for t in G.load_mps(f).tensors]
        p_fit, p_true = M.purity(fit), M.purity(truth)
        hs = M.overlap(fit, truth) / np.sqrt(p_fit * p_true)
        hs_ideal = M.overlap(fit, ideal) / np.sqrt(p_fit)
        held = np.load(d / f"tables-L{L + 1}.npy")
        kl = M.nll(fit, held) - M.nll(truth, held)
        uhl = S.uhlmann(S.dense(truth), S.dense(fit)) if n <= 10 else float("nan")
        info = json.loads((out / "runs" / name / "info.json").read_text())
        rows.append({"name": name, "n": n, "channel": ch, "eps": eps, "L": L, "kappa": kappa, "method": method,
                     "f": hs, "f_ideal": hs_ideal, "uhlmann": uhl, "purity_fit": p_fit, "purity_true": p_true,
                     "heldout_kl": kl, "seconds": info.get("seconds"), "nit": info.get("nit"),
                     "passes": info.get("passes_done")})
        print(f"scored {name}: f {hs:.5f}", flush=True)
    G.write_json(out / "scores.json", rows)
    lines = ["SIMULATED. Guo-Yang Fig. 3 setting: Heisenberg ground state (open, D0 = 16), one noise channel on every "
             "qubit, EXACT window data (L neighbouring qubits, all Pauli settings). Our mixed model: bond 16, partner "
             "size kappa (theirs: Kraus dimension 2), data-built start. f = tr(rho_fit rho_true) / sqrt(tr rho_fit^2 "
             "tr rho_true^2) (their figure of merit); Uhlmann fidelity only at N = 10 (dense matrices). Held-out KL "
             "on (L+1)-site windows, fit minus truth. Published reference (their text): L = 4 gives f > 0.985 for "
             "depolarizing noise up to N = 20.", "",
             "| N | noise | eps | L | kappa | method | f | Uhlmann | f with ideal state | purity fit / truth | "
             "held-out KL | iterations / passes | s |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        it = r["nit"] if r["method"] != "relay" else r["passes"]
        lines.append(f"| {r['n']} | {r['channel']} | {r['eps']:g} | {r['L']} | {r['kappa']} | {r['method']} | "
                     f"{r['f']:.5f} | {r['uhlmann']:.5f} | {r['f_ideal']:.5f} | {r['purity_fit']:.4f} / "
                     f"{r['purity_true']:.4f} | {r['heldout_kl']:.1e} | {it} | {r['seconds']:.0f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_fit", "score"))
    ap.add_argument("--hans", type=Path, default=Path("../hans"))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--job")
    ap.add_argument("--quick", action="store_true", help="smoke test: N = 10 only, 30 iterations")
    ap.add_argument("--out", type=Path, default=Path("experiments") / "runs" / "gy-noisy")
    a = ap.parse_args()
    G.use_hans(a.hans)
    G.enable_two_site_windows()
    out = a.out.resolve()
    if a.action == "_fit":
        return run_one(a, out, a.job)
    if a.action == "score":
        return score(out)
    t0 = time.monotonic()
    names = [j[0] for j in jobs() if not a.quick or j[1] == 10]
    for j in jobs():                                    # targets first (one process), so fits never race on them
        if j[0] in names:
            build_target(out, j[1], j[2], j[3])
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "VECLIB_MAXIMUM_THREADS": "4"}
    waiting = [x for x in names if not (out / "runs" / x / "info.json").exists()]
    active = []
    (out / "logs").mkdir(parents=True, exist_ok=True)
    while waiting or active:
        while waiting and len(active) < a.jobs:
            name = waiting.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), "_fit", "--job", name, "--hans", str(a.hans),
                   "--iters", str(30 if a.quick else a.iters), "--out", str(out)]
            active.append((name, subprocess.Popen(cmd, stdout=open(out / "logs" / f"{name}.log", "w"),
                                                  stderr=subprocess.STDOUT, env=env), time.monotonic()))
            print(f"[{time.strftime('%H:%M')}] start {name}", flush=True)
        still = []
        for name, proc, ts in active:
            if proc.poll() is None:
                still.append((name, proc, ts))
            else:
                ok = "done" if proc.returncode == 0 else "FAILED (see logs)"
                print(f"[{time.strftime('%H:%M')}] {ok} {name} ({(time.monotonic() - ts) / 60:.1f} min)", flush=True)
        active = still
        time.sleep(5)
    score(out)
    print(f"total {(time.monotonic() - t0) / 60:.0f} min; results in {out}", flush=True)


if __name__ == "__main__":
    main()

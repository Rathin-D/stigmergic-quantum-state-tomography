"""Long-range scouts on the 51-ion data (Joshi et al., Nature 624, 539 (2023)), state GS_Delta_1. MEASURED.

Question: the fits from 3-ion windows reproduce short-range correlations but miss the 1-3 % correlations the device
shows out to about 12-16 ions. Do pair scouts (two distant ions, all 9 Pauli settings) fix that, and do they
predict correlations at distances never used in fitting?

Design (fixed before fitting; see results/hardware-joshi-longrange-check-20261103/FINDINGS.md):
- training = even shot columns, test = odd shot columns (as hardware_joshi);
- distances that are multiples of 5 are never used (only XX/YY/ZZ measured there, and pooling over settings
  creates an artefact);
- fitted distances: sparse = 3, 4, 6, 8, 12, 16;  dense = 3, 4, 6, 8, 9, 11, 12, 14, 16, 18, 22, 24;
  held-out distances (never fitted, only scored) = 7, 13, 17, 19, 23;
- model: mixed MPS, bond 16, partner size 4 (the size chosen earlier by the 2-standard-error rule on these data)
  and 2 (check); every fit includes all contiguous 3-ion windows; pair arms start from the windows-only fit of the
  same seed and partner size.
Scores (test shots only): window loss (3 and 5 ions), pair loss on fitted and held-out distances, connected
correlators computed WITHIN each setting (the artefact-free estimator) by distance, for every fit and for the ideal
XXZ ground state.

Usage (repo root, integrated checkout; data zip found automatically or via --zip):
  python benchmark/guo_yang/joshi_longrange.py --hans . --jobs 3
Restartable: finished fits are kept. Output: experiments/runs/hardware/joshi-longrange-GS_Delta_1/summary.md
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gy_benchmark as G  # noqa: E402

SPARSE = (3, 4, 6, 8, 12, 16)
DENSE = (3, 4, 6, 8, 9, 11, 12, 14, 16, 18, 22, 24)
HELD = (7, 13, 17, 19, 23)
ARMS = [  # name, distances, kappa, seed, start-from
    ("windows-k4-s0", (), 4, 0, None), ("windows-k4-s1", (), 4, 1, None), ("windows-k2-s0", (), 2, 0, None),
    ("sparse-k4-s0", SPARSE, 4, 0, "windows-k4-s0"), ("dense-k4-s0", DENSE, 4, 0, "windows-k4-s0"),
    ("sparse-k4-s1", SPARSE, 4, 1, "windows-k4-s1"), ("dense-k4-s1", DENSE, 4, 1, "windows-k4-s1"),
    ("sparse-k2-s0", SPARSE, 2, 0, "windows-k2-s0")]


def pairs_at(n, dists):
    return [(i, i + r) for r in dists for i in range(n - r)]


def find_zip(a):
    if a.zip:
        return Path(a.zip)
    for c in [Path("experiments/data/joshi2023/DataUploadBWPaper.zip"),
              *Path("..").glob("*/experiments/data/joshi2023/DataUploadBWPaper.zip")]:
        if c.exists():
            return c
    import hardware_joshi as HJ
    target = Path("experiments/data/joshi2023/DataUploadBWPaper.zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request
    urllib.request.urlretrieve(HJ.ZENODO, target)
    return target


def within_setting_correlators(axes, bits, rmax):
    """Connected <P_i Q_j> computed inside each setting, then averaged over settings (unbiased factor ns/(ns-1)).
    Returns {(r, P, Q): [(i, value, shots)]} for every pair and Pauli pair that was measured."""
    s = 1 - 2 * bits.astype(float)
    nset, ns, n = s.shape
    out = {}
    for r in range(1, rmax + 1):
        for P in range(3):
            for Q in range(3):
                vals = []
                for i in range(n - r):
                    m = (axes[:, i] == P) & (axes[:, i + r] == Q)
                    if not m.any():
                        continue
                    x, y = s[m][:, :, i], s[m][:, :, i + r]
                    c = ((x * y).mean(1) - x.mean(1) * y.mean(1)).mean() * ns / (ns - 1)
                    vals.append((i, float(c), int(m.sum()) * ns))
                if vals:
                    out[(r, P, Q)] = vals
    return out


def prepare(a, out):
    d = out / "data"
    if (d / "train.npz").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    import families
    import hardware_joshi as HJ
    import longrange_fit as LR
    from joshi_sweep import pad_bond

    from quantum_swarms.constructive_init import initialize_from_counts

    axes, bits = HJ.load_raw(find_zip(a), "GS_Delta_1")
    train, test = bits[:, 0::2], bits[:, 1::2]
    n = axes.shape[1]
    win3 = HJ.window_counts(axes, train, 3)
    allfit = sorted(set(SPARSE) | set(DENSE))
    np.savez_compressed(d / "train.npz", win3=win3,
                        **{f"pairs_r{r}": LR.pair_counts(axes, train, pairs_at(n, [r])) for r in allfit})
    np.savez_compressed(d / "test.npz", win3=HJ.window_counts(axes, test, 3), win5=HJ.window_counts(axes, test, 5),
                        **{f"pairs_r{r}": LR.pair_counts(axes, test, pairs_at(n, [r])) for r in allfit + list(HELD)})
    corr = within_setting_correlators(axes, test, 30)
    G.write_json(d / "correlators-test.json", {f"{r},{P},{Q}": v for (r, P, Q), v in corr.items()})
    ideal, info = families.xxz(n, 1.0)
    G.save_mps(d / "ideal-ground-state.npz", ideal)
    for seed in (0, 1):
        start, _ = initialize_from_counts(win3.astype(float), bond=16, seed=seed, retained_rank=4, max_sweeps=4)
        G.save_mps(d / f"start-s{seed}.npz", pad_bond(start, 16, seed))
    G.write_json(d / "info.json", {"qubits": n, "settings": int(axes.shape[0]), "train_shots": int(train.shape[1]),
                                   "test_shots": int(test.shape[1]), "ideal": info, "sparse": SPARSE,
                                   "dense": DENSE, "held_out": HELD,
                                   "source": "Joshi et al. Nature 624, 539 (2023); Zenodo 10.5281/zenodo.8279583"})


def prepare_sim(a, out):
    """SIMULATED control with the real measurement design: the true state is the ideal XXZ (Delta = 1) ground state
    (bond 16) with local depolarizing noise p on every ion (partner size 4); counts are drawn from its exact window
    and pair probabilities, with exactly as many shots per window/pair and Pauli pattern as the real 243 settings x
    100 shots per half give. Windows and pairs are sampled independently (the real data share shots between them)."""
    d = out / "data"
    if (d / "train.npz").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    import families
    import hardware_joshi as HJ
    import longrange_fit as LR
    import mixed_fit as M
    from joshi_sweep import pad_bond

    from quantum_swarms.constructive_init import initialize_from_counts

    axes, bits = HJ.load_raw(find_zip(a), "GS_Delta_1")
    n, half = axes.shape[1], bits.shape[1] // 2
    p = a.sim_noise
    psi, info = families.xxz(n, 1.0, d0=16)
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
    K = np.stack([np.sqrt(1 - 3 * p / 4) * P[0]] + [np.sqrt(p / 4) * x for x in P[1:]], axis=1).astype(complex)
    truth = [np.einsum("sjt,atc->asjc", K, np.asarray(A, dtype=complex)) for A in psi]
    rng = np.random.default_rng([a.sim_seed, 777])

    def draw(probs, totals):
        probs = np.clip(probs, 0, None)
        probs = probs / probs.sum(-1, keepdims=True)
        out_ = np.zeros(probs.shape, dtype=np.int64)
        for idx in np.ndindex(*probs.shape[:-1]):
            if totals[idx]:
                out_[idx] = rng.multinomial(int(totals[idx]), probs[idx])
        return out_

    def win_totals(k):
        w3 = 3 ** np.arange(k)[::-1]
        return np.array([np.bincount((axes[:, s:s + k] * w3).sum(1), minlength=3 ** k) * half
                         for s in range(n - k + 1)])

    def pair_totals(pairs):
        return np.array([np.bincount(axes[:, i] * 3 + axes[:, j], minlength=9) * half for i, j in pairs])

    t3, t5 = M.tables(truth, 3), M.tables(truth, 5)
    allfit = sorted(set(SPARSE) | set(DENSE))
    ptab = {r: LR.pair_tables_fast(truth, pairs_at(n, [r])) for r in allfit + list(HELD)}
    win3 = draw(t3, win_totals(3))
    np.savez_compressed(d / "train.npz", win3=win3,
                        **{f"pairs_r{r}": draw(ptab[r], pair_totals(pairs_at(n, [r]))) for r in allfit})
    np.savez_compressed(d / "test.npz", win3=draw(t3, win_totals(3)), win5=draw(t5, win_totals(5)),
                        **{f"pairs_r{r}": draw(ptab[r], pair_totals(pairs_at(n, [r]))) for r in allfit + list(HELD)})
    keys = {}
    for r in range(1, 31):
        for Pp in range(3):
            for Q in range(3):
                lst = [(i, 0) for i in range(n - r) if np.any((axes[:, i] == Pp) & (axes[:, i + r] == Q))]
                if lst:
                    keys[(r, Pp, Q)] = lst
    exact = M.correlators(truth, keys)
    corr = {f"{r},{Pp},{Q}": [(i, float(v), int(np.sum((axes[:, i] == Pp) & (axes[:, i + r] == Q))) * half)
                              for i, v in exact[(r, Pp, Q)]] for (r, Pp, Q) in keys}
    G.write_json(d / "correlators-test.json", corr)
    G.save_mps(d / "ideal-ground-state.npz", psi)
    G.save_mps(d / "truth.npz", truth)
    for seed in (0, 1):
        start, _ = initialize_from_counts(win3.astype(float), bond=16, seed=seed, retained_rank=4, max_sweeps=4)
        G.save_mps(d / f"start-s{seed}.npz", pad_bond(start, 16, seed))
    G.write_json(d / "info.json", {
        "title": f"SIMULATED CONTROL with the 51-ion measurement design: true state = ideal XXZ ground state (bond 16) "
                 f"with depolarizing noise p = {p:g} on every ion; correlator columns 'data' = EXACT correlators of the "
                 f"true state (not sampled)", "qubits": n, "noise_p": p, "sim_seed": a.sim_seed,
        "purity_truth": M.purity(truth), "ideal": info, "sparse": SPARSE, "dense": DENSE, "held_out": HELD})


def load_pairs(z, dists, n):
    pairs, counts = [], []
    for r in dists:
        pairs += pairs_at(n, [r])
        counts.append(z[f"pairs_r{r}"])
    return pairs, (np.concatenate(counts) if counts else np.zeros((0, 9, 4)))


def run_one(a, out, name):
    import longrange_fit as LR
    import mixed_fit as M

    arm = {x[0]: x for x in ARMS}[name]
    _, dists, kappa, seed, base = arm
    folder = out / "runs" / name
    if (folder / "info.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(out / "data" / "train.npz") as z:
        win3 = z["win3"].astype(float)
        n = win3.shape[0] + 2
        pairs, pc = load_pairs(z, dists, n)
    if base:
        start = [np.asarray(t) for t in G.load_mps(out / "runs" / base / "chain.npz").tensors]
    else:
        start = M.to_mixed([np.asarray(t) for t in G.load_mps(out / "data" / f"start-s{seed}.npz").tensors],
                           kappa, seed)
    log = lambda s: print(f"[{name}] {s}", flush=True)  # noqa: E731
    chain, info = LR.fit_central(start, win3, pairs, pc, pair_weight=1.0, maxiter=a.iters, log=log)
    G.save_mps(folder / "chain.npz", chain)
    G.write_json(folder / "info.json", {**info, "arm": name, "distances": list(dists), "kappa": kappa,
                                        "seed": seed, "start_from": base or f"data-built start s{seed}"})


def score(out):
    import longrange_fit as LR
    import mixed_fit as M

    with np.load(out / "data" / "test.npz") as z:
        test = {k: z[k] for k in z.files}
    n = test["win3"].shape[0] + 2
    corr = {tuple(int(x) for x in k.split(",")): v
            for k, v in json.loads((out / "data" / "correlators-test.json").read_text()).items()}
    sim = (out / "data" / "truth.npz").exists()
    truth = [np.asarray(t) for t in G.load_mps(out / "data" / "truth.npz").tensors] if sim else None
    models = {"TRUE noisy state": truth} if sim else {}
    models["ideal XXZ ground state"] = [np.asarray(t) for t in G.load_mps(out / "data" / "ideal-ground-state.npz").tensors]
    for name, *_ in ARMS:
        f = out / "runs" / name / "chain.npz"
        if f.exists():
            models[name] = [np.asarray(t) for t in G.load_mps(f).tensors]
    groups = {"r <= 2 (inside windows)": lambda r: r <= 2,
              "fitted by sparse arms": lambda r: r in SPARSE,
              "fitted by dense arms only": lambda r: r in DENSE and r not in SPARSE,
              "HELD OUT (never fitted)": lambda r: r in HELD,
              "other r <= 30, not multiple of 5": lambda r: r > 2 and r % 5 and r not in DENSE and r not in HELD,
              "multiples of 5 (artefact-prone)": lambda r: r % 5 == 0}
    keys = {k: [(i, 0) for i, _, _ in v] for k, v in corr.items()}
    floor = {g: float(np.sqrt(np.mean([(1 - c * c) / sh for (r, P, Q), v in corr.items() if sel(r)
                                        for _, c, sh in v]))) for g, sel in groups.items()}
    rows, per_r = [], {}
    for name, T in models.items():
        mc = M.correlators(T, keys)
        r_err = {}
        for (r, P, Q), v in corr.items():
            mv = dict(mc[(r, P, Q)])
            r_err.setdefault(r, []).extend((c - mv[i]) for i, c, _ in v)
        rms = {g: float(np.sqrt(np.mean([e * e for r, es in r_err.items() if sel(r) for e in es])))
               for g, sel in groups.items()}
        per_r[name] = {r: float(np.mean([dict(mc[(r, P, P)])[i] for P in range(3) for i, _, _ in corr[(r, P, P)]]))
                       for r in range(1, 31)}
        pl = {}
        for label, dists in (("sparse", SPARSE), ("dense-only", tuple(r for r in DENSE if r not in SPARSE)),
                             ("held-out", HELD)):
            pairs, pc = load_pairs(test, dists, n)
            pl[label] = LR.nll_pairs(T, pairs, pc)
        extra = {}
        if sim:
            pt, pf = M.purity(truth), M.purity(T)
            extra = {"f_truth": M.overlap(T, truth) / np.sqrt(pt * pf), "purity": pf, "purity_truth": pt}
        rows.append({"model": name, "win3": M.nll(T, test["win3"]), "win5": M.nll(T, test["win5"]), **extra,
                     **{f"pairs_{k}": v for k, v in pl.items()}, **{f"rms {g}": v for g, v in rms.items()}})
        print(f"scored {name}", flush=True)
    data_r = {r: float(np.mean([c for P in range(3) for _, c, _ in corr[(r, P, P)]])) for r in range(1, 31)}
    G.write_json(out / "scores.json", {"rows": rows, "per_distance_model": per_r, "per_distance_data": data_r,
                                       "noise_floor": floor})
    ref = rows[0]
    title = json.loads((out / "data" / "info.json").read_text()).get("title") or (
        "REAL HARDWARE DATA, Joshi et al. 2023, GS_Delta_1, 51 ions: LONG-RANGE SCOUTS. MEASURED")
    lines = [f"{title}; all scores on "
             "the test half (odd shot columns), never used for fitting. Mixed MPS bond 16, partner size k; every fit "
             "uses all 3-ion windows; pair arms add ion pairs at the listed distances (multiples of 5 never used). "
             f"Sparse = {SPARSE}; dense = {DENSE}; held out = {HELD}.", "",
             f"## Held-out loss per shot (lower = better), relative to the {ref['model']}", "",
             "| model | 3-ion windows | 5-ion windows | pairs at sparse distances | pairs at dense-only distances | "
             "pairs at HELD-OUT distances |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['win3'] - ref['win3']:+.5f} | {r['win5'] - ref['win5']:+.5f} | "
                     f"{r['pairs_sparse'] - ref['pairs_sparse']:+.5f} | {r['pairs_dense-only'] - ref['pairs_dense-only']:+.5f} | "
                     f"{r['pairs_held-out'] - ref['pairs_held-out']:+.5f} |")
    if sim:
        lines += ["", "## Against the known true state (simulation only)", "",
                  "| model | f = tr(rho rho_true) / sqrt(tr rho^2 tr rho_true^2) | purity (truth " +
                  f"{rows[0]['purity_truth']:.3e}) |", "|---|---|---|"]
        lines += [f"| {r['model']} | {r['f_truth']:.4f} | {r['purity']:.3e} |" for r in rows]
    lines += ["", "## RMS error of connected correlators (within-setting data, every ion pair and Pauli pair)", "",
              "| model | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups),
              "| shot-noise floor | " + " | ".join(f"{floor[g]:.4f}" for g in groups) + " |"]
    for r in rows:
        lines.append(f"| {r['model']} | " + " | ".join(f"{r['rms ' + g]:.4f}" for g in groups) + " |")
    lines += ["", "## Mean connected <PP> (P = X, Y, Z) by distance: data (within-setting) vs models", "",
              "| r | role | data | " + " | ".join(per_r) + " |", "|---|---|---|" + "---|" * len(per_r)]
    for rr in range(1, 31):
        role = ("window" if rr <= 2 else "sparse" if rr in SPARSE else "dense" if rr in DENSE else
                "HELD OUT" if rr in HELD else "x5 (unused)" if rr % 5 == 0 else "-")
        lines.append(f"| {rr} | {role} | {data_r[rr]:+.4f} | " + " | ".join(f"{per_r[m][rr]:+.4f}" for m in per_r) + " |")
    infos = []
    for name, *_ in ARMS:
        f = out / "runs" / name / "info.json"
        if f.exists():
            i = json.loads(f.read_text())
            infos.append(f"- {name}: {i['nit']} iterations, {i['seconds']:.0f} s, start {i['start_from']}, "
                         f"cap reached {i['cap_reached']}")
    lines += ["", "Fits:", *infos]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_fit", "score"))
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--zip")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--arm")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sim-noise", type=float, help="SIMULATED control: depolarizing noise p on the ideal ground state")
    ap.add_argument("--sim-seed", type=int, default=0)
    a = ap.parse_args()
    G.use_hans(a.hans)
    out = (a.out or (Path("experiments") / "runs" / "hardware" / (
        f"joshi-longrange-SIM-p{a.sim_noise:g}" if a.sim_noise is not None else "joshi-longrange-GS_Delta_1"))).resolve()
    if a.action == "_fit":
        return run_one(a, out, a.arm)
    if a.action == "score":
        return score(out)
    t0 = time.monotonic()
    (prepare_sim if a.sim_noise is not None else prepare)(a, out)
    print(f"data ready ({time.monotonic() - t0:.0f} s)", flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "VECLIB_MAXIMUM_THREADS": "4"}
    waiting, active, done = [x[0] for x in ARMS], [], set()
    for name in list(waiting):
        if (out / "runs" / name / "info.json").exists():
            done.add(name)
            waiting.remove(name)
    (out / "logs").mkdir(exist_ok=True)
    while waiting or active:
        ready = [w for w in waiting if ({x[0]: x for x in ARMS}[w][4] or "") in done | {""}]
        while ready and len(active) < a.jobs:
            name = ready.pop(0)
            waiting.remove(name)
            cmd = [sys.executable, str(Path(__file__).resolve()), "_fit", "--arm", name, "--hans", str(a.hans),
                   "--iters", str(a.iters), "--out", str(out)]
            logf = open(out / "logs" / f"{name}.log", "w")
            active.append((name, subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env),
                           time.monotonic()))
            print(f"[{time.strftime('%H:%M')}] start {name}", flush=True)
        still = []
        for name, proc, ts in active:
            if proc.poll() is None:
                still.append((name, proc, ts))
            elif proc.returncode == 0:
                done.add(name)
                print(f"[{time.strftime('%H:%M')}] done {name} ({(time.monotonic() - ts) / 60:.0f} min)", flush=True)
            else:
                print(f"[{time.strftime('%H:%M')}] FAILED {name}; see logs/{name}.log", flush=True)
                waiting = [w for w in waiting if {x[0]: x for x in ARMS}[w][4] != name]
        active = still
        ready = [w for w in waiting if ({x[0]: x for x in ARMS}[w][4] or "") in done | {""}]
        if not ready and not active and waiting:      # only arms whose start fit failed are left
            break
        time.sleep(10)
    score(out)
    print(f"total {(time.monotonic() - t0) / 60:.0f} min; results in {out}", flush=True)


if __name__ == "__main__":
    main()

"""51-ion real data (Joshi et al. 2023) with the mixed-state swarm fitter (mixed_fit.py).

Every site carries the ion and a hidden partner of size kappa; kappa = 1 is exactly the pure-state code used so
far. Same data, same split and the same honest selection as joshi_sweep.py:
  training half    fits;
  validation quarter  only to choose kappa (the smallest kappa whose 5-site validation loss is within 2 standard
                   errors, paired over measurement settings, of the best kappa's; rule fixed before fitting);
  final quarter    every reported number.
Window size L and bond default to the configuration chosen by joshi_sweep.py (read from its results.json), else
L = 3, bond 16. Stage 1: central fits for every kappa (two seeds). Stage 2: the relay (width 12, early stop) for
the chosen kappa (two seeds).
Reported per model (final quarter): held-out loss on 2- to 5-site windows, correlator RMS error, <ideal|rho|ideal>
(the probability that the device state is the ideal ground state, if the model is right) and its per-ion root,
whole-chain purity and its per-ion root, mean 2- and 3-site purity (compare with the data's own estimate), and
agreement between seeds / between relay and central as tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2).

Usage (repo root, after joshi_sweep.py has finished):
  python benchmark/guo_yang/joshi_mixed.py --hans . --state GS_Delta_1 --jobs 3
Output: experiments/runs/hardware/joshi-mixed-<state>/summary.md. Finished fits are reused.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402
import hardware_joshi as HJ  # noqa: E402
import joshi_sweep as JS  # noqa: E402


def name(L, bond, kappa, arm, seed):
    return f"L{L}-b{bond}-kappa{kappa}-{arm}-s{seed}"


def save(path, tensors):
    np.savez_compressed(path, **{f"site_{i}": np.asarray(t) for i, t in enumerate(tensors)})


def load(path):
    with np.load(path) as d:
        return [d[f"site_{i}"].copy() for i in range(len(d.files))]


def run_fit(a):
    import mixed_fit as M

    from quantum_swarms.constructive_init import initialize_from_counts

    folder = a.out / "runs" / name(a.L, a.bond, a.kappa, a.arm, a.seed)
    if (folder / "fixed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(a.out / "data" / "train.npz") as d:
        counts = d[f"train_L{a.L}"].astype(float)
    start, _ = initialize_from_counts(counts, bond=a.bond, seed=a.seed, retained_rank=4 if a.L >= 3 else None,
                                      max_sweeps=4)
    T0 = M.to_mixed(JS.pad_bond(start, a.bond, a.seed), a.kappa, seed=a.seed)
    t0 = time.monotonic()
    if a.arm == "central":
        chain, info = M.fit_global_mixed(T0, counts, maxiter=a.central_iters)
    elif a.arm.startswith("relay"):
        chain, info = M.relay_mixed(T0, counts, width=a.width, overlap=a.overlap, passes=a.passes, iters=a.iters,
                                    tol=a.tol)
    else:
        raise SystemExit(f"Unknown arm {a.arm}")
    save(folder / "candidate.npz", chain)
    G.write_json(folder / "fixed.json", {"L": a.L, "bond": a.bond, "kappa": a.kappa, "arm": a.arm, "seed": a.seed,
                                         "width": a.width, "seconds": time.monotonic() - t0, **info,
                                         "sha256": G.sha(folder / "candidate.npz"), "test_data_accessed": False})


def frozen(folder):
    fixed = json.loads((folder / "fixed.json").read_text())
    if G.sha(folder / "candidate.npz") != fixed["sha256"]:
        raise ValueError(f"Frozen candidate changed: {folder}")
    return load(folder / "candidate.npz"), fixed


def per_setting_loss(T, axes, bits, k):
    """Validation loss of a model summed per measurement setting (row of axes), over its shots and all k-site
    windows. Settings are independent experiments, so their spread gives an honest standard error."""
    import mixed_fit as M

    probs = np.log(np.clip(M.tables(T, k), 1e-12, None))
    w3, w2 = 3 ** np.arange(k)[::-1], 2 ** np.arange(k)[::-1]
    out = np.zeros(axes.shape[0])
    for w in range(axes.shape[1] - k + 1):
        sett = (axes[:, w:w + k] * w3).sum(1)
        res = (bits[:, :, w:w + k] * w2).sum(2)
        out -= probs[w][sett[:, None], res].sum(1)
    return out


def choose_kappa(a, kappas, seeds, k):
    """Rule fixed before fitting: find the kappa with the lowest validation loss; choose the SMALLEST kappa whose
    loss is not worse than that by more than 2 standard errors (paired over measurement settings)."""
    with np.load(a.out / "data" / "test.npz") as d:
        axes, bits = d["axes"], d["bits"][:, 0::2]           # validation quarter = even test shots
    per = {}
    for kap in kappas:
        runs = [a.out / "runs" / name(a.L, a.bond, kap, "central", s) for s in seeds]
        runs = [r for r in runs if (r / "fixed.json").exists()]
        if runs:
            per[kap] = np.mean([per_setting_loss(frozen(r)[0], axes, bits, k) for r in runs], axis=0)
    if not per:
        return None, {}
    shots = bits.shape[1] * (axes.shape[1] - k + 1) * axes.shape[0]
    best = min(per, key=lambda x: per[x].sum())
    detail = {}
    for kap in per:
        d = per[kap] - per[best]
        se = float(d.std(ddof=1) * np.sqrt(len(d))) if kap != best else 0.0
        detail[kap] = {"loss_per_shot": float(per[kap].sum() / shots), "minus_best_per_shot": float(d.sum() / shots),
                       "standard_error_per_shot": se / shots}
    chosen = min(kap for kap in per if detail[kap]["minus_best_per_shot"] <= 2 * detail[kap]["standard_error_per_shot"])
    return chosen, detail


def data_local_purity(a, k):
    from quantum_swarms.constructive_init import reconstruct_local_rdms

    with np.load(a.out / "data" / "train.npz") as tr, np.load(a.out / "data" / "test.npz") as te:
        ra, _ = reconstruct_local_rdms(tr[f"train_L{k}"].astype(float))
        rb, _ = reconstruct_local_rdms(te[f"test_L{k}"].astype(float))
    return float(np.mean(np.real(np.einsum("wij,wji->w", ra, rb))))


def score(a, chosen_kappa, valid):
    import mixed_fit as M

    d = a.out / "data"
    sp = np.load(d / "split.npz")
    tr = np.load(d / "train.npz")
    ideal = [np.asarray(t) for t in G.load_mps(d / "ideal-ground-state.npz").tensors]
    n = len(ideal)
    pairs = HJ.data_correlators(sp["axes"], sp["final_bits"], a.rmax)
    data_c = {key: np.array([v for _, v in vals]) for key, vals in pairs.items()}
    models = {"ideal XXZ ground state": (ideal, {"kappa": 1, "arm": "-"})}
    for f in sorted((a.out / "runs").glob("*/fixed.json")):
        models[f.parent.name] = frozen(f.parent)
    rows = {}
    for nm, (T, fx) in models.items():
        t0 = time.monotonic()
        r = {"model": nm, "kappa": fx.get("kappa"), "arm": fx.get("arm"), "seed": fx.get("seed"),
             "fit_seconds": fx.get("seconds"), "nit": fx.get("nit"), "passes_done": fx.get("passes_done"),
             "cap_reached": fx.get("cap_reached")}
        for k in (2, 3, 4, 5):
            p = M.tables(T, k)
            r[f"valid_k{k}"] = HJ.nll(p, sp[f"valid_L{k}"].astype(float))
            r[f"final_k{k}"] = HJ.nll(p, sp[f"final_L{k}"].astype(float))
            if k == a.L:
                r["train"] = HJ.nll(p, tr[f"train_L{k}"].astype(float))
        mc = M.correlators(T, pairs)
        diffs = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs])
        far = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs if key[0] >= 5])
        r["corr_rms_all"], r["corr_rms_far"] = float(np.sqrt(np.mean(diffs**2))), float(np.sqrt(np.mean(far**2)))
        f = M.fidelity_with_pure(T, ideal)
        r["ideal_fidelity"], r["ideal_fidelity_per_ion"] = f, float(max(f, 1e-300) ** (1 / n))
        pu = M.purity(T)
        r["purity"], r["purity_per_ion"] = pu, float(max(pu, 1e-300) ** (1 / n))
        for k in (2, 3):
            rho = M.window_rdms(T, k)
            r[f"local_purity_k{k}"] = float(np.mean(np.real(np.einsum("wij,wji->w", rho, rho))))
        r["score_seconds"] = time.monotonic() - t0
        rows[nm] = r
        print(f"  scored {nm} ({r['score_seconds']:.0f} s)", flush=True)
    agree = {}

    def norm_overlap(x, y):
        o = M.overlap(models[x][0], models[y][0])
        return o / np.sqrt(rows[x]["purity"] * rows[y]["purity"])

    for nm in rows:
        if nm.endswith("-s0") and nm.replace("-s0", "-s1") in rows:
            agree[nm[:-3] + ": seed 0 vs 1"] = norm_overlap(nm, nm.replace("-s0", "-s1"))
    if chosen_kappa:
        c0, r0 = name(a.L, a.bond, chosen_kappa, "central", 0), name(a.L, a.bond, chosen_kappa, f"relay{a.width}", 0)
        if c0 in rows and r0 in rows:
            agree[f"{c0} vs {r0}"] = norm_overlap(c0, r0)
    data_pur = {k: data_local_purity(a, k) for k in (2, 3)}
    return rows, agree, data_pur


def write(a, rows, agree, data_pur, chosen, valid):
    cols = [("model", "{}"), ("train", "{:.5f}"), ("valid_k5", "{:.5f}"), ("final_k3", "{:.5f}"), ("final_k4", "{:.5f}"),
            ("final_k5", "{:.5f}"), ("corr_rms_all", "{:.4f}"), ("corr_rms_far", "{:.4f}"), ("ideal_fidelity", "{:.3e}"),
            ("ideal_fidelity_per_ion", "{:.4f}"), ("purity", "{:.3e}"), ("purity_per_ion", "{:.4f}"),
            ("local_purity_k2", "{:.3f}"), ("local_purity_k3", "{:.3f}"), ("fit_seconds", "{:.0f}"), ("nit", "{}"),
            ("passes_done", "{}")]
    head = ("| model | train loss | VALID 5-site | final 3-site | final 4-site | final 5-site | correlator RMS (all) | "
            "(distance >= 5) | <ideal|rho|ideal> | per ion | purity tr rho^2 | per ion | 2-site purity | 3-site purity "
            "| fit s | iterations | relay passes |")

    def fmt(r):
        out = []
        for c, f in cols:
            v = r.get(c)
            out.append("-" if v is None else (f.format(v) if isinstance(v, (int, float)) else str(v)))
        return "| " + " | ".join(out) + " |"

    order = sorted(rows.values(), key=lambda r: (r["kappa"] or 0, str(r["arm"]), r["seed"] or 0))
    lines = [f"REAL HARDWARE DATA, Joshi et al. 2023, state {a.state}, 51 ions: MIXED-STATE swarm fits (partner size "
             f"kappa; kappa = 1 is the pure-state model). L = {a.L}, bond {a.bond}. MEASURED; every number on the final "
             "quarter of the test shots.", "",
             "Selection rule, fixed before fitting: smallest kappa whose validation loss (5-site windows) is within 2 standard "
             "errors (paired over measurement settings) of the best kappa's. Validation loss per shot (minus best, "
             "standard error): " + ", ".join(f"kappa {k}: {v['loss_per_shot']:.5f} ({v['minus_best_per_shot']:+.1e}, "
                                             f"{v['standard_error_per_shot']:.1e})" for k, v in sorted(valid.items()))
             + f". Chosen kappa: {chosen}.", "",
             head, "|" + "---|" * len(cols)] + [fmt(r) for r in order]
    lines += ["", f"Data's own local purity (unbiased, training x test halves): 2-site {data_pur[2]:.3f}, 3-site "
              f"{data_pur[3]:.3f}.", "", "Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2) (1 = same state):", ""]
    lines += [f"- {k}: {v:.4f}" for k, v in sorted(agree.items())]
    text = "\n".join(lines) + "\n"
    (a.out / "summary.md").write_text(text)
    G.write_json(a.out / "results.json", {"rows": list(rows.values()), "agree": agree, "data_local_purity": data_pur,
                                          "chosen_kappa": chosen, "valid5": valid, "L": a.L, "bond": a.bond})
    print("\n" + text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_run", "score"))
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--zip", type=Path, default=Path("experiments") / "data" / "joshi2023" / "DataUploadBWPaper.zip")
    ap.add_argument("--state", choices=HJ.STATES, default="GS_Delta_1")
    ap.add_argument("--kappas", default="1,2,4")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--central-iters", type=int, default=20000)
    ap.add_argument("--sim-seed", type=int, default=20231)
    ap.add_argument("--rmax", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--L", type=int, default=0, help="window size (default: chosen by joshi_sweep, else 3)")
    ap.add_argument("--bond", type=int, default=0, help="bond (default: chosen by joshi_sweep, else 16)")
    ap.add_argument("--kappa", type=int, default=1)
    ap.add_argument("--arm", default="central")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.out = (a.out or Path("experiments") / "runs" / "hardware" / f"joshi-mixed-{a.state}").resolve()
        if a.action == "_run":
            return run_fit(a)
        if not (a.L and a.bond):
            sweep = Path("experiments") / "runs" / "hardware" / f"joshi-sweep-{a.state}" / "results.json"
            chosen = json.loads(sweep.read_text()).get("chosen") if sweep.exists() else None
            a.L, a.bond = a.L or (chosen[0] if chosen else 3), a.bond or (chosen[1] if chosen else 16)
            print(f"L = {a.L}, bond = {a.bond} ({'from joshi_sweep' if chosen else 'default'})", flush=True)
        t0 = time.monotonic()
        a.out.mkdir(parents=True, exist_ok=True)
        JS.prepare(a)
        kappas, seeds = [int(x) for x in a.kappas.split(",")], [int(x) for x in a.seeds.split(",")]
        common = [sys.executable, str(Path(__file__).resolve()), "_run", "--hans", str(a.hans), "--state", a.state,
                  "--out", str(a.out), "--L", str(a.L), "--bond", str(a.bond), "--overlap", str(a.overlap),
                  "--passes", str(a.passes), "--iters", str(a.iters), "--tol", str(a.tol),
                  "--central-iters", str(a.central_iters), "--width", str(a.width)]

        def cmd(kappa, arm, seed):
            return (name(a.L, a.bond, kappa, arm, seed),
                    [*common, "--kappa", str(kappa), "--arm", arm, "--seed", str(seed)])

        def launch(cmds, label):
            cmds = [c for c in cmds if not (a.out / "runs" / c[0] / "fixed.json").exists()]
            print(f"{label}: {len(cmds)} fits, {a.jobs} at a time", flush=True)
            try:
                G.launch(cmds, a.jobs, 1, a.out / "logs")
            except SystemExit as e:
                print(f"WARNING: {e}", flush=True)

        if a.action == "go":
            launch([cmd(k, "central", s) for k in sorted(kappas, reverse=True) for s in seeds], "Stage 1 (central fits)")
        chosen, valid = choose_kappa(a, kappas, seeds, 5)
        if chosen and a.action == "go":
            print(f"Chosen kappa {chosen}", flush=True)
            launch([cmd(chosen, f"relay{a.width}", s) for s in seeds], "Stage 2 (relay, chosen kappa)")
        print("Scoring (final quarter)", flush=True)
        rows, agree, data_pur = score(a, chosen, valid)
        write(a, rows, agree, data_pur, chosen, valid)
        print(f"total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


if __name__ == "__main__":
    main()

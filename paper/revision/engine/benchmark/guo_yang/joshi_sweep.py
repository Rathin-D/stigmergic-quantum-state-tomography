"""51-ion real data (Joshi et al. 2023): which window size and bond size describe the device best, chosen fairly.

Why: the first run (3-site windows, bond 16) predicted held-out shots well, but different seeds gave nearly
orthogonal 51-qubit states. This sweep asks, on the same data:
  1. Which (window size L, bond size) predicts unseen shots best?  Central fits, L = 2, 3, 4 and bond 4 - 32,
     two seeds each.
  2. Does more context (L = 4) or a different bond make the fits agree with each other (seed 0 vs seed 1)?
  3. Control: the same pipeline on SIMULATED shots drawn from the ideal XXZ ground state with the same 243 settings
     and the same 100 training shots per setting. If these fits also miss the ideal state, the limit is the
     information in the data; if they recover it, the limit on real data is the device (noise, mixed state).
  4. The relay on the chosen (L, bond), with and without early stopping, to measure the time saved.

Honest selection (fixed before any fit): the test half of the shots is split once into a VALIDATION quarter and a
FINAL quarter. The chosen configuration is the real-data central (L, bond) with the lowest mean validation loss on
5-site windows (never fitted by any model). Everything in the summary is reported on the FINAL quarter.
Overlap with the ideal ground state is printed for information and never used to choose.

Usage (repo root; reuses the data folder of hardware_joshi.py if present):
  python benchmark/guo_yang/joshi_sweep.py --hans . --state GS_Delta_1 --jobs 3
Resumes: finished fits (runs/*/fixed.json) are skipped. Output: experiments/runs/hardware/joshi-sweep-<state>/.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402
import hardware_joshi as HJ  # noqa: E402

REAL_GRID = "2:4,2:8,2:16,3:4,3:8,3:16,3:32,4:4,4:8,4:16,4:32"
SIM_GRID = "3:16,3:32,4:16,4:32"


def grid(text):
    return [tuple(int(x) for x in item.split(":")) for item in text.split(",") if item]


def fit_name(source, L, bond, arm, seed):
    return f"{source}-L{L}-b{bond}-{arm}-s{seed}"


# ---------------------------------------------------------------- data (trusted lab step)

def prepare(a):
    d = a.out / "data"
    if not (d / "train.npz").exists():
        old = Path("experiments") / "runs" / "hardware" / f"joshi-{a.state}-L3" / "data"
        if (old / "train.npz").exists():                      # same split as the first run
            d.mkdir(parents=True, exist_ok=True)
            for f in ("train.npz", "test.npz", "ideal-ground-state.npz", "info.json"):
                shutil.copy(old / f, d / f)
        else:
            HJ.prepare(a)
    if not (d / "split.npz").exists():
        with np.load(d / "test.npz") as t:
            axes, bits = t["axes"], t["bits"]
        val, fin = bits[:, 0::2], bits[:, 1::2]                # fixed split of the test half
        tabs = {f"{tag}_L{k}": HJ.window_counts(axes, b, k) for tag, b in (("valid", val), ("final", fin))
                for k in (2, 3, 4, 5)}
        np.savez_compressed(d / "split.npz", **tabs, axes=axes, final_bits=fin)
    if not (d / "sim_train.npz").exists():
        from quantum_swarms.parallel_readout import FullRegisterLab

        with np.load(d / "test.npz") as t:
            axes = t["axes"]
        shots = json.loads((d / "info.json").read_text())["train_shots"]
        ideal = G.load_mps(d / "ideal-ground-state.npz")
        lab = FullRegisterLab(ideal, axes.shape[0] * shots, a.sim_seed)
        bits = np.stack([np.asarray(lab.measure("".join("XYZ"[x] for x in row), shots)["bits"], dtype=np.int8)
                         for row in axes])                     # (settings, shots, N), 0 = eigenvalue +1
        np.savez_compressed(d / "sim_train.npz", **{f"train_L{k}": HJ.window_counts(axes, bits, k) for k in (2, 3, 4)})
        pairs = HJ.data_correlators(axes, bits, 1)
        model = HJ.model_correlators(ideal.tensors, pairs)
        print("Simulated-shot check, nearest-neighbour connected <PP> (shots vs ideal state):",
              {P: (round(float(np.mean([v for _, v in pairs[(1, q, q)]])), 3),
                   round(float(np.mean([v for _, v in model[(1, q, q)]])), 3)) for q, P in enumerate("XYZ")},
              flush=True)


# ---------------------------------------------------------------- one fit (training data only)

def pad_bond(start, bond, seed, eps=1e-3):
    """The data-built start never exceeds bond 16. To let a larger bond be used, grow every bond to
    min(bond, 2^distance to the nearer end) with small random entries (the state changes by about eps).
    Starts that already have the requested bond are returned unchanged."""
    T = [np.asarray(t, dtype=complex) for t in start]
    n = len(T)
    want = [1] + [min(bond, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
    if all(T[i].shape[0] >= want[i] for i in range(n)):
        return T
    rng = np.random.default_rng([seed, bond, 991])
    out = []
    for i, t in enumerate(T):
        left_dim, s, r = t.shape
        L, R = max(left_dim, want[i]), max(r, want[i + 1])
        x = eps * np.max(np.abs(t)) * (rng.normal(size=(L, s, R)) + 1j * rng.normal(size=(L, s, R)))
        x[:left_dim, :, :r] = t
        out.append(x)
    return out


def run_fit(a):
    import comm_test as C

    from quantum_swarms.constructive_init import initialize_from_counts
    from quantum_swarms.window_fit import fit_global

    folder = a.out / "runs" / fit_name(a.source, a.L, a.bond, a.arm, a.seed)
    if (folder / "fixed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    src = "train.npz" if a.source == "real" else "sim_train.npz"
    with np.load(a.out / "data" / src) as d:
        counts = d[f"train_L{a.L}"].astype(float)
    start, _ = initialize_from_counts(counts, bond=a.bond, seed=a.seed,
                                      retained_rank=4 if a.L >= 3 else None, max_sweeps=4)
    start = pad_bond(start, a.bond, a.seed)
    t0 = time.monotonic()
    if a.arm == "central":
        chain, info = fit_global([np.array(t, copy=True) for t in start], counts,
                                 maxiter=a.central_iters, maxfun=int(1.2 * a.central_iters))
        chain, meta = list(chain), {"nit": info.get("nit"), "cap_reached": info.get("iteration_cap_reached")}
    elif a.arm.startswith("relay"):
        tol = None if a.arm.endswith("full") else a.tol
        args = argparse.Namespace(width=a.width, overlap=a.overlap, passes=a.passes, iters=a.iters,
                                  gauge="original", tol=tol)
        chain, meta = C.metered_relay(start, counts, a.bond, 64, args)
        meta = {k: v for k, v in meta.items() if k != "cut_errors"}
    else:
        raise SystemExit(f"Unknown arm {a.arm}")
    G.save_mps(folder / "candidate.npz", chain)
    G.write_json(folder / "fixed.json", {"source": a.source, "L": a.L, "bond": a.bond, "arm": a.arm,
                                         "width": a.width, "seed": a.seed, "seconds": time.monotonic() - t0,
                                         **meta, "sha256": G.sha(folder / "candidate.npz"),
                                         "test_data_accessed": False})


# ---------------------------------------------------------------- scoring (only after fits are frozen)

def load_frozen(folder):
    fixed = json.loads((folder / "fixed.json").read_text())
    if G.sha(folder / "candidate.npz") != fixed["sha256"]:
        raise ValueError(f"Frozen candidate changed: {folder}")
    return G.load_mps(folder / "candidate.npz"), fixed


def tables(m, k):
    p = G.exact_tables(m, k)[0]
    return p / p.sum(2, keepdims=True)


def mid_entropy(m):
    T = [np.asarray(t, dtype=complex) for t in m.tensors]
    n = len(T)
    for i in range(n // 2):                                   # left-canonical up to the middle cut
        left_dim, s, r = T[i].shape
        q, R = np.linalg.qr(T[i].reshape(left_dim * s, r))
        T[i], T[i + 1] = q.reshape(left_dim, s, -1), np.tensordot(R, T[i + 1], (1, 0))
    for i in range(n - 1, n // 2, -1):                         # right-canonical down to the middle cut
        left_dim, s, r = T[i].shape
        q, R = np.linalg.qr(T[i].reshape(left_dim, s * r).T)
        T[i], T[i - 1] = q.T.reshape(-1, s, r), np.tensordot(T[i - 1], R.T, (2, 0))
    sv = np.linalg.svd(T[n // 2].reshape(T[n // 2].shape[0], -1), compute_uv=False)
    p = sv**2 / (sv**2).sum()
    p = p[p > 1e-14]
    return float(-(p * np.log(p)).sum())


def score_valid(a, names):
    """Validation loss on 5-site windows (selection only)."""
    with np.load(a.out / "data" / "split.npz") as d:
        val5 = d["valid_L5"].astype(float)
    out = {}
    for nm in names:
        m, _ = load_frozen(a.out / "runs" / nm)
        out[nm] = HJ.nll(tables(m, 5), val5)
    return out


def score_all(a, chosen):
    d = a.out / "data"
    sp = np.load(d / "split.npz")
    tr, sim = np.load(d / "train.npz"), np.load(d / "sim_train.npz")
    ideal = G.load_mps(d / "ideal-ground-state.npz")
    pairs = HJ.data_correlators(sp["axes"], sp["final_bits"], a.rmax)
    data_c = {key: np.array([v for _, v in vals]) for key, vals in pairs.items()}
    models = {"ideal": (ideal, {"source": "reference", "L": None, "bond": max(t.shape[2] for t in ideal.tensors[:-1])})}
    for f in sorted((a.out / "runs").glob("*/fixed.json")):
        models[f.parent.name] = load_frozen(f.parent)
    rows = {}
    for nm, (m, fx) in models.items():
        t0 = time.monotonic()
        r = {"model": nm, "source": fx["source"], "L": fx["L"], "bond": fx["bond"], "arm": fx.get("arm", "-"),
             "seed": fx.get("seed"), "fit_seconds": fx.get("seconds"), "passes_done": fx.get("passes_done"),
             "nit": fx.get("nit"), "cap_reached": fx.get("cap_reached")}
        probs = {k: tables(m, k) for k in (2, 3, 4, 5)}
        for k in (2, 3, 4, 5):
            r[f"valid_k{k}"] = HJ.nll(probs[k], sp[f"valid_L{k}"].astype(float))
            r[f"final_k{k}"] = HJ.nll(probs[k], sp[f"final_L{k}"].astype(float))
        for k in (2, 3, 4):
            r[f"train_real_k{k}"] = HJ.nll(probs[k], tr[f"train_L{k}"].astype(float))
            r[f"train_sim_k{k}"] = HJ.nll(probs[k], sim[f"train_L{k}"].astype(float))
        mc = HJ.model_correlators(m.tensors, pairs)
        diffs = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs])
        far = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs if key[0] >= 5])
        r["corr_rms_all"], r["corr_rms_far"] = float(np.sqrt(np.mean(diffs**2))), float(np.sqrt(np.mean(far**2)))
        f = ideal.fidelity(m)
        r["overlap_ideal"], r["per_site_overlap_ideal"] = f, float(max(f, 1e-300) ** (1 / ideal.n))
        r["mid_entropy"] = mid_entropy(m)
        r["score_seconds"] = time.monotonic() - t0
        rows[nm] = r
        print(f"  scored {nm} ({r['score_seconds']:.0f} s)", flush=True)
    agree = {}
    for nm in rows:
        if nm.endswith("-s0") and nm.replace("-s0", "-s1") in rows:
            f = models[nm][0].fidelity(models[nm.replace("-s0", "-s1")][0])
            agree[nm[:-3]] = {"overlap": f, "per_site": float(max(f, 1e-300) ** (1 / ideal.n))}
    if chosen:
        base = fit_name("real", chosen[0], chosen[1], "central", 0)
        for nm in rows:
            if nm.startswith(f"real-L{chosen[0]}-b{chosen[1]}-relay") and nm.endswith("-s0") and base in models:
                f = models[base][0].fidelity(models[nm][0])
                agree[f"{base} vs {nm}"] = {"overlap": f, "per_site": float(max(f, 1e-300) ** (1 / ideal.n))}
    noise = float(np.sqrt(np.mean(np.concatenate([
        (np.array([v for _, v in q1]) - np.array([v for _, v in q2])) ** 2
        for q1, q2 in zip(HJ.data_correlators(sp["axes"], sp["final_bits"][:, 0::2], a.rmax).values(),
                          HJ.data_correlators(sp["axes"], sp["final_bits"][:, 1::2], a.rmax).values(), strict=True)]))) / 2)   # SE of one final-quarter value = RMS(half - half) / 2
    return rows, agree, noise


def write_summary(a, rows, agree, noise, chosen, valid5):
    def line(r, cols):
        out = []
        for c, fmt in cols:
            v = r.get(c)
            out.append("-" if v is None else (fmt.format(v) if isinstance(v, (int, float)) else str(v)))
        return "| " + " | ".join(out) + " |"

    real_cols = [("model", "{}"), ("train_real_k3", "{:.5f}"), ("valid_k5", "{:.5f}"), ("final_k3", "{:.5f}"),
                 ("final_k4", "{:.5f}"), ("final_k5", "{:.5f}"), ("corr_rms_all", "{:.4f}"), ("corr_rms_far", "{:.4f}"),
                 ("overlap_ideal", "{:.4f}"), ("per_site_overlap_ideal", "{:.5f}"), ("mid_entropy", "{:.3f}"),
                 ("fit_seconds", "{:.0f}"), ("nit", "{}"), ("passes_done", "{}")]
    head = ("| model | train loss (3-site) | VALID loss 5-site | final 3-site | final 4-site | final 5-site | "
            "correlator RMS (all) | (distance >= 5) | overlap with ideal | per site | middle-cut entropy | fit s | "
            "iterations | relay passes |")
    sep = "|" + "---|" * len(real_cols)
    real = [r for r in rows.values() if r["source"] in ("real", "reference")]
    sims = [r for r in rows.values() if r["source"] in ("sim", "reference")]
    real.sort(key=lambda r: (r["L"] or 0, r["bond"], r["arm"], r["seed"] or 0))
    sims.sort(key=lambda r: (r["L"] or 0, r["bond"], r["seed"] or 0))
    sim_cols = [("model", "{}"), ("train_sim_k3", "{:.5f}"), ("train_sim_k4", "{:.5f}"), ("overlap_ideal", "{:.4f}"),
                ("per_site_overlap_ideal", "{:.5f}"), ("mid_entropy", "{:.3f}"), ("fit_seconds", "{:.0f}"), ("nit", "{}")]
    lines = [f"REAL HARDWARE DATA, Joshi et al. 2023, state {a.state}, 51 ions: parameter sweep. MEASURED (fits on the "
             "training half; test half split into a validation quarter, used only to choose, and a final quarter, "
             "used for every number below). Pure-state MPS models of a mixed device state.", "",
             "Selection rule, fixed before fitting: real-data central (L, bond) with the lowest mean VALIDATION loss on "
             "5-site windows. Overlap with the ideal state is never used to choose.",
             f"Chosen: L = {chosen[0]}, bond = {chosen[1]}." if chosen else "Chosen: none (stage 1 incomplete).", "",
             "Mean validation 5-site loss per (L, bond): " + ", ".join(f"L{k[0]} b{k[1]} {v:.5f}" for k, v in sorted(valid5.items())),
             "", "## Real data", "", head, sep] + [line(r, real_cols) for r in real]
    lines += ["", f"Correlator noise floor (final quarter, about): {noise:.4f}. 'ideal' = ideal XXZ ground state (DMRG).",
              "", "## Do fits agree with each other? (seed 0 vs seed 1, and central vs relay)", "",
              "| pair | overlap | per site |", "|---|---|---|"]
    lines += [f"| {k} | {v['overlap']:.4f} | {v['per_site']:.5f} |" for k, v in sorted(agree.items())]
    lines += ["", "## Control: SIMULATED shots from the ideal state (same 243 settings, same training shots)", "",
              "Here the ideal state IS the truth, so overlap with it is the true reconstruction fidelity.", "",
              "| model | train loss 3-site | train loss 4-site | fidelity with truth | per site | middle-cut entropy | fit s | iterations |",
              "|" + "---|" * len(sim_cols)] + [line(r, sim_cols) for r in sims]
    text = "\n".join(lines) + "\n"
    (a.out / "summary.md").write_text(text)
    G.write_json(a.out / "results.json", {"rows": list(rows.values()), "agree": agree, "noise": noise,
                                          "chosen": chosen, "valid5": {f"L{k[0]}-b{k[1]}": v for k, v in valid5.items()}})
    print("\n" + text, flush=True)


# ---------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_run", "score"))
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--zip", type=Path, default=Path("experiments") / "data" / "joshi2023" / "DataUploadBWPaper.zip")
    ap.add_argument("--state", choices=HJ.STATES, default="GS_Delta_1")
    ap.add_argument("--real-grid", default=REAL_GRID, help="L:bond list for real-data central fits")
    ap.add_argument("--sim-grid", default=SIM_GRID, help="L:bond list for the simulated-shot control")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--relay-width", type=int, default=12)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-6, help="relay early stop: training-loss change per pass")
    ap.add_argument("--central-iters", type=int, default=20000)
    ap.add_argument("--sim-seed", type=int, default=20231)
    ap.add_argument("--rmax", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-relay", action="store_true")
    for x in ("source", "arm"):
        ap.add_argument(f"--{x}")
    for x in ("L", "bond", "width", "seed"):
        ap.add_argument(f"--{x}", type=int, default=0)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.out = (a.out or Path("experiments") / "runs" / "hardware" / f"joshi-sweep-{a.state}").resolve()
        if a.action == "_run":
            return run_fit(a)
        t0 = time.monotonic()
        a.out.mkdir(parents=True, exist_ok=True)
        prepare(a)
        seeds = [int(s) for s in a.seeds.split(",")]
        common = [sys.executable, str(Path(__file__).resolve()), "_run", "--hans", str(a.hans), "--state", a.state,
                  "--out", str(a.out), "--overlap", str(a.overlap), "--passes", str(a.passes), "--iters", str(a.iters),
                  "--tol", str(a.tol), "--central-iters", str(a.central_iters)]

        def cmd(source, L, bond, arm, seed, width=0):
            return (fit_name(source, L, bond, arm, seed),
                    [*common, "--source", source, "--L", str(L), "--bond", str(bond), "--arm", arm, "--seed", str(seed),
                     "--width", str(width)])

        def todo(cmds):
            return [c for c in cmds if not (a.out / "runs" / c[0] / "fixed.json").exists()]

        def launch(cmds, label):
            cmds = todo(cmds)
            print(f"{label}: {len(cmds)} fits, {a.jobs} at a time", flush=True)
            try:
                G.launch(cmds, a.jobs, 1, a.out / "logs")
            except SystemExit as e:
                print(f"WARNING: {e}", flush=True)

        real, sim = grid(a.real_grid), grid(a.sim_grid)
        if a.action == "go":
            stage1 = [cmd("real", L, b, "central", s) for L, b in real for s in seeds]
            stage1 += [cmd("sim", L, b, "central", seeds[0]) for L, b in sim]
            stage1.sort(key=lambda c: -int(c[0].split("-b")[1].split("-")[0]))   # big bonds first
            launch(stage1, "Stage 1 (central fits, real data + simulated control)")
        names = [fit_name("real", L, b, "central", s) for L, b in real for s in seeds
                 if (a.out / "runs" / fit_name("real", L, b, "central", s) / "fixed.json").exists()]
        v = score_valid(a, names)
        valid5 = {}
        for L, b in real:
            vals = [v[fit_name("real", L, b, "central", s)] for s in seeds if fit_name("real", L, b, "central", s) in v]
            if vals:
                valid5[(L, b)] = float(np.mean(vals))
        chosen = min(valid5, key=valid5.get) if valid5 else None
        if chosen and a.action == "go" and not a.no_relay:
            print(f"Chosen by validation loss: L = {chosen[0]}, bond = {chosen[1]}", flush=True)
            stage2 = [cmd("real", *chosen, f"relay{a.relay_width}", s, a.relay_width) for s in seeds]
            stage2 += [cmd("real", *chosen, f"relay{a.relay_width}full", seeds[0], a.relay_width)]
            launch(stage2, "Stage 2 (relay on the chosen configuration; early stop vs full 40 passes)")
        print("Scoring (final quarter)", flush=True)
        rows, agree, noise = score_all(a, chosen)
        write_summary(a, rows, agree, noise, chosen, valid5)
        print(f"total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


if __name__ == "__main__":
    main()

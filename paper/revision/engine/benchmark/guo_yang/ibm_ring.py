"""IBM ibm_fez data (Fischer et al. 2025, 16-80 qubits on a ring) with RING-AWARE swarm fits (ring_fit.py).

Same raw data, ring order and sign conventions as hardware_ibm.py; differences from ibm_mixed.py:
  - the model is a closed ring (bond --bond on every link, including the closing one), pure or mixed (partner
    size kappa), and ALL N windows of the ring are used, so the closing link is determined by the data
    (open-chain fits cannot do this: results/mixed-sim-ibm-20261103; ring fits recover the noise-free ring state
    exactly: ring_sim_test.py);
  - the reference is the exact ring ground state (periodic bond-2 chain of Wolf et al.).
Split: training half / validation quarter (choices only) / final quarter (every reported number). Partner size:
smallest kappa within 2 standard errors (paired over bases) of the best validation loss on (L+1)-site windows.
Central fits for every kappa (two seeds); ring relay for kappa 1 and the chosen kappa (two seeds).
Scores (final quarter): held-out loss (L and L+1 windows, all ring windows) minus the target's; correlator RMS
error; <target|rho|target> and its per-qubit root; energy density (all ring terms) against the device's; mean
5-qubit fidelity with density matrices rebuilt from the measured shots; local agreement between seeds and between
central and relay (mean 5-qubit fidelity between the two models).

Usage (repo root):
  python benchmark/guo_yang/ibm_ring.py --hans . --gs=-0.5,0.9,-0.9 --scan 16,32,48,64,80 --jobs 3
Output: experiments/runs/hardware/ibm-ring-N{N}-g{g}-L{L}/summary.md; over N and g:
experiments/runs/hardware/ibm-ring-scaling-L{L}/scaling.md. Finished fits are reused.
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
import hardware_ibm as HI  # noqa: E402
import hardware_joshi as HJ  # noqa: E402


def wolf_ring(n, g):
    A = np.array([[[0, 0], [1, 1.]], [[1, g], [0, 0.]]])
    return [np.asarray(A.transpose(1, 0, 2), dtype=complex) for _ in range(n)]


def name(L, bond, kappa, arm, seed):
    return f"L{L}-b{bond}-kappa{kappa}-{arm}-s{seed}"


def save(path, T):
    np.savez_compressed(path, **{f"site_{i}": np.asarray(t) for i, t in enumerate(T)})


def load(path):
    with np.load(path) as d:
        return [d[f"site_{i}"].copy() for i in range(len(d.files))]


# ---------------------------------------------------------------- data (trusted lab step)

def prepare(a):
    import ring_fit as R

    d = a.out / "data"
    if (d / "ring.npz").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    f = HI.load_file(a.data_dir / f"N{a.n}.npz", a.n)
    ax0, b0 = HI.decode(f["g0"])
    rule = HI.rule_order(a.n)
    inferred, _ = HI.infer_order(ax0, b0)
    s_rule = HI.chain_score(ax0, b0, rule)
    s_inf = HI.chain_score(ax0, b0, inferred) if inferred else (float("nan"), -1, None)
    use = inferred if inferred and s_inf[0] >= s_rule[0] else rule
    axes, bits = HI.decode(f[f"g{HI.GS.index(a.g)}"])
    axes, bits = axes[:, use], bits[:, :, use]
    train, test = HJ.split(bits)
    valid, final = test[:, 0::2], test[:, 1::2]
    tabs = {f"train_L{a.L}": R.window_counts_ring(axes, train, a.L)}
    for k in (2, 3):
        tabs[f"train_L{k}"] = R.window_counts_ring(axes, train, k)
        tabs[f"test_L{k}"] = R.window_counts_ring(axes, test, k)
    for tag, b in (("valid", valid), ("final", final)):
        for k in (a.L, a.L + 1, 5):
            tabs[f"{tag}_L{k}"] = R.window_counts_ring(axes, b, k)
    np.savez_compressed(d / "ring.npz", **tabs, axes=axes, valid_bits=valid, final_bits=final)
    save(d / "target.npz", wolf_ring(a.n, a.g))
    G.write_json(d / "info.json", {"qubits": a.n, "g": a.g, "order_used": "inferred" if use is inferred else "rule",
                                   "order_score_inferred": s_inf[:2] if inferred else None, "order_score_rule": s_rule[:2],
                                   "bases": int(axes.shape[0]), "shots_per_basis": int(bits.shape[1]),
                                   "source": "Fischer et al. arXiv:2510.25640; Zenodo 10.5281/zenodo.20323161"})


# ---------------------------------------------------------------- one fit (training data only)

def run_fit(a):
    import ring_fit as R
    from joshi_sweep import pad_bond

    from quantum_swarms.constructive_init import initialize_from_counts

    folder = a.out / "runs" / name(a.L, a.bond, a.kappa, a.arm, a.seed)
    if (folder / "fixed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(a.out / "data" / "ring.npz") as z:
        counts = z[f"train_L{a.L}"].astype(float)
    open_start, _ = initialize_from_counts(counts[:a.n - a.L + 1], bond=a.bond, seed=a.seed,
                                           retained_rank=4 if a.L >= 3 else None, max_sweeps=4)
    T0 = R.ring_start(pad_bond(open_start, a.bond, a.seed), a.bond, a.kappa, a.seed)
    t0 = time.monotonic()
    if a.arm == "central":
        chain, info = R.fit_central(T0, counts, maxiter=a.central_iters)
    elif a.arm.startswith("relay"):
        chain, info = R.relay(T0, counts, a.width, a.overlap, a.passes, a.iters, tol=a.tol)
        info = {k: v for k, v in info.items() if k != "train_loss_per_pass"}
    else:
        raise SystemExit(f"Unknown arm {a.arm}")
    save(folder / "candidate.npz", chain)
    G.write_json(folder / "fixed.json", {"L": a.L, "bond": a.bond, "kappa": a.kappa, "arm": a.arm, "seed": a.seed,
                                         "seconds": time.monotonic() - t0, **info,
                                         "sha256": G.sha(folder / "candidate.npz"), "test_data_accessed": False})


def frozen(folder):
    fixed = json.loads((folder / "fixed.json").read_text())
    if G.sha(folder / "candidate.npz") != fixed["sha256"]:
        raise ValueError(f"Frozen candidate changed: {folder}")
    return load(folder / "candidate.npz"), fixed


# ---------------------------------------------------------------- choice of kappa (validation quarter only)

def per_setting_loss(T, axes, bits, k):
    import ring_fit as R

    logp = np.log(np.clip(R.tables(T, k), 1e-12, None))
    n = axes.shape[1]
    w3, w2 = 3 ** np.arange(k)[::-1], 2 ** np.arange(k)[::-1]
    out = np.zeros(axes.shape[0])
    for w in range(n):
        idx = [(w + i) % n for i in range(k)]
        sett = (axes[:, idx] * w3).sum(1)
        res = (bits[:, :, idx] * w2).sum(2)
        out -= logp[w][sett[:, None], res].sum(1)
    return out


def choose_kappa(a, kappas, seeds):
    k = a.L + 1
    with np.load(a.out / "data" / "ring.npz") as z:
        axes, bits = z["axes"], z["valid_bits"]
    per = {}
    for kap in kappas:
        runs = [a.out / "runs" / name(a.L, a.bond, kap, "central", s) for s in seeds]
        runs = [r for r in runs if (r / "fixed.json").exists()]
        if runs:
            per[kap] = np.mean([per_setting_loss(frozen(r)[0], axes, bits, k) for r in runs], axis=0)
    if not per:
        return None, {}
    shots = bits.shape[1] * axes.shape[1] * axes.shape[0]
    best = min(per, key=lambda x: per[x].sum())
    detail = {}
    for kap in per:
        dlt = per[kap] - per[best]
        se = float(dlt.std(ddof=1) * np.sqrt(len(dlt))) if kap != best else 0.0
        detail[kap] = {"loss_per_shot": float(per[kap].sum() / shots), "minus_best_per_shot": float(dlt.sum() / shots),
                       "standard_error_per_shot": se / shots}
    chosen = min(kap for kap in per if detail[kap]["minus_best_per_shot"] <= 2 * detail[kap]["standard_error_per_shot"])
    return chosen, detail


# ---------------------------------------------------------------- scoring (after freezing)

def energy_model(T, g):
    import ring_fit as R

    from quantum_swarms.physics import PAULI

    n = len(T)
    gzz, gx, gzxz = HI.couplings(g)
    X, Z = PAULI["X"], PAULI["Z"]
    return float(np.mean([-gzz * R.expect(T, {i: Z, (i + 1) % n: Z}) - gx * R.expect(T, {i: X})
                          + gzxz * R.expect(T, {i: Z, (i + 1) % n: X, (i + 2) % n: Z}) for i in range(n)]))


def energy_data(axes, bits, g):
    s = 1 - 2 * bits.astype(float)
    n = axes.shape[1]
    gzz, gx, gzxz = HI.couplings(g)

    def term(sites, paulis):
        sel = np.all([axes[:, i] == p for i, p in zip(sites, paulis, strict=True)], axis=0)
        return np.prod(s[sel][:, :, sites], axis=2).mean()

    return float(np.mean([-gzz * term([i, (i + 1) % n], [2, 2]) - gx * term([i], [0])
                          + gzxz * term([i, (i + 1) % n, (i + 2) % n], [2, 0, 2]) for i in range(n)]))


def score(a, chosen, valid):
    import ring_fit as R
    from joshi_local_fidelity import linear_inversion, uhlmann

    z = np.load(a.out / "data" / "ring.npz")
    axes, fin = z["axes"], z["final_bits"]
    ideal = load(a.out / "data" / "target.npz")
    models = {"target (exact ring ground state)": (ideal, {"kappa": 1, "arm": "-"})}
    for f in sorted((a.out / "runs").glob("*/fixed.json")):
        models[f.parent.name] = frozen(f.parent)
    pairs = HJ.data_correlators(axes, fin, a.rmax)
    data_c = {key: np.array([v for _, v in vals]) for key, vals in pairs.items()}
    h1, h2 = HJ.data_correlators(axes, fin[:, 0::2], a.rmax), HJ.data_correlators(axes, fin[:, 1::2], a.rmax)
    noise = float(np.sqrt(np.mean(np.concatenate([(np.array([v for _, v in h1[k]]) - np.array([v for _, v in h2[k]])) ** 2
                                                   for k in h1]))) / 2)
    rho5_data = linear_inversion(z["final_L5"].astype(float))
    e_dev = energy_data(axes, fin, a.g)
    rows, rho5 = {}, {}
    for nm, (T, fx) in models.items():
        t0 = time.monotonic()
        r = {"model": nm, "kappa": fx.get("kappa"), "arm": fx.get("arm"), "seed": fx.get("seed"),
             "fit_seconds": fx.get("seconds"), "nit": fx.get("nit"), "passes_done": fx.get("passes_done")}
        for k in (a.L, a.L + 1):
            p = R.tables(T, k)
            r[f"final_k{k}"] = HJ.nll(p, z[f"final_L{k}"].astype(float))
            r[f"valid_k{k}"] = HJ.nll(p, z[f"valid_L{k}"].astype(float))
        mc = R.correlators(T, pairs)
        diffs = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs])
        r["corr_rms"] = float(np.sqrt(np.mean(diffs**2)))
        F = R.fidelity_with_pure(T, ideal)
        r["target_fidelity"], r["target_fidelity_per_qubit"] = F, float(max(F, 1e-300) ** (1 / a.n))
        r["energy"] = energy_model(T, a.g)
        rho5[nm] = R.window_rdms(T, 5)
        r["local5_fidelity_measured"] = float(np.mean([uhlmann(x, y) for x, y in zip(rho5[nm], rho5_data, strict=True)]))
        r["score_seconds"] = time.monotonic() - t0
        rows[nm] = r
        print(f"  scored {nm} ({r['score_seconds']:.0f} s)", flush=True)
    agree = {}
    for nm in rows:
        if nm.endswith("-s0") and nm.replace("-s0", "-s1") in rows:
            agree[nm[:-3] + ": seed 0 vs 1"] = float(np.mean([uhlmann(x, y) for x, y in zip(rho5[nm], rho5[nm.replace("-s0", "-s1")], strict=True)]))
    for kap in sorted({1, chosen} - {None}):
        c0, r0 = name(a.L, a.bond, kap, "central", 0), name(a.L, a.bond, kap, f"relay{a.width}", 0)
        if c0 in rows and r0 in rows:
            agree[f"{c0} vs {r0}"] = float(np.mean([uhlmann(x, y) for x, y in zip(rho5[c0], rho5[r0], strict=True)]))
    return rows, agree, noise, e_dev


def write_n(a, rows, agree, noise, e_dev, chosen, valid):
    tgt = rows["target (exact ring ground state)"]
    k1, k2 = a.L, a.L + 1
    lines = [f"REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = {a.n}, g = {a.g:g}: RING-AWARE swarm fits "
             f"(closed ring, all {a.n} windows of {a.L} qubits, bond {a.bond}). MEASURED; every number on the final quarter "
             "of the test shots. Held-out excess = model's loss minus the exact ring target's.", "",
             "Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best "
             f"validation loss on {k2}-site windows. Per shot (minus best, standard error): "
             + ", ".join(f"kappa {k}: {v['loss_per_shot']:.5f} ({v['minus_best_per_shot']:+.1e}, {v['standard_error_per_shot']:.1e})"
                         for k, v in sorted(valid.items())) + f". Chosen kappa: {chosen}.",
             f"Device energy density (final quarter, all ring terms): {e_dev:.4f}. Correlator noise floor: {noise:.4f}.", "",
             f"| model | held-out excess {k1}-site | {k2}-site | correlator RMS | <target|rho|target> | per qubit | energy | "
             "5-qubit fidelity with measured | fit s | iterations / passes |", "|" + "---|" * 10]
    for r in sorted(rows.values(), key=lambda r: (r["arm"] != "-", r["kappa"] or 0, str(r["arm"]), r["seed"] or 0)):
        it = r.get("nit") if r.get("nit") is not None else r.get("passes_done")
        sec = "-" if r["fit_seconds"] is None else f"{r['fit_seconds']:.0f}"
        lines.append(f"| {r['model']} | {r[f'final_k{k1}'] - tgt[f'final_k{k1}']:+.2e} | {r[f'final_k{k2}'] - tgt[f'final_k{k2}']:+.2e} | "
                     f"{r['corr_rms']:.4f} | {r['target_fidelity']:.3e} | {r['target_fidelity_per_qubit']:.4f} | {r['energy']:.4f} | "
                     f"{r['local5_fidelity_measured']:.4f} | {sec} | {'-' if it is None else it} |")
    lines += ["", "Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):"]
    lines += [f"- {k}: {v:.4f}" for k, v in sorted(agree.items())]
    text = "\n".join(lines) + "\n"
    (a.out / "summary.md").write_text(text)
    G.write_json(a.out / "results.json", {"rows": list(rows.values()), "agree": agree, "noise": noise, "device_energy": e_dev,
                                          "chosen_kappa": chosen, "valid": valid, "n": a.n, "g": a.g, "L": a.L, "bond": a.bond})
    print("\n" + text, flush=True)


def run_n(a):
    a.out = (Path("experiments") / "runs" / "hardware" / f"ibm-ring-N{a.n}-g{a.g:g}-L{a.L}").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    prepare(a)
    kappas, seeds = [int(x) for x in a.kappas.split(",")], [int(x) for x in a.seeds.split(",")]
    common = [sys.executable, str(Path(__file__).resolve()), "_run", "--hans", str(a.hans), "--data-dir", str(a.data_dir),
              "--n", str(a.n), "--g", str(a.g), "--L", str(a.L), "--bond", str(a.bond), "--width", str(a.width),
              "--overlap", str(a.overlap), "--passes", str(a.passes), "--iters", str(a.iters), "--tol", str(a.tol),
              "--central-iters", str(a.central_iters)]

    def cmd(kappa, arm, seed):
        return (name(a.L, a.bond, kappa, arm, seed), [*common, "--kappa", str(kappa), "--arm", arm, "--seed", str(seed)])

    def launch(cmds, label):
        cmds = [c for c in cmds if not (a.out / "runs" / c[0] / "fixed.json").exists()]
        print(f"N = {a.n}, g = {a.g:g}, {label}: {len(cmds)} fits, {a.jobs} at a time", flush=True)
        try:
            G.launch(cmds, a.jobs, 1, a.out / "logs")
        except SystemExit as e:
            print(f"WARNING: {e}", flush=True)

    launch([cmd(k, "central", s) for k in sorted(kappas, reverse=True) for s in seeds], "central fits")
    chosen, valid = choose_kappa(a, kappas, seeds)
    launch([cmd(k, f"relay{a.width}", s) for k in sorted({1, chosen} - {None}) for s in seeds], "ring relay")
    rows, agree, noise, e_dev = score(a, chosen, valid)
    write_n(a, rows, agree, noise, e_dev, chosen, valid)
    print(f"N = {a.n}, g = {a.g:g}: total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


def scaling(a, ns, gs):
    lines = [f"REAL HARDWARE DATA, IBM ibm_fez, RING-AWARE fits ({a.L}-qubit windows, bond {a.bond}), over N and g. "
             "Final-quarter scores, mean over the two seeds. Per qubit = whole-state value^(1/N).", "",
             "| g | N | chosen kappa | method | held-out excess (L+1) | correlator RMS | <target|rho|target> per qubit | energy (device) | 5-qubit fidelity with measured | local agreement central vs relay | fit s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in gs:
        for n in sorted(ns):
            f = Path("experiments") / "runs" / "hardware" / f"ibm-ring-N{n}-g{g:g}-L{a.L}" / "results.json"
            if not f.exists():
                continue
            Rj = json.loads(f.read_text())
            rows = {r["model"]: r for r in Rj["rows"]}
            tgt = rows["target (exact ring ground state)"]
            k = Rj["chosen_kappa"]
            for kap in sorted({1, k} - {None}):
                for arm in ("central", f"relay{a.width}"):
                    fits = [r for nm, r in rows.items() if nm.startswith(name(a.L, a.bond, kap, arm, 0)[:-3] + "-s")]
                    if not fits:
                        continue
                    ag = [v for nm, v in Rj["agree"].items() if " vs " in nm and ": seed" not in nm and f"kappa{kap}-" in nm]

                    def m(key, fits=fits):
                        return float(np.mean([r[key] for r in fits]))
                    ag_text = f"{ag[0]:.4f}" if ag else "-"
                    lines.append(f"| {g:g} | {n} | {k} | kappa {kap} {arm} | {m(f'final_k{a.L + 1}') - tgt[f'final_k{a.L + 1}']:+.2e} | "
                                 f"{m('corr_rms'):.4f} | {m('target_fidelity_per_qubit'):.4f} | {m('energy'):.4f} ({Rj['device_energy']:.4f}) | "
                                 f"{m('local5_fidelity_measured'):.4f} | {ag_text} | {m('fit_seconds'):.0f} |")
    d = Path("experiments") / "runs" / "hardware" / f"ibm-ring-scaling-L{a.L}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scaling.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_run"))
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--data-dir", type=Path, default=Path("experiments") / "data" / "fischer2025")
    ap.add_argument("--scan", default="16,32,48,64,80")
    ap.add_argument("--gs", default="-0.5,0.9,-0.9")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--g", type=float, default=-0.5)
    ap.add_argument("--L", type=int, default=4, choices=(2, 3, 4))
    ap.add_argument("--bond", type=int, default=4)
    ap.add_argument("--kappas", default="1,2")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--width", type=int, default=10)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--central-iters", type=int, default=10000)
    ap.add_argument("--rmax", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--kappa", type=int, default=1)
    ap.add_argument("--arm", default="central")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.data_dir = a.data_dir.resolve()
        if a.action == "_run":
            a.out = (Path("experiments") / "runs" / "hardware" / f"ibm-ring-N{a.n}-g{a.g:g}-L{a.L}").resolve()
            return run_fit(a)
        ns, gs = [int(x) for x in a.scan.split(",")], [float(x) for x in a.gs.split(",")]
        for g in gs:
            for n in ns:
                a.n, a.g = n, g
                run_n(a)
                scaling(a, ns, gs)


if __name__ == "__main__":
    main()

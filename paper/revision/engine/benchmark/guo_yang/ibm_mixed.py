"""IBM ibm_fez data (Fischer et al. 2025, 16-80 qubits) with the pure AND mixed-state swarm fitters, over N.

Same data, ring order, sign check and ideal state as hardware_ibm.py (its prepare() is reused). Changes, from what
the 51-ion analysis taught us:
  1. Noise check before fitting: mean 2- and 3-site purity of the device data (unbiased, training x test halves)
     against the ideal state's. If the device is much less pure, a pure model can only imitate the noise with fake
     entanglement and overstates the fidelity with the ideal state.
  2. Three-way split: training half / validation quarter (choices only) / final quarter (every reported number).
  3. Central fits for partner sizes kappa = 1 (pure), 2, 4 (two seeds each). Chosen kappa = lowest mean validation
     loss on (L+1)-site windows (never fitted); the smallest kappa within 2 standard errors (paired over bases) of the
     best one. Fixed before fitting.
  4. Relay (width --width, early stop) for the chosen kappa, two seeds; and for kappa = 1 if that was not chosen, so
     the pure relay vs central comparison exists at every N.
Scores per model on the final quarter: held-out loss (L- and (L+1)-site windows) minus the ideal state's,
correlator RMS error, <ideal|rho|ideal> and its per-qubit root, purity and its per-qubit root, local purities,
energy density against the device's, agreement between seeds and relay vs central.

Usage (repo root):
  python benchmark/guo_yang/ibm_mixed.py --hans . --scan 80,16,32,48,64 --g -0.5 --L 4 --jobs 3
Per N: experiments/runs/hardware/ibm-mixed-N{N}-g{g}-L{L}/summary.md; over N:
experiments/runs/hardware/ibm-mixed-scaling-g{g}-L{L}/scaling.md. Finished fits are reused.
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
import joshi_mixed as JM  # noqa: E402


def split(a):
    d = a.out / "data"
    if (d / "split.npz").exists():
        return
    with np.load(d / "test.npz") as t:
        axes, bits = t["axes"], t["bits"]
    val, fin = bits[:, 0::2], bits[:, 1::2]
    tabs = {f"{tag}_L{k}": HJ.window_counts(axes, b, k) for tag, b in (("valid", val), ("final", fin))
            for k in (2, 3, 4, 5)}
    np.savez_compressed(d / "split.npz", **tabs, axes=axes, final_bits=fin)


def noise_check(a):
    import mixed_fit as M

    f = a.out / "data" / "noise.json"
    if f.exists():
        return json.loads(f.read_text())
    ideal = [np.asarray(t) for t in G.load_mps(a.out / "data" / "ideal-ground-state.npz").tensors]
    out = {}
    for k in (2, 3):
        rho = M.window_rdms(ideal, k)
        out[f"data_k{k}"] = JM.data_local_purity(a, k)
        out[f"ideal_k{k}"] = float(np.mean(np.real(np.einsum("wij,wji->w", rho, rho))))
    G.write_json(f, out)
    print(f"N = {a.n}: local purity, device data vs ideal state: 2-site {out['data_k2']:.3f} vs {out['ideal_k2']:.3f}, "
          f"3-site {out['data_k3']:.3f} vs {out['ideal_k3']:.3f}", flush=True)
    return out


def energy(T, g, n):
    """Energy density (open-chain terms on sites 1..N-3) of a pure or mixed model."""
    import mixed_fit as M

    from quantum_swarms.physics import PAULI

    T = M.as4(T)
    gzz, gx, gzxz = HI.couplings(g)
    L, R = M.left_envs(T), M.right_envs(T)

    def ev(ops):
        i0, i1 = min(ops), max(ops)
        env, env0 = L[i0], L[i0]
        for i in range(i0, i1 + 1):
            env, env0 = M._step_left(env, T[i], ops.get(i)), M._step_left(env0, T[i])
        return float(np.einsum("ab,ab->", env, R[i1 + 1]).real / np.einsum("ab,ab->", env0, R[i1 + 1]).real)

    X, Z = PAULI["X"], PAULI["Z"]
    return float(np.mean([-gzz * ev({i: Z, i + 1: Z}) - gx * ev({i: X}) + gzxz * ev({i: Z, i + 1: X, i + 2: Z})
                          for i in range(1, n - 3)]))


def data_energy(a):
    with np.load(a.out / "data" / "split.npz") as d:
        axes, bits = d["axes"], d["final_bits"]
    s = 1 - 2 * bits.astype(float)
    gzz, gx, gzxz = HI.couplings(a.g)

    def term(sites, paulis):
        sel = np.all([axes[:, i] == p for i, p in zip(sites, paulis, strict=True)], axis=0)
        return np.prod(s[sel][:, :, sites], axis=2).mean()

    return float(np.mean([-gzz * term([i, i + 1], [2, 2]) - gx * term([i], [0]) + gzxz * term([i, i + 1, i + 2], [2, 0, 2])
                          for i in range(1, a.n - 3)]))


def run_n(a):

    a.out = (Path("experiments") / "runs" / "hardware" / f"ibm-mixed-N{a.n}-g{a.g:g}-L{a.L}").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    HI.prepare(a)
    split(a)
    noise = noise_check(a)
    kappas, seeds = [int(x) for x in a.kappas.split(",")], [int(x) for x in a.seeds.split(",")]
    common = [sys.executable, str(Path(JM.__file__).resolve()), "_run", "--hans", str(a.hans), "--out", str(a.out),
              "--L", str(a.L), "--bond", str(a.bond), "--overlap", str(a.overlap), "--passes", str(a.passes),
              "--iters", str(a.iters), "--tol", str(a.tol), "--central-iters", str(a.central_iters),
              "--width", str(a.width)]

    def cmd(kappa, arm, seed):
        return (JM.name(a.L, a.bond, kappa, arm, seed), [*common, "--kappa", str(kappa), "--arm", arm, "--seed", str(seed)])

    def launch(cmds, label):
        cmds = [c for c in cmds if not (a.out / "runs" / c[0] / "fixed.json").exists()]
        print(f"N = {a.n}, {label}: {len(cmds)} fits, {a.jobs} at a time", flush=True)
        try:
            G.launch(cmds, a.jobs, 1, a.out / "logs")
        except SystemExit as e:
            print(f"WARNING: {e}", flush=True)

    launch([cmd(k, "central", s) for k in sorted(kappas, reverse=True) for s in seeds], "central fits")
    chosen, valid = JM.choose_kappa(a, kappas, seeds, a.L + 1)
    relay_k = sorted({chosen, 1} - {None})
    launch([cmd(k, f"relay{a.width}", s) for k in relay_k for s in seeds], f"relay (kappa {relay_k})")
    print(f"N = {a.n}: scoring (final quarter)", flush=True)
    rows, agree, data_pur = JM.score(a, chosen, valid)
    ideal = [np.asarray(t) for t in G.load_mps(a.out / "data" / "ideal-ground-state.npz").tensors]
    models = {"ideal XXZ ground state": ideal}
    for f in sorted((a.out / "runs").glob("*/fixed.json")):
        models[f.parent.name] = JM.frozen(f.parent)[0]
    for nm, T in models.items():
        rows[nm]["energy"] = energy(T, a.g, a.n)
    e_dev = data_energy(a)
    write_n(a, rows, agree, noise, chosen, valid, e_dev)
    print(f"N = {a.n}: total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


def write_n(a, rows, agree, noise, chosen, valid, e_dev):
    ideal = rows.pop("ideal XXZ ground state")
    ideal["model"] = "ideal ground state (exact)"
    rows = {"ideal": ideal, **rows}
    k1, k2 = a.L, a.L + 1
    head = (f"| model | held-out excess {k1}-site | {k2}-site | VALID {k2}-site | correlator RMS | <ideal|rho|ideal> | per qubit "
            "| purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |")
    lines = [f"REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = {a.n}, g = {a.g:g}, {a.L}-site windows, bond "
             f"{a.bond}; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter "
             "of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes "
             "the device better).", "",
             f"Device noise check (local purity, data vs ideal): 2-site {noise['data_k2']:.3f} vs {noise['ideal_k2']:.3f}, "
             f"3-site {noise['data_k3']:.3f} vs {noise['ideal_k3']:.3f}.",
             f"Selection (fixed before fitting): smallest kappa whose validation loss on {k2}-site windows is within 2 standard "
             "errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): "
             + ", ".join(f"kappa {k}: {v['loss_per_shot']:.5f} ({v['minus_best_per_shot']:+.1e}, {v['standard_error_per_shot']:.1e})"
                         for k, v in sorted(valid.items())) + f". Chosen kappa: {chosen}.", f"Device energy density (final quarter): {e_dev:.4f}.", "", head,
             "|" + "---|" * 14]
    for r in sorted(rows.values(), key=lambda r: (r["model"] != "ideal ground state (exact)", r["kappa"] or 0,
                                                   str(r["arm"]), r["seed"] or 0)):
        def f(x, fmt):
            return "-" if x is None else fmt.format(x)
        lines.append(f"| {r['model']} | {r[f'final_k{k1}'] - ideal[f'final_k{k1}']:+.2e} | "
                     f"{r[f'final_k{k2}'] - ideal[f'final_k{k2}']:+.2e} | {r[f'valid_k{k2}']:.5f} | {r['corr_rms_all']:.4f} | "
                     f"{r['ideal_fidelity']:.3e} | {r['ideal_fidelity_per_ion']:.4f} | {r['purity_per_ion']:.4f} | "
                     f"{r['local_purity_k2']:.3f} | {r['local_purity_k3']:.3f} | {r['energy']:.4f} | "
                     f"{f(r['fit_seconds'], '{:.0f}')} | {f(r['nit'], '{}')} | {f(r['passes_done'], '{}')} |")
    lines += ["", "Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):"] + [f"- {k}: {v:.4f}" for k, v in sorted(agree.items())]
    text = "\n".join(lines) + "\n"
    (a.out / "summary.md").write_text(text)
    G.write_json(a.out / "results.json", {"rows": list(rows.values()), "agree": agree, "noise": noise,
                                          "chosen_kappa": chosen, "valid": valid, "device_energy": e_dev,
                                          "n": a.n, "g": a.g, "L": a.L, "bond": a.bond})
    print("\n" + text, flush=True)


def scaling(a, ns):
    lines = [f"REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), g = {a.g:g}, {a.L}-site windows, bond {a.bond}, "
             "over chain length N. Final-quarter scores, mean over seeds. Per qubit = (whole-state value)^(1/N). "
             "Fit seconds: central = one fit; relay = sequential stitchers (no parallel speed-up claimed).", "",
             "| N | device 2-site purity (ideal) | chosen kappa | method | held-out excess, seen | larger | correlator RMS "
             "| <ideal|rho|ideal> per qubit | purity per qubit | energy (device) | relay-central agreement | fit s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for n in sorted(ns):
        f = Path("experiments") / "runs" / "hardware" / f"ibm-mixed-N{n}-g{a.g:g}-L{a.L}" / "results.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text())
        rows = {r["model"]: r for r in R["rows"]}
        ideal = rows["ideal ground state (exact)"]
        k = R["chosen_kappa"]
        for kap in sorted({1, k} - {None}):
            for arm in ("central", f"relay{a.width}"):
                fits = [r for nm, r in rows.items() if nm.startswith(JM.name(a.L, a.bond, kap, arm, 0)[:-3] + "-s")]
                if not fits:
                    continue
                ag = [v for nm, v in R["agree"].items() if ": seed" not in nm and f"kappa{kap}-" in nm]

                def m(key, fits=fits):
                    return float(np.mean([r[key] for r in fits]))
                row = {"N": n, "kappa": kap, "arm": arm, "chosen": k,
                       "excess_seen": m(f"final_k{a.L}") - ideal[f"final_k{a.L}"],
                       "excess_larger": m(f"final_k{a.L + 1}") - ideal[f"final_k{a.L + 1}"], "corr": m("corr_rms_all"),
                       "fid_per_qubit": m("ideal_fidelity_per_ion"), "fid": m("ideal_fidelity"),
                       "purity_per_qubit": m("purity_per_ion"), "energy": m("energy"), "device_energy": R["device_energy"],
                       "seconds": m("fit_seconds"), "noise": R["noise"], "agree": ag[0] if ag else None}
                out.append(row)
                agree_text = '-' if row['agree'] is None else f"{row['agree']:.3f}"
                lines.append(f"| {n} | {R['noise']['data_k2']:.3f} ({R['noise']['ideal_k2']:.3f}) | {k} | kappa {kap} {arm} | "
                             f"{row['excess_seen']:+.2e} | {row['excess_larger']:+.2e} | {row['corr']:.4f} | "
                             f"{row['fid_per_qubit']:.4f} | {row['purity_per_qubit']:.4f} | {row['energy']:.4f} "
                             f"({row['device_energy']:.4f}) | {agree_text} | "
                             f"{row['seconds']:.0f} |")
    d = Path("experiments") / "runs" / "hardware" / f"ibm-mixed-scaling-g{a.g:g}-L{a.L}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scaling.md").write_text("\n".join(lines) + "\n")
    G.write_json(d / "scaling.json", out)
    print("\n" + "\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--data-dir", type=Path, default=Path("experiments") / "data" / "fischer2025")
    ap.add_argument("--scan", default="80,16,32,48,64")
    ap.add_argument("--g", type=float, default=-0.5, choices=HI.GS)
    ap.add_argument("--L", type=int, default=4, choices=(2, 3, 4))
    ap.add_argument("--bond", type=int, default=8)
    ap.add_argument("--kappas", default="1,2,4")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--central-iters", type=int, default=20000)
    ap.add_argument("--rmax", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.data_dir = a.data_dir.resolve()
        a.state = f"g={a.g:g}"
        ns = [int(x) for x in a.scan.split(",")]
        for n in ns:
            a.n = n
            run_n(a)
        scaling(a, ns)


if __name__ == "__main__":
    main()

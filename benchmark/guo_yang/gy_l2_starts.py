"""Why are we behind Guo-Yang with 2-site windows on noisy states? (SIMULATED)

Their Fig. 3, N = 20, eps = 0.01, L = 2, Kraus dimension 2: f = 0.956 (DP), 0.956 (BF), 0.969 (AD), 0.978 (PD).
Ours (gy_noisy.py): 0.918 / 0.929 / no result / 0.972. Same states, same data, same model family. The methods
differ in three ways, and this script changes them one at a time:
  tolerance   our fits stop after 500-600 iterations (gtol 1e-7, ftol 1e-12); here also 1e-12 / 1e-15;
  start       ours is built from the data; theirs is a product state (all qubits |+>); also random starts;
  loss        ours is the likelihood of the outcome counts; theirs is the squared distance between the fitted and
              the measured 2-site density matrices (here obtained from the same tables by linear inversion).
Variants (L = 2, partner size 2, bond 16, N = 10 and 20, the four channels, eps = 0.01):
  data          data-built start, usual tolerances (= gy_noisy.py, the reference)
  data-tight    data-built start, tight tolerances
  plus-tight    product |+> start (small random entries elsewhere), tight
  rand0/1-tight random start (two seeds), tight
  rdm-data      their loss, data-built start, tight
  rdm-plus      their loss, product start, tight (closest to their method)
For every case the fits are compared by training loss (2-site data only) and by held-out KL on 3-site windows
(extra data), and the spread of f over the variants is reported. Scores after freezing: f (their measure),
purity, training excess, held-out KL on 3-site windows.

Reuses the targets of gy_noisy.py (experiments/runs/gy-noisy/targets), building any that are missing.
Usage (repo root):  python benchmark/guo_yang/gy_l2_starts.py --hans ../hans --jobs 3
Output: experiments/runs/gy-l2-starts/summary.md (restartable)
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

VARIANTS = ("data", "data-tight", "plus-tight", "rand0-tight", "rand1-tight", "rdm-data", "rdm-plus")
GUO_YANG = {(20, "DP"): 0.956, (20, "BF"): 0.956, (20, "AD"): 0.969, (20, "PD"): 0.978, (10, "DP"): 0.988}
KAPPA, L, BOND, EPS = 2, 2, 16, 0.01


def jobs():
    return [(f"N{n}-{ch}-{v}", n, ch, v) for n in (10, 20) for ch in ("DP", "BF", "AD", "PD") for v in VARIANTS]


def product_start(n, kind, seed):
    """Bond-16, partner-2 chain: |+> on every qubit (kind 'plus') or fully random (kind 'rand'). Small random
    entries everywhere else, because exactly zero entries get zero gradient and would never be used."""
    rng = np.random.default_rng([seed, n, 777])
    out = []
    for i in range(n):
        l, r = (1 if i == 0 else BOND), (1 if i == n - 1 else BOND)
        x = rng.normal(size=(l, 2, KAPPA, r)) + 1j * rng.normal(size=(l, 2, KAPPA, r))
        if kind == "plus":
            x *= 1e-2
            x[0, :, 0, 0] = 1 / np.sqrt(2)
        else:
            x /= np.sqrt(l * r)
        out.append(x)
    return out


def run_one(out, name, iters):
    import gy_noisy as N
    import mixed_fit as M
    from quantum_swarms.constructive_init import initialize_from_counts
    from joshi_sweep import pad_bond

    _, n, ch, v = {j[0]: j for j in jobs()}[name]
    folder = out / "runs" / name
    if (folder / "info.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    d = N.build_target(out.parent / "gy-noisy", n, ch, EPS)
    tables = np.load(d / f"tables-L{L}.npy")
    counts = tables * 1e6
    tight = dict(gtol=1e-12, ftol=1e-15) if (v.endswith("tight") or v.startswith("rdm")) else {}
    t0 = time.monotonic()
    if "plus" in v:
        start = product_start(n, "plus", 0)
    elif v.startswith("rand"):
        start = product_start(n, "rand", int(v[4]))
    else:
        start, err = None, []
        for seed in (0, 1, 2):                                  # the data-built start can fail (ARPACK)
            try:
                st, _ = initialize_from_counts(counts, bond=BOND, seed=seed, retained_rank=None, max_sweeps=4)
                start = M.to_mixed(pad_bond(st, BOND, seed), KAPPA, seed)
                break
            except Exception as e:  # noqa: BLE001
                err.append(repr(e)[:200])
        if start is None:
            G.write_json(folder / "info.json", {"failed": "no data-built start", "errors": err})
            return
    if v.startswith("rdm"):
        chain, info = M.fit_global_mixed(start, M.rdms_from_tables(tables), maxiter=iters, kind="rdm", **tight)
    else:
        chain, info = M.fit_global_mixed(start, counts, maxiter=iters, **tight)
    G.save_mps(folder / "chain.npz", chain)
    G.write_json(folder / "info.json", {**info, "seconds": time.monotonic() - t0})


def score(out):
    import gy_noisy as N
    import mixed_fit as M

    rows = []
    for name, n, ch, v in jobs():
        f = out / "runs" / name / "info.json"
        if not f.exists():
            continue
        info = json.loads(f.read_text())
        if "failed" in info:
            rows.append({"n": n, "channel": ch, "variant": v, "failed": info["failed"]})
            continue
        d = N.target_dir(out.parent / "gy-noisy", n, ch, EPS)
        truth = [np.asarray(t) for t in G.load_mps(d / "noisy.npz").tensors]
        fit = [np.asarray(t) for t in G.load_mps(out / "runs" / name / "chain.npz").tensors]
        p_fit, p_true = M.purity(fit), M.purity(truth)
        tab, held = np.load(d / f"tables-L{L}.npy"), np.load(d / f"tables-L{L + 1}.npy")
        rows.append({"n": n, "channel": ch, "variant": v, "f": M.overlap(fit, truth) / np.sqrt(p_fit * p_true),
                     "purity_fit": p_fit, "purity_true": p_true,
                     "train_excess": M.nll(fit, tab) - M.nll(truth, tab),
                     "heldout_kl": M.nll(fit, held) - M.nll(truth, held),
                     "nit": info.get("nit"), "message": info.get("message", ""), "seconds": info.get("seconds")})
    G.write_json(out / "scores.json", rows)
    L_ = ["SIMULATED. Guo-Yang Fig. 3 setting, 2-site windows, eps = 0.01, partner size 2, bond 16, exact data. "
          "f = their normalized Hilbert-Schmidt fidelity. 'train excess' = training likelihood loss minus the true "
          "state's (data only). Tight = gtol 1e-12, ftol 1e-15. rdm = their loss (squared distance of 2-site "
          "density matrices). Guo-Yang values read off their Fig. 3 (+-0.002).", "",
          "| N | noise | variant | f | Guo-Yang f | purity fit / truth | train excess | held-out KL | iterations | "
          "stop reason | s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    best = []
    for n in (10, 20):
        for ch in ("DP", "BF", "AD", "PD"):
            rr = [r for r in rows if r["n"] == n and r["channel"] == ch]
            gy = GUO_YANG.get((n, ch))
            for r in rr:
                if "failed" in r:
                    L_.append(f"| {n} | {ch} | {r['variant']} | FAILED: {r['failed']} | | | | | | | |")
                    continue
                L_.append(f"| {n} | {ch} | {r['variant']} | {r['f']:.5f} | {gy if gy else '-'} | "
                          f"{r['purity_fit']:.4f} / {r['purity_true']:.4f} | {r['train_excess']:.2e} | "
                          f"{r['heldout_kl']:.2e} | {r['nit']} | {r['message'][:40]} | {r['seconds']:.0f} |")
            ok = [r for r in rr if "failed" not in r]
            if ok:
                b = min(ok, key=lambda r: r["train_excess"])
                h = min(ok, key=lambda r: r["heldout_kl"])
                hi = max(ok, key=lambda r: r["f"])
                lo = min(ok, key=lambda r: r["f"])
                best.append(f"| {n} | {ch} | {b['variant']} {b['f']:.5f} | {h['variant']} {h['f']:.5f} | "
                            f"{lo['f']:.5f} - {hi['f']:.5f} | {hi['variant']} | {gy if gy else '-'} |")
    L_ += ["", "Choosing among the variants. By training loss: uses only the 2-site data, but when every fit "
           "reproduces the data (training excess near 0) this choice is noise. By held-out KL: needs 3-site data "
           "(extra measurements, not in Guo-Yang's 2-site budget). The spread of f over variants that all fit the "
           "data shows how far the 2-site data leave the state undetermined.", "",
           "| N | noise | chosen by training loss | chosen by held-out 3-site KL | f range over variants | "
           "highest f (uses truth) | Guo-Yang f |", "|---|---|---|---|---|---|---|"]
    L_ += best
    (out / "summary.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_fit", "score"))
    ap.add_argument("--hans", type=Path, default=Path("../hans"))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--job")
    ap.add_argument("--quick", action="store_true", help="smoke test: N = 10, DP only, 40 iterations")
    ap.add_argument("--out", type=Path, default=Path("experiments") / "runs" / "gy-l2-starts")
    a = ap.parse_args()
    G.use_hans(a.hans)
    G.enable_two_site_windows()
    out = a.out.resolve()
    if a.action == "_fit":
        return run_one(out, a.job, a.iters)
    if a.action == "score":
        return score(out)
    import gy_noisy as N

    t0 = time.monotonic()
    names = [j for j in jobs() if not a.quick or (j[1] == 10 and j[2] == "DP")]
    for _, n, ch, _v in names:                          # targets first, in one process
        N.build_target(out.parent / "gy-noisy", n, ch, EPS)
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "VECLIB_MAXIMUM_THREADS": "4"}
    waiting = [j[0] for j in names if not (out / "runs" / j[0] / "info.json").exists()]
    active = []
    (out / "logs").mkdir(parents=True, exist_ok=True)
    while waiting or active:
        while waiting and len(active) < a.jobs:
            name = waiting.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), "_fit", "--job", name, "--hans", str(a.hans),
                   "--iters", str(40 if a.quick else a.iters), "--out", str(out)]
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
        time.sleep(3)
    score(out)
    print(f"total {(time.monotonic() - t0) / 60:.0f} min; results in {out}", flush=True)


if __name__ == "__main__":
    main()

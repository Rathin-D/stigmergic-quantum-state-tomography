"""Quick look at an IBM run folder of ibm_mixed.py while it is still running (frozen fits only).

Prints, on the final quarter: held-out loss of each frozen fit relative to the exact target state (4- and 5-site
windows), fidelity with the target (whole state and per qubit), purity per qubit, agreement between seeds; and,
from the test shots, the measured <Z Z> and <Z X Z> along the chain (target: 1/3 and -8/9 at g = -0.5) to spot
dead qubits or a wrong ring order.
Usage: python benchmark/guo_yang/ibm_inspect.py --hans . --run experiments/runs/hardware/ibm-mixed-N80-g-0.5-L4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
ap.add_argument("--run", type=Path, required=True)
a = ap.parse_args()
G.use_hans(a.hans)
with G.two_site_windows():
    import hardware_joshi as HJ  # noqa: E402
    import joshi_mixed as JM  # noqa: E402
    import mixed_fit as M  # noqa: E402

    D = a.run
    sp = np.load(D / "data/split.npz")
    ideal = [np.asarray(t) for t in G.load_mps(D / "data/ideal-ground-state.npz").tensors]
    n = len(ideal)
    models = {"target (exact ideal state)": ideal}
    for f in sorted((D / "runs").glob("*/fixed.json")):
        models[f.parent.name] = JM.frozen(f.parent)[0]
    base = {}
    for name, T in models.items():
        r = {k: HJ.nll(M.tables(T, k), sp[f"final_L{k}"].astype(float)) for k in (4, 5)}
        base = base or r
        F, pu = M.fidelity_with_pure(T, ideal), M.purity(T)
        print(f"{name:28s} held-out vs target: 4-site {r[4] - base[4]:+.4f}, 5-site {r[5] - base[5]:+.4f} per shot | "
              f"fidelity with target {F:.2e} (per qubit {max(F, 1e-300) ** (1 / n):.4f}) | purity per qubit "
              f"{max(pu, 1e-300) ** (1 / n):.4f}", flush=True)
    names = list(models)
    for x in names:
        if x.endswith("-s0") and x.replace("-s0", "-s1") in models:
            y = x.replace("-s0", "-s1")
            o = M.overlap(models[x], models[y]) / np.sqrt(M.purity(models[x]) * M.purity(models[y]))
            print(f"agreement {x[:-3]} seed 0 vs 1: {o:.4f}")
    te = np.load(D / "data/test.npz")
    axes, bits = te["axes"], te["bits"]
    s = 1 - 2 * bits.astype(float)


    def term(sites, paulis):
        sel = np.all([axes[:, i] == p for i, p in zip(sites, paulis, strict=True)], axis=0)
        return np.prod(s[sel][:, :, sites], axis=2).mean()


    zz = np.array([term([i, i + 1], [2, 2]) for i in range(n - 1)])
    zxz = np.array([term([i, i + 1, i + 2], [2, 0, 2]) for i in range(n - 2)])
    print("measured <Z_i Z_i+1> along the chain:", np.round(zz, 2).tolist())
    print("measured <Z_i X_i+1 Z_i+2> along the chain:", np.round(zxz, 2).tolist())
    print(f"median <ZZ> {np.median(zz):.3f}, median <ZXZ> {np.median(zxz):.3f}; triples with <ZXZ> > -0.25: "
          f"{np.where(zxz > -0.25)[0].tolist()}")

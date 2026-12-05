"""Fair checks of the first 51-ion run against what was MEASURED (no target state involved as a score).

Reads the frozen first run (hardware_joshi.py output folder) and prints, on the test half:
  held-out loss of reference predictors: uniform guess; empirical frequencies of the training shots (one free
  distribution per window and setting, not a quantum state); one density matrix per window from the training shots
  (linear inversion + positive projection);
  connected correlators by distance: RMS error against the measured values for the noise floor, a zero-correlation
  model, the ideal state, a central fit and a relay fit; and mean same-axis correlators by distance.
Usage: python benchmark/guo_yang/joshi_fair_checks.py --hans . --run experiments/runs/hardware/joshi-GS_Delta_1-L3
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
ap.add_argument("--run", type=Path, default=Path("experiments/runs/hardware/joshi-GS_Delta_1-L3"))
a = ap.parse_args()
G.use_hans(a.hans)
with G.two_site_windows():
    import hardware_joshi as HJ  # noqa: E402

    from quantum_swarms.constructive_init import reconstruct_local_rdms  # noqa: E402
    from quantum_swarms.physics import probabilities  # noqa: E402

    D = a.run
    tr, te = np.load(D / "data/train.npz"), np.load(D / "data/test.npz")
    for k in (3, 4):
        c_tr, c_te = tr[f"train_L{k}"].astype(float), te[f"test_L{k}"].astype(float)
        p = (c_tr + 0.5) / (c_tr + 0.5).sum(2, keepdims=True)
        rho, _ = reconstruct_local_rdms(c_tr)
        q = np.array([[probabilities(r, s) for s in G.settings(k)] for r in rho])
        print(f"{k}-site test loss: uniform {k * np.log(2):.5f}; training frequencies {HJ.nll(p, c_te):.5f}; "
              f"one density matrix per window {HJ.nll(q, c_te):.5f}")
    axes, bits = te["axes"], te["bits"]
    pairs = HJ.data_correlators(axes, bits, 20)
    q1, q2 = HJ.data_correlators(axes, bits[:, 0::2], 20), HJ.data_correlators(axes, bits[:, 1::2], 20)
    models = {"ideal": G.load_mps(D / "data/ideal-ground-state.npz"), "central": G.load_mps(D / "runs/central-s0/candidate.npz"),
              "relay": G.load_mps(D / "runs/relay12-s0/candidate.npz")}
    mc = {k: HJ.model_correlators(m.tensors, pairs) for k, m in models.items()}


    def arr(src, key):
        return np.array([v for _, v in src[key]])


    for name, sel in [("distance 1", lambda k: k[0] == 1), ("distance 2-4", lambda k: 2 <= k[0] <= 4),
                      ("distance 5-20", lambda k: k[0] >= 5), ("same axis, distance 5-20", lambda k: k[0] >= 5 and k[1] == k[2])]:
        keys = [k for k in pairs if sel(k)]
        noise = np.sqrt(np.mean(np.concatenate([(arr(q1, k) - arr(q2, k)) ** 2 for k in keys]))) / 2
        zero = np.sqrt(np.mean(np.concatenate([arr(pairs, k) ** 2 for k in keys])))
        errs = {m: np.sqrt(np.mean(np.concatenate([(arr(mc[m], k) - arr(pairs, k)) ** 2 for k in keys]))) for m in mc}
        print(f"{name:26s} noise floor {noise:.4f} | zero-correlation model {zero:.4f} | "
              + " | ".join(f"{m} {e:.4f}" for m, e in errs.items()))
    for r in (1, 2, 3, 5, 8, 12):
        vals = {m: np.mean([arr(src, (r, q, q)).mean() for q in range(3)]) for m, src in [("device", pairs)] + list(mc.items())}
        print(f"distance {r:2d}, mean same-axis connected correlator: " + "  ".join(f"{m} {v:+.4f}" for m, v in vals.items()))

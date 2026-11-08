"""Short- and long-range correlations of an IBM run folder (ibm_mixed.py) against the MEASURED final quarter.

Connected two-point correlators <P_i Q_j> - <P_i><Q_j> for all Pauli pairs, grouped by distance: RMS error of each
model against the measured values, with the noise floor (standard error of a measured value, from two halves of
the final quarter) and a zero-correlation model for scale; and the mean magnitude of the measured and predicted
connected ZZ correlator by distance. Models: the exact target, and seed 0 of each fit family found in runs/.
Usage: python benchmark/guo_yang/ibm_correlations.py --hans ../hans --run FOLDER [--rmax 20]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hans", type=Path, default=Path("../hans"))
ap.add_argument("--run", type=Path, required=True)
ap.add_argument("--rmax", type=int, default=20)
a = ap.parse_args()
G.use_hans(a.hans)
import hardware_joshi as HJ  # noqa: E402
import joshi_mixed as JM  # noqa: E402
import mixed_fit as M  # noqa: E402

D = a.run
sp = np.load(D / "data/split.npz")
axes, bits = sp["axes"], sp["final_bits"]
n = axes.shape[1]
rmax = min(a.rmax, n - 1)
data = HJ.data_correlators(axes, bits, rmax)
h1, h2 = HJ.data_correlators(axes, bits[:, 0::2], rmax), HJ.data_correlators(axes, bits[:, 1::2], rmax)
models = {"target": [np.asarray(t) for t in G.load_mps(D / "data/ideal-ground-state.npz").tensors]}
for f in sorted((D / "runs").glob("*-s0/fixed.json")):
    models[f.parent.name[:-3]] = JM.frozen(f.parent)[0]
pred = {m: M.correlators(T, data) for m, T in models.items()}


def arr(src, key):
    return np.array([v for _, v in src[key]])


bins = [(1, 1), (2, 3), (4, 7), (8, rmax)]
print(f"{D.name}: RMS error of connected two-point correlators (all Pauli pairs) against the measured final quarter")
print("distance | noise floor | zero model | " + " | ".join(models))
for lo, hi in bins:
    if lo > rmax:
        continue
    keys = [k for k in data if lo <= k[0] <= hi]
    noise = np.sqrt(np.mean(np.concatenate([(arr(h1, k) - arr(h2, k)) ** 2 for k in keys]))) / 2
    zero = np.sqrt(np.mean(np.concatenate([arr(data, k) ** 2 for k in keys])))
    errs = [np.sqrt(np.mean(np.concatenate([(arr(pred[m], k) - arr(data, k)) ** 2 for k in keys]))) for m in models]
    print(f"{lo}-{hi} | {noise:.4f} | {zero:.4f} | " + " | ".join(f"{e:.4f}" for e in errs))
print("\nMean connected <Z_i Z_i+r> by distance r (measured | " + " | ".join(models) + ")")
for r in [1, 2, 3, 4, 6, 8, 12, 16, 20]:
    if r > rmax:
        continue
    print(f"r={r:2d} | {arr(data, (r, 2, 2)).mean():+.4f} | " + " | ".join(f"{arr(pred[m], (r, 2, 2)).mean():+.4f}" for m in models))

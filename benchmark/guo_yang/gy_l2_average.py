"""Average the equally good 2-site fits (SIMULATED). Reads the fits saved by gy_l2_starts.py.

When the 2-site data leave the noisy state undetermined, every fit in gy_l2_starts.py reproduces the data almost
exactly, but they sit at different points of the set of states that agree with the data. That set is convex (the
data are linear in the density matrix), so the equal-weight average of the fits agrees with the data too. The
average needs no truth and no extra data: the choice "average all fits that reproduce the data" is fixed in
advance. Here: f (Guo-Yang's normalized Hilbert-Schmidt fidelity) of the average of all variants (and of the
non-data-start variants), computed from pairwise overlaps:
  tr(rho_avg sigma) = mean_i tr(rho_i sigma),   tr(rho_avg^2) = mean_ij tr(rho_i rho_j).

Usage (repo root, after gy_l2_starts.py):  python benchmark/guo_yang/gy_l2_average.py --hans ../hans
Output: experiments/runs/gy-l2-starts/average.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gy_benchmark as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hans", type=Path, default=Path("../hans"))
    ap.add_argument("--out", type=Path, default=Path("experiments") / "runs" / "gy-l2-starts")
    a = ap.parse_args()
    G.use_hans(a.hans)
    import gy_l2_starts as S
    import gy_noisy as N
    import mixed_fit as M

    out = a.out.resolve()
    lines = ["SIMULATED. Equal-weight average of the 2-site fits of gy_l2_starts.py (all fit the data almost exactly). "
             "f = normalized Hilbert-Schmidt fidelity; Guo-Yang read off their Fig. 3 (+-0.002).", "",
             "| N | noise | fits | f of each fit (min - max) | f of the average, all fits | f of the average, "
             "non-data starts | purity avg / truth | Guo-Yang f |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for n in (10, 20):
        for ch in ("DP", "BF", "AD", "PD"):
            fits = {}
            for v in S.VARIANTS:
                f = out / "runs" / f"N{n}-{ch}-{v}" / "chain.npz"
                if f.exists():
                    fits[v] = [np.asarray(t) for t in G.load_mps(f).tensors]
            if len(fits) < 2:
                continue
            d = N.target_dir(out.parent / "gy-noisy", n, ch, S.EPS)
            truth = [np.asarray(t) for t in G.load_mps(d / "noisy.npz").tensors]
            names = list(fits)
            ov_t = np.array([M.overlap(fits[v], truth) for v in names])
            ov = np.array([[M.overlap(fits[u], fits[v]) for v in names] for u in names])
            p_t = M.purity(truth)
            single = ov_t / np.sqrt(np.diag(ov) * p_t)

            def avg(idx):
                idx = np.array(idx)
                p = ov[np.ix_(idx, idx)].mean()
                return ov_t[idx].mean() / np.sqrt(p * p_t), p

            f_all, p_all = avg(range(len(names)))
            nd = [i for i, v in enumerate(names) if not v.endswith("data") and v != "data-tight"]
            f_nd = avg(nd)[0] if len(nd) >= 2 else float("nan")
            gy = S.GUO_YANG.get((n, ch))
            rows.append({"n": n, "channel": ch, "fits": names, "single": single.tolist(), "avg_all": f_all,
                         "avg_nondata": f_nd, "purity_avg": p_all, "purity_true": p_t})
            lines.append(f"| {n} | {ch} | {len(names)} | {single.min():.5f} - {single.max():.5f} | {f_all:.5f} | "
                         f"{f_nd:.5f} | {p_all:.4f} / {p_t:.4f} | {gy if gy else '-'} |")
            print(lines[-1], flush=True)
    G.write_json(out / "average.json", rows)
    (out / "average.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

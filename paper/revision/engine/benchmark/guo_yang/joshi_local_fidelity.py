"""Fair check 3: 5-ion density matrices rebuilt from MEASURED held-out shots vs each model's 5-ion density matrices.

The 243 settings are tomographically complete on every 5-ion window, so each window's density matrix can be
rebuilt from the test shots alone (linear inversion, then made positive). Shot noise makes this estimate imperfect,
so a fidelity below 1 is expected even for a perfect model. To know what a perfect model would score, each model is
also scored against data SIMULATED from the model itself with exactly the same settings and shot numbers:
  F(model, measured)     mean over the 47 windows, Uhlmann fidelity, test half of the shots;
  F(model, own shots)    the same with shots drawn from the model (the score the model would get if it were true);
  ratio                  1 = the model is as consistent with the 5-ion data as shot noise allows.
Also per-ion roots F^(1/5). The ideal state is listed only as a reference model.

Usage (repo root): python benchmark/guo_yang/joshi_local_fidelity.py --hans . --runs FOLDER [FOLDER ...]
FOLDER = a run folder of hardware_joshi.py, joshi_sweep.py or joshi_mixed.py (needs data/test.npz and runs/*/).
Writes local-fidelity.md into each folder.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402


def uhlmann(r, s):
    w, v = np.linalg.eigh((r + r.conj().T) / 2)
    sq = (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T
    ev = np.linalg.eigvalsh(sq @ s @ sq)
    return float(np.sum(np.sqrt(np.clip(ev, 0, None))) ** 2)


def linear_inversion(counts):
    """Density matrices from complete k-site Pauli-setting tables (W, 3^k, 2^k): every Pauli string is estimated from
    all settings that measure it (pooled by shots), then rho = sum_P <P> P / 2^k, made positive (negative
    eigenvalues set to zero) and normalized."""
    from itertools import product

    W, nset, nout = counts.shape
    k = int(np.log2(nout))
    sets = list(product(range(3), repeat=k))                      # 0 = X, 1 = Y, 2 = Z, first qubit most significant
    paulis = list(product(range(4), repeat=k))                    # 0 = I, 1 = X, 2 = Y, 3 = Z
    bits = np.array([[(o >> (k - 1 - i)) & 1 for i in range(k)] for o in range(nout)])
    eig = 1 - 2 * bits                                             # (outcomes, k)
    C = np.array([[all(p[i] == 0 or p[i] == s[i] + 1 for i in range(k)) for s in sets] for p in paulis], float)
    S = np.array([np.prod([eig[:, i] if p[i] else np.ones(nout) for i in range(k)], axis=0) for p in paulis])
    mats = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
    P = np.array([__import__("functools").reduce(np.kron, [mats[x] for x in p]) for p in paulis])
    out = []
    for c in counts:
        num = (C * (S @ c.T)).sum(1)
        den = C @ c.sum(1)
        ev = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        rho = np.einsum("p,pij->ij", ev, P) / 2**k
        w, v = np.linalg.eigh((rho + rho.conj().T) / 2)
        w = np.clip(w, 0, None)
        rho = (v * w) @ v.conj().T
        out.append(rho / np.trace(rho).real)
    return np.array(out)


def load(path):
    with np.load(path) as d:
        return [d[f"site_{i}"].copy() for i in range(len(d.files))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        import hardware_joshi as HJ
        import mixed_fit as M

        k = a.k
        rng = np.random.default_rng(a.seed)
        for run in a.runs:
            with np.load(run / "data" / "test.npz") as d:
                axes, bits = d["axes"], d["bits"]
            counts = HJ.window_counts(axes, bits, k).astype(float)
            rho_data = linear_inversion(counts)
            shots = counts.sum(2).astype(int)                         # shots per window and setting
            models = {"ideal (target) state, reference only": load(run / "data" / "ideal-ground-state.npz")}
            for f in sorted((run / "runs").glob("*/candidate.npz")):
                models[f.parent.name] = load(f)
            lines = [f"MEASURED, {run.name}: {k}-ion density matrices from the test shots vs models; mean over "
                     f"{counts.shape[0]} windows. 'Own shots' = the same settings and shot numbers simulated from the model "
                     f"(seed {a.seed}), i.e. the score the model would get if it were the true state.", "",
                     "| model | F(model, measured) | per ion | F(model, own shots) | per ion | ratio |", "|---|---|---|---|---|---|"]
            for name, T in models.items():
                rho = M.window_rdms(T, k)
                probs = M.tables(T, k)
                sim = np.array([[rng.multinomial(n, p / p.sum()) for n, p in zip(nrow, prow, strict=True)] for nrow, prow in zip(shots, probs, strict=True)])
                f_meas = np.mean([uhlmann(x, y) for x, y in zip(rho, rho_data, strict=True)])
                f_self = np.mean([uhlmann(x, y) for x, y in zip(rho, linear_inversion(sim.astype(float)), strict=True)])
                lines.append(f"| {name} | {f_meas:.4f} | {f_meas ** (1 / k):.4f} | {f_self:.4f} | {f_self ** (1 / k):.4f} | "
                             f"{f_meas / f_self:.3f} |")
                print(f"  {run.name}: {name} done", flush=True)
            text = "\n".join(lines) + "\n"
            (run / "local-fidelity.md").write_text(text)
            print("\n" + text, flush=True)


if __name__ == "__main__":
    main()

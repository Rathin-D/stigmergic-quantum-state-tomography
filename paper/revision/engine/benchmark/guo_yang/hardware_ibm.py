"""Real hardware data: IBM ibm_fez, 16-80 qubits on a ring (Fischer, Bultrini, Tavernelli, Tacchino,
arXiv:2510.25640; data Zenodo 10.5281/zenodo.20323161, CC-BY-4.0).

State: ground state of the ring Hamiltonian H = sum_i [ -g_zz Z_i Z_{i+1} - g_x X_i + g_zxz Z_i X_{i+1} Z_{i+2} ],
(g_zz, g_x, g_zxz) = (2(1-g^2), (1+g)^2, (g-1)^2), prepared approximately by a log-depth circuit. This is the
family of Wolf et al. (PRL 97, 110403, 2006): the exact ground state is the translation-invariant bond-2 MPS with
A^0 = [[0,0],[1,1]], A^1 = [[1,g],[0,0]] (checked against exact diagonalisation at N = 10 for all g used here).
Data: files N{16,32,48,64,80}.npz, members g0..g5 for g = -0.9, -0.5, -0.1, 0.1, 0.5, 0.9; int8 arrays
(32768 bases, 8 shots, N qubits), codes 0/1 = Z +/-1, 2/3 = X +/-1, 4/5 = Y +/-1, basis random per qubit and fixed
within a basis. The qubit axis is NOT the order around the ring: the order is inferred from the data at g = -0.9,
where the Z X Z term dominates (the survey's block-of-4 rule is used as a fallback and compared).

Fits and scoring as in hardware_joshi.py: training half (even shots) / test half (odd shots), central fit and
relay on the open chain along the ring (windows across the closing bond are not used), scored on the test half
(held-out loss on L- and (L+1)-site windows, correlators against a noise floor, overlap with the exact ideal state).
Extra: energy density from test shots vs each model (open-chain terms only).

Usage (repo root):  python benchmark/guo_yang/hardware_ibm.py --hans . --n 80 --g 0.5 --L 3
Download the N{n}.npz files from https://zenodo.org/records/20323161 into experiments/data/fischer2025/
(the script tries to download them itself).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402
import hardware_joshi as HJ  # noqa: E402

GS = (-0.9, -0.5, -0.1, 0.1, 0.5, 0.9)
ZENODO = "https://zenodo.org/records/20323161/files/N{n}.npz?download=1"


def couplings(g):
    return 2 * (1 - g * g), (1 + g) ** 2, (g - 1) ** 2


def wolf_ring_mps(n, g):
    """Exact ground state on the ring as an open-chain MPS of bond 4 (trace written out)."""
    A = np.array([[[0, 0], [1, 1.]], [[1, g], [0, 0.]]])            # A[s]
    eye = np.eye(2)
    first = A.reshape(1, 2, 4)                                      # [0, s, (a, b)] = A^s_ab, a kept open
    mid = np.einsum("ac,sbd->abscd", eye, A).reshape(4, 2, 4)        # a passed on, b multiplied
    last = np.einsum("sba->abs", A).reshape(4, 2, 1)                 # [(a, b), s] = A^s_ba closes the trace
    T = [np.array(t, dtype=complex) for t in [first] + [mid] * (n - 2) + [last]]
    T[0] = T[0] / np.sqrt(_norm2(T))
    return T


def _norm2(T):
    env = np.ones((1, 1), dtype=complex)
    for t in T:
        env = np.einsum("ab,asc,bsd->cd", env, t, t.conj())
    return env[0, 0].real


def rule_order(n):
    """Survey's block-of-4 permutation: chain position -> array column."""
    order = []
    for b in range(n // 4):
        order += [4 * b + 3, 4 * b, 4 * b + 2, 4 * b + 1] if b % 2 == 0 else [4 * b + 2, 4 * b + 1, 4 * b + 3, 4 * b]
    return order


def decode(arr):
    """int8 codes (bases, shots, N) -> axes (bases, N) with 0=X, 1=Y, 2=Z, and bits (bases, shots, N), 0 = +1."""
    arr = np.asarray(arr)
    ax = np.array([2, 0, 1])[arr[:, 0, :] // 2]                     # file: 0=Z, 1=X, 2=Y
    if np.any(np.array([2, 0, 1])[arr // 2] != ax[:, None, :]):
        raise ValueError("Basis differs between shots of one basis")
    return ax, (arr % 2).astype(np.int8)


def zxz_matrix(axes, bits, j):
    """M[a, b] = <Z_a X_j Z_b> over bases where a, b are Z and j is X (columns = array qubits)."""
    sel = axes[:, j] == 0
    s = 1 - 2 * bits[sel].astype(float)                             # (bases, shots, N)
    zmask = (axes[sel] == 2).astype(float)                          # (bases, N)
    sz = s * zmask[:, None, :] * s[:, :, j:j + 1]                   # s_a * s_j where a is Z
    num = sz.reshape(-1, sz.shape[2]).T @ (s * zmask[:, None, :]).reshape(-1, sz.shape[2])   # sum of s_a s_j s_c
    den = np.einsum("ba,bc->ac", zmask, zmask) * s.shape[1]
    M = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    np.fill_diagonal(M, 0.0)
    M[j, :] = M[:, j] = 0.0
    return M


def infer_order(axes, bits):
    """Ring order from <Z_a X_j Z_b> (strongly negative for ring neighbours a, b of j at g = -0.9)."""
    n = axes.shape[1]
    best = {}
    for j in range(n):
        M = zxz_matrix(axes, bits, j)
        a, b = np.unravel_index(np.argmin(M), M.shape)
        best[j] = (int(a), int(b), float(M[a, b]))
    nbr = {j: set() for j in range(n)}
    for j, (a, b, v) in best.items():
        if v < -0.2:
            nbr[j] |= {a, b}
            nbr[a].add(j)
            nbr[b].add(j)
    start = 0
    order = [start]
    while len(order) < n:
        cands = [x for x in nbr[order[-1]] if x not in order]
        if not cands:
            return None, best
        order.append(cands[0])
    return order, best


def chain_score(axes, bits, order):
    """Mean -<Z X Z> along consecutive chain triples (high is good) and the number of weak triples."""
    vals = []
    for i in range(len(order) - 2):
        a, j, b = order[i], order[i + 1], order[i + 2]
        sel = (axes[:, a] == 2) & (axes[:, j] == 0) & (axes[:, b] == 2)
        s = 1 - 2 * bits[sel][:, :, [a, j, b]].astype(float)
        vals.append(-(s[:, :, 0] * s[:, :, 1] * s[:, :, 2]).mean())
    vals = np.array(vals)
    return float(vals.mean()), int((vals < 0.3).sum()), vals


def load_file(path, n):
    if not path.exists():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        url = ZENODO.format(n=n)
        print(f"Downloading {url}", flush=True)
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            raise SystemExit(f"Download failed ({e}). Download N{n}.npz by hand from https://zenodo.org/records/20323161 "
                             f"into {path.parent}") from e
    return np.load(path)


def prepare(a):
    folder = a.out / "data"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "train.npz").exists():
        return
    f = load_file(a.data_dir / f"N{a.n}.npz", a.n)
    ax0, b0 = decode(f["g0"])                                        # g = -0.9: order reference
    rule = rule_order(a.n)
    inferred, best = infer_order(ax0, b0)
    s_rule = chain_score(ax0, b0, rule)
    s_inf = chain_score(ax0, b0, inferred) if inferred else (float("nan"), -1, None)
    use = inferred if inferred and s_inf[0] >= s_rule[0] else rule
    print(f"Ring order: inferred {'found' if inferred else 'NOT found'} (mean -<ZXZ> {s_inf[0]:.3f}, weak triples "
          f"{s_inf[1]}); survey rule (mean {s_rule[0]:.3f}, weak {s_rule[1]}); using "
          f"{'inferred' if use is inferred else 'rule'}", flush=True)
    gi = GS.index(a.g)
    axes, bits = decode(f[f"g{gi}"])
    axes, bits = axes[:, use], bits[:, :, use]
    s = 1 - 2 * bits.astype(float)
    mx = float(np.mean([s[axes[:, i] == 0][:, :, i].mean() for i in range(a.n)]))
    print(f"Sign check at g = {a.g}: mean <X_i> = {mx:.3f} (ideal state: "
          f"{_ideal_x(a.g):.3f}; strongly positive expected for g = 0.9)", flush=True)
    train, test = HJ.split(bits)
    tables = {f"train_L{k}": HJ.window_counts(axes, train, k) for k in (2, 3, 4)}
    for k in (2, 3, 4):
        if np.any(tables[f"train_L{k}"].sum(2) == 0):
            raise ValueError(f"Missing {k}-site settings in the training half")
    np.savez_compressed(folder / "train.npz", **tables)
    np.savez_compressed(folder / "test.npz", **{f"test_L{k}": HJ.window_counts(axes, test, k) for k in (2, 3, 4, 5)},
                        axes=axes, bits=test)
    G.save_mps(folder / "ideal-ground-state.npz", wolf_ring_mps(a.n, a.g))
    G.write_json(folder / "info.json", {"qubits": a.n, "g": a.g, "couplings": couplings(a.g),
                                        "bases": int(axes.shape[0]), "shots_per_basis": int(bits.shape[1]),
                                        "order_used": "inferred" if use is inferred else "rule", "order": [int(x) for x in use],
                                        "order_score_inferred": s_inf[:2] if inferred else None, "order_score_rule": s_rule[:2],
                                        "mean_X": mx, "source": "Fischer et al. arXiv:2510.25640; Zenodo 10.5281/zenodo.20323161"})


def _ideal_x(g):
    T = wolf_ring_mps(16, g)
    import families as F
    T = [np.asarray(t) for t in T]
    L, R = F._left_envs(T), F._right_envs(T)
    return float(F._expect(T, L, R, {8: F.PAULI["X"]}).real / F._expect(T, L, R, {0: np.eye(2)}).real)


def energy_lines(a):
    import families as F

    gzz, gx, gzxz = couplings(a.g)
    with np.load(a.out / "data" / "test.npz") as d:
        axes, bits = d["axes"], d["bits"]
    s = 1 - 2 * bits.astype(float)
    n = axes.shape[1]

    def data_term(sites, paulis):
        sel = np.all([axes[:, i] == p for i, p in zip(sites, paulis, strict=True)], axis=0)
        return np.prod(s[sel][:, :, sites], axis=2).mean()

    e_data = np.mean([-gzz * data_term([i, i + 1], [2, 2]) - gx * data_term([i], [0])
                      + gzxz * data_term([i, i + 1, i + 2], [2, 0, 2]) for i in range(1, n - 3)])

    def lines(models):
        out = ["", "Energy density (open-chain terms, sites 1..N-3), test shots vs models:",
               f"- measured on the device (test half): {e_data:.4f}"]
        for name, m in models.items():
            T = [np.asarray(t, dtype=complex) for t in m.tensors]
            L, R = F._left_envs(T), F._right_envs(T)
            nrm = F._expect(T, L, R, {0: np.eye(2)}).real
            X, Z = F.PAULI["X"], F.PAULI["Z"]
            e = np.mean([(-gzz * F._expect(T, L, R, {i: Z, i + 1: Z}) - gx * F._expect(T, L, R, {i: X})
                          + gzxz * F._expect(T, L, R, {i: Z, i + 1: X, i + 2: Z})).real / nrm for i in range(1, n - 3)])
            out.append(f"- {name}: {e:.4f}")
        return out
    return lines


def run_n(a):
    """Prepare, fit and score one chain length a.n (resumes finished fits)."""
    a.out = (Path("experiments") / "runs" / "hardware" / f"ibm-N{a.n}-g{a.g:g}-L{a.L}").resolve() \
        if not a.out_fixed else a.out_fixed
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    prepare(a)
    common = [sys.executable, str(Path(HJ.__file__).resolve()), "_run", "--hans", str(a.hans), "--L", str(a.L),
              "--bond", str(a.bond), "--overlap", str(a.overlap), "--passes", str(a.passes), "--iters", str(a.iters),
              "--central-iters", str(a.central_iters), "--out", str(a.out)]
    seeds = [int(x) for x in a.seeds.split(",")]
    widths = [int(x) for x in a.widths.split(",")]
    cmds = [(f"central-s{s}", [*common, "--arm", "central", "--seed", str(s)]) for s in seeds]
    cmds += [(f"relay{w}-s{s}", [*common, "--arm", "relay", "--width", str(w), "--seed", str(s)])
             for w in widths for s in seeds]
    cmds = [c for c in cmds if not (a.out / "runs" / c[0] / "fixed.json").exists()]
    print(f"N = {a.n}: {len(cmds)} fits, {a.jobs} at a time", flush=True)
    G.launch(cmds, a.jobs, 1, a.out / "logs")
    a.label, a.state = "IBM ibm_fez, Fischer et al. 2025", f"g={a.g:g}"
    a.ideal_name = "ideal ground state (exact)"
    a.extra_lines = energy_lines(a)
    HJ.score(a)
    print(f"N = {a.n}: total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


def scaling_summary(a, ns):
    """One table over chain lengths: accuracy per site and per window, energy error, compute, relay vs central."""
    import json
    rows = []
    for n in sorted(ns):
        folder = (Path("experiments") / "runs" / "hardware" / f"ibm-N{n}-g{a.g:g}-L{a.L}").resolve()
        if not (folder / "results.json").exists():
            continue
        res = {r["model"]: r for r in json.loads((folder / "results.json").read_text())}
        info = json.loads((folder / "data" / "info.json").read_text())
        ideal = res.get("ideal ground state (exact)")
        for arm in ["central"] + [f"relay{w}" for w in a.widths.split(",")]:
            fits = [r for name, r in res.items() if name.startswith(arm + "-s")]
            if not fits:
                continue
            secs = [json.loads((folder / "runs" / name / "fixed.json").read_text())["seconds"]
                    for name in res if name.startswith(arm + "-s")]
            rows.append({"N": n, "arm": arm,
                         "per_site_overlap": float(np.mean([r["per_site_overlap_with_ideal"] for r in fits])),
                         "overlap": float(np.mean([r["overlap_with_ideal"] for r in fits])),
                         "test_loss_excess": float(np.mean([r[f"test_nll_k{a.L}"] for r in fits]) - ideal[f"test_nll_k{a.L}"]),
                         "test_loss_excess_next": float(np.mean([r[f"test_nll_k{a.L + 1}"] for r in fits])
                                                        - ideal[f"test_nll_k{a.L + 1}"]),
                         "corr_rms": float(np.mean([r["corr_rms_all"] for r in fits])),
                         "seconds": float(np.mean(secs)), "order": info["order_used"],
                         "order_weak": info["order_score_inferred"][1] if info["order_used"] == "inferred"
                         else info["order_score_rule"][1], "mean_X": info["mean_X"]})
    lines = [f"REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), g = {a.g:g}, {a.L}-site windows, chain lengths "
             f"{ns}. Fits on training shots, scored on test shots. Per-site overlap = (overlap with the exact ideal "
             "state)^(1/N); the device state itself gets noisier with N (deeper circuits), so whole-state numbers fall "
             "for any method. Test-loss excess = model's held-out loss minus the exact ideal state's (negative: the model "
             "describes the device better than the ideal state does). Seconds: sequential relay (one stitcher at a time).",
             "", "| N | method | per-site overlap | overlap | test-loss excess, seen windows | larger windows | "
             "correlator RMS | seconds | ring order (weak triples) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['N']} | {r['arm']} | {r['per_site_overlap']:.5f} | {r['overlap']:.4f} | "
                     f"{r['test_loss_excess']:+.2e} | {r['test_loss_excess_next']:+.2e} | {r['corr_rms']:.4f} | "
                     f"{r['seconds']:.0f} | {r['order']} ({r['order_weak']}) |")
    out = (Path("experiments") / "runs" / "hardware" / f"ibm-scaling-g{a.g:g}-L{a.L}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "scaling.md").write_text("\n".join(lines) + "\n")
    G.write_json(out / "scaling.json", rows)
    print("\n" + "\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--data-dir", type=Path, default=Path("experiments") / "data" / "fischer2025")
    ap.add_argument("--n", type=int, default=80, choices=(16, 32, 48, 64, 80))
    ap.add_argument("--scan", help="comma list of chain lengths to run one after another, e.g. 16,32,48,64,80")
    ap.add_argument("--g", type=float, default=0.5, choices=GS)
    ap.add_argument("--L", type=int, default=3, choices=(2, 3, 4))
    ap.add_argument("--widths", default="8,12")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--bond", type=int, default=16)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--central-iters", type=int, default=20000)
    ap.add_argument("--rmax", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.data_dir = a.data_dir.resolve()
        a.out_fixed = a.out.resolve() if a.out else None
        ns = [int(x) for x in a.scan.split(",")] if a.scan else [a.n]
        if a.scan and a.out_fixed:
            raise SystemExit("--out cannot be combined with --scan")
        for n in ns:
            a.n = n
            run_n(a)
        if a.scan:
            scaling_summary(a, ns)


if __name__ == "__main__":
    main()

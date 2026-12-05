"""Real hardware data: 51 trapped ions, XXZ chain (Joshi et al., Nature 624, 539 (2023)).

Data: Zenodo 10.5281/zenodo.8279583 (CC-BY-4.0, DataUploadBWPaper.zip, 1.9 MB). Files
RawData/dataRawParam_{GS,ES}_Delta_{1,1p7}.mat:
  combdatasorted   (243, 201): column 0 = setting index, columns 1..200 = single-shot bitstrings as integers,
                   bit j (least significant = ion 1) is 1 for "bright" = outcome -1 along the measured axis;
  combtomohistory  (243, 51):  axis code per setting and ion, 1..6 = +X, -X, +Y, -Y, +Z, -Z.
The 243 settings are tomographically complete on every 5-ion window. Shots are split into a training half (even
shot columns) and a test half (odd columns) BEFORE anything is fitted. Fits see only the training half.

Fits (pure-state MPS, bond cap 16; the device state is mixed, so this is a pure-state approximation):
  central   one fit on all training windows (up to 20,000 iterations), data-built start;
  relay     cooperating stitchers, full boundary messages, widths given by --widths (default 8, 12).
Scoring needs no true state:
  held-out loss  average negative log-likelihood of the TEST shots on k-site windows, k = L (seen size) and
                 L+1 (larger, never used), for each fit and for the ideal XXZ ground state (DMRG) as reference;
  correlators    connected <P_i Q_j> on test shots at distance 1-20 versus each model (RMS error);
  overlaps       each fit with the ideal ground state (whole-state and per site) and relay with central.

Usage (repo root, integrated checkout):
  python benchmark/guo_yang/hardware_joshi.py --hans . --state GS_Delta_1 --L 3
The zip is downloaded to experiments/data/joshi2023/ if missing (or pass --zip PATH).
"""

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gy_benchmark as G  # noqa: E402

ZENODO = "https://zenodo.org/records/8279583/files/DataUploadBWPaper.zip?download=1"
STATES = ("GS_Delta_1", "GS_Delta_1p7", "ES_Delta_1", "ES_Delta_1p7")


# ---------------------------------------------------------------- data

def load_raw(zip_path, state):
    """Return (axes, bits): axes (243, N) in 0=X, 1=Y, 2=Z; bits (243, shots, N) with 0 = +1 along +axis."""
    import scipy.io as sio

    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(f"dataRawParam_{state}.mat"))
        m = sio.loadmat(io.BytesIO(z.read(name)))
    return convert(m["combdatasorted"], m["combtomohistory"])


def convert(datasorted, history):
    codes = np.asarray(history).astype(int)
    if codes.min() < 1 or codes.max() > 6:
        raise ValueError("Unexpected axis codes")
    n = codes.shape[1]
    vals = np.asarray(datasorted)[:, 1:]
    if np.any(vals != np.round(vals)) or vals.max() >= 2.0**53:
        raise ValueError("Bitstrings are not exact integers")
    vals = vals.astype(np.uint64)
    bits = ((vals[:, :, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(np.int8)
    axes = (codes - 1) // 2                       # 0 = X, 1 = Y, 2 = Z
    neg = ((codes - 1) % 2).astype(np.int8)       # 1 = measured along the negative axis
    return axes, bits ^ neg[:, None, :]           # outcome along the +axis; 0 = eigenvalue +1


def window_counts(axes, bits, k):
    """Counts shaped (N-k+1, 3^k, 2^k): setting index over 'XYZ' with the first qubit most significant (as
    window_fit.settings), outcome index with the first qubit most significant, bit 0 = eigenvalue +1."""
    nset, ns, n = bits.shape
    out = np.zeros((n - k + 1, 3**k, 2**k), dtype=np.int64)
    w3, w2 = 3 ** np.arange(k)[::-1], 2 ** np.arange(k)[::-1]
    for s in range(n - k + 1):
        sett = (axes[:, s:s + k] * w3).sum(1)
        res = (bits[:, :, s:s + k] * w2).sum(2)
        np.add.at(out[s], (np.repeat(sett, ns), res.ravel()), 1)
    return out


def split(bits):
    return bits[:, 0::2], bits[:, 1::2]


def prepare(a):
    """Trusted lab step: training and test count tables, plus the ideal XXZ ground state as reference."""
    folder = a.out / "data"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "train.npz").exists():
        return
    axes, bits = load_raw(a.zip, a.state)
    train, test = split(bits)
    n = axes.shape[1]
    tables = {f"train_L{k}": window_counts(axes, train, k) for k in (2, 3, 4)}
    tables.update({f"test_L{k}": window_counts(axes, test, k) for k in (2, 3, 4, 5)})
    for k in (2, 3, 4):
        if np.any(tables[f"train_L{k}"].sum(2) == 0):
            raise ValueError(f"Missing {k}-site settings in the training half")
    np.savez_compressed(folder / "train.npz", **{k: v for k, v in tables.items() if k.startswith("train")})
    np.savez_compressed(folder / "test.npz", **{k: v for k, v in tables.items() if k.startswith("test")},
                        axes=axes, bits=test)
    s = 1 - 2 * bits.astype(float)                       # sanity check of the file conventions
    nn = {P: float(np.mean([(s[(axes[:, i] == q) & (axes[:, i + 1] == q)][:, :, i] *
                             s[(axes[:, i] == q) & (axes[:, i + 1] == q)][:, :, i + 1]).mean()
                            for i in range(n - 1)])) for q, P in enumerate("XYZ")}
    print("Nearest-neighbour <XX>, <YY>, <ZZ> on all shots:", {k: round(v, 3) for k, v in nn.items()},
          "(Heisenberg-like ground state: about equal and negative)", flush=True)
    import families
    delta = 1.0 if a.state.endswith("Delta_1") else 1.7
    ref, info = families.xxz(n, delta)
    G.save_mps(folder / "ideal-ground-state.npz", ref)
    G.write_json(folder / "info.json", {"state": a.state, "qubits": n, "settings": int(axes.shape[0]),
                                        "shots_per_setting": int(bits.shape[1]), "train_shots": int(train.shape[1]),
                                        "test_shots": int(test.shape[1]), "delta": delta, "ideal": info, "nearest_neighbour_correlations": nn,
                                        "source": "Joshi et al. Nature 624, 539 (2023); Zenodo 10.5281/zenodo.8279583"})


# ---------------------------------------------------------------- fits (training half only)

def run_one(a, arm, width, seed):
    import comm_test as C

    from quantum_swarms.constructive_init import initialize_from_counts
    from quantum_swarms.window_fit import fit_global

    folder = a.out / "runs" / f"{arm}{width if arm == 'relay' else ''}-s{seed}"
    if (folder / "fixed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(a.out / "data" / "train.npz") as d:
        counts = d[f"train_L{a.L}"].astype(float)
    start, _ = initialize_from_counts(counts, bond=a.bond, seed=seed,
                                      retained_rank=4 if a.L >= 3 else None, max_sweeps=4)
    t0 = time.monotonic()
    if arm == "central":
        chain, info = fit_global([np.array(t, copy=True) for t in start], counts,
                                 maxiter=a.central_iters, maxfun=int(1.2 * a.central_iters))
        meta = {"nit": info.get("nit"), "cap_reached": info.get("iteration_cap_reached")}
        chain = list(chain)
    else:
        args = argparse.Namespace(width=width, overlap=a.overlap, passes=a.passes, iters=a.iters, gauge="original",
                                  tol=getattr(a, "tol", None))
        chain, meta = C.metered_relay(start, counts, a.bond, 64, args)     # full messages (rank = bond)
    G.save_mps(folder / "candidate.npz", chain)
    G.write_json(folder / "fixed.json", {"arm": arm, "width": width, "seed": seed, "L": a.L,
                                         "seconds": time.monotonic() - t0, **meta,
                                         "sha256": G.sha(folder / "candidate.npz"), "test_data_accessed": False})
    print(f"{arm} {width} s{seed}: done", flush=True)


# ---------------------------------------------------------------- scoring (after freezing)

def nll(probs, counts):
    return float(-(counts * np.log(np.clip(probs, 1e-12, None))).sum() / counts.sum())


def data_correlators(axes, bits, rmax):
    """Connected <P_i Q_j> from shots, averaged over i, for distance r and Pauli pair; also per-pair values."""
    s = 1 - 2 * bits.astype(float)                        # +1 / -1
    n = axes.shape[1]
    m = {(i, P): s[axes[:, i] == P][:, :, i].mean() for i in range(n) for P in range(3) if (axes[:, i] == P).any()}
    out = {}
    for r in range(1, rmax + 1):
        for P in range(3):
            for Q in range(3):
                vals = []
                for i in range(n - r):
                    sel = (axes[:, i] == P) & (axes[:, i + r] == Q)
                    if not sel.any():
                        continue
                    a_i = s[sel, :, i].ravel()
                    a_j = s[sel, :, i + r].ravel()
                    vals.append((i, (a_i * a_j).mean() - m[(i, P)] * m[(i + r, Q)]))
                if vals:
                    out[(r, P, Q)] = vals
    return out


def model_correlators(tensors, pairs):
    """Same quantities as model_correlators_slow, but each left environment carrying P_i is walked to the right
    once (cost ~ n * 3 * rmax contractions instead of ~ n^2 * 9 * rmax)."""
    import families as F

    T = [np.asarray(t, dtype=complex) for t in tensors]
    n = len(T)
    L, R = F._left_envs(T), F._right_envs(T)
    norm = float(np.einsum("ab,ab->", L[n], R[n]).real)
    ops = [F.PAULI[x] for x in "XYZ"]
    rmax = max(r for r, _, _ in pairs)

    def step(env, i, op=None):
        x = np.tensordot(env, T[i], (0, 0))                      # (b, s, c)
        if op is not None:
            x = np.tensordot(x, op, (1, 1)).transpose(0, 2, 1)   # (b, t, c): ket -> op ket
        return np.tensordot(x, T[i].conj(), ((0, 1), (0, 1)))    # (c, d)

    one = {(i, P): float(np.einsum("ab,ab->", step(L[i], i, ops[P]), R[i + 1]).real) / norm
           for i in range(n) for P in range(3)}
    two = {}
    for i in range(n - 1):
        for P in range(3):
            env = step(L[i], i, ops[P])
            for r in range(1, min(rmax, n - 1 - i) + 1):
                j = i + r
                for Q in range(3):
                    two[(i, r, P, Q)] = float(np.einsum("ab,ab->", step(env, j, ops[Q]), R[j + 1]).real) / norm
                env = step(env, j)
    return {(r, P, Q): [(i, two[(i, r, P, Q)] - one[(i, P)] * one[(i + r, Q)]) for i, _ in vals]
            for (r, P, Q), vals in pairs.items()}


def model_correlators_slow(tensors, pairs):
    import families as F

    T = [np.asarray(t, dtype=complex) for t in tensors]
    L, R = F._left_envs(T), F._right_envs(T)
    norm = F._expect(T, L, R, {0: np.eye(2)}).real
    ops = [F.PAULI[x] for x in "XYZ"]
    one = {(i, P): F._expect(T, L, R, {i: ops[P]}).real / norm for i in range(len(T)) for P in range(3)}
    res = {}
    for (r, P, Q), vals in pairs.items():
        res[(r, P, Q)] = [(i, F._expect(T, L, R, {i: ops[P], i + r: ops[Q]}).real / norm - one[(i, P)] * one[(i + r, Q)])
                          for i, _ in vals]
    return res


def score(a):

    with np.load(a.out / "data" / "test.npz") as d:
        test = {k: d[f"test_L{k}"].astype(float) for k in (2, 3, 4, 5)}
        axes, bits = d["axes"], d["bits"]
    ideal = G.load_mps(a.out / "data" / "ideal-ground-state.npz")
    models = {getattr(a, "ideal_name", "ideal XXZ ground state"): ideal}
    for f in sorted((a.out / "runs").glob("*/fixed.json")):
        fixed = json.loads(f.read_text())
        if G.sha(f.parent / "candidate.npz") != fixed["sha256"]:
            raise ValueError(f"Frozen candidate changed: {f.parent}")
        models[f.parent.name] = G.load_mps(f.parent / "candidate.npz")
    ks = [a.L, a.L + 1]
    pairs = data_correlators(axes, bits, a.rmax)
    data_c = {key: np.array([v for _, v in vals]) for key, vals in pairs.items()}
    rows = []
    for name, m in models.items():
        row = {"model": name}
        for k in ks:
            row[f"test_nll_k{k}"] = nll(G.exact_tables(m, k)[0], test[k])
        mc = model_correlators(m.tensors, pairs)
        diffs = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs])
        far = np.concatenate([np.array([v for _, v in mc[key]]) - data_c[key] for key in pairs if key[0] >= 5])
        row["corr_rms_all"] = float(np.sqrt(np.mean(diffs**2)))
        row["corr_rms_far"] = float(np.sqrt(np.mean(far**2)))
        f_ideal = ideal.fidelity(m)
        row["overlap_with_ideal"] = f_ideal
        row["per_site_overlap_with_ideal"] = float(f_ideal ** (1 / ideal.n)) if f_ideal > 0 else 0.0
        rows.append(row)
    # noise floor: two quarters of the test shots give two estimates; standard error of the test-half value is
    # about RMS(q1 - q2) / 2
    q1 = data_correlators(axes, bits[:, 0::2], a.rmax)
    q2 = data_correlators(axes, bits[:, 1::2], a.rmax)
    se = float(np.sqrt(np.mean(np.concatenate([(np.array([v for _, v in q1[key]]) - np.array([v for _, v in q2[key]])) ** 2
                                               for key in q1]))) / 2)
    agree = {f"central-s0 vs {x}": models["central-s0"].fidelity(models[x])
             for x in models if x.startswith("relay") and x.endswith("-s0") and "central-s0" in models}
    lines = [f"REAL HARDWARE DATA ({getattr(a, 'label', 'Joshi et al. 2023')}), state {a.state}, {ideal.n} qubits; fits on the training half "
             f"({a.L}-site windows), scored on the test half. Pure-state MPS models of a mixed device state.", "",
             "| model | test loss, " + " | test loss, ".join(f"{k}-site" for k in ks)
             + " | correlator RMS error (all) | (distance >= 5) | overlap with ideal ground state | per site |",
             "|---|" + "---|" * len(ks) + "---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | " + " | ".join(f"{r[f'test_nll_k{k}']:.5f}" for k in ks)
                     + f" | {r['corr_rms_all']:.4f} | {r['corr_rms_far']:.4f} | {r['overlap_with_ideal']:.4f} | "
                     f"{r['per_site_overlap_with_ideal']:.5f} |")
    lines += getattr(a, "extra_lines", lambda m: [])(models)
    lines += ["", f"Noise floor: standard error of a measured test-half correlator about {se:.4f} (a model that is "
              "right up to shot noise has RMS error near this value).",
              "Overlaps between fits (seed 0): " + ", ".join(f"{k} {v:.4f}" for k, v in agree.items())]
    text = "\n".join(lines) + "\n"
    (a.out / "summary.md").write_text(text)
    G.write_json(a.out / "results.json", rows)
    print("\n" + text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_run"))
    ap.add_argument("--hans", type=Path, default=G.REPOSITORY_ROOT)
    ap.add_argument("--zip", type=Path, default=Path("experiments") / "data" / "joshi2023" / "DataUploadBWPaper.zip")
    ap.add_argument("--state", choices=STATES, default="GS_Delta_1")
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
    ap.add_argument("--arm")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    G.use_hans(a.hans)
    with G.two_site_windows():
        os.environ["JAX_PLATFORMS"] = "cpu"
        a.out = (a.out or Path("experiments") / "runs" / "hardware" / f"joshi-{a.state}-L{a.L}").resolve()
        if a.action == "_run":
            return run_one(a, a.arm, a.width, a.seed)
        if not a.zip.exists():
            import urllib.request
            a.zip.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {ZENODO}", flush=True)
            try:
                urllib.request.urlretrieve(ZENODO, a.zip)
            except Exception as e:
                raise SystemExit(f"Download failed ({e}). Download the zip by hand from https://zenodo.org/records/8279583 "
                                 f"and put it at {a.zip}") from e
        a.out.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        prepare(a)
        common = [sys.executable, str(Path(__file__).resolve()), "_run", "--hans", str(a.hans), "--zip", str(a.zip),
                  "--state", a.state, "--L", str(a.L), "--bond", str(a.bond), "--overlap", str(a.overlap),
                  "--passes", str(a.passes), "--iters", str(a.iters), "--central-iters", str(a.central_iters),
                  "--out", str(a.out)]
        seeds = [int(x) for x in a.seeds.split(",")]
        widths = [int(x) for x in a.widths.split(",")]
        cmds = [(f"central-s{s}", [*common, "--arm", "central", "--seed", str(s)]) for s in seeds]
        cmds += [(f"relay{w}-s{s}", [*common, "--arm", "relay", "--width", str(w), "--seed", str(s)])
                 for w in widths for s in seeds]
        cmds = [c for c in cmds if not (a.out / "runs" / c[0] / "fixed.json").exists()]
        print(f"{len(cmds)} fits, {a.jobs} at a time", flush=True)
        G.launch(cmds, a.jobs, 1, a.out / "logs")
        score(a)
        print(f"total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


if __name__ == "__main__":
    main()

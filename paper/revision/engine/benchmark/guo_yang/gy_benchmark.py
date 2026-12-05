"""Same state, same data: Quantum Swarm recipe vs Grad-LPDO on the critical Ising chain.

Benchmark from Y. Guo and S. Yang, "Quantum state tomography with locally purified density
operators and local measurements", Commun. Phys. 7, 322 (2024), Fig. 1:
  target  ground state of H = -sum_i Z_i Z_{i+1} + g sum_i X_i, g = 1 (critical), open chain,
          computed as an MPS with D0 = 16 by DMRG (their "standard variational method");
  data    exact L-site reduced density matrices of the target (no shot noise);
  method  Grad-LPDO: minimise sum_i ||sigma_i - rho_i||_F^2 over an LPDO with Adam
          (xi1 = xi2 = 0.8, eps = 1e-8), starting from the paramagnetic g -> +inf state.
Their data and code are "available on reasonable request" only, so both are regenerated here
from the published definitions. For pure targets the LPDO with Kraus dimension 1 is an MPS,
which is what this re-implementation fits (labelled `gradlpdo`, our implementation).

Both methods always receive the SAME data for the same (N, data kind, L, seed):
  exact   probabilities of every Pauli setting on every L-site window, computed from the target
          (Grad-LPDO uses the equivalent exact reduced density matrices);
  shots   every copy reads all qubits, each in its own Pauli direction (3^L periodic patterns,
          `copies` per pattern); Grad-LPDO gets the reduced density matrices estimated from these
          counts, the Quantum Swarm recipe gets the counts.
Quantum Swarm recipe = data-built start, one relay pass (stitchers on overlapping stretches),
long final fit (Hans's modules, research/rathin/hans100). Arms: `qs` uses the state's declared
symmetries (real, global spin flip, reflection), `qs-noprior` uses none, like Grad-LPDO.
L = 2 is their Fig. 1 setting; The integrated driver explicitly opts into scoped 2-site validation here.

Truth wall: fitting tasks read only their data files. The target is opened again only after
every candidate is frozen, to score whole-state fidelity |<target|candidate>|^2.

Usage (repo root, integrated checkout, see benchmark/guo_yang/README.md):
  python benchmark/guo_yang/gy_benchmark.py --hans .            # full default grid
  python benchmark/guo_yang/gy_benchmark.py --hans . --ns 10,14 --quick   # smoke test
Rerunning resumes; finished pieces are skipped.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(UTC).isoformat()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def write_json(path, data):
    """Serialize finite results atomically; invalid results cannot replace evidence."""
    payload = json.dumps(data, indent=1, default=_json_default, allow_nan=False) + "\n"
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def use_hans(hans=None):
    """Resolve this checkout by default; reject mixing already imported checkouts.

    Historical results belong to their recorded complete source checkout. A
    historical checkout predating the scoped two-site API must use its original
    driver rather than mixing old modules into this integrated driver.
    """
    hans = Path(hans if hans is not None else REPOSITORY_ROOT).resolve()
    for sub in ("src", "scripts/hans"):
        if not (hans / sub).is_dir():
            raise SystemExit(f"Research checkout not found: {hans / sub}")
    package = sys.modules.get("quantum_swarms")
    if package is not None and not Path(package.__file__).resolve().is_relative_to(hans / "src"):
        raise RuntimeError("quantum_swarms is already imported from a different checkout; "
                           "start a fresh process with the requested source")
    for sub in ("src", "scripts/hans"):
        location = str(hans / sub)
        if location not in sys.path:
            sys.path.insert(0, location)
    return hans


@contextmanager
def two_site_windows():
    """Opt in explicitly, restoring historical width checks even after failure."""
    try:
        from quantum_swarms._window_widths import allow_two_site_windows
    except ImportError as error:
        raise RuntimeError("This driver requires the integrated scoped two-site API. "
                           "Use the recorded original driver for an older frozen checkout.") from error
    with allow_two_site_windows():
        yield


def save_mps(path, tensors):
    np.savez_compressed(path, **{f"site_{i}": np.asarray(t) for i, t in enumerate(tensors)})


def load_mps(path):
    from quantum_swarms.physics import MPS

    with np.load(path) as saved:
        return MPS([saved[f"site_{i}"].copy() for i in range(len(saved.files))])


# ============================================================ target (trusted)

def make_target(n, g, d0):
    """Ground state of H = -sum Z Z + g sum X (their eq. 7, open chain) as an MPS, bond <= d0."""
    import quimb.tensor as qtn

    builder = qtn.SpinHam1D(S=0.5, cyclic=False)   # spin-1/2 operators: S = sigma / 2
    builder += -4.0, "Z", "Z"                        # -4 Sz Sz = -Z Z
    builder += 2.0 * g, "X"                          # 2 g Sx = g X
    dmrg = qtn.DMRG2(builder.build_mpo(n), bond_dims=[4, 8, d0], cutoffs=1e-12,
                     p0=qtn.MPS_computational_state("0" * n))
    converged = dmrg.solve(tol=1e-10, max_sweeps=40, verbosity=0)
    state = dmrg.state
    state.normalize()
    arrays = []
    for i in range(n):
        idx = ([state.bond(i - 1, i)] if i else []) + [state.site_ind(i)]
        idx += [state.bond(i, i + 1)] if i < n - 1 else []
        left = state.bond_size(i - 1, i) if i else 1
        right = state.bond_size(i, i + 1) if i < n - 1 else 1
        arrays.append(np.asarray(state[i].transpose(*idx).data).reshape(left, 2, right))
    return arrays, {"energy": float(np.real(dmrg.energy)), "converged": bool(converged),
                    "max_bond": max(max(a.shape[0], a.shape[2]) for a in arrays)}


def settings(k):
    from itertools import product
    return ["".join(s) for s in product("XYZ", repeat=k)]


def exact_tables(target, k):
    """Exact Born probabilities, shape (N-k+1, 3^k, 2^k), and exact k-site density matrices."""
    from quantum_swarms.physics import probabilities

    rdms = np.array([target.rdm(w, width=k) for w in range(target.n - k + 1)])
    probs = np.array([[probabilities(r, s) for s in settings(k)] for r in rdms])
    return probs, rdms


def shot_tables(target, k, copies, seed):
    """Every copy reads all qubits in one of the 3^k periodic Pauli patterns."""
    from quantum_swarms.constructive_init import reconstruct_local_rdms
    from quantum_swarms.parallel_readout import FullRegisterLab, marginal_counts, periodic_patterns

    patterns = periodic_patterns(target.n, k)
    lab = FullRegisterLab(target, len(patterns) * copies,
                          int(np.random.SeedSequence([seed, k, 7311]).generate_state(1)[0]))
    counts = np.zeros((target.n - k + 1, 3**k, 2**k), dtype=np.int64)
    for pattern in patterns:
        counts += marginal_counts(lab.measure(pattern, copies)["bits"], pattern, k)
    rdms, _ = reconstruct_local_rdms(counts)
    return counts, np.asarray(rdms), lab.shots_used


def prepare(out, n, g, d0, kinds, ls, seeds, copies):
    """Trusted lab step: target plus every data table. No fitting, no scoring."""
    tdir = out / f"N{n}"
    tdir.mkdir(parents=True, exist_ok=True)
    tpath = tdir / "trusted-target.npz"
    if not tpath.exists():
        t0 = time.monotonic()
        arrays, info = make_target(n, g, d0)
        save_mps(tpath, arrays)
        write_json(tdir / "trusted-target.json", {**info, "n": n, "g": g, "d0": d0,
                                                  "hamiltonian": "-sum Z_i Z_{i+1} + g sum X_i, open (Guo-Yang eq. 7)",
                                                  "seconds": time.monotonic() - t0})
    target = load_mps(tpath)
    for kind in kinds:
        for k in ls:
            for seed in (seeds if kind == "shots" else [0]):
                path = tdir / f"data-{kind}-L{k}-s{seed}.npz"
                if path.exists():
                    continue
                if kind == "exact":
                    probs, rdms = exact_tables(target, k)
                    arrays = {"rdms": rdms, "counts": probs * copies}
                    meta = {"kind": "exact", "note": "counts = exact probabilities x copies per setting"}
                else:
                    counts, rdms, used = shot_tables(target, k, copies, seed)
                    arrays = {"rdms": rdms, "counts": counts}
                    meta = {"kind": "shots", "physical_copies": used, "copies_per_pattern": copies}
                np.savez_compressed(path, **arrays)
                write_json(path.with_suffix(".json"), {**meta, "n": n, "L": k, "seed": seed,
                                                       "sha256": sha(path)})


# ============================================================ learners (no target access)

def gradlpdo(rdms, n, bond, L, budgets, lr, seed, device):
    """Grad-LPDO for a pure target (Kraus dimension 1 = MPS), Adam on the local loss."""
    import jax
    import jax.numpy as jnp
    import optax

    jax.config.update("jax_enable_x64", True)
    D = bond
    dims = [min(D, 2**i, 2 ** (n - i)) for i in range(n + 1)]
    mask = np.zeros((n, D, 2, D))
    for i in range(n):
        mask[i, : dims[i], :, : dims[i + 1]] = 1.0
    rng = np.random.default_rng(seed)
    a0 = np.zeros((n, D, 2, D), dtype=complex)
    a0[:, 0, :, 0] = np.array([1.0, -1.0]) / np.sqrt(2)   # paramagnetic g -> +inf state |-...->
    a0 += 1e-3 * (rng.normal(size=a0.shape) + 1j * rng.normal(size=a0.shape))
    a0 *= mask
    params = {"re": jnp.asarray(a0.real), "im": jnp.asarray(a0.imag)}
    mask_j, sigma = jnp.asarray(mask), jnp.asarray(rdms)
    W = n - L + 1
    e0 = jnp.zeros((D, D), dtype=complex).at[0, 0].set(1.0)

    def loss(p):
        A = (p["re"] + 1j * p["im"]) * mask_j

        def lstep(env, a):
            return jnp.einsum("ab,asr,bst->rt", env, a, a.conj()), env

        def rstep(env, a):
            return jnp.einsum("asr,bst,rt->ab", a, a.conj(), env), env

        _, lefts = jax.lax.scan(lstep, e0, A)               # lefts[i]: sites < i
        _, rights = jax.lax.scan(rstep, e0, A[::-1])
        rights = rights[::-1]                               # rights[i]: sites > i

        def rho(w):
            blk = jax.lax.dynamic_slice(A, (w, 0, 0, 0), (L, D, 2, D))
            ket = blk[0]
            for j in range(1, L):
                ket = jnp.einsum("aIr,rsb->aIsb", ket, blk[j]).reshape(D, 2 ** (j + 1), D)
            r = jnp.einsum("ab,aIr,bJs,rs->IJ", lefts[w], ket, ket.conj(), rights[w + L - 1])
            return r / jnp.trace(r)

        diff = jax.vmap(rho)(jnp.arange(W)) - sigma
        return jnp.sum(jnp.abs(diff) ** 2)

    opt = optax.adam(lr, b1=0.8, b2=0.8, eps=1e-8)
    state = opt.init(params)

    @jax.jit
    def step(p, s):
        val, grad = jax.value_and_grad(loss)(p)
        upd, s = opt.update(grad, s, p)
        return optax.apply_updates(p, upd), s, val

    out, history, t0, done = [], [], time.monotonic(), 0
    for budget in sorted(budgets):
        while done < budget:
            params, state, val = step(params, state)
            done += 1
            if done % 100 == 0 or done == 1:
                history.append((done, float(val)))
        A = np.asarray((params["re"] + 1j * params["im"]) * mask_j)
        tensors = [A[i, : dims[i], :, : dims[i + 1]] for i in range(n)]
        out.append({"steps": budget, "tensors": tensors, "loss": float(loss(params)),
                    "seconds": time.monotonic() - t0})
    return out, history


def qs_recipe(counts, bond, seed, priors, maxiter):
    """Quantum Swarm recipe on count weights (Hans's modules, research/rathin/hans100)."""
    import real_mps_fit

    from quantum_swarms.constructive_init import initialize_from_counts
    from quantum_swarms.window_fit import fit_global, fit_relay, transform_counts

    t0 = time.monotonic()
    data = transform_counts(counts, real=True, spin_flip=True, reflection=True) if priors else counts
    k = int(np.log2(counts.shape[2]))
    init, _ = initialize_from_counts(data, bond=bond, seed=seed,
                                     retained_rank=4 if k >= 3 else None, max_sweeps=4)
    if priors:
        proj, _ = real_mps_fit.real_projection(list(init))
        init, _ = real_mps_fit.compress_real(proj, bond)
    tensors, relay = fit_relay(init, data, passes=1, maxiter=50, maxfun=90, hard_real=priors)
    tensors, final = fit_global(tensors, data, maxiter=maxiter, maxfun=int(1.2 * maxiter),
                                hard_real=priors)
    return list(tensors), {"seconds": time.monotonic() - t0, "final_iterations": final.get("nit"),
                           "cap_reached": final.get("iteration_cap_reached")}


def relay_vs_central(counts, bond, seed, priors, args):
    """Cooperative-only finish vs one all-data fit, same data-built start, matched compute.

    Relay: stitchers on overlapping stretches (width x overlap); each sees only the windows inside
    its stretch plus boundary summaries of the current shared state; repeated passes, no all-data
    fit. Central: one fit on all the data, given the same compute, counted as sites touched x
    gradient evaluations (the relay's halo sites, the central fit's whole chain)."""
    import real_mps_fit

    from quantum_swarms.constructive_init import initialize_from_counts
    from quantum_swarms.window_fit import fit_global, fit_relay, transform_counts

    k = int(np.log2(counts.shape[2]))
    n = counts.shape[0] + k - 1
    data = transform_counts(counts, real=True, spin_flip=True, reflection=True) if priors else counts
    init, _ = initialize_from_counts(data, bond=bond, seed=seed,
                                     retained_rank=4 if k >= 3 else None, max_sweeps=4)
    if priors:
        proj, _ = real_mps_fit.real_projection(list(init))
        init, _ = real_mps_fit.compress_real(proj, bond)
    start = [np.array(t, copy=True) for t in init]
    t0 = time.monotonic()
    relay_t, relay = fit_relay(start, data, width=args.relay_width, overlap=args.relay_overlap,
                               passes=args.relay_passes, maxiter=args.relay_iters,
                               maxfun=int(1.5 * args.relay_iters), hard_real=priors)
    relay_s = time.monotonic() - t0
    budget = max(1, int(relay["site_gradient_proxy"] // n))  # all-data gradient evaluations
    t0 = time.monotonic()
    central_t, central = fit_global([np.array(t, copy=True) for t in init], data, maxiter=budget,
                                    maxfun=budget, hard_real=priors)
    central_s = time.monotonic() - t0
    return [("relay", list(relay_t), {"seconds": relay_s, "work": relay["site_gradient_proxy"],
                                      "stretches": relay["plan"], "passes": args.relay_passes,
                                      "max_windows_seen": max(len(t["windows"]) for t in relay["turns"])}),
            ("central", list(central_t), {"seconds": central_s,
                                          "work": central.get("site_gradient_proxy", n * central.get("njev", 0)),
                                          "gradient_budget": budget, "nit": central.get("nit")}),
            ("start", start, {"seconds": 0.0, "work": 0})]


def fit_task(out, task, args):
    """One frozen candidate (or one per step budget). Reads only its data file."""
    folder = out / "fits" / task["name"]
    if (folder / "fixed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(out / f"N{task['n']}" / f"data-{task['kind']}-L{task['L']}-s{task['seed']}.npz") as d:
        data = {k: d[k].copy() for k in d.files}
    records = []
    if task["method"] == "gradlpdo":
        # learning rate: short trial of each, lowest loss wins (never fidelity); then full budget
        trials = []
        for lr in args.gl_lrs:
            o, _ = gradlpdo(data["rdms"], task["n"], task["bond"], task["L"], [args.gl_trial],
                            lr, task["seed"], args.device)
            trials.append((o[-1]["loss"], lr))
        lr = min(trials)[1]
        outs, hist = gradlpdo(data["rdms"], task["n"], task["bond"], task["L"], args.gl_steps,
                              lr, task["seed"], args.device)
        write_json(folder / "lr-trials.json", [{"lr": b, "loss": a} for a, b in trials])
        for o in outs:
            name = f"candidate-steps{o['steps']}.npz"
            save_mps(folder / name, o["tensors"])
            records.append({"candidate": name, "steps": o["steps"], "loss": o["loss"],
                            "seconds": o["seconds"], "lr": lr, "sha256": sha(folder / name)})
        write_json(folder / "loss-history.json", hist)
    elif task["method"] in ("pair", "pair-noprior"):
        for label, tensors, info in relay_vs_central(data["counts"], task["bond"], task["seed"],
                                                     task["method"] == "pair", args):
            name = f"candidate-{label}.npz"
            save_mps(folder / name, tensors)
            records.append({"candidate": name, "label": label, **info, "sha256": sha(folder / name)})
    else:
        tensors, info = qs_recipe(data["counts"], task["bond"], task["seed"],
                                  task["method"] == "qs", args.qs_maxiter)
        save_mps(folder / "candidate.npz", tensors)
        records.append({"candidate": "candidate.npz", **info, "sha256": sha(folder / "candidate.npz")})
    write_json(folder / "fixed.json", {**task, "candidates": records, "frozen_at_utc": now(),
                                       "target_accessed": False})
    print(f"{task['name']}: done", flush=True)


# ============================================================ driver

def tasks_for(args):
    tasks = []
    for n in args.ns:
        for kind in args.kinds:
            for L in args.ls:
                for seed in (args.seeds if kind == "shots" else args.exact_seeds):
                    for bond in args.bonds:
                        methods = ["gradlpdo", "qs", "qs-noprior", "pair", "pair-noprior"]
                        for m in methods:
                            if m not in args.methods:
                                continue
                            tasks.append({"name": f"N{n}-{kind}-L{L}-s{seed}-{m}-D{bond}", "n": n,
                                          "kind": kind, "L": L, "seed": seed, "method": m,
                                          "bond": bond})
    return tasks


def launch(cmds, jobs, threads, logs):
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), XLA_PYTHON_CLIENT_PREALLOCATE="false")
    waiting, active, failed = list(cmds), [], []
    while waiting or active:
        while waiting and len(active) < jobs:
            name, cmd = waiting.pop(0)
            log = open(logs / f"{name}.log", "w")
            active.append((name, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT),
                           log, time.monotonic()))
        still = []
        for name, proc, log, t0 in active:
            if proc.poll() is None:
                still.append((name, proc, log, t0))
                continue
            log.close()
            print(f"  {name}: {'done' if proc.returncode == 0 else 'FAILED'} "
                  f"{time.monotonic() - t0:.0f} s", flush=True)
            if proc.returncode:
                failed.append(name)
        active = still
        time.sleep(0.5)
    if failed:
        raise SystemExit(f"{len(failed)} tasks failed (see {logs}): {failed[:5]}")


def score(out, tasks):
    """Privileged referee, after every candidate is frozen."""
    rows = []
    targets = {}
    for t in tasks:
        fixed = json.loads((out / "fits" / t["name"] / "fixed.json").read_text())
        if t["n"] not in targets:
            targets[t["n"]] = load_mps(out / f"N{t['n']}" / "trusted-target.npz")
        for rec in fixed["candidates"]:
            path = out / "fits" / t["name"] / rec["candidate"]
            if sha(path) != rec["sha256"]:
                raise ValueError(f"Frozen candidate changed: {path}")
            cand = load_mps(path)
            method = t["method"] + (f":{rec['label']}" if rec.get("label") else "")
            rows.append({**{k: t[k] for k in ("n", "kind", "L", "seed", "bond")}, "method": method,
                         "work": rec.get("work", ""),
                         "steps": rec.get("steps", ""), "lr": rec.get("lr", ""),
                         "loss": rec.get("loss", ""), "seconds": round(rec["seconds"], 2),
                         "fidelity": targets[t["n"]].fidelity(cand)})
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # summary: mean over seeds; Grad-LPDO at its largest step budget
    groups = {}
    for r in rows:
        if r["method"] == "gradlpdo" and r["steps"] != max(x["steps"] for x in rows
                                                            if x["method"] == "gradlpdo"):
            continue
        groups.setdefault((r["n"], r["kind"], r["L"], r["bond"], r["method"]), []).append(r)
    lines = ["| N | data | L | bond | method | fidelity (mean, min-max) | runs | mean seconds |",
             "|---|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        f = [g["fidelity"] for g in groups[key]]
        s = [g["seconds"] for g in groups[key]]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | "
                     f"{np.mean(f):.4f} ({min(f):.4f}-{max(f):.4f}) | {len(f)} | {np.mean(s):.0f} |")
    text = "\n".join(lines)
    (out / "summary.md").write_text("SIMULATED. Critical Ising (g=1, open), target D0=16.\n\n" + text + "\n")
    print("\n" + text, flush=True)


# Guo-Yang Fig. 1d, Grad-LPDO "maximal fidelity during iterations" (red), D = D0 = 16, L = 2,
# exact data. Read off the published figure (about +/-0.002). Note: maximal over the iteration
# trajectory, i.e. chosen with knowledge of the true state; our numbers are frozen endpoints.
PUBLISHED_FIG1D = {10: 0.991, 12: 0.986, 14: 0.981, 16: 0.974, 18: 0.967, 20: 0.960, 22: 0.952}


def paper_table(out):
    rows = list(csv.DictReader(open(out / "results.csv")))
    lines = ["| N | Grad-LPDO, published (Fig. 1d) | Quantum Swarm, no symmetries | Quantum Swarm, with symmetries |",
             "|---|---|---|---|"]
    for n in sorted(PUBLISHED_FIG1D):
        def pick(m, n=n):
            return [float(r["fidelity"]) for r in rows if int(r["n"]) == n and r["method"] == m
                          and r["kind"] == "exact" and int(r["L"]) == 2 and int(r["bond"]) == 16]
        a, b = pick("qs-noprior"), pick("qs")
        if a or b:
            lines.append(f"| {n} | {PUBLISHED_FIG1D[n]:.3f} | {np.mean(a):.4f} | {np.mean(b):.4f} |")
    text = ("Same state (critical Ising, -ZZ + X, open, D0 = 16), same data (exact 2-site density "
            "matrices), same bond 16. SIMULATED.\nPublished values read off their Fig. 1d (+/-0.002) "
            "and are the best fidelity along their optimisation, picked with the true state known; "
            "ours are frozen endpoints scored once.\n\n" + "\n".join(lines) + "\n")
    (out / "paper-fig1-comparison.md").write_text(text)
    print("\n" + text, flush=True)


def relay_table(out):
    rows = list(csv.DictReader(open(out / "results.csv")))
    def get(n, m):
        return [r for r in rows if int(r["n"]) == n and r["method"] == m]
    lines = ["| N | Grad-LPDO, published | start (built from data) | relay only, no symmetries | central, same compute, no symmetries | relay only, symmetries | central, same compute, symmetries |",
             "|---|---|---|---|---|---|---|"]
    for n in sorted(PUBLISHED_FIG1D):
        cells = []
        for m in ("pair-noprior:start", "pair-noprior:relay", "pair-noprior:central", "pair:relay", "pair:central"):
            r = get(n, m)
            cells.append(f"{np.mean([float(x['fidelity']) for x in r]):.4f}" if r else "")
        if any(cells):
            lines.append(f"| {n} | {PUBLISHED_FIG1D[n]:.3f} | " + " | ".join(cells) + " |")
    text = ("Cooperative stitching only. Same state, same exact 2-site data, bond 16, same data-built "
            "start for relay and central; central gets the relay's compute (sites x gradient "
            "evaluations). SIMULATED. Published values: their Fig. 1d (+/-0.002), best along their "
            "run.\n\n" + "\n".join(lines) + "\n")
    (out / "relay-vs-central.md").write_text(text)
    print("\n" + text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="go", choices=("go", "_fit"))
    ap.add_argument("--hans", type=Path, default=REPOSITORY_ROOT)
    ap.add_argument("--out", type=Path, default=Path("experiments/runs/benchmark-guo-yang"))
    ap.add_argument("--ns", default="10,14,18,22,50,100")
    ap.add_argument("--kinds", default="exact,shots")
    ap.add_argument("--ls", default="2,3,4")
    ap.add_argument("--bonds", default="8,16")
    ap.add_argument("--methods", default="gradlpdo,qs,qs-noprior")
    ap.add_argument("--seeds", default="0,1,2", help="seeds for shot data")
    ap.add_argument("--exact-seeds", default="0", help="initialisation seeds for exact data")
    ap.add_argument("--copies", type=int, default=4000, help="copies per measurement pattern")
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--d0", type=int, default=16)
    ap.add_argument("--gl-steps", default="1000,3000,10000,30000", help="Grad-LPDO step budgets, each scored")
    ap.add_argument("--gl-trial", type=int, default=2000, help="steps per learning-rate trial")
    ap.add_argument("--gl-lrs", default="0.003,0.01,0.03,0.1", help="Grad-LPDO learning rates, best by loss")
    ap.add_argument("--qs-maxiter", type=int, default=20000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--quick", action="store_true", help="tiny budgets for a smoke test")
    ap.add_argument("--relay-test", action="store_true",
                    help="their Fig. 1 setting, cooperative relay only vs central fit at matched compute")
    ap.add_argument("--relay-width", type=int, default=6)
    ap.add_argument("--relay-overlap", type=int, default=2)
    ap.add_argument("--relay-passes", type=int, default=40)
    ap.add_argument("--relay-iters", type=int, default=100)
    ap.add_argument("--paper-fig1", action="store_true",
                    help="exactly their Fig. 1: N = 10..22 step 2, exact 2-site data, bond 16, our method only")
    ap.add_argument("--task")
    a = ap.parse_args()
    use_hans(a.hans)
    with two_site_windows():
        if a.relay_test:
            a.ns, a.kinds, a.ls, a.bonds, a.methods = "10,12,14,16,18,20,22", "exact", "2", "16", "pair,pair-noprior"
            if a.out == Path("experiments/runs/benchmark-guo-yang"):
                a.out = Path("experiments/runs/benchmark-guo-yang-relay")
        if a.paper_fig1:
            a.ns, a.kinds, a.ls, a.bonds, a.methods = "10,12,14,16,18,20,22", "exact", "2", "16", "qs,qs-noprior"
            if a.out == Path("experiments/runs/benchmark-guo-yang"):
                a.out = Path("experiments/runs/benchmark-guo-yang-fig1")
        a.out = a.out.resolve()
        a.ns = [int(x) for x in a.ns.split(",")]
        a.kinds, a.methods = a.kinds.split(","), a.methods.split(",")
        a.ls = [int(x) for x in a.ls.split(",")]
        a.bonds = [int(x) for x in a.bonds.split(",")]
        a.seeds = [int(x) for x in a.seeds.split(",")]
        a.exact_seeds = [int(x) for x in a.exact_seeds.split(",")]
        a.gl_steps = [int(x) for x in a.gl_steps.split(",")]
        a.gl_lrs = [float(x) for x in a.gl_lrs.split(",")]
        if a.quick:
            a.gl_steps, a.gl_lrs, a.gl_trial, a.qs_maxiter = [200, 600], [0.01], 100, 600
        os.environ["JAX_PLATFORMS"] = "cuda" if a.device == "gpu" else "cpu"
        if a.action == "_fit":
            return fit_task(a.out, json.loads(a.task), a)
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "config.json", {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()})
        t0 = time.monotonic()
        for n in a.ns:
            prepare(a.out, n, a.g, a.d0, a.kinds, a.ls, a.seeds, a.copies)
        print(f"targets and data ready ({time.monotonic() - t0:.0f} s)", flush=True)
        tasks = tasks_for(a)
        # slowest first: big N, gradlpdo, big bond
        tasks.sort(key=lambda t: (-t["n"], t["method"] != "gradlpdo", -t["bond"], -t["L"]))
        base = [sys.executable, str(Path(__file__).resolve()), "_fit", "--hans", str(a.hans),
                "--out", str(a.out), "--device", a.device, "--qs-maxiter", str(a.qs_maxiter),
                "--gl-steps", ",".join(map(str, a.gl_steps)), "--gl-lrs", ",".join(map(str, a.gl_lrs)),
                "--gl-trial", str(a.gl_trial), "--relay-width", str(a.relay_width),
                "--relay-overlap", str(a.relay_overlap), "--relay-passes", str(a.relay_passes),
                "--relay-iters", str(a.relay_iters)]
        cmds = [(t["name"], base + ["--task", json.dumps(t)]) for t in tasks
                if not (a.out / "fits" / t["name"] / "fixed.json").exists()]
        print(f"fits: {len(cmds)} to run, {a.jobs} at a time", flush=True)
        launch(cmds, a.jobs, a.threads, a.out / "logs")
        score(a.out, tasks)
        if a.paper_fig1:
            paper_table(a.out)
        if a.relay_test:
            relay_table(a.out)
        print(f"total {time.monotonic() - t0:.0f} s; results in {a.out}", flush=True)


if __name__ == "__main__":
    main()

"""Frozen speed-up run for paper 1 (SIMULATED): relay against a TUNED central fit at N = 1,024, same machine,
same number of cores, settings written down before any timing.

Question: how much faster is the relay than the best central fit we can run on the same K cores?
(The earlier Brev table compared the relay with a central fit that used all 128 threads, which may have been
slowed by thread overload. This run removes that doubt.)

For each target (Ising g = 1.5 and XXZ Delta = 1.5, both gapped; critical chains are left out because the relay
does not reach the central optimum there) and each core count K in --ks:
  central-K   the central fit pinned to K physical cores, with K linear-algebra / XLA threads;
  relay-K     the relay with K stitchers pinned to the same K physical cores (one thread each);
plus central-all (no pinning, library defaults = the configuration of the earlier table), once.
Every job runs in its own fresh process from the SAME saved target, data and start. All jobs are repeated
--repeats times (timing noise). Accuracy (per-site fidelity) is reported for every job, so a fast but worse fit
is visible.

Before any timing, protocol.json records: settings, file checksums, CPU model and core layout, package versions.
After every job, results.json and summary.md are rewritten (a stopped run keeps what finished; rerunning the same
command skips finished jobs). At the end: frozen-results.tgz in the folder above the repo, then (with --shutdown)
the machine powers off after --grace minutes.

Usage (repo root):
  python benchmark/guo_yang/frozen_speedup.py --hans ../hans --shutdown              (Brev, full run)
  python benchmark/guo_yang/frozen_speedup.py --hans ../hans --test                  (2-minute check, N = 48)
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

TARGETS = {"ising-g1.5": ["--target", "ising", "--g", "1.5"],
           "xxz-d1.5": ["--target", "xxz", "--anisotropy", "1.5"]}
# frozen fit settings (identical to the earlier Brev tables)
FIT = ["--L", "2", "--data", "exact", "--copies", "1e6", "--bond", "16", "--width", "12", "--overlap", "2",
       "--passes", "40", "--iters", "300", "--tol", "1e-7", "--central-iters", "20000"]


def physical_cores():
    """One logical CPU per physical core (first hyperthread sibling), in order; falls back to all CPUs."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return list(range(os.cpu_count()))
    seen, out = set(), []
    for c in allowed:
        f = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        key = f.read_text().strip() if f.exists() else str(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def env_for(kind, k):
    e = dict(os.environ, JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    t = None if k == "all" else (str(k) if kind == "central" else "1")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if t is None:
            e.pop(v, None)
        else:
            e[v] = t
    if t is None:
        e.pop("XLA_FLAGS", None)
    else:
        e["XLA_FLAGS"] = (f"--xla_cpu_multi_thread_eigen={'true' if int(t) > 1 else 'false'} "
                          f"intra_op_parallelism_threads={t}")
    return e


def link_build(base, job, n):
    d = job / f"N{n}"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("target.npz", "start.npz", "data.npz", "build.json"):
        if not (d / f).exists():
            shutil.copy2(base / f"N{n}" / f, d / f)      # copies, not links: every job reads the same bytes


def table(rows, ks):
    out = []
    for tgt in TARGETS:
        rr = [r for r in rows if r["target"] == tgt]
        if not rr:
            continue

        def med(method, k, key="seconds"):
            v = [r[key] for r in rr if r["method"] == method and str(r["k"]) == str(k) and r["status"] == "ok"]
            return statistics.median(v) if v else None

        def fmt(x, f="{:.0f}"):
            return "-" if x is None else f.format(x)

        r1 = med("relay", 1)
        out += [f"### {tgt}, N = {rr[0]['n']}", "",
                "| cores K | central s | relay s | central / relay (same K) | relay speed-up vs relay-1 | "
                "central speed-up vs central-1 | per-site central | per-site relay | runs (c / r) |",
                "|---|---|---|---|---|---|---|---|---|"]
        c1 = med("central", 1)
        for k in ks:
            c, r = med("central", k), med("relay", k)
            nc = sum(1 for x in rr if x["method"] == "central" and str(x["k"]) == str(k) and x["status"] == "ok")
            nr = sum(1 for x in rr if x["method"] == "relay" and str(x["k"]) == str(k) and x["status"] == "ok")
            bad = [x["status"] for x in rr if str(x["k"]) == str(k) and x["status"] != "ok"]
            out.append(f"| {k} | {fmt(c)} | {fmt(r)} | {fmt(c / r if c and r else None, '{:.2f}')} | "
                       f"{fmt(r1 / r if r1 and r else None, '{:.2f}')} | {fmt(c1 / c if c1 and c else None, '{:.2f}')} | "
                       f"{fmt(med('central', k, 'per_site'), '{:.6f}')} | {fmt(med('relay', k, 'per_site'), '{:.6f}')} | "
                       f"{nc} / {nr}{' ' + ','.join(bad) if bad else ''} |")
        ca = med("central", "all")
        out.append(f"| all (no pinning, default threads) | {fmt(ca)} | - | - | - | - | "
                   f"{fmt(med('central', 'all', 'per_site'), '{:.6f}')} | - | - |")
        cs = [(med("central", k), k) for k in ks + ["all"] if med("central", k)]
        rs = [(med("relay", k), k) for k in ks if med("relay", k)]
        if cs and rs:
            (bc, bk), (br, bkr) = min(cs), min(rs)
            out += ["", f"Headline: best central {bc:.0f} s (K = {bk}) vs best relay {br:.0f} s (K = {bkr}): "
                        f"**{bc / br:.2f}x** faster (median times)."]
        out.append("")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", type=Path, default=Path("../hans"))
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--ks", default="1,4,8,16,32,64")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--targets", default="ising-g1.5,xxz-d1.5")
    ap.add_argument("--central-timeout-h", type=float, default=3.0)
    ap.add_argument("--relay-timeout-h", type=float, default=2.0)
    ap.add_argument("--max-hours", type=float, default=12.0, help="no new job starts after this many hours")
    ap.add_argument("--shutdown", action="store_true", help="power the machine off at the end (needs sudo)")
    ap.add_argument("--grace", type=float, default=20, help="minutes to wait before powering off")
    ap.add_argument("--test", action="store_true", help="quick check: N = 48, K = 1,2, one repeat")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.test:
        a.n, a.ks, a.repeats = 48, "1,2", 1
    t_start = time.time()
    hans = a.hans.resolve()
    out = (a.out or REPO / "experiments" / "runs" / ("frozen-test" if a.test else "frozen-speedup")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cores = physical_cores()
    ks = [int(k) for k in a.ks.split(",")]
    over = [k for k in ks if k > len(cores)]
    if over:
        print(f"only {len(cores)} physical cores: dropping K = {over}", flush=True)
        ks = [k for k in ks if k <= len(cores)]
    targets = [t for t in a.targets.split(",")]
    scaling = HERE / "scaling.py"
    log = open(out / "run.log", "a")

    def say(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    proto = out / "protocol.json"
    if not proto.exists():
        proto.write_text(json.dumps({
            "written_before_any_timing": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "question": "relay-K vs best central fit on the same K physical cores, N fixed, gapped chains only",
            "n": a.n, "ks": ks, "repeats": a.repeats, "targets": {t: TARGETS[t] for t in targets}, "fit": FIT,
            "pinning": "each job pinned (sched_setaffinity) to the first K physical cores; central: K threads "
                       "(OMP/OpenBLAS/MKL/XLA); relay: K single-threaded stitcher processes + the coordinator",
            "extra": "central-all: no pinning, library default threads (the earlier table's configuration)",
            "headline_rule": "median wall time over repeats; best central over all K (and 'all') vs best relay; "
                             "per-site fidelity must agree to 1e-3 or the row is flagged",
            "checksums": {p: sha(HERE / p) for p in ("scaling.py", "frozen_speedup.py", "mixed_fit.py",
                                                      "families.py", "gy_benchmark.py")} |
                         {"hans/window_fit.py": sha(hans / "src" / "quantum_swarms" / "window_fit.py")},
            "git": sh(f"git -C {REPO} rev-parse HEAD"),
            "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "physical_cores": len(cores),
                        "pinned_cpus_in_order": cores, "lscpu": sh("lscpu"), "mem": sh("free -g")},
            "python": sys.version, "packages": sh(f"{sys.executable} -m pip freeze"),
        }, indent=1))
    say(f"protocol: {proto}")
    cpu_model = sh("lscpu | grep 'Model name' | sed 's/.*: *//'") or platform.processor()
    say(f"{len(cores)} physical cores; K = {ks}; N = {a.n}; repeats {a.repeats}; targets {targets}")

    # 1. build each target once (both in parallel, 8 threads each)
    procs = []
    for t in targets:
        base = out / t / "base"
        if (base / f"N{a.n}" / "data.npz").exists():
            continue
        cmd = [sys.executable, str(scaling), "--hans", str(hans), *TARGETS[t], *FIT, "--ns", str(a.n),
               "--workers", "1", "--build-only", "--out", str(base)]
        e = env_for("central", 8)
        say(f"build {t}")
        procs.append((t, subprocess.Popen(cmd, env=e, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)))
    for t, p in procs:
        if p.wait() != 0:
            say(f"BUILD FAILED for {t} (see run.log); stopping")
            sys.exit(1)
        say(f"built {t}")

    def write_summary():
        lines = ["# Frozen speed-up run (SIMULATED)", "",
                 f"Settings frozen in protocol.json before any timing. N = {a.n}, exact 2-site data, bond 16, "
                 f"stretches 12/2. Times are fit wall times (median over repeats), each job a fresh process pinned "
                 f"to the first K physical cores ({len(cores)} available). Machine: {cpu_model}.", ""]
        (out / "summary.md").write_text("\n".join(lines + table(rows, ks)) + "\n")

    # 2. the jobs, interleaved (central-K then relay-K), repeat 0 for everything first
    jobs = []
    for rep in range(a.repeats):
        for t in targets:
            if rep == 0:
                jobs.append((t, "central", "all", rep))
            for k in ks:
                jobs += [(t, "central", k, rep), (t, "relay", k, rep)]
    res_file = out / "results.json"
    rows = json.loads(res_file.read_text()) if res_file.exists() else []
    done = {(r["target"], r["method"], str(r["k"]), r["rep"]) for r in rows}
    for i, (t, m, k, rep) in enumerate(jobs, 1):
        if (t, m, str(k), rep) in done:
            continue
        name = f"{m}-K{k}-r{rep}"
        if (time.time() - t_start) / 3600 > a.max_hours:
            say(f"[{i}/{len(jobs)}] {t} {name}: skipped (time budget {a.max_hours} h used)")
            rows.append({"target": t, "method": m, "k": k, "rep": rep, "n": a.n, "status": "skipped-budget"})
            continue
        job = out / t / name
        if job.exists():
            shutil.rmtree(job)                     # an unfinished earlier attempt
        link_build(out / t / "base", job, a.n)
        cmd = [sys.executable, str(scaling), "--hans", str(hans), *TARGETS[t], *FIT, "--ns", str(a.n),
               "--out", str(job)]
        cmd += ["--workers", "1", "--skip-relay"] if m == "central" else ["--workers", str(k), "--skip-central"]
        pin = None if k == "all" else set(cores[:k])
        say(f"[{i}/{len(jobs)}] {t} {name} start" + (f" (cpus {min(pin)}..{max(pin)})" if pin else ""))
        t0 = time.monotonic()
        status = "ok"
        with open(job / "job.log", "w") as jl:
            p = subprocess.Popen(cmd, env=env_for(m, k), cwd=REPO, stdout=jl, stderr=subprocess.STDOUT,
                                 start_new_session=True, preexec_fn=(lambda: os.sched_setaffinity(0, pin)) if pin else None)
            try:
                rc = p.wait(timeout=3600 * (a.central_timeout_h if m == "central" else a.relay_timeout_h))
                if rc != 0:
                    status = f"failed-rc{rc}"
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)       # the fit and all its stitcher processes
                p.wait()
                status = "timeout"
        wall = time.monotonic() - t0
        row = {"target": t, "method": m, "k": k, "rep": rep, "n": a.n, "status": status, "process_wall_s": wall,
               "cpus": sorted(pin) if pin else "all"}
        jr = job / "results.json"
        if status == "ok" and jr.exists():
            r = json.loads(jr.read_text())[0]
            row.update({x: r.get(x) for x in ("seconds", "per_site", "fidelity", "excess_train_loss",
                                               "heldout_kl", "passes_done", "seconds_inside_stitchers", "nit")})
        elif status == "ok":
            row["status"] = "failed-noresult"
        rows.append(row)
        res_file.write_text(json.dumps(rows, indent=1))
        say(f"[{i}/{len(jobs)}] {t} {name}: {row['status']}, fit {row.get('seconds') or 0:.0f} s, "
            f"per-site {row.get('per_site') or 0:.6f}")
        write_summary()

    res_file.write_text(json.dumps(rows, indent=1))
    write_summary()
    say("all jobs finished")
    print((out / "summary.md").read_text(), flush=True)
    tgz = REPO.parent / ("frozen-test.tgz" if a.test else "frozen-results.tgz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(out, arcname=out.name)
    say(f"saved {tgz}")
    log.close()
    if a.shutdown:
        print(f"powering off in {a.grace:g} minutes (download {tgz} now, or restart the instance later: "
              "the disk is kept)", flush=True)
        time.sleep(60 * a.grace)
        subprocess.run(["sudo", "-n", "shutdown", "-h", "now"], check=False)


if __name__ == "__main__":
    main()

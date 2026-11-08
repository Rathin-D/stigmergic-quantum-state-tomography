"""Overnight batch for the communication study: plan steps 0-3 in one command.

  python benchmark/guo_yang/overnight.py --hans ../hans          (Mac: prefix with  caffeinate -i)

Runs each job below with comm_test.py, one after another (each job uses --jobs cores in parallel). A job
that fails is logged and skipped; the next one starts. Finished runs are never redone, so the same command
resumes after an interruption. After every job, experiments/runs/overnight-summary.md is rewritten:
an overview table, then every job's full summary.

Step 0  law test: does the loss follow (number of message cuts) x (weight dropped)? N = 22 with stretch
        width 6 (5 cuts) and 4 (11 cuts), and N = 50 (12 cuts); exact data and 100,000 shots; more seeds.
Step 1  controls, in every job: central fit on all data from the same start ('central'), Hans's relay
        ('original'), and the true state cut to the relay's bond sizes (scored after freezing).
Step 2  bond growth: start padded to bond 8, ranks 0-8; exact, 100,000 and 1,000 shots.
Step 3  random complex bond-4 state, 3-site data: stretch width 6/8/12/22, overlap 2/4, passes 40/120,
        relay (full messages) against the central fit; exact and 100,000 shots.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
S10 = "0,1,2,3,4,5,6,7,8,9"
S20 = ",".join(map(str, range(20)))
LAWARMS = "original,central,rank1,rank2,rank3,bits8"
SHOTS = ["--data", "shots", "--copies", "100000"]


def jobs():
    j = []
    # step 0 + 1, Ising, all arms (cheap at N = 22)
    j += [("0 exact N22 w6", ["--seeds", S10]),
          ("0 shots1e5 N22 w6", [*SHOTS, "--seeds", S10]),
          ("0 shots1e3 N22 w6", ["--data", "shots", "--copies", "1000", "--seeds", S20]),
          ("0 exact N22 w4", ["--width", "4", "--seeds", S10]),
          ("0 shots1e5 N22 w4", [*SHOTS, "--width", "4", "--seeds", S10]),
          ("0 exact N50 w6", ["--n", "50", "--only", LAWARMS, "--seeds", S10]),
          ("0 shots1e5 N50 w6", [*SHOTS, "--n", "50", "--only", LAWARMS, "--seeds", S10])]
    # step 2, bond growth
    g = ["--grow", "8", "--ranks", "0,1,2,3,4,6,8"]
    j += [("2 exact N22 grow8", [*g, "--seeds", "0,1,2,3,4"]),
          ("2 shots1e5 N22 grow8", [*g, *SHOTS, "--seeds", "0,1,2,3,4"]),
          ("2 shots1e3 N22 grow8", [*g, "--data", "shots", "--copies", "1000", "--seeds", S10])]
    # step 3, random state: relay with full messages vs central
    r = ["--target", "random", "--target-bond", "4", "--L", "3", "--seeds", S10]
    for data, extra in (("exact", []), ("shots1e5", SHOTS)):
        j.append((f"3 {data} random w6 o2 p40 (+central, original)", [*r, *extra, "--only", "original,central"]))
        for w, o, p in [(6, 4, 40), (8, 2, 40), (8, 4, 40), (12, 2, 40), (12, 4, 40), (22, 2, 40),
                        (6, 2, 120), (8, 4, 120), (12, 4, 120)]:
            j.append((f"3 {data} random w{w} o{o} p{p}", [*r, *extra, "--width", str(w), "--overlap", str(o),
                                                         "--passes", str(p), "--only", "full"]))
    j.append(("3 exact random target seed 1 (+central, original)",
              [*r, "--target-seed", "1", "--only", "original,central"]))
    return j


def morning_jobs():
    """Follow-up 2026-11-02: per-cut message errors (fresh runs) and central fits without the iteration cap."""
    arms = "central,central-long,rank1,rank2,rank3,rank4,bits8"
    j = [("M exact N22 w6", ["--seeds", S10, "--only", arms]),
         ("M shots1e5 N22 w6", [*SHOTS, "--seeds", S10, "--only", arms]),
         ("M shots1e3 N22 w6", ["--data", "shots", "--copies", "1000", "--seeds", S20, "--only", arms]),
         ("M exact N22 w4", ["--width", "4", "--seeds", S10, "--only", arms]),
         ("M shots1e5 N22 w4", [*SHOTS, "--width", "4", "--seeds", S10, "--only", arms]),
         ("M exact N50 w6", ["--n", "50", "--seeds", S10, "--only", arms]),
         ("M shots1e5 N50 w6", [*SHOTS, "--n", "50", "--seeds", S10, "--only", arms]),
         ("M exact N22 grow8", ["--grow", "8", "--ranks", "0,1,2,3,4,6", "--seeds", S10, "--only", arms + ",rank6"])]
    r = ["--target", "random", "--target-bond", "4", "--L", "3", "--seeds", S10, "--only", "central,central-long"]
    j += [("M exact random s0 w6", r), ("M shots1e5 random s0 w6", [*r, *SHOTS]),
          ("M exact random s1 w6", [*r, "--target-seed", "1"])]
    return j


def step4_jobs():
    """Step 4: which states need how much context and how many message weights. N = 22, exact data, 300
    iterations per turn (fewer optimizer restarts), 40 passes. Per state: a width scan (4, 6, 8, 12, 22 = one
    stretch, no messages) with full messages, plus at width 8 a rank scan, 8-bit messages and the long central
    fit. Ground states of nearest-neighbour Hamiltonians use 2-site data (enough to fix a unique ground state);
    random states and quenches use 3-site data; the critical Ising chain is run with both."""
    l2 = [("ising g1", ["--target", "ising", "--g", "1"]), ("ising g1.25", ["--target", "ising", "--g", "1.25"]),
          ("ising g1.5", ["--target", "ising", "--g", "1.5"]), ("ising g2", ["--target", "ising", "--g", "2"]),
          ("xxz d0.5", ["--target", "xxz", "--anisotropy", "0.5"]), ("xxz d1", ["--target", "xxz", "--anisotropy", "1"]),
          ("rfising s0", ["--target", "rfising", "--target-seed", "0"]),
          ("rfising s1", ["--target", "rfising", "--target-seed", "1"])]
    l3 = [("ising g1 (3-site data)", ["--target", "ising", "--g", "1"]),
          ("random bond2", ["--target", "random", "--target-bond", "2"]),
          ("random bond4", ["--target", "random", "--target-bond", "4"]),
          ("random bond8", ["--target", "random", "--target-bond", "8"]),
          ("quench t0.5", ["--target", "quench", "--time", "0.5"]),
          ("quench t1", ["--target", "quench", "--time", "1"]),
          ("quench t1.5", ["--target", "quench", "--time", "1.5"])]
    j = []
    for states, L, seeds in ((l2, "2", S10), (l3, "3", "0,1,2,3,4")):
        for name, target in states:
            common = [*target, "--L", L, "--iters", "300", "--seeds", seeds]
            j.append((f"4 {name} w8 ranks + central-long", [*common, "--width", "8", "--ranks", "1,2,3,4,6",
                      "--only", "central-long,rank1,rank2,rank3,rank4,rank6,bits8"]))
            for w in (4, 6, 12, 22):
                j.append((f"4 {name} w{w}", [*common, "--width", str(w), "--only", "full"]))
    return j


def diagnose_jobs():
    """Is the random-state difficulty missing information, or the optimizer? 10 independent random bond-4
    targets, exact data, 3- and 4-site windows; long central fit and relay (full messages, widths 6 and 12),
    one start each; scored with excess training loss (fit minus truth, same data) and held-out KL."""
    j = []
    for L in ("3", "4"):
        for t in range(10):
            r = ["--target", "random", "--target-bond", "4", "--target-seed", str(t), "--L", L, "--iters", "300",
                 "--seeds", "0", "--diagnose"]
            j.append((f"D L{L} target {t} w6 (+central-long)", [*r, "--width", "6", "--only", "central-long"]))
            j.append((f"D L{L} target {t} w12", [*r, "--width", "12", "--only", "full"]))
    return j


def paper_jobs():
    """All data needed before the theory work (2026-11-02). Every fit scored with --diagnose.
    A  context vs entanglement: 11 ground states (Ising g = 1, 1.1, 1.25, 1.5, 2, 3; XXZ Delta = 0, 0.25, 0.5,
       0.75, 1), 2-site exact data, widths 4-22 and a width-8 rank scan; Ising g = 1 and XXZ Delta = 1 at N = 40.
    B  shot noise: Ising g = 1 and 1.5, XXZ Delta = 1 (2-site), quench t = 1 and random bond 2 (3-site), random
       bond 4 (4-site), at 1,000 and 100,000 copies per pattern.
    C  identifiability threshold: random bond 2, 3, 4, 5, 6, 8 with 3-site data and 3, 4, 5, 6, 8 with 4-site
       data, 3 independent targets each, one start; quench t = 1.5 with 4-site data."""
    S5, S3 = "0,1,2,3,4", "0,1,2"
    base = ["--iters", "300", "--diagnose"]
    rank_arms = ["--ranks", "1,2,3,4,6", "--only", "central-long,rank1,rank2,rank3,rank4,rank6,bits8"]
    j = []
    ground = [(f"ising g{g}", ["--target", "ising", "--g", g]) for g in ("1", "1.1", "1.25", "1.5", "2", "3")]
    ground += [(f"xxz d{d}", ["--target", "xxz", "--anisotropy", d]) for d in ("0", "0.25", "0.5", "0.75", "1")]
    # A: context vs entanglement
    for name, tg in ground:
        c = [*tg, "--L", "2", *base, "--seeds", S5]
        j.append((f"A {name} w8 ranks + central-long", [*c, "--width", "8", *rank_arms]))
        for w in (4, 6, 10, 12, 16, 22):
            j.append((f"A {name} w{w}", [*c, "--width", str(w), "--only", "full"]))
    for name, tg in (("ising g1", ["--target", "ising", "--g", "1"]), ("xxz d1", ["--target", "xxz", "--anisotropy", "1"])):
        c = [*tg, "--L", "2", "--n", "40", *base, "--seeds", S5]
        j.append((f"A N40 {name} w8 + central-long", [*c, "--width", "8", "--only", "central-long"]))
        for w in (4, 12, 16, 40):
            j.append((f"A N40 {name} w{w}", [*c, "--width", str(w), "--only", "full"]))
    # B: shot noise
    noisy = [("ising g1", ["--target", "ising", "--g", "1", "--L", "2"]),
             ("ising g1.5", ["--target", "ising", "--g", "1.5", "--L", "2"]),
             ("xxz d1", ["--target", "xxz", "--anisotropy", "1", "--L", "2"]),
             ("quench t1", ["--target", "quench", "--time", "1", "--L", "3"]),
             ("random bond2", ["--target", "random", "--target-bond", "2", "--L", "3"])]
    for copies in ("1000", "100000"):
        shots = ["--data", "shots", "--copies", copies]
        for name, tg in noisy:
            c = [*tg, *shots, *base, "--seeds", S5]
            j.append((f"B {name} shots{copies} w8 ranks + central-long", [*c, "--width", "8", *rank_arms]))
            for w in (4, 12, 22):
                j.append((f"B {name} shots{copies} w{w}", [*c, "--width", str(w), "--only", "full"]))
        c = ["--target", "random", "--target-bond", "4", "--L", "4", *shots, *base, "--seeds", S3]
        j.append((f"B random bond4 L4 shots{copies} w8 + central-long", [*c, "--width", "8", "--only", "central-long"]))
        j.append((f"B random bond4 L4 shots{copies} w12", [*c, "--width", "12", "--only", "full"]))
    # C: identifiability threshold
    for L, bonds in (("3", (2, 3, 4, 5, 6, 8)), ("4", (3, 4, 5, 6, 8))):
        for chi in bonds:
            for tseed in (0, 1, 2):
                j.append((f"C L{L} random bond{chi} target {tseed}",
                          ["--target", "random", "--target-bond", str(chi), "--target-seed", str(tseed), "--L", L,
                           *base, "--seeds", "0", "--width", "12", "--only", "central-long"]))
    j.append(("C L4 quench t1.5", ["--target", "quench", "--time", "1.5", "--L", "4", *base, "--seeds", S3,
                                    "--width", "12", "--only", "central-long"]))
    return j


def followup_jobs():
    """Follow-up to the second review (2026-11-02), central fit only (--skip-full), every fit diagnosed.
    F1  fixed total budget: 3-site windows at 3x the copies per pattern of 4-site windows (27 x 3c = 81 x c
        copies in total), c = 1,000 and 10,000; random bond 4 (5 independent targets) and quench t = 1.5 (3 starts).
    F2  more targets near the threshold: random bond 2, 3, 4 with 3-site data and 4, 5 with 4-site data,
        targets 3-9 (the paper batch has targets 0-2), exact data."""
    base = ["--iters", "300", "--diagnose", "--skip-full", "--only", "central-long", "--width", "12"]
    j = []
    for c in (1000, 10000):
        for L, copies in (("3", 3 * c), ("4", c)):
            shots = ["--data", "shots", "--copies", str(copies)]
            for t in range(5):
                j.append((f"F1 budget {81 * c} random bond4 target {t} L{L}",
                          ["--target", "random", "--target-bond", "4", "--target-seed", str(t), "--L", L, *shots,
                           *base, "--seeds", "0"]))
            j.append((f"F1 budget {81 * c} quench t1.5 L{L}",
                      ["--target", "quench", "--time", "1.5", "--L", L, *shots, *base, "--seeds", "0,1,2"]))
    for L, bonds in (("3", (2, 3, 4)), ("4", (4, 5))):
        for chi in bonds:
            for t in range(3, 10):
                j.append((f"F2 L{L} random bond{chi} target {t}",
                          ["--target", "random", "--target-bond", str(chi), "--target-seed", str(t), "--L", L,
                           *base, "--seeds", "0"]))
    return j


def boundary_jobs():
    """Pin the recovery boundary for 4-site windows (2026-11-02 night). Paper batch part C left chi < 2^(L-1) as the
    surviving rule and bond 7 untested. Central fit only (--skip-full), every fit diagnosed, exact data.
    N = 22: bond 7 targets 0-9; bonds 6 and 8 targets 3-9 (targets 0-2 are in the paper batch).
    N = 40: bonds 6, 7, 8 targets 0-2 (does the boundary depend on N?)."""
    base = ["--iters", "300", "--diagnose", "--skip-full", "--only", "central-long", "--width", "12", "--L", "4"]
    j = []
    for chi, targets in ((7, range(10)), (6, range(3, 10)), (8, range(3, 10))):
        for t in targets:
            j.append((f"BD N22 L4 random bond{chi} target {t}",
                      ["--target", "random", "--target-bond", str(chi), "--target-seed", str(t), *base, "--seeds", "0"]))
    for chi in (6, 7, 8):
        for t in range(3):
            j.append((f"BD N40 L4 random bond{chi} target {t}",
                      ["--target", "random", "--target-bond", str(chi), "--target-seed", str(t), "--n", "40", *base,
                       "--seeds", "0"]))
    return j


def zone_jobs():
    """Map of the approximate-recovery zone (2026-11-03): per-site fidelity against bond, window size and N.
    Random MPS targets 0-2, exact data, central fit only (--skip-full), every fit diagnosed (excess training loss).
    3-site windows: bond 2, 3, 4, 5; 4-site windows: bond 4, 5, 6, 7, 8; N = 16, 24, 32, 48, 64."""
    base = ["--iters", "300", "--diagnose", "--skip-full", "--only", "central-long", "--width", "12", "--seeds", "0"]
    j = []
    for n in (16, 24, 32, 48, 64):
        for L, bonds in (("3", (2, 3, 4, 5)), ("4", (4, 5, 6, 7, 8))):
            for chi in bonds:
                for t in range(3):
                    j.append((f"Z N{n} L{L} random bond{chi} target {t}",
                              ["--target", "random", "--target-bond", str(chi), "--target-seed", str(t), "--L", L,
                               "--n", str(n), *base]))
    return j


def quench_jobs():
    """Entanglement growth (2026-11-03): exp(-iHt)|0...0>, H = -sum ZZ + g sum X + hz sum Z, exact data, N = 32,
    central fit only (--skip-full), every fit diagnosed. Integrable (g = 1, hz = 0) and chaotic (g = 1.05, hz = 0.5)
    dynamics; t = 0.25 ... 3; windows L = 2, 3, 4; fit bond 16. Then: fit bond 32 with 4-site windows (is the bond or
    the window the limit?), and N = 64 at t = 1, 2, 3 with 4-site windows (does the breakdown depend on N?)."""
    base = ["--iters", "300", "--diagnose", "--skip-full", "--only", "central-long", "--width", "12", "--seeds", "0"]
    models = (("integrable", ["--g", "1", "--hz", "0"]), ("chaotic", ["--g", "1.05", "--hz", "0.5"]))
    times = ("0.25", "0.5", "0.75", "1", "1.25", "1.5", "2", "2.5", "3")
    j = []
    for name, m in models:
        for t in times:
            for L in ("2", "3", "4"):
                j.append((f"Q {name} t{t} L{L} bond16 N32", ["--target", "quench", "--time", t, *m, "--L", L,
                                                             "--n", "32", *base]))
    for name, m in models:
        for t in times:
            j.append((f"Q {name} t{t} L4 bond32 N32", ["--target", "quench", "--time", t, *m, "--L", "4", "--bond", "32",
                                                       "--n", "32", *base]))
    for name, m in models:
        for t in ("1", "2", "3"):
            j.append((f"Q {name} t{t} L4 bond16 N64", ["--target", "quench", "--time", t, *m, "--L", "4",
                                                       "--n", "64", *base]))
    return j


def folder_of(log_text):
    for line in reversed(log_text.splitlines()):
        if "results in " in line:
            return Path(line.split("results in ", 1)[1].strip())
    return None


def overview(done, root):
    rows = ["| job | status | minutes | full relay | central | central-long | original | folder |",
            "|---|---|---|---|---|---|---|---|"]
    parts = []
    for name, status, minutes, folder in done:
        means = {}
        if folder and (folder / "comm-results.csv").exists():
            with open(folder / "comm-results.csv") as f:
                for r in csv.DictReader(f):
                    means.setdefault(r["name"], []).append(float(r["fidelity"]))
            parts.append(f"\n\n## {name}\n\n" + (folder / "comm-summary.md").read_text())
        m = {k: f"{sum(v) / len(v):.4f}" for k, v in means.items()}
        rows.append(f"| {name} | {status} | {minutes:.0f} | {m.get('full', '-')} | {m.get('central', '-')} | "
                    f"{m.get('central-long', '-')} | "
                    f"{m.get('original', '-')} | {folder.name if folder else '-'} |")
    text = ("# Overnight communication study (SIMULATED)\n\nMeans over seeds. Details per job below.\n\n"
            + "\n".join(rows) + "".join(parts) + "\n")
    (root / "overnight-summary.md").write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hans", default="../hans")
    ap.add_argument("--runs-root", default=str(Path("experiments") / "runs"))
    ap.add_argument("--jobs", type=int, default=0, help="parallel runs per job (default: cores - 1)")
    ap.add_argument("--parallel", type=int, default=1, help="jobs run side by side (each with --jobs runs)")
    ap.add_argument("--dry", action="store_true", help="print the job list only")
    ap.add_argument("--smoke", action="store_true", help="tiny version of every job, for testing")
    ap.add_argument("--plan", choices=("overnight", "morning", "step4", "diagnose", "paper", "followup", "boundary", "zone", "quench"), default="overnight")
    a = ap.parse_args()
    root = Path(a.runs_root) / ("" if a.plan == "overnight" else a.plan)
    root.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(HERE / "comm_test.py"), "--hans", a.hans, "--runs-root", str(root)]
    if a.jobs:
        base += ["--jobs", str(a.jobs)]
    smoke = ["--n", "10", "--passes", "1", "--iters", "10", "--seeds", "0", "--central-iters", "20"]
    plan = {"morning": morning_jobs, "step4": step4_jobs, "overnight": jobs, "diagnose": diagnose_jobs,
            "paper": paper_jobs, "followup": followup_jobs, "boundary": boundary_jobs, "zone": zone_jobs,
            "quench": quench_jobs}[a.plan]()
    if a.dry:
        for name, args in plan:
            print(name, ":", " ".join(args))
        return
    done, waiting, active = [], list(plan), []
    with open(root / "overnight.log", "a") as log:
        while waiting or active:
            while waiting and len(active) < max(1, a.parallel):
                name, args = waiting.pop(0)
                cmd = base + args + (smoke if a.smoke else [])
                print(f"[{time.strftime('%H:%M')}] start {name}", flush=True)
                out = open(root / f".job-{len(done) + len(active)}.out", "w+")
                active.append((name, cmd, subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, text=True),
                               out, time.monotonic()))
            still = []
            for name, cmd, proc, out, t0 in active:
                if proc.poll() is None:
                    still.append((name, cmd, proc, out, t0))
                    continue
                out.seek(0)
                text = out.read()
                out.close()
                Path(out.name).unlink(missing_ok=True)
                log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {name}\n{' '.join(cmd)}\n{text}")
                log.flush()
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                done.append((name, status, (time.monotonic() - t0) / 60, folder_of(text)))
                print(f"[{time.strftime('%H:%M')}] {status} {name}, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
                overview(done, root)
            active = still
            time.sleep(1)
    print(f"All jobs finished. Read {root / 'overnight-summary.md'}", flush=True)


if __name__ == "__main__":
    main()

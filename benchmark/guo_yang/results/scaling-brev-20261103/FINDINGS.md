# Brev scaling run (SIMULATED), part 1: calibration and a build problem

Machine: Brev / GCP n2d-standard-128 (128 vCPUs, 512 GiB RAM, x86_64), shown as $6.54/hr. Code: benchmark branch at
6f0514f with Hans's code at 979ab58, uploaded as a tarball. Started 2026-11-03 10:42 EST.

## Ising calibration (g = 1.5, 2-site exact data, bond 16, stretch width 12, N = 1,024)

| method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|
| central | 0.999871 | 0.8761 | 1.2e-07 | 9.0e-06 | - | 275 | - |
| relay-1 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 870 | 1.00 |
| relay-8 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 135 | 6.44 |
| relay-32 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 72 | 12.09 |
| relay-64 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 62 | 13.99 |

- At N = 1,024 there are about 102 stretches, so at most about 51 can work at once (red-black); 64 workers is the
  useful maximum here.
- One Brev core is about 2x slower than one Mac core (relay-1 870 s vs 405 s on the Mac; central 275 s vs 144 s).
- Caveat to check: the central fit ran with all 128 threads; part of its slowness may be thread overload (see
  below), which would flatter the relay in a relay-vs-central comparison. To be rechecked with a thread limit.

## Build problem (negative result, fixed)
The first attempt built the three XXZ targets (DMRG, bond 32, up to 40 sweeps) in three parallel processes, each
letting the linear-algebra library start 128 threads: N = 256 took 2,415-2,753 s and N = 512 4,885-5,657 s. With 4
threads per process the same N = 256 build took 74 s (35x faster). Run stopped at 14:58 and restarted
(`run_brev2.sh`): the nine remaining builds (Delta = 1, 0.5, 1.5 x N = 1,024, 2,048, 4,096) in parallel with
4 threads each, then the fits. About 4.3 hours of instance time were lost to this.

## XXZ target builds after the fix (DMRG bond 32, 4 threads each, nine in parallel)
N = 1,024: 374-388 s; N = 2,048: 977-1,038 s (Delta = 1, 0.5, 1.5; about 2.6x per doubling). N = 4,096 running.

## Part 2: XXZ results (complete; capped at N = 1,024 except a few N = 2,048 rows from before the cap)
Tables: `xxz-d{0.5,1,1.5}-L2-exact-w12/summary.md`, `xxz-d0.5-tol1e-9/summary.md`. Exact 2-site data, bond 16,
stretch width 12. Each (N, worker count) ran in its own process (Python's process pools crashed when several large
pools lived in one process: SemLock FileNotFoundError; fixed by running them separately).

- Gapped chain (Delta = 1.5): relay = central. Per site 0.99832 vs 0.99912 (N = 256), 0.99880 vs 0.99876 (512),
  0.99890 vs 0.99872 (1,024). Speed-up vs one stitcher at N = 1,024: 6.4x (8), 12.6x (32), 15.2x (64).
- Critical chains (Delta = 1 and 0.5), negative first: the relay ends well above the central fit's training loss
  (excess 1.7e-4 to 9.3e-4 vs 1e-6 to 1e-5) and behind it in fidelity at small N: Delta = 0.5, N = 256: per site
  0.9639 vs 0.9955; Delta = 1, N = 512: 0.9837 vs 0.9944. At N = 1,024 the gap is small (Delta = 1: 0.99248 vs
  0.99311) and at N = 2,048 the relay is ahead (0.99341 vs 0.99207). The relay stops after 4-9 passes.
- A 100x stricter stopping rule (1e-9 instead of 1e-7, Delta = 0.5, N = 256) gives the identical result after the same
  4 passes: the training loss stops going down after pass 3 (it stalls or oscillates), so the early stop is not the
  cause. To test: the relay without early stopping (40 passes), and the order of updates.
- Speed-ups at N = 1,024 with 64 stitchers: 14.0x (Delta = 0.5), 15.2x (Delta = 1), 15.2x (Delta = 1.5).
- Central fit for Delta = 0.5 at N = 1,024 did not finish: one attempt ran 2.5 h on about 32 cores, a second was cut
  at 1 h. Not understood (thread overload on 128 cores is the main suspect; the same fit at N = 512 took 12 min).
  Row missing; to be run on the Mac.

## Part 3 (Mac, 2026-11-04): the relay on the critical chain without early stopping
`scaling.py --target xxz --anisotropy 0.5 --L 2 --ns 256 --workers 12 --tol -1 --skip-central --label
xxz-d0.5-nostop` (40 passes, training loss recorded after every pass).
- Training loss per shot: 1.32969 (pass 1), 1.32509, 1.32496 (pass 3, the minimum), then it RISES slowly and
  fluctuates: 1.32505, 1.32518, 1.32535 (pass 9), ... 1.32544 (pass 40). So the relay is not a descent method on
  this chain: after pass 3 the stitchers' local updates (each fitted to its own windows with fixed boundary
  environments) increase the global loss. The early stop at pass 4 was therefore correct.
- After 40 passes: per site 0.98376 (vs 0.96390 after 4 passes; central fit 0.99550), excess training loss 1.3e-3
  (vs 3.2e-4 after 4 passes). Fidelity improved while the training loss got worse.
- Reading: on critical chains the parallel relay of width-12 stretches does not converge to the central optimum.
  Candidate fixes: accept an update only if the loss over the stitcher's halo windows and its neighbours' does not
  rise; larger overlap; a few final iterations of the central fit ("polish"). To test.

## Part 4 (Mac, 2026-11-04): the missing central row, critical XXZ Delta = 0.5 at N = 1,024
`scaling.py --target xxz --anisotropy 0.5 --L 2 --ns 1024 --workers 12` on the 14-core Mac (same target recipe,
same settings as the Brev table; the Mac rebuilt the target itself).

| N | method | machine | per-site fidelity | excess training loss | held-out KL | passes | wall s |
|---|---|---|---|---|---|---|---|
| 1024 | central | Mac, all threads | 0.996135 | 1.6e-06 | 2.0e-05 | - | 7,801 |
| 1024 | relay-12 | Mac | 0.990039 | 3.8e-04 | 7.5e-04 | 4 | 113 |
| 1024 | relay-64 | Brev (part 2) | 0.990170 | 3.8e-04 | 7.5e-04 | 4 | 44 |

- Negative first: on this critical chain the relay is clearly worse than the central fit at N = 1,024 as well:
  per-site infidelity 1.0e-2 vs 3.9e-3 (about 2.5x), excess training loss 240x larger, held-out KL 38x larger.
  The early stop is not the cause (part 3).
- The central fit took 2.2 hours on the Mac (the slowest central fit of the whole study; Brev never finished it).
  The relay was 69x faster on the same Mac, but at lower accuracy, so this is NOT a speed-up claim.
- Paper: speed-up claims only for the gapped chains (Ising g = 1.5, XXZ Delta = 1.5), where relay = central;
  the critical chains go in the limits section with this row. The Mac and Brev relay agree (0.99004 vs 0.99017:
  different machines rebuilt the target, small differences in the DMRG target are expected).

## Part 5 (main Mac, 2026-11-04): time to equal accuracy on the critical chain (XXZ Delta = 0.5, N = 1,024)
`time_to_accuracy.py --hans ../hans` (commit 13b285b), one session on the 14-core Mac: relay-12 re-timed, then
the central fit from the relay's answer ("polish"), then the central fit from the usual start, each scored at
checkpoints (5, 10, 20, 40, 80, then every 60 s of fit time; scoring time excluded). Table:
`time-to-accuracy/summary.md`.

- Speed-up at equal accuracy (positive): the relay reaches per-site 0.9900 in 62 s. The central fit from the usual
  start first reaches that per-site fidelity at the 500 s checkpoint (between 440 and 500 s): 7-8x. Judged by the
  data alone (training loss), the central fit reaches the relay's training loss at the 200 s checkpoint (between
  140 and 200 s): 2-3x. Quote both; the data-only number is the one an experiment could use.
- The central fit's final accuracy is higher: per-site 0.9961 after 7,488 s (iteration cap 20,000 reached), the
  same endpoint as the earlier run. So on this critical chain the relay gets to a good answer several times faster
  but stops short of the best one.
- Relay + central polish (negative): starting the central fit from the relay's answer ends at per-site 0.9943
  (excess training loss 2.6e-6) after 2,283 s, below the central fit's 0.9961; the optimizer stopped by its
  tolerance, not the cap (5,951 iterations). Relay + polish (2,345 s) is better than the relay alone but does not
  reach the central optimum: the relay leaves the fit in a region the global optimizer does not leave.
- Paper: limits section. "On a critical chain the relay reaches per-qubit fidelity 0.990 several times faster
  than the central fit (7-8x by fidelity, 2-3x by training loss) but stops below the central optimum (0.9961), and
  a central refinement from the relay's answer does not close the gap (0.9943)."

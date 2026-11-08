# Frozen speed-up run (SIMULATED): relay vs a tuned central fit on the same cores, N = 1,024

Script `frozen_speedup.py` (package qs-frozen.tgz = benchmark at 184cd42 + Hans 979ab58). Settings written to
`protocol.json` at 2026-11-04 17:10 UTC, before any timing. Machine: Brev / GCP, AMD EPYC 7B13, 2 sockets, 64
physical cores (128 logical). Targets: Ising g = 1.5 and XXZ Delta = 1.5 (both gapped), N = 1,024, exact 2-site
data, bond 16, stretches 12/2, the same saved target, data and start for every job. Each job a fresh process
pinned to the first K physical cores (central: K threads; relay: K single-threaded stitchers). Two repeats per
cell; table values are medians. Finished 2026-11-05 06:14 UTC. Full table: `summary.md`; per-job rows:
`results.json`; log: `run.log`.

| | Ising g = 1.5 | XXZ Delta = 1.5 |
|---|---|---|
| best central fit (any K, or all 128 threads unpinned) | 278 s (all threads) | 997 s (all threads) |
| relay, 64 cores | 56 s | 79 s |
| headline: best central / relay-64 | **5.0x** | **12.7x** |
| central / relay at equal cores, K = 64 | 5.8x | 15.0x |
| central / relay at equal cores, K = 1 | 2.9x | 5.6x |
| relay speed-up, 1 -> 64 cores | 13.8x | 15.0x |
| central speed-up, 1 core -> best | 8.1x (all threads) | 6.6x (all threads); 5.9x at K = 16, flat beyond |
| per-site fidelity, central (range over K) | 0.99984 - 0.99986 | 0.99840 - 0.99872 |
| per-site fidelity, relay | 0.99987 | 0.99897 |

Reading:
- Headline (conservative): the relay on 64 physical cores is 5.0x (Ising) and 12.7x (XXZ) faster than the BEST
  central fit we could run on the same machine, which was the unpinned run using all 128 logical cores, i.e. more
  hardware than the relay used. At the same 64 cores: 5.8x and 15.0x.
- The relay is at least as accurate in every cell (per-site 0.99987 vs 0.99984-0.99986 Ising; 0.99897 vs
  0.99840-0.99872 XXZ). Gapped chains only; on critical chains see scaling-brev part 5 (faster to the relay's
  accuracy, but the central optimum is higher).
- Two sources of the speed-up, to be stated separately: (1) the relay is already faster on ONE core (2.9x, 5.6x):
  fitting short stretches with fixed boundaries converges in less work than fitting the whole chain at once;
  (2) parallel scaling: the relay keeps gaining up to 64 cores (13.8-15.0x), while the central fit stops gaining
  beyond 16-32 cores (best 5.6-7.2x on pinned cores).
- This replaces the earlier preliminary 14-15x (relay-64 vs relay-1) as the paper's speed-up claim; the earlier
  numbers compared the relay with itself.
- The central fit's per-site fidelity varies slightly with K (0.9984-0.9987 for XXZ): different thread counts
  change the floating-point order and with it the optimization path. Reported, not hidden.
- Failures: one XXZ relay repeat (K = 8, repeat 1) crashed in Python's process-pool cleanup (semaphore error, as in
  earlier Brev runs), not in the fit; that cell has one timing. The 12-hour cap skipped five XXZ repeat-1 jobs;
  they were rerun without the cap (finish2.sh) and are included.

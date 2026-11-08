# Parallel relay on the user's Mac (SIMULATED; scaling.py, Apple arm64, 14 logical cores, 2026-11-03)

Ising g = 1.5, exact 2-site data, bond 16, stretches 12/2, relay early stop 1e-7 per shot.
`python benchmark/guo_yang/scaling.py --hans ../hans --target ising --g 1.5 --L 2 --ns 64,128,256 --workers 1,2,4,8`

| N | central (all threads) | relay, 1 stitcher | 2 | 4 | 8 | speed-up with 8 |
|---|---|---|---|---|---|---|
| 64 | 15 s, per site 0.999938 | 25 s, 0.999907 | 17 s | 11 s | 12 s | 2.1x |
| 128 | 25 s, 0.999926 | 69 s, 0.999847 | 39 s | 25 s | 16 s | 4.2x |
| 256 | 34 s, 0.999897 | 132 s, 0.999854 | 76 s | 45 s | 30 s | 4.4x |
- Parallel works: identical results for every number of stitchers, speed-up 4.2-4.4x with 8 stitchers at N >= 128
  (about 55% efficiency) and growing with N (more stretches to share out).
- Up to N = 256 (superseded for larger N below): on one 14-core machine the central fit, which uses all cores through JAX, is about as fast as
  the relay with 8 stitchers (N = 128: 25 s vs 16 s; N = 256: 34 s vs 30 s) and more accurate (excess training
  loss 2.6e-8 / 5.3e-8 vs 2.3e-7 to 2.5e-7; whole-state fidelity at N = 256 0.974 vs 0.963). The relay stopped
  after 7 passes; its remaining gap is convergence, not information (held-out KL 1e-5).
- The central fit's time grew slower than N here (15, 25, 34 s); the relay's grew about linearly. Up to N = 256 a wall-time
  advantage of the relay on a single machine is not shown (see below for N >= 512); its case rests on data locality (each stitcher holds
  only its own windows) and on spreading over many machines.

## Larger N on the Mac (run-log.md; same settings)
| N | central | relay-1 | relay-4 | relay-8 | relay-12 | speed-up relay-12 vs relay-1 |
|---|---|---|---|---|---|---|
| 512 | 71 s, per site 0.999863, F 0.932 | 196 s, 0.999856, F 0.929 | 65 s | 43 s | 40 s | 4.96x |
| 1024 | 144 s, 0.999847, F 0.855 | 405 s, 0.999889, F 0.893 | 121 s | 79 s | 66 s | 6.09x |
- At N = 1024 the relay's fidelity printed as nan: overflow in quantum_swarms.physics.MPS.fidelity for an
  unnormalized chain. Fixed in scaling.py (mixed_fit.fidelity_with_pure, scaled site by site) with a --rescore
  option; the numbers above were recomputed from the saved chains (cloud workspace): relay 0.8926 (0.999889 per
  site), central 0.8552 (0.999847, unchanged).
- Crossover: from N = 512 the relay with 8-12 stitchers is faster than the central fit on all 14 cores
  (N = 1024: 66 s vs 144 s, 2.2x) and at N = 1024 also more accurate (0.893 vs 0.855). The central fit's time
  roughly doubles with N from 256 on (34, 71, 144 s).
- Stricter early stop (1e-8) at N = 256, relay-8: 11 passes, 42 s, per site 0.999882 (central 0.999897, 33 s;
  relay with 1e-7 stop 0.999854, 30 s): the accuracy gap to the central fit is convergence and closes with passes.

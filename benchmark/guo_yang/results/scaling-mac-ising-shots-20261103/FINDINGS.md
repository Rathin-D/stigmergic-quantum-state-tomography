# Scaling with finite shots (SIMULATED): Ising g = 1.5, 2-site windows, N = 64-1,024

Run on the Mac, 2026-11-03: `scaling.py --target ising --g 1.5 --L 2 --ns 64,256,1024 --workers 1,12 --data shots
--copies C --label ising-g1.5-shotsC`, C = 1,000 / 10,000 / 100,000 shots per window and Pauli setting (each window
sampled independently; data seed 0). Bond 16, stretch width 12. Tables: `shotsC.md`.

| shots per window and setting | per-site fidelity central (N = 64 / 256 / 1,024) | relay (N = 64 / 256 / 1,024) | speed-up relay-12 vs relay-1 at N = 1,024 |
|---|---|---|---|
| 1,000 | 0.99638 / 0.99599 / 0.99584 | 0.99617 / 0.99583 / 0.99574 | 5.5x |
| 10,000 | 0.99892 / 0.99891 / 0.99883 | 0.99885 / 0.99889 / 0.99882 | 5.7x |
| 100,000 | 0.99975 / 0.99970 / 0.99970 | 0.99965 / 0.99967 / 0.99969 | 6.0x |
| exact (reference) | 0.99994 / 0.99990 / 0.99985 (earlier run) | | |

- Per-site fidelity does not depend on N at fixed shots: the per-site error is set by the shot noise, not by the
  chain length. Whole-state fidelity then falls as (per-site)^N, e.g. 0.74 at N = 1,024 with 100,000 shots.
- Per-site infidelity falls by about 3.5x and 4x per factor 10 in shots, i.e. roughly as shots^(-0.55-0.6): closer
  to 1/sqrt(shots) than to 1/shots. The theory session predicted 1/shots for a fit with the matched bond and a slower
  law for an oversized bond (bond 16 here vs about 4-8 needed): consistent, to be checked with a matched bond.
- Relay matches the central fit within 1e-4 per site at every N and shot number.
- Negative excess training loss (fit below the truth on the same noisy data) is expected with shot noise.

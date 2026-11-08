# Whole-register shots (SIMULATED): Ising g = 1.5, 2-site windows, N = 64-1,024

Run on the second Mac (ctparies, 8 logical cores), 2026-11-04: `scaling.py --target ising --g 1.5 --L 2
--ns 64,256,1024 --workers 1,12 --data register --copies C --label ising-g1.5-registerC`, C = 1,000 / 10,000 /
100,000 (commit 3efc686). Every simulated shot measures ALL qubits in one of the 3^2 = 9 periodic Pauli patterns,
C shots per pattern, as on hardware; every window's counts come from those same shots, so overlapping windows
share shots. Each window still gets C shots per 2-site setting, the same as the independent-window run
(`scaling-mac-ising-shots-20261103`). Tables: `registerC.md` (their header line still says "multinomial per
window and setting"; that text is not updated for this mode, the data are whole-register shots).

| shots per window and setting | per-site, whole register: central (N = 64 / 256 / 1,024) | relay (N = 64 / 256 / 1,024) | per-site, independent windows: central (same N) |
|---|---|---|---|
| 1,000 | 0.99688 / 0.99615 / 0.99615 | 0.99681 / 0.99609 / 0.99611 | 0.99638 / 0.99599 / 0.99584 |
| 10,000 | 0.99906 / 0.99896 / 0.99897 | 0.99901 / 0.99896 / 0.99896 | 0.99892 / 0.99891 / 0.99883 |
| 100,000 | 0.99978 / 0.99973 / 0.99972 | 0.99966 / 0.99966 / 0.99970 | 0.99975 / 0.99970 / 0.99970 |

- Whole-register shots are as good as independent windows at equal shots per window and setting, in fact slightly
  better: per-site infidelity 4-16% smaller at every N and shot number (ratio independent / register 1.04-1.16).
  Likely reason: shared shots make the data of overlapping windows consistent with each other.
- They need far fewer prepared copies of the state: 9 x C in total instead of (N - 1) x 9 x C, i.e. 1,023x fewer at
  N = 1,024. This is the hardware-relevant count.
- Same shot law: per-site infidelity at N = 1,024 falls as shots^(-0.57) (3.85e-3, 1.03e-3, 2.8e-4), as in the
  independent-window run (-0.55 to -0.6). Per-site fidelity again does not depend on N.
- Relay matches the central fit within 5e-5 per site at N = 1,024 (within 1.2e-4 at smaller N, 100,000 shots).
- Timings are NOT comparable with the other tables: this Mac has 8 cores and relay-12 runs 12 stitchers on them.
- Negative excess training loss (fit below the truth on the same noisy data) is expected with shot noise.

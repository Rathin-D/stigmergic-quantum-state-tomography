# Frozen speed-up run (SIMULATED)

Settings frozen in protocol.json before any timing. N = 1024, exact 2-site data, bond 16, stretches 12/2. Times are fit wall times (median over repeats), each job a fresh process pinned to the first K physical cores (64 available). Machine: AMD EPYC 7B13.

### ising-g1.5, N = 1024

| cores K | central s | relay s | central / relay (same K) | relay speed-up vs relay-1 | central speed-up vs central-1 | per-site central | per-site relay | runs (c / r) |
|---|---|---|---|---|---|---|---|---|
| 1 | 2240 | 772 | 2.90 | 1.00 | 1.00 | 0.999861 | 0.999870 | 2 / 2 |
| 4 | 723 | 257 | 2.81 | 3.00 | 3.10 | 0.999855 | 0.999870 | 2 / 2 |
| 8 | 420 | 166 | 2.52 | 4.64 | 5.33 | 0.999844 | 0.999870 | 2 / 2 |
| 16 | 393 | 103 | 3.81 | 7.48 | 5.70 | 0.999863 | 0.999870 | 2 / 2 |
| 32 | 310 | 67 | 4.66 | 11.61 | 7.22 | 0.999853 | 0.999870 | 2 / 2 |
| 64 | 325 | 56 | 5.79 | 13.75 | 6.89 | 0.999861 | 0.999870 | 2 / 2 |
| all (no pinning, default threads) | 278 | - | - | - | - | 0.999861 | - | - |

Headline: best central 278 s (K = all) vs best relay 56 s (K = 64): **4.96x** faster (median times).

### xxz-d1.5, N = 1024

| cores K | central s | relay s | central / relay (same K) | relay speed-up vs relay-1 | central speed-up vs central-1 | per-site central | per-site relay | runs (c / r) |
|---|---|---|---|---|---|---|---|---|
| 1 | 6627 | 1178 | 5.63 | 1.00 | 1.00 | 0.998417 | 0.998965 | 2 / 2 |
| 4 | 2692 | 395 | 6.81 | 2.98 | 2.46 | 0.998724 | 0.998965 | 2 / 2 |
| 8 | 1702 | 252 | 6.75 | 4.67 | 3.89 | 0.998662 | 0.998965 | 2 / 1 failed-rc1 |
| 16 | 1120 | 157 | 7.11 | 7.48 | 5.92 | 0.998397 | 0.998965 | 2 / 2 |
| 32 | 1139 | 100 | 11.44 | 11.84 | 5.82 | 0.998623 | 0.998965 | 2 / 2 |
| 64 | 1181 | 79 | 15.00 | 14.96 | 5.61 | 0.998669 | 0.998965 | 2 / 2 |
| all (no pinning, default threads) | 997 | - | - | - | - | 0.998669 | - | - |

Headline: best central 997 s (K = all) vs best relay 79 s (K = 64): **12.66x** faster (median times).


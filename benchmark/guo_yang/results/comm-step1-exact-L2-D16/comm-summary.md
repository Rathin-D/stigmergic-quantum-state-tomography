Run on Rathindra's Mac, 2026-11-01, commit a4dcbaa (before message-error logging), 189 s total.

SIMULATED. N = 22, exact 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4]. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|
| original | all | 64 | 0.9848 (0.9812-0.9864) | 542,720 | 8,382,720 | 15 |
| full | all | 64 | 0.9834 (0.9831-0.9841) | 71,680 | 7,911,680 | 15 |
| rank0 | 0 | 64 | 0.0589 (0.0126-0.1184) | 0 | 7,840,000 | 38 |
| rank1 | 1 | 64 | 0.5561 (0.3139-0.6555) | 21,200 | 7,861,200 | 72 |
| rank2 | 2 | 64 | 0.9695 (0.9364-0.9841) | 42,400 | 7,882,400 | 72 |
| rank3 | 3 | 64 | 0.9731 (0.9475-0.9836) | 62,160 | 7,902,160 | 46 |
| rank4 | 4 | 64 | 0.9810 (0.9719-0.9835) | 67,520 | 7,907,520 | 39 |
| bits4 | all | 4 | 0.9261 (0.8180-0.9777) | 4,480 | 7,844,480 | 38 |
| bits8 | all | 8 | 0.9496 (0.8169-0.9841) | 8,960 | 7,848,960 | 37 |
| bits16 | all | 16 | 0.9834 (0.9828-0.9837) | 17,920 | 7,857,920 | 38 |
| bits32 | all | 32 | 0.9833 (0.9828-0.9837) | 35,840 | 7,875,840 | 21 |

Full-information relay: mean fidelity 0.9834. Within delta = 0.005: fewest boundary bits 17,920 (bits16); total bits then 7,857,920.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.58e-01, r=2: 2.91e-03, r=3: 4.67e-04, r=4: 1.61e-05

Run on Rathindra's Mac, 2026-11-01, Schmidt-gauge version (before --gauge original), 78 s total.

SIMULATED. N = 22, finite-shot (100000 copies per pattern) 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4]. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | loss vs full | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.9874 (0.9859-0.9880) | 0.9878 | -0.0115 | 0.00e+00 | 757,760 | 11,800,832 | 15 |
| full | all | 64 | 0.9759 (0.9756-0.9768) | 0.9757 | 0.0000 | 1.57e-17 | 87,040 | 11,130,112 | 15 |
| rank0 | 0 | 64 | 0.0637 (0.0089-0.1124) | 0.0590 | 0.9122 | 6.35e-01 | 0 | 11,043,072 | 15 |
| rank1 | 1 | 64 | 0.6026 (0.4732-0.6591) | 0.6362 | 0.3733 | 1.98e-01 | 21,200 | 11,064,272 | 15 |
| rank2 | 2 | 64 | 0.9527 (0.9322-0.9774) | 0.9462 | 0.0232 | 1.61e-03 | 42,400 | 11,085,472 | 15 |
| rank3 | 3 | 64 | 0.9664 (0.9552-0.9763) | 0.9643 | 0.0096 | 9.75e-05 | 63,600 | 11,106,672 | 15 |
| rank4 | 4 | 64 | 0.9759 (0.9747-0.9766) | 0.9762 | 0.0000 | 3.02e-06 | 82,880 | 11,125,952 | 15 |
| bits4 | all | 4 | 0.9245 (0.8594-0.9750) | 0.9222 | 0.0514 | 8.99e-03 | 5,440 | 11,048,512 | 15 |
| bits8 | all | 8 | 0.9762 (0.9752-0.9784) | 0.9756 | -0.0002 | 1.79e-03 | 10,880 | 11,053,952 | 15 |
| bits16 | all | 16 | 0.9763 (0.9759-0.9768) | 0.9763 | -0.0003 | 1.29e-05 | 21,760 | 11,064,832 | 15 |
| bits32 | all | 32 | 0.9761 (0.9758-0.9765) | 0.9761 | -0.0002 | 1.63e-09 | 43,520 | 11,086,592 | 10 |

Full-information relay: mean fidelity 0.9759. Within delta = 0.005: fewest boundary bits 10,880 (bits8); total bits then 11,053,952.

Target weight dropped at the message cuts, summed: r=1: 7.01e-01, r=2: 8.76e-03, r=3: 1.32e-03, r=4: 3.52e-05
Per cut: c=3: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=7: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=11: r1 1.6e-01, r2 2.9e-03, r3 4.7e-04, r4 1.6e-05; c=15: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=19: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07

Run on Rathindra's Mac, 2026-11-01 ~21:20, commit ad0a687 (original gauge), --only rank1,rank2,rank3.

## N22-width6-10seeds

SIMULATED. N = 22, exact 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], original gauge. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | paired loss mean (worst) | seeds lost > delta | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.9852 (0.9812-0.9891) | 0.9856 | -0.0002 (0.0002) | 0/10 | 0.00e+00 | 557,056 | 8,543,488 | 15 |
| full | all | 64 | 0.9850 (0.9809-0.9891) | 0.9855 | 0.0000 (0.0000) | 0/10 | 1.69e-17 | 72,704 | 8,059,136 | 15 |
| rank1 | 1 | 64 | 0.4498 (0.2398-0.6835) | 0.4447 | 0.5352 (0.7459) | 10/10 | 1.91e-01 | 21,200 | 8,007,632 | 14 |
| rank2 | 2 | 64 | 0.9387 (0.8306-0.9826) | 0.9690 | 0.0463 (0.1584) | 7/10 | 4.42e-03 | 42,400 | 8,028,832 | 14 |
| rank3 | 3 | 64 | 0.9848 (0.9811-0.9889) | 0.9852 | 0.0002 (0.0006) | 0/10 | 5.03e-05 | 62,256 | 8,048,688 | 15 |

Full-information relay: mean fidelity 0.9850. Within delta = 0.005: fewest boundary bits 62,256 (rank3); total bits then 8,048,688. Every seed within delta (paired): fewest boundary bits 62,256 (rank3); total bits then 8,048,688. Bits are a modelled payload (values x bits + kept indices), not serialized bytes.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.58e-01, r=2: 2.91e-03, r=3: 4.67e-04, r=4: 1.61e-05

Target weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), summed over those cuts: r=1: 7.01e-01, r=2: 8.76e-03, r=3: 1.32e-03, r=4: 3.52e-05
Per cut: c=3: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=7: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=11: r1 1.6e-01, r2 2.9e-03, r3 4.7e-04, r4 1.6e-05; c=15: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=19: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07

Law check: 5 message cuts [3, 7, 11, 15, 19]. For rank cuts (full precision), paired loss / (number of cuts x mean message error): rank1 0.56, rank2 2.09, rank3 0.90. A value that stays the same across ranks, data and settings supports loss ~ constant x (sum over cuts of the weight dropped); the analogous bound for cutting an MPS would allow at most 2.

Message error = trace distance between the true and the sent message, averaged over all messages of all turns (for a rank cut, the model's own Schmidt weight dropped).

total 33 s; results in experiments/runs/benchmark-comm-exact

## N22-width4

SIMULATED. N = 22, exact 2-site data, bond 16, stretches 4/2, 40 passes, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], original gauge. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | paired loss mean (worst) | seeds lost > delta | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.9748 (0.9622-0.9808) | 0.9766 | 0.0000 (0.0038) | 0/10 | 0.00e+00 | 1,074,176 | 12,991,488 | 26 |
| full | all | 64 | 0.9748 (0.9595-0.9796) | 0.9760 | 0.0000 (0.0000) | 0/10 | 1.58e-17 | 152,064 | 12,069,376 | 26 |
| rank1 | 1 | 64 | 0.1716 (0.0150-0.4042) | 0.0879 | 0.8033 (0.9602) | 10/10 | 1.79e-01 | 47,520 | 11,964,832 | 26 |
| rank2 | 2 | 64 | 0.9216 (0.8552-0.9738) | 0.9278 | 0.0532 (0.1224) | 10/10 | 9.36e-03 | 94,880 | 12,012,192 | 25 |
| rank3 | 3 | 64 | 0.9679 (0.9394-0.9791) | 0.9728 | 0.0070 (0.0362) | 4/10 | 2.00e-04 | 134,656 | 12,051,968 | 22 |

Full-information relay: mean fidelity 0.9748. Within delta = 0.005: fewest boundary bits 152,064 (full); total bits then 12,069,376. Every seed within delta (paired): fewest boundary bits 152,064 (full); total bits then 12,069,376. Bits are a modelled payload (values x bits + kept indices), not serialized bytes.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.58e-01, r=2: 2.91e-03, r=3: 4.67e-04, r=4: 1.61e-05

Target weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), summed over those cuts: r=1: 1.45e+00, r=2: 1.73e-02, r=3: 2.62e-03, r=4: 7.07e-05
Per cut: c=1: r1 7.5e-02, r2 0.0e+00, r3 0.0e+00, r4 0.0e+00; c=3: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=5: r1 1.4e-01, r2 1.5e-03, r3 2.2e-04, r4 3.6e-06; c=7: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=9: r1 1.6e-01, r2 2.8e-03, r3 4.4e-04, r4 1.4e-05; c=11: r1 1.6e-01, r2 2.9e-03, r3 4.7e-04, r4 1.6e-05; c=13: r1 1.6e-01, r2 2.8e-03, r3 4.4e-04, r4 1.4e-05; c=15: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=17: r1 1.4e-01, r2 1.5e-03, r3 2.2e-04, r4 3.6e-06; c=19: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=21: r1 7.5e-02, r2 0.0e+00, r3 0.0e+00, r4 0.0e+00

Law check: 11 message cuts [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]. For rank cuts (full precision), paired loss / (number of cuts x mean message error): rank1 0.41, rank2 0.52, rank3 3.17. A value that stays the same across ranks, data and settings supports loss ~ constant x (sum over cuts of the weight dropped); the analogous bound for cutting an MPS would allow at most 2.

Message error = trace distance between the true and the sent message, averaged over all messages of all turns (for a rank cut, the model's own Schmidt weight dropped).

total 108 s; results in experiments/runs/benchmark-comm-exact-width4

## N50-width6

SIMULATED. N = 50, exact 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], original gauge. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | paired loss mean (worst) | seeds lost > delta | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.8542 (0.8522-0.8597) | 0.8537 | 0.0001 (0.0006) | 0/10 | 0.00e+00 | 804,864 | 12,598,784 | 22 |
| full | all | 64 | 0.8543 (0.8528-0.8596) | 0.8536 | 0.0000 (0.0000) | 0/10 | 7.31e-18 | 140,288 | 11,934,208 | 24 |
| rank1 | 1 | 64 | 0.5246 (0.4106-0.5707) | 0.5469 | 0.3297 (0.4426) | 10/10 | 1.38e-01 | 57,528 | 11,851,448 | 30 |
| rank2 | 2 | 64 | 0.8328 (0.7853-0.8532) | 0.8408 | 0.0215 (0.0679) | 7/10 | 4.23e-04 | 113,792 | 11,907,712 | 23 |
| rank3 | 3 | 64 | 0.8539 (0.8487-0.8591) | 0.8538 | 0.0004 (0.0060) | 1/10 | 2.17e-05 | 129,376 | 11,923,296 | 19 |

Full-information relay: mean fidelity 0.8543. Within delta = 0.005: fewest boundary bits 129,376 (rank3); total bits then 11,923,296. Every seed within delta (paired): fewest boundary bits 140,288 (full); total bits then 11,934,208. Bits are a modelled payload (values x bits + kept indices), not serialized bytes.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.92e-01, r=2: 7.42e-03, r=3: 1.48e-03, r=4: 1.23e-04

Target weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), summed over those cuts: r=1: 2.03e+00, r=2: 5.69e-02, r=3: 1.06e-02, r=4: 7.35e-04
Per cut: c=3: r1 1.2e-01, r2 6.8e-04, r3 8.3e-05, r4 3.9e-07; c=7: r1 1.6e-01, r2 2.8e-03, r3 4.5e-04, r4 1.5e-05; c=11: r1 1.7e-01, r2 4.7e-03, r3 8.3e-04, r4 4.6e-05; c=15: r1 1.8e-01, r2 6.0e-03, r3 1.1e-03, r4 7.9e-05; c=19: r1 1.9e-01, r2 6.9e-03, r3 1.4e-03, r4 1.1e-04; c=23: r1 1.9e-01, r2 7.4e-03, r3 1.5e-03, r4 1.2e-04; c=27: r1 1.9e-01, r2 7.4e-03, r3 1.5e-03, r4 1.2e-04; c=31: r1 1.9e-01, r2 6.9e-03, r3 1.4e-03, r4 1.1e-04; c=35: r1 1.8e-01, r2 6.0e-03, r3 1.1e-03, r4 7.9e-05; c=39: r1 1.7e-01, r2 4.7e-03, r3 8.3e-04, r4 4.6e-05; c=43: r1 1.6e-01, r2 2.8e-03, r3 4.5e-04, r4 1.5e-05; c=47: r1 1.2e-01, r2 6.8e-04, r3 8.3e-05, r4 3.9e-07

Law check: 12 message cuts [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]. For rank cuts (full precision), paired loss / (number of cuts x mean message error): rank1 0.20, rank2 4.24, rank3 1.54. A value that stays the same across ranks, data and settings supports loss ~ constant x (sum over cuts of the weight dropped); the analogous bound for cutting an MPS would allow at most 2.

Message error = trace distance between the true and the sent message, averaged over all messages of all turns (for a rank cut, the model's own Schmidt weight dropped).

total 104 s; results in experiments/runs/benchmark-comm-exact-n50

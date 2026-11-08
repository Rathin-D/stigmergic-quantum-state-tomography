Run on Rathindra's Mac, 2026-11-01, commit d51d112 (original gauge).

SIMULATED. N = 22, exact 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4], original gauge. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | paired loss mean (worst) | seeds lost > delta | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.9848 (0.9812-0.9864) | 0.9858 | -0.0001 (0.0002) | 0/5 | 0.00e+00 | 542,720 | 8,382,720 | 16 |
| full | all | 64 | 0.9847 (0.9809-0.9866) | 0.9856 | 0.0000 (0.0000) | 0/5 | 1.59e-17 | 71,680 | 7,911,680 | 16 |
| rank0 | 0 | 64 | 0.1660 (0.1011-0.2876) | 0.1473 | 0.8187 (0.8799) | 5/5 | 5.95e-01 | 0 | 7,840,000 | 14 |
| rank1 | 1 | 64 | 0.4665 (0.2398-0.6835) | 0.4551 | 0.5182 (0.7459) | 5/5 | 1.85e-01 | 21,200 | 7,861,200 | 14 |
| rank2 | 2 | 64 | 0.9655 (0.9276-0.9822) | 0.9776 | 0.0192 (0.0581) | 3/5 | 3.12e-03 | 42,400 | 7,882,400 | 14 |
| rank3 | 3 | 64 | 0.9846 (0.9811-0.9865) | 0.9850 | 0.0001 (0.0006) | 0/5 | 4.46e-05 | 62,160 | 7,902,160 | 16 |
| rank4 | 4 | 64 | 0.9847 (0.9809-0.9866) | 0.9855 | -0.0000 (0.0002) | 0/5 | 7.60e-06 | 67,520 | 7,907,520 | 16 |
| bits4 | all | 4 | 0.9626 (0.9465-0.9767) | 0.9677 | 0.0221 (0.0344) | 5/5 | 1.16e-02 | 4,480 | 7,844,480 | 16 |
| bits8 | all | 8 | 0.9852 (0.9838-0.9860) | 0.9854 | -0.0005 (0.0007) | 0/5 | 1.78e-03 | 8,960 | 7,848,960 | 16 |
| bits10 | all | 10 | 0.9854 (0.9837-0.9870) | 0.9851 | -0.0007 (0.0007) | 0/5 | 4.39e-04 | 11,200 | 7,851,200 | 15 |
| bits12 | all | 12 | 0.9846 (0.9796-0.9865) | 0.9857 | 0.0001 (0.0014) | 0/5 | 2.20e-04 | 13,440 | 7,853,440 | 16 |
| bits14 | all | 14 | 0.9850 (0.9825-0.9862) | 0.9853 | -0.0003 (0.0004) | 0/5 | 5.41e-05 | 15,680 | 7,855,680 | 15 |
| bits16 | all | 16 | 0.9843 (0.9779-0.9862) | 0.9859 | 0.0004 (0.0031) | 0/5 | 1.35e-05 | 17,920 | 7,857,920 | 15 |
| bits32 | all | 32 | 0.9846 (0.9809-0.9863) | 0.9854 | 0.0001 (0.0003) | 0/5 | 1.66e-09 | 35,840 | 7,875,840 | 15 |
| rank3-bits8 | 3 | 8 | 0.9844 (0.9800-0.9863) | 0.9851 | 0.0003 (0.0010) | 0/5 | 1.79e-03 | 8,400 | 7,848,400 | 15 |
| rank3-bits12 | 3 | 12 | 0.9844 (0.9798-0.9863) | 0.9851 | 0.0003 (0.0011) | 0/5 | 2.45e-04 | 12,240 | 7,852,240 | 15 |
| rank3-bits16 | 3 | 16 | 0.9844 (0.9801-0.9860) | 0.9852 | 0.0003 (0.0008) | 0/5 | 5.60e-05 | 16,080 | 7,856,080 | 16 |
| rank4-bits8 | 4 | 8 | 0.9844 (0.9789-0.9862) | 0.9855 | 0.0003 (0.0021) | 0/5 | 1.78e-03 | 9,280 | 7,849,280 | 16 |
| rank4-bits12 | 4 | 12 | 0.9842 (0.9790-0.9864) | 0.9853 | 0.0005 (0.0019) | 0/5 | 2.24e-04 | 13,440 | 7,853,440 | 12 |
| rank4-bits16 | 4 | 16 | 0.9851 (0.9828-0.9863) | 0.9856 | -0.0004 (0.0003) | 0/5 | 2.06e-05 | 17,600 | 7,857,600 | 10 |

Full-information relay: mean fidelity 0.9847. Within delta = 0.005: fewest boundary bits 8,400 (rank3-bits8); total bits then 7,848,400. Every seed within delta (paired): fewest boundary bits 8,400 (rank3-bits8); total bits then 7,848,400. Bits are a modelled payload (values x bits + kept indices), not serialized bytes.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.58e-01, r=2: 2.91e-03, r=3: 4.67e-04, r=4: 1.61e-05

Target weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), summed over those cuts: r=1: 7.01e-01, r=2: 8.76e-03, r=3: 1.32e-03, r=4: 3.52e-05
Per cut: c=3: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=7: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=11: r1 1.6e-01, r2 2.9e-03, r3 4.7e-04, r4 1.6e-05; c=15: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=19: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07

Message error = trace distance between the true and the sent message, averaged over all messages of all turns (for a rank cut, the model's own Schmidt weight dropped).

total 135 s; results in experiments/runs/benchmark-comm-exact

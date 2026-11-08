Run on Rathindra's Mac, 2026-11-01, commit d51d112 (original gauge).

SIMULATED. N = 22, finite-shot (100000 copies per pattern) 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4], original gauge. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | paired loss mean (worst) | seeds lost > delta | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.9874 (0.9859-0.9880) | 0.9878 | -0.0003 (0.0004) | 0/5 | 0.00e+00 | 757,760 | 11,800,832 | 15 |
| full | all | 64 | 0.9871 (0.9853-0.9884) | 0.9878 | 0.0000 (0.0000) | 0/5 | 1.62e-17 | 87,040 | 11,130,112 | 15 |
| rank0 | 0 | 64 | 0.1082 (0.0208-0.1433) | 0.1334 | 0.8789 (0.9656) | 5/5 | 6.64e-01 | 0 | 11,043,072 | 13 |
| rank1 | 1 | 64 | 0.2531 (0.0688-0.5473) | 0.2272 | 0.7340 (0.9190) | 5/5 | 2.03e-01 | 21,200 | 11,064,272 | 15 |
| rank2 | 2 | 64 | 0.9741 (0.9672-0.9821) | 0.9718 | 0.0130 (0.0207) | 5/5 | 2.26e-03 | 42,400 | 11,085,472 | 14 |
| rank3 | 3 | 64 | 0.9864 (0.9812-0.9884) | 0.9878 | 0.0007 (0.0051) | 1/5 | 1.77e-04 | 63,600 | 11,106,672 | 15 |
| rank4 | 4 | 64 | 0.9872 (0.9855-0.9882) | 0.9874 | -0.0001 (0.0005) | 0/5 | 6.92e-06 | 82,880 | 11,125,952 | 15 |
| bits4 | all | 4 | 0.9722 (0.9611-0.9814) | 0.9755 | 0.0150 (0.0273) | 4/5 | 1.17e-02 | 5,440 | 11,048,512 | 15 |
| bits8 | all | 8 | 0.9863 (0.9844-0.9875) | 0.9872 | 0.0008 (0.0014) | 0/5 | 1.59e-03 | 10,880 | 11,053,952 | 16 |
| bits10 | all | 10 | 0.9872 (0.9851-0.9881) | 0.9878 | -0.0001 (0.0003) | 0/5 | 4.34e-04 | 13,600 | 11,056,672 | 15 |
| bits12 | all | 12 | 0.9870 (0.9855-0.9884) | 0.9875 | 0.0002 (0.0009) | 0/5 | 2.04e-04 | 16,320 | 11,059,392 | 16 |
| bits14 | all | 14 | 0.9874 (0.9856-0.9884) | 0.9876 | -0.0003 (0.0007) | 0/5 | 5.49e-05 | 19,040 | 11,062,112 | 16 |
| bits16 | all | 16 | 0.9873 (0.9861-0.9883) | 0.9873 | -0.0002 (0.0005) | 0/5 | 1.34e-05 | 21,760 | 11,064,832 | 16 |
| bits32 | all | 32 | 0.9873 (0.9859-0.9882) | 0.9875 | -0.0002 (0.0009) | 0/5 | 1.65e-09 | 43,520 | 11,086,592 | 16 |
| rank3-bits8 | 3 | 8 | 0.9864 (0.9809-0.9883) | 0.9877 | 0.0008 (0.0054) | 1/5 | 1.59e-03 | 9,840 | 11,052,912 | 16 |
| rank3-bits12 | 3 | 12 | 0.9867 (0.9821-0.9884) | 0.9881 | 0.0004 (0.0032) | 0/5 | 3.35e-04 | 13,680 | 11,056,752 | 17 |
| rank3-bits16 | 3 | 16 | 0.9873 (0.9858-0.9880) | 0.9878 | -0.0002 (0.0004) | 0/5 | 1.61e-04 | 17,520 | 11,060,592 | 17 |
| rank4-bits8 | 4 | 8 | 0.9868 (0.9848-0.9879) | 0.9871 | 0.0003 (0.0008) | 0/5 | 1.62e-03 | 11,200 | 11,054,272 | 17 |
| rank4-bits12 | 4 | 12 | 0.9869 (0.9853-0.9880) | 0.9875 | 0.0003 (0.0010) | 0/5 | 2.15e-04 | 16,320 | 11,059,392 | 13 |
| rank4-bits16 | 4 | 16 | 0.9871 (0.9847-0.9883) | 0.9875 | -0.0000 (0.0016) | 0/5 | 1.97e-05 | 21,440 | 11,064,512 | 12 |

Full-information relay: mean fidelity 0.9871. Within delta = 0.005: fewest boundary bits 9,840 (rank3-bits8); total bits then 11,052,912. Every seed within delta (paired): fewest boundary bits 10,880 (bits8); total bits then 11,053,952. Bits are a modelled payload (values x bits + kept indices), not serialized bytes.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.58e-01, r=2: 2.91e-03, r=3: 4.67e-04, r=4: 1.61e-05

Target weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), summed over those cuts: r=1: 7.01e-01, r=2: 8.76e-03, r=3: 1.32e-03, r=4: 3.52e-05
Per cut: c=3: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=7: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=11: r1 1.6e-01, r2 2.9e-03, r3 4.7e-04, r4 1.6e-05; c=15: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=19: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07

Message error = trace distance between the true and the sent message, averaged over all messages of all turns (for a rank cut, the model's own Schmidt weight dropped).

total 141 s; results in experiments/runs/benchmark-comm-shots100000

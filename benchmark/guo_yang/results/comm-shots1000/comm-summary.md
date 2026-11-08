Run on Rathindra's Mac, 2026-11-01, commit d51d112 (original gauge).

SIMULATED. N = 22, finite-shot (1000 copies per pattern) 2-site data, bond 16, stretches 6/2, 40 passes, seeds [0, 1, 2, 3, 4], original gauge. Only boundary messages vary. Bond cap 16; bonds actually used by the fitted chain (seed 0): [2, 4, 7, 8, 8, 9, 9, 9, 8, 9, 8, 7, 9, 8, 8, 8, 9, 8, 7, 4, 2].

| condition | rank | bits/value | fidelity mean (min-max) | median | paired loss mean (worst) | seeds lost > delta | mean message error | boundary bits | total bits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| original | all | 64 | 0.8738 (0.8536-0.8904) | 0.8741 | 0.0003 (0.0161) | 1/5 | 0.00e+00 | 3,190,784 | 51,417,344 | 26 |
| full | all | 64 | 0.8741 (0.8664-0.8853) | 0.8707 | 0.0000 (0.0000) | 0/5 | 1.81e-17 | 179,200 | 48,405,760 | 26 |
| rank0 | 0 | 64 | 0.1885 (0.0553-0.3177) | 0.1820 | 0.6856 (0.8229) | 5/5 | 7.85e-01 | 0 | 48,226,560 | 25 |
| rank1 | 1 | 64 | 0.5708 (0.4842-0.6314) | 0.5648 | 0.3033 (0.3855) | 5/5 | 2.19e-01 | 21,632 | 48,248,192 | 25 |
| rank2 | 2 | 64 | 0.8156 (0.7542-0.8740) | 0.8286 | 0.0585 (0.1155) | 4/5 | 9.92e-03 | 43,264 | 48,269,824 | 25 |
| rank3 | 3 | 64 | 0.8649 (0.8532-0.8875) | 0.8583 | 0.0092 (0.0321) | 3/5 | 1.59e-03 | 64,896 | 48,291,456 | 26 |
| rank4 | 4 | 64 | 0.8717 (0.8638-0.8789) | 0.8702 | 0.0024 (0.0080) | 3/5 | 3.18e-04 | 86,528 | 48,313,088 | 26 |
| bits4 | all | 4 | 0.8340 (0.7654-0.8868) | 0.8456 | 0.0401 (0.1044) | 3/5 | 1.35e-02 | 11,200 | 48,237,760 | 26 |
| bits8 | all | 8 | 0.8733 (0.8626-0.8820) | 0.8753 | 0.0008 (0.0227) | 1/5 | 1.61e-03 | 22,400 | 48,248,960 | 27 |
| bits10 | all | 10 | 0.8774 (0.8674-0.8873) | 0.8770 | -0.0034 (0.0132) | 1/5 | 4.41e-04 | 28,000 | 48,254,560 | 26 |
| bits12 | all | 12 | 0.8822 (0.8680-0.8869) | 0.8856 | -0.0081 (0.0018) | 0/5 | 2.11e-04 | 33,600 | 48,260,160 | 26 |
| bits14 | all | 14 | 0.8805 (0.8619-0.8929) | 0.8821 | -0.0064 (0.0079) | 1/5 | 5.23e-05 | 39,200 | 48,265,760 | 26 |
| bits16 | all | 16 | 0.8774 (0.8606-0.8948) | 0.8787 | -0.0033 (0.0092) | 1/5 | 1.32e-05 | 44,800 | 48,271,360 | 26 |
| bits32 | all | 32 | 0.8754 (0.8674-0.8905) | 0.8734 | -0.0013 (0.0062) | 1/5 | 1.65e-09 | 89,600 | 48,316,160 | 27 |
| rank3-bits8 | 3 | 8 | 0.8674 (0.8487-0.8851) | 0.8681 | 0.0067 (0.0326) | 3/5 | 2.45e-03 | 11,136 | 48,237,696 | 26 |
| rank3-bits12 | 3 | 12 | 0.8543 (0.8226-0.8701) | 0.8635 | 0.0198 (0.0438) | 4/5 | 1.56e-03 | 14,976 | 48,241,536 | 27 |
| rank3-bits16 | 3 | 16 | 0.8616 (0.8423-0.8744) | 0.8614 | 0.0125 (0.0242) | 3/5 | 1.85e-03 | 18,816 | 48,245,376 | 27 |
| rank4-bits8 | 4 | 8 | 0.8736 (0.8563-0.8909) | 0.8760 | 0.0005 (0.0135) | 2/5 | 1.84e-03 | 14,848 | 48,241,408 | 26 |
| rank4-bits12 | 4 | 12 | 0.8775 (0.8634-0.8887) | 0.8801 | -0.0034 (0.0073) | 2/5 | 5.29e-04 | 19,968 | 48,246,528 | 23 |
| rank4-bits16 | 4 | 16 | 0.8705 (0.8251-0.8895) | 0.8868 | 0.0036 (0.0447) | 2/5 | 3.06e-04 | 25,088 | 48,251,648 | 19 |

Full-information relay: mean fidelity 0.8741. Within delta = 0.005: fewest boundary bits 14,848 (rank4-bits8); total bits then 48,241,408. Every seed within delta (paired): fewest boundary bits 33,600 (bits12); total bits then 48,260,160. Bits are a modelled payload (values x bits + kept indices), not serialized bytes.

Target Schmidt weights discarded at the middle cut if only the top r are kept: r=1: 1.58e-01, r=2: 2.91e-03, r=3: 4.67e-04, r=4: 1.61e-05

Target weight dropped at the cuts where messages are sent (cut c = between sites c-1 and c), summed over those cuts: r=1: 7.01e-01, r=2: 8.76e-03, r=3: 1.32e-03, r=4: 3.52e-05
Per cut: c=3: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07; c=7: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=11: r1 1.6e-01, r2 2.9e-03, r3 4.7e-04, r4 1.6e-05; c=15: r1 1.5e-01, r2 2.3e-03, r3 3.5e-04, r4 9.2e-06; c=19: r1 1.2e-01, r2 6.4e-04, r3 7.7e-05, r4 3.4e-07

Message error = trace distance between the true and the sent message, averaged over all messages of all turns (for a rank cut, the model's own Schmidt weight dropped).

total 220 s; results in experiments/runs/benchmark-comm-shots1000

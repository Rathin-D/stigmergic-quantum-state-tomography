SIMULATED scaling: target ising-g1.5-L2-exact-w12; exact = Born tables, shots = multinomial per window and setting (1e+06 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Darwin arm64, 14 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 64 | central | 0.999938 | 0.9960 | 1.2e-08 | 4.2e-06 | - | 15 | 0 | - |
| 64 | relay-1 | 0.999907 | 0.9941 | 8.5e-08 | 9.7e-06 | 5 | 25 | 24 | 1.00 |
| 64 | relay-2 | 0.999907 | 0.9941 | 8.5e-08 | 9.7e-06 | 5 | 17 | 27 | 1.46 |
| 64 | relay-4 | 0.999907 | 0.9941 | 8.5e-08 | 9.7e-06 | 5 | 11 | 33 | 2.19 |
| 64 | relay-8 | 0.999907 | 0.9941 | 8.5e-08 | 9.7e-06 | 5 | 12 | 34 | 2.12 |
| 128 | central | 0.999926 | 0.9905 | 2.6e-08 | 7.3e-06 | - | 25 | 0 | - |
| 128 | relay-1 | 0.999847 | 0.9806 | 2.5e-07 | 1.9e-05 | 7 | 69 | 68 | 1.00 |
| 128 | relay-2 | 0.999847 | 0.9806 | 2.5e-07 | 1.9e-05 | 7 | 39 | 75 | 1.74 |
| 128 | relay-4 | 0.999847 | 0.9806 | 2.5e-07 | 1.9e-05 | 7 | 25 | 79 | 2.70 |
| 128 | relay-8 | 0.999847 | 0.9806 | 2.5e-07 | 1.9e-05 | 7 | 16 | 93 | 4.21 |
| 256 | central | 0.999897 | 0.9739 | 5.3e-08 | 4.9e-06 | - | 34 | 0 | - |
| 256 | relay-1 | 0.999854 | 0.9634 | 2.3e-07 | 9.6e-06 | 7 | 132 | 132 | 1.00 |
| 256 | relay-2 | 0.999854 | 0.9634 | 2.3e-07 | 9.6e-06 | 7 | 76 | 144 | 1.73 |
| 256 | relay-4 | 0.999854 | 0.9634 | 2.3e-07 | 9.6e-06 | 7 | 45 | 154 | 2.94 |
| 256 | relay-8 | 0.999854 | 0.9634 | 2.3e-07 | 9.6e-06 | 7 | 30 | 177 | 4.44 |

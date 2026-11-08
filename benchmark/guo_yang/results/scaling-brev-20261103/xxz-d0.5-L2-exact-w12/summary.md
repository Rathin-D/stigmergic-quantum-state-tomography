SIMULATED scaling: target xxz-d0.5-L2-exact-w12; exact = Born tables, shots = multinomial per window and setting (1e+06 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Linux x86_64, 128 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | central | 0.995499 | 0.3151 | 2.1e-06 | 1.6e-05 | - | 589 | 0 | - |
| 256 | relay-1 | 0.963895 | 0.0001 | 3.2e-04 | 6.5e-04 | 4 | 159 | 158 | 1.00 |
| 256 | relay-8 | 0.963895 | 0.0001 | 3.2e-04 | 6.5e-04 | 4 | 33 | 193 | 4.80 |
| 256 | relay-32 | 0.963895 | 0.0001 | 3.2e-04 | 6.5e-04 | 4 | 21 | 219 | 7.41 |
| 256 | relay-64 | 0.963895 | 0.0001 | 3.2e-04 | 6.5e-04 | 4 | 21 | 219 | 7.55 |
| 512 | central | 0.994252 | 0.0523 | 2.9e-06 | 2.9e-05 | - | 732 | 0 | - |
| 512 | relay-1 | 0.991947 | 0.0159 | 1.7e-04 | 3.2e-04 | 6 | 459 | 457 | 1.00 |
| 512 | relay-8 | 0.991947 | 0.0159 | 1.7e-04 | 3.2e-04 | 6 | 78 | 540 | 5.88 |
| 512 | relay-32 | 0.991947 | 0.0159 | 1.7e-04 | 3.2e-04 | 6 | 42 | 922 | 11.02 |
| 512 | relay-64 | 0.991947 | 0.0159 | 1.7e-04 | 3.2e-04 | 6 | 42 | 927 | 11.05 |
| 1024 | relay-1 | 0.990170 | 0.0000 | 3.8e-04 | 7.5e-04 | 4 | 614 | 612 | 1.00 |
| 1024 | relay-8 | 0.990170 | 0.0000 | 3.8e-04 | 7.5e-04 | 4 | 94 | 680 | 6.52 |
| 1024 | relay-32 | 0.990170 | 0.0000 | 3.8e-04 | 7.5e-04 | 4 | 51 | 1225 | 12.10 |
| 1024 | relay-64 | 0.990170 | 0.0000 | 3.8e-04 | 7.5e-04 | 4 | 44 | 1939 | 14.02 |

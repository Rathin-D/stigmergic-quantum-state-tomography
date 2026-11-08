SIMULATED scaling: target xxz-d1.5-L2-exact-w12; exact = Born tables, shots = multinomial per window and setting (1e+06 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Linux x86_64, 128 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | central | 0.999120 | 0.7982 | 6.4e-07 | 1.3e-05 | - | 517 | 0 | - |
| 256 | relay-1 | 0.998320 | 0.6503 | 1.8e-05 | 4.8e-05 | 6 | 234 | 233 | 1.00 |
| 256 | relay-8 | 0.998320 | 0.6503 | 1.8e-05 | 4.8e-05 | 6 | 49 | 288 | 4.82 |
| 256 | relay-32 | 0.998320 | 0.6503 | 1.8e-05 | 4.8e-05 | 6 | 30 | 314 | 7.83 |
| 256 | relay-64 | 0.998320 | 0.6503 | 1.8e-05 | 4.8e-05 | 6 | 30 | 315 | 7.87 |
| 512 | central | 0.998761 | 0.5301 | 1.7e-06 | 2.4e-05 | - | 534 | 0 | - |
| 512 | relay-1 | 0.998801 | 0.5412 | 9.9e-06 | 2.6e-05 | 9 | 672 | 670 | 1.00 |
| 512 | relay-8 | 0.998801 | 0.5412 | 9.9e-06 | 2.6e-05 | 9 | 110 | 748 | 6.09 |
| 512 | relay-32 | 0.998801 | 0.5412 | 9.9e-06 | 2.6e-05 | 9 | 59 | 1270 | 11.48 |
| 512 | relay-64 | 0.998801 | 0.5412 | 9.9e-06 | 2.6e-05 | 9 | 57 | 1210 | 11.78 |
| 1024 | central | 0.998722 | 0.2701 | 1.6e-06 | 2.0e-05 | - | 1043 | 0 | - |
| 1024 | relay-1 | 0.998899 | 0.3236 | 7.0e-06 | 1.9e-05 | 8 | 1211 | 1207 | 1.00 |
| 1024 | relay-8 | 0.998899 | 0.3236 | 7.0e-06 | 1.9e-05 | 8 | 188 | 1369 | 6.44 |
| 1024 | relay-32 | 0.998899 | 0.3236 | 7.0e-06 | 1.9e-05 | 8 | 96 | 2280 | 12.56 |
| 1024 | relay-64 | 0.998899 | 0.3236 | 7.0e-06 | 1.9e-05 | 8 | 80 | 3431 | 15.21 |

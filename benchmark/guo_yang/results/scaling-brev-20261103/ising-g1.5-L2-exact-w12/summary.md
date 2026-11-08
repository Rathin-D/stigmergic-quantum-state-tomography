SIMULATED scaling: target ising-g1.5-L2-exact-w12; exact = Born tables, shots = multinomial per window and setting (1e+06 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Linux x86_64, 128 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | central | 0.999871 | 0.8761 | 1.2e-07 | 9.0e-06 | - | 275 | 0 | - |
| 1024 | relay-1 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 870 | 867 | 1.00 |
| 1024 | relay-8 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 135 | 975 | 6.44 |
| 1024 | relay-32 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 72 | 1691 | 12.09 |
| 1024 | relay-64 | 0.999872 | 0.8773 | 1.8e-07 | 1.1e-05 | 6 | 62 | 2514 | 13.99 |

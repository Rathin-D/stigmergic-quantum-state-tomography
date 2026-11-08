SIMULATED scaling: target ising-g1.5-register10000; exact = Born tables, shots = multinomial per window and setting (10000 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Darwin arm64, 8 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 64 | central | 0.999055 | 0.9413 | -7.3e-05 | 3.4e-04 | - | 37 | 0 | - |
| 64 | relay-1 | 0.999011 | 0.9387 | -7.1e-05 | 3.4e-04 | 10 | 58 | 57 | 1.00 |
| 64 | relay-12 | 0.999011 | 0.9387 | -7.1e-05 | 3.4e-04 | 10 | 28 | 85 | 2.05 |
| 256 | central | 0.998962 | 0.7666 | -7.2e-05 | 3.6e-04 | - | 125 | 0 | - |
| 256 | relay-1 | 0.998957 | 0.7656 | -6.8e-05 | 3.6e-04 | 5 | 115 | 114 | 1.00 |
| 256 | relay-12 | 0.998957 | 0.7656 | -6.8e-05 | 3.6e-04 | 5 | 43 | 399 | 2.67 |
| 1024 | central | 0.998974 | 0.3494 | -7.4e-05 | 3.7e-04 | - | 324 | 0 | - |
| 1024 | relay-1 | 0.998955 | 0.3428 | -7.1e-05 | 3.8e-04 | 5 | 459 | 458 | 1.00 |
| 1024 | relay-12 | 0.998955 | 0.3428 | -7.1e-05 | 3.8e-04 | 5 | 139 | 1527 | 3.31 |

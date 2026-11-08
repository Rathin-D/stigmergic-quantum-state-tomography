SIMULATED scaling: target xxz-d0.5-tol1e-9; exact = Born tables, shots = multinomial per window and setting (1e+06 shots). Bond 16, stretches 12/2, relay early stop 1e-09 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Linux x86_64, 128 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | relay-8 | 0.963895 | 0.0001 | 3.2e-04 | 6.5e-04 | 4 | 33 | 201 | - |

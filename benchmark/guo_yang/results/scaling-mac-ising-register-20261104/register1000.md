SIMULATED scaling: target ising-g1.5-register1000; exact = Born tables, shots = multinomial per window and setting (1000 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Darwin arm64, 8 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 64 | central | 0.996875 | 0.8185 | -6.3e-04 | 1.9e-03 | - | 55 | 0 | - |
| 64 | relay-1 | 0.996812 | 0.8151 | -5.9e-04 | 2.0e-03 | 4 | 24 | 24 | 1.00 |
| 64 | relay-12 | 0.996812 | 0.8151 | -5.9e-04 | 2.0e-03 | 4 | 13 | 40 | 1.83 |
| 256 | central | 0.996147 | 0.3722 | -7.2e-04 | 2.3e-03 | - | 194 | 0 | - |
| 256 | relay-1 | 0.996088 | 0.3666 | -6.7e-04 | 2.4e-03 | 4 | 91 | 91 | 1.00 |
| 256 | relay-12 | 0.996088 | 0.3666 | -6.7e-04 | 2.4e-03 | 4 | 36 | 326 | 2.56 |
| 1024 | central | 0.996148 | 0.0192 | -7.1e-04 | 2.2e-03 | - | 655 | 0 | - |
| 1024 | relay-1 | 0.996114 | 0.0186 | -6.5e-04 | 2.3e-03 | 5 | 459 | 458 | 1.00 |
| 1024 | relay-12 | 0.996114 | 0.0186 | -6.5e-04 | 2.3e-03 | 5 | 138 | 1526 | 3.32 |

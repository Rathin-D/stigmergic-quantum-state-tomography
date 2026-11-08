SIMULATED scaling: target ising-g1.5-shots1000; exact = Born tables, shots = multinomial per window and setting (1000 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Darwin arm64, 14 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 64 | central | 0.996381 | 0.7929 | -4.9e-04 | 1.7e-03 | - | 51 | 0 | - |
| 64 | relay-1 | 0.996174 | 0.7825 | -3.4e-04 | 2.0e-03 | 4 | 30 | 30 | 1.00 |
| 64 | relay-12 | 0.996174 | 0.7825 | -3.4e-04 | 2.0e-03 | 4 | 12 | 37 | 2.44 |
| 256 | central | 0.995992 | 0.3577 | -5.1e-04 | 1.8e-03 | - | 120 | 0 | - |
| 256 | relay-1 | 0.995833 | 0.3434 | -4.2e-04 | 2.0e-03 | 5 | 151 | 150 | 1.00 |
| 256 | relay-12 | 0.995833 | 0.3434 | -4.2e-04 | 2.0e-03 | 5 | 38 | 354 | 4.01 |
| 1024 | central | 0.995843 | 0.0140 | -5.3e-04 | 1.9e-03 | - | 505 | 0 | - |
| 1024 | relay-1 | 0.995735 | 0.0126 | -4.2e-04 | 2.1e-03 | 6 | 596 | 595 | 1.00 |
| 1024 | relay-12 | 0.995735 | 0.0126 | -4.2e-04 | 2.1e-03 | 6 | 109 | 1180 | 5.48 |

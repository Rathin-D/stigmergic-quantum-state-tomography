SIMULATED scaling: target ising-g1.5-register100000; exact = Born tables, shots = multinomial per window and setting (100000 shots). Bond 16, stretches 12/2, relay early stop 1e-07 per shot. relay-P = P stitchers at the same time (single-threaded processes); central = one fit, all threads. Machine: Darwin arm64, 8 logical cores.

| N | method | per-site fidelity | fidelity | excess training loss | held-out KL | passes | wall s | s inside stitchers | speed-up vs relay-1 |
|---|---|---|---|---|---|---|---|---|---|
| 64 | central | 0.999776 | 0.9858 | -7.2e-06 | 5.5e-05 | - | 21 | 0 | - |
| 64 | relay-1 | 0.999660 | 0.9785 | -5.8e-06 | 6.0e-05 | 5 | 30 | 30 | 1.00 |
| 64 | relay-12 | 0.999660 | 0.9785 | -5.8e-06 | 6.0e-05 | 5 | 16 | 48 | 1.90 |
| 256 | central | 0.999733 | 0.9338 | -7.7e-06 | 5.9e-05 | - | 65 | 0 | - |
| 256 | relay-1 | 0.999655 | 0.9154 | -7.2e-06 | 6.4e-05 | 8 | 183 | 182 | 1.00 |
| 256 | relay-12 | 0.999655 | 0.9154 | -7.2e-06 | 6.4e-05 | 8 | 66 | 626 | 2.77 |
| 1024 | central | 0.999720 | 0.7506 | -7.9e-06 | 5.7e-05 | - | 321 | 0 | - |
| 1024 | relay-1 | 0.999696 | 0.7326 | -7.6e-06 | 6.3e-05 | 5 | 457 | 456 | 1.00 |
| 1024 | relay-12 | 0.999696 | 0.7326 | -7.6e-06 | 6.3e-05 | 5 | 137 | 1509 | 3.35 |

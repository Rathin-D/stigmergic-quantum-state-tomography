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
(.venv) (base) user@mac qs-bench % python benchmark/guo_yang/scaling.py --hans ../hans --target ising --g 1.5 --L 2 --ns 512,1024 --workers 1,4,8,12 ; python benchmark/guo_yang/scaling.py --hans ../hans --target ising --g 1.5 --L 2 --ns 256 --workers 8 --tol 1e-8 --label ising-g1.5-L2-exact-w12-tol1e-8
N=512 central: per-site 0.999863, fidelity 0.9321, held-out KL 6.53e-06, 71 s
N=512 relay-1: per-site 0.999856, fidelity 0.9291, held-out KL 9.51e-06, 197 s
N=512 relay-4: per-site 0.999856, fidelity 0.9291, held-out KL 9.51e-06, 65 s
N=512 relay-8: per-site 0.999856, fidelity 0.9291, held-out KL 9.51e-06, 43 s
N=512 relay-12: per-site 0.999856, fidelity 0.9291, held-out KL 9.51e-06, 40 s
N=1024 central: per-site 0.999847, fidelity 0.8552, held-out KL 7.80e-06, 144 s
hans/src/quantum_swarms/physics.py:126: RuntimeWarning: overflow encountered in scalar power
  value = abs(inner(self, other)) ** 2 / (inner(self, self).real * inner(other, other).real)
N=1024 relay-1: per-site nan, fidelity nan, held-out KL 6.68e-06, 405 s
N=1024 relay-4: per-site nan, fidelity nan, held-out KL 6.68e-06, 121 s
N=1024 relay-8: per-site nan, fidelity nan, held-out KL 6.68e-06, 79 s
N=1024 relay-12: per-site nan, fidelity nan, held-out KL 6.68e-06, 66 s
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
| 512 | central | 0.999863 | 0.9321 | 8.5e-08 | 6.5e-06 | - | 71 | 0 | - |
| 512 | relay-1 | 0.999856 | 0.9291 | 1.9e-07 | 9.5e-06 | 5 | 196 | 196 | 1.00 |
| 512 | relay-4 | 0.999856 | 0.9291 | 1.9e-07 | 9.5e-06 | 5 | 65 | 236 | 3.02 |
| 512 | relay-8 | 0.999856 | 0.9291 | 1.9e-07 | 9.5e-06 | 5 | 43 | 287 | 4.54 |
| 512 | relay-12 | 0.999856 | 0.9291 | 1.9e-07 | 9.5e-06 | 5 | 40 | 382 | 4.96 |
| 1024 | central | 0.999847 | 0.8552 | 1.4e-07 | 7.8e-06 | - | 144 | 0 | - |
| 1024 | relay-1 | nan | nan | 1.0e-07 | 6.7e-06 | 5 | 405 | 404 | 1.00 |
| 1024 | relay-4 | nan | nan | 1.0e-07 | 6.7e-06 | 5 | 121 | 471 | 3.33 |
| 1024 | relay-8 | nan | nan | 1.0e-07 | 6.7e-06 | 5 | 79 | 575 | 5.14 |
| 1024 | relay-12 | nan | nan | 1.0e-07 | 6.7e-06 | 5 | 66 | 702 | 6.09 |

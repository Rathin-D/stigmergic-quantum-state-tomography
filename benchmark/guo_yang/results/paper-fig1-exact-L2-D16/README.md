Run: `python benchmark/guo_yang/gy_benchmark.py --hans ../hans --paper-fig1` (no other options).
Machine: 2-CPU Linux cloud container, 2 fits at a time; 117 s for all 14 fits. One run per size
(the exact data are deterministic; initialisation seed 0). Final fit up to 20,000 iterations.
SIMULATED. Targets: DMRG ground states of -sum ZZ + sum X (open), bond <= 16; N = 10 energy
-12.38149 matches the exact critical open-chain value 1 - 1/sin(pi/(2(2N+1))).

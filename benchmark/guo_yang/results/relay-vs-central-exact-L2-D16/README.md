Run: `python benchmark/guo_yang/gy_benchmark.py --hans ../hans --relay-test` (defaults: stretches of
6 qubits overlapping by 2, 40 passes, up to 100 iterations per turn). 2-CPU cloud container, 317 s.
SIMULATED, one run per size (exact data; initialisation seed 0).
Relay: no all-data fit at any point; at N = 22 each stitcher saw at most 7 of the 21 two-site windows.
Central: given the relay's compute as a cap, but it converged before using it (N = 22, no symmetries:
58,586 vs the relay's 165,330 site-gradient units; 4.6 s vs 20.9 s). So the relay reaches the same
accuracy as the central fit, using about 3x more compute.

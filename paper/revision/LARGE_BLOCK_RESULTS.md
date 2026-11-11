# Large-system central block and matched-execution results

10 November 2026. SIMULATED exact-probability CPU benchmark.
[Protocol](LARGE_BLOCK_PROTOCOL.md) · [Programme](README.md) · [Trial CSV](results/large-blocks-20261110/trials.csv).

**Two regional workers reduce elapsed fitting time by 34% while returning exactly the same learned state.** The 1,024-qubit serial/parallel pairs give 1.514× speedup for Ising and 1.525× for XXZ. Both complete the same 412 block turns with byte-identical selected models and matching objective evaluations. The largest regional input remains 126,624 bytes as the Ising chain grows from 256 to 1,024 qubits.

The completed 18-fit study adds compact whole-chain and active-block likelihood kernels, a cached live central solver, and strict serial/parallel relay controls. It quantifies both the execution benefit and the accuracy–resource tradeoff against strong central implementations.

## Matched execution

| 1,024-qubit case | Serial wall (s) | Two-worker wall (s) | Speedup | CPU increase | Matching evaluations | Whole-state F, both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising | 190.84 | 126.06 | 1.514× | 6.64% | 13,494 | 0.589027 |
| XXZ | 195.20 | 128.01 | 1.525× | 6.72% | 13,951 | 7.439e-08 |

The Ising pair uses 193.19 versus 206.01 fitting CPU seconds; XXZ uses 196.64 versus 209.85. This is a measured execution gain at identical computation and model output. Peak sampled aggregate RSS rises from about 594 to 1,306 MiB for Ising and 589 to 1,302 MiB for XXZ: roughly 2.2× the serial process footprint. Workers exchange the scoped arrays described below.

The independently frozen analysis rule also checks the longest shared, fully visited pass prefix. All four passes match in both families, including each block's evaluations, iterations and stop reason. Pass clocks give 1.525× and 1.536× wall ratios before final checkpoint writing/shutdown. The headline above uses the full fitting clocks, including those costs.

## Accuracy and cost

Whole-chain fitting has the highest whole-state fidelity in each case within this panel. At 1,024-qubit Ising, the relay reaches F=0.589027 and the cached central regional fit F=0.568169, versus F=0.634805 for whole-chain fitting. The relay's held-out three-site KL is 4.68e-5 nats. This separates the demonstrated execution gain from the remaining reconstruction-accuracy target.

XXZ is the harder accuracy case: the best whole-chain endpoint is F=0.000591, while the relay gives 7.44e-8. Its saved reference has bond 32 and the fit cap is 16. Capacity and convergence are the next controlled variables to test on these archived observations.

| Case | Method | Whole-state F | Per-qubit F^(1/N) | Fitting CPU (s) | Wall (s) | Three-site KL (nats) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ising 256 | Whole chain | 0.870506 | 0.999458 | 60.43 | 51.49 | 5.497e-05 |
| Ising 256 | Full-objective blocks | 3.206e-09 | 0.926446 | 60.66 | 55.52 | 2.800e-01 |
| Ising 256 | Cached live blocks | 0.835002 | 0.999296 | 60.36 | 58.59 | 8.356e-05 |
| Ising 256 | Two-worker relay | 0.814652 | 0.999200 | 62.85 | 40.77 | 1.078e-04 |
| Ising 512 | Whole chain | 0.761078 | 0.999467 | 120.67 | 118.64 | 5.104e-05 |
| Ising 512 | Full-objective blocks | 6.573e-19 | 0.921484 | 121.31 | 110.81 | 2.879e-01 |
| Ising 512 | Cached live blocks | 0.704662 | 0.999317 | 96.13 | 80.75 | 6.176e-05 |
| Ising 512 | Two-worker relay | 0.751265 | 0.999442 | 119.08 | 72.58 | 4.980e-05 |
| Ising 1,024 | Whole chain | 0.634805 | 0.999556 | 241.78 | 230.91 | 4.046e-05 |
| Ising 1,024 | Full-objective blocks | 8.028e-43 | 0.909685 | 241.96 | 231.06 | 3.763e-01 |
| Ising 1,024 | Cached live blocks | 0.568169 | 0.999448 | 192.53 | 191.44 | 4.911e-05 |
| Ising 1,024 | Serial relay | 0.589027 | 0.999483 | 193.19 | 190.84 | 4.676e-05 |
| Ising 1,024 | Two-worker relay | 0.589027 | 0.999483 | 206.01 | 126.06 | 4.676e-05 |
| XXZ 1,024 | Whole chain | 0.000591 | 0.992767 | 242.16 | 236.33 | 1.612e-03 |
| XXZ 1,024 | Full-objective blocks | 1.566 × 10^-369 | 0.436354 | 242.31 | 233.48 | 3.022e+00 |
| XXZ 1,024 | Cached live blocks | 1.944e-08 | 0.982810 | 195.33 | 196.69 | 1.676e-02 |
| XXZ 1,024 | Serial relay | 7.439e-08 | 0.984099 | 196.64 | 195.20 | 1.633e-02 |
| XXZ 1,024 | Two-worker relay | 7.439e-08 | 0.984099 | 209.85 | 128.01 | 1.633e-02 |

The full-objective block control visits only 5/6/6 cores in the respective Ising runs and 4 in XXZ before its CPU ceiling. At 1,024 qubits, cached live blocks and both relay runs visit 412 core turns. Restricting the differentiated coordinates still leaves a whole-chain objective to evaluate; local objectives and cached boundaries provide the efficient regional primitive in either execution topology.

The count-derived starts have whole-state fidelities 4.99e-11, 1.90e-21 and 1.82e-45 for Ising N256/512/1024. Their recovery during fitting is substantial. The XXZ start has log F=-873.846; logarithmic scoring retains this value below float64 whole-state range.

[Large-system accuracy and resource comparison, Fig. S4](../../manuscript/figures/fig8.pdf)

## Regional data and memory

| Case | Maximum packet (KiB) | Global counts (KiB) | Global initial tensors (MiB) | Peak worker RSS (MiB) | Recorded block turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ising 256 | 123.66 | 71.72 | 1.95 | 420.11 | 64 |
| Ising 512 | 123.66 | 143.72 | 3.95 | 414.25 | 204 |
| Ising 1,024 | 123.66 | 287.72 | 7.95 | 450.46 | 412 |
| XXZ 1,024 | 123.66 | 287.72 | 7.95 | 452.84 | 412 |

An interior packet contains 14 core/halo tensors (114,688 bytes), two boundary matrices (8,192 bytes) and 13 count windows (3,744 bytes). These are array payloads. The coordinator retains the shared model and global observations; task count and coordinator data grow with N. Each worker callable receives a scoped packet. Worker RSS includes Python/JAX runtime memory; aggregate RSS sums processes and can count shared pages more than once.

## Experimental setting

SIMULATED exact two-site Born probabilities; zero acquired physical copies. Ising g=1.5 runs at 256, 512 and 1,024 qubits; XXZ Delta=1.5 supplies the second 1,024-qubit case. Saved reference bonds are at most 9 for Ising and 32 for XXZ. Every fit has maximum tensor bond 16, the same count-derived start within its case, and separately seeded complex padding. Exact three-site predictions and reference fidelity are evaluated after every candidate and pass in the panel is frozen.

Each job uses a two-physical-core allocation on an AMD Ryzen 7 PRO 6850U; regional workers use one core each. Timing jobs run sequentially. These are single measurements per cell on a shared host, with load traces in the archive. The fit clock includes input loading, JIT, fitting and worker startup/shutdown; CLI bootstrap wall time and common preparation work are recorded separately. CPU ceilings are 60/120/240 seconds, with up to four regional sweeps; actual charged work, including small overruns, is tabulated. Total fitting CPU is 2,863.26 seconds (47.72 minutes).

## What the controls resolve

| Method | Objective and update | Execution |
| --- | --- | --- |
| Whole chain | All windows; all tensors trainable | Central |
| Full-objective blocks | All windows; gradients only for the active 12-site core | Central |
| Cached live blocks | Touching-window likelihood; live boundaries after each core update | Central |
| Serial frozen relay | Touching-window likelihood; common context within each even/odd phase | Central serial |
| Two-worker relay | Identical packets, optimizer and ordered writeback to serial relay | Parallel |

Whole versus full-objective blocks tests update scope. Cached live blocks versus serial relay tests refresh/scheduling. Serial versus parallel relay isolates execution. Cached live blocks versus parallel relay compares practical implementations with achieved quality shown alongside cost.

## Validation and evidence

Five kernel/cache correctness tests and three scaled-overlap tests passed. Checks cover reference gradients, directional finite differences, frozen coordinates, incremental boundary contractions in both directions, exact orthogonality and overlap underflow. The five-method N64 smoke check passed before primary preparation; its serial and parallel models match byte for byte.

All 18 selected fidelities agree with independent scaled NumPy contractions to maximum absolute error 1.7e-14. 61 frozen checkpoint hashes and all shared input hashes verify. Per-qubit values use exp(log F/N); raw primary score files remain preserved. The XXZ full-block overlap is about 1.566 × 10^-369, with per-qubit fidelity 0.436354.

- [Machine-readable summary and paired controls](results/large-blocks-20261110/summary.json)
- [Independent checks and starting-state scores](results/large-blocks-20261110/crosschecks.json)
- [Frozen run plan](results/large-blocks-20261110/run-plan.json), [executed commands](results/large-blocks-20261110/executed.json), [checkpoint freeze](results/large-blocks-20261110/panel-freeze.json)
- [Environment](results/large-blocks-20261110/ENVIRONMENT.json) and [artifact checksums](results/large-blocks-20261110/checksums.json)
- [Archive and reproduction guide](results/large-blocks-20261110/FINDINGS.md)

The release includes the frozen scores, launch sources, preparation metadata and hash manifests. The original PR #1 archive retains the selected endpoints, shared observations and initial and reference tensors. The ignored experiment directory retains the full set of raw pass checkpoints, named in the freeze manifest.

## Next accuracy step

Continue from the archived training-derived candidates to measure convergence curves for whole-chain, cached central and relay fitting. Freeze training-based stopping before reference scoring. Add a matched bond-16/bond-32 XXZ continuation to separate fitting work from model capacity. These controls turn the current quality–cost endpoints into the next time-to-quality experiment. Repeat the strict execution pairs on a dedicated node for the paper's final timing estimates.

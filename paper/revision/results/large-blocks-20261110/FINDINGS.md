# Two-core central-block and matched-execution panel, 10 November 2026

SIMULATED exact two-site Born probabilities. The panel has 18 primary fits at N = 256, 512 and 1,024 on gapped Ising chains and N = 1,024 on gapped XXZ. Each case shares one reference, exact input table and cap-16 initialization across methods. Three-site probabilities are reserved for scoring. Timing uses one measurement per cell on two physical cores of a shared laptop.

The initializer seed is 0. The bond-padding seed uses `SeedSequence([20261110, 4, N, family_index])` and the frozen fit order uses `SeedSequence([20261110, 5, N, family_index])`. The Ising and XXZ indices are 0 and 1. The [run plan](run-plan.json) records the order and the CPU assignments. The preparation records give the realized seeds and input hashes for [Ising 256](ising-256/preparation.json), [Ising 512](ising-512/preparation.json), [Ising 1,024](ising-1024/preparation.json) and [XXZ 1,024](xxz-1024/preparation.json).

| N = 1,024 case | Serial and parallel relay, wall s | Speed ratio | Relay whole-state F | Budgeted whole-chain F |
| --- | --- | ---: | ---: | ---: |
| Ising | 190.84 and 126.06 | 1.51391 | 0.589027 | 0.634805 |
| XXZ | 195.20 and 128.01 | 1.52490 | 7.44 × 10⁻⁸ | 5.91 × 10⁻⁴ |

Each matched pair uses the same number of turns and gradient evaluations and has byte-identical selected tensors, as recorded in the [summary](summary.json), [trial CSV](trials.csv), [freeze manifest](panel-freeze.json) and [independent cross-checks](crosschecks.json). The budgeted whole-chain fit has the highest whole-state fidelity. The [protocol](../../LARGE_BLOCK_PROTOCOL.md) and [full results report](../../LARGE_BLOCK_RESULTS.md) describe the scoring, budgets and scope.

From the repository root, check the saved outputs and rebuild Fig. S4 and the current Tables S38–S40:

```bash
python paper/revision/verify_evidence.py
python paper/figures/make_fig8.py
python paper/revision/results/large-blocks-20261110/render_sources/make_large_block_tables.py \
  --root paper/revision/results/large-blocks-20261110 --output manuscript/revision_large_blocks.tex
```

To rerun the panel on Linux, set up `QS_ENGINE_ROOT` as described in the [archive README](../../README.md). Run the frozen launcher from the manuscript repository root:

```bash
snapshot="$PWD/paper/revision/results/large-blocks-20261110/source_versions/0c6f2c5d93dda9f88d87ea6a750193056e72bb19"
export PYTHONPATH="$PWD/benchmark/guo_yang${PYTHONPATH:+:$PYTHONPATH}"
OPENBLAS_NUM_THREADS=1 taskset -c 0,2 "$QS_ENGINE_ROOT/.venv/bin/python" \
  "$snapshot/paper/revision/scripts/run_large_blocks.py" --root experiments/large-blocks-reproduction
```

The snapshot includes the original shared helper module required by the large-block launcher. The launcher runs only the methods listed in the frozen plan. The [executed commands](executed.json) preserve the original arguments and paths. Use the committed records for the exact reported timings and scores. The raw selected checkpoints and shared inputs are archived under `paper/revision/results/large-blocks-20261110/` in PR #1 at `c1355fe24b30b333c97731f9a4bcb114a1240c22`. The original ignored run directory `experiments/large-blocks-20261110/` holds the full per-pass tensors. The [checksums](checksums.json) and [freeze manifest](panel-freeze.json) preserve their identities.

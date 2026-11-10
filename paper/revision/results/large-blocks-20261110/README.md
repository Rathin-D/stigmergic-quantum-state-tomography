# Frozen large-block benchmark evidence

SIMULATED exact-probability data: four cases, 18 budgeted fits, zero acquired
physical copies. See the [report](../../LARGE_BLOCK_RESULTS.md) and
[protocol](../../LARGE_BLOCK_PROTOCOL.md).

- `summary.json` and `trials.csv`: selected endpoint scores and resources.
- Each case: shared observations, initial/reference models, exact three-site
  evaluation tables, preparation hashes and raw scores. Each method contains its
  selected `candidate.npz` and complete `fixed.json` work record.
- `matched-relay-pass-4.npz`: identical four-pass serial/parallel checkpoint in
  each N1024 case. Full-clock and checkpoint-clock ratios are recorded separately.
- `panel-freeze.json`: hashes of every raw pass and endpoint before scoring.
  Other raw passes remain in the ignored `experiments/large-blocks-20261110/`.
- `source_versions/`: exact committed launch sources at 0c6f2c5. The public
  MIT engine is hcekne/quantumSwarms@ff56fb9a6f53d027f373ec1c319afce36c967815;
  its license notice accompanies the adapted kernel.
- `analysis-sources/` and analysis-plan JSONs: analysis rules and numerical
  refinements recorded before scoring, with earlier snapshots preserved.
- `validation/`: synthetic throughput output, N64 smoke inputs/endpoints and
  correctness-check record. Smoke endpoints supply a software check.
- `ENVIRONMENT.json`, launch logs and `executed.json`: hardware, versions,
  commands, preparation/scoring wall time and load. Per-fit records retain CPU,
  RSS and load traces.
- `checksums.json`: every archive file except the manifest itself.

Raw `results.json` fidelity uses normalized squared quimb overlap. Independent
scaled NumPy contractions verify it and retain log F below float64 range.
Summary/CSV per-qubit scores use exp(log F/N). This recovers the finite geometric
score for the underflowed XXZ full-block row. Raw score files remain unchanged.

## Reproduction

Use the pinned public engine environment and set `QS_ENGINE_ROOT` as described
in the [programme](../../README.md). The primary launcher uses Linux cores0,2
and the frozen protocol's limits. Use fresh destinations:

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0,2 "$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/run_large_blocks.py --root experiments/large-blocks-new
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/verify_large_blocks.py --root experiments/large-blocks-new --output experiments/large-blocks-new/crosschecks.json
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/summarize_large_blocks.py --root experiments/large-blocks-new --out paper/revision/results/large-blocks-new
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/verify_large_blocks.py --root experiments/large-blocks-new --summary paper/revision/results/large-blocks-new/summary.json --output paper/revision/results/large-blocks-new/crosschecks.json
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/make_large_block_tables.py --root paper/revision/results/large-blocks-new --output manuscript/revision_large_blocks.tex
```

CPU-limited stopping depends on the host. Archived inputs/endpoints permit exact
scoring checks independently of a new fit. Preparation saves the finite bounded
DMRG reference explicitly. Source changes use a new experiment directory.

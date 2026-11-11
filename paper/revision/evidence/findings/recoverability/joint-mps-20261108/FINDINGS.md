# Matched-record rescue, 8 November 2026

SIMULATED finite-shot Born readout. Both preparations use the same target definitions as the exact-data scan. At N = 32 and t = 2, the integrable target uses (g, h_z) = (1, 0) and the nonintegrable target uses (1.05, 0.5). The rescue reference files are byte-identical to the historical production audit's `production-integrable/truth.npz` and `production-chaotic/truth.npz`. The [frozen preparation code](preparation-source/scripts/research/audit_recoverability.py) and [target generator](preparation-source/benchmark/guo_yang/families.py) match the source hashes in each `preparation-source.json`.

Each preparation has 81 periodic four-site measurement settings and 2,048 training, 256 validation and 256 test copies per setting, for 207,360 simulated copies. Both objectives use the same acquired strings, complex bond-at-most-16 model shapes, two starts and a 600-process-CPU-second ceiling per start. The [integrable](integrable/ledger.json) and [nonintegrable](chaotic/ledger.json) ledgers give the exact seeds and SHA-256 hashes. The acquisition seed is `SeedSequence([20261108, purpose, family_index, 0])` with purpose 1, 2 and 3 for train, validation and test. The first start uses the count-based initializer with seed 0. The second perturbs it using purpose 4. The integrable and nonintegrable family indices are 0 and 1, respectively.

| Preparation | Four-site marginals, whole-state F | Complete readout records, whole-state F | Frozen scores and selection |
| --- | ---: | ---: | --- |
| Integrable | 0.001513 | 0.976979 | [Scores](integrable/results.json#L3), [selection](integrable/selection.json) |
| Nonintegrable | 0.131655 | 0.980408 | [Scores](chaotic/results.json#L3), [selection](chaotic/selection.json) |

The full-record likelihood is fitted over the entire chain. Full-record validation likelihood selects an endpoint for each objective before test and reference scoring. The archive includes the acquired records, reference tensors, shared starts and selected candidates. All trial outcomes and their SHA-256 hashes are recorded in the [results](summary.json), per-preparation selection files and [original manifest](manifest.json). Unselected candidate binaries and detailed histories remain in `findings/recoverability/joint-mps-20261108/` at the [pinned quantumSwarms commit](https://github.com/hcekne/quantumSwarms/commit/ff56fb9a6f53d027f373ec1c319afce36c967815). The original scratch run root is listed in [SOURCE.json](SOURCE.json).

From the manuscript repository root, check the hashes and rescore the four selected candidates, then rebuild Fig. S3:

```bash
python paper/revision/verify_evidence.py
python paper/figures/make_fig7.py
```

To rerun with the frozen inputs on Linux, first set up a disposable engine checkout as described in the [archive README](../../../../README.md). The numerical snapshot in `source/` comes from runner commit `59e2617f4c16bab91ec494ddf01ac17dc4a69b53`. The following overlays that snapshot in the disposable checkout and runs the original prepare, fit, select and score entry points on new output paths. The prepare stage regenerates the records from the same saved reference and seeds. The original per-worker fit commands and affinities are recorded in each `batch.json`.

```bash
archive="$(pwd)/paper/revision/evidence/findings/recoverability/joint-mps-20261108"
cp -R "$archive/source/." "$QS_ENGINE_ROOT/"
cd "$QS_ENGINE_ROOT"
for family in integrable chaotic; do
    source_dir="findings/recoverability/20261104/production-$family"
    mkdir -p "$source_dir"
    cp "$archive/$family/trusted-reference.npz" "$source_dir/truth.npz"
    cp "$archive/$family/preparation-source.json" "$source_dir/metadata.json"
    out="experiments/runs/rescue-reproduction/$family"
    .venv/bin/python scripts/research/joint_mps_rescue.py prepare --folder "$out" --family "$family"
    .venv/bin/python scripts/research/run_joint_mps_rescue.py --folder "$out" --cpus 0,1,2
    .venv/bin/python scripts/research/joint_mps_rescue.py select --folder "$out"
    .venv/bin/python scripts/research/joint_mps_rescue.py score --folder "$out"
done
```

The CPU ceilings make fresh fit endpoints sensitive to the host. The archived candidates are the source of the published fidelities.

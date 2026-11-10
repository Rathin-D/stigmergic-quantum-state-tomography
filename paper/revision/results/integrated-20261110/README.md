# Integrated shared-MPS development evidence

10 November 2026. [Canonical results and decision](../../RESULTS.md) ·
[Frozen protocol](../../INTEGRATED_PROTOCOL.md) · [Trial table](trials.csv) ·
[Summary](summary.json) · [Quality/cost plot](quality-cost.png).

SIMULATED, three fixed N32 preparations, one training dataset per preparation.
Quench training is replayed; validation/test are fresh. The complex gapped
control is newly prepared and sampled. Total new acquisition:290,304 copies;
total analysis allocation:622,080. No provider or GPU calls.

Every case retains training/validation/test records, trusted reference, actual
model shapes, common start, all arm endpoints/prefixes, fit/stop/work metadata,
gate decisions, immutable selection hashes and final outcomes. All selections
freeze before target or final-test scoring. `[case]-freeze.attempt1.log` preserves
an evaluator API error before any choice succeeded; the corrected evaluator
implements the same predeclared probability hedge and changes no fitting.

`source/` contains the final analysis/evaluator version. `source_versions/`
preserves exact launch-time fitting/protocol blobs checked against their Git
commits. The numerical engine is public Quantum Swarm at
`ff56fb9a6f53d027f373ec1c319afce36c967815`, with source hashes in per-job metadata.
`crosschecks.json` records independent quimb checks of all12 selected fidelities.
`checksums.json` covers every other artifact and excludes itself.

The gate misses both hard cases. The one easy-case saving is not a general
adaptive benefit. Serial schedule replay, shared-host CPU accounting and file
sizes do not establish network performance or an execution-topology advantage.

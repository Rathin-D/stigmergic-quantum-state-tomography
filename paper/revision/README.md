# Quench and two-core benchmark evidence

Hans Christian Ekne (hcekne) ran and archived the simulations and supplied the source bundles in PR #1. The manuscript archive preserves the [Quantum Swarm contributors' MIT licence notice](LICENSE.quantumSwarms) for imported code.

- [Historical quench bond audit](evidence/findings/recoverability/20261104/FINDINGS.md)
- [Matched-record rescue and Fig. S3](evidence/findings/recoverability/joint-mps-20261108/FINDINGS.md)
- [Two-core panel, Fig. S4 and Tables S38–S40](results/large-blocks-20261110/FINDINGS.md)

From the repository root, run `python paper/revision/verify_evidence.py` with NumPy installed. It checks the archived hashes and actual quench dimensions, independently contracts the selected rescue tensors, and reconciles the two-core trials with the freeze manifest and timing summary. The [numerical ledger](../NUMBERS.md) points to the source rows for each manuscript claim.

The frozen numerical engine (commit ff56fb9) is included in this repository at [engine/](engine/README.md). To rerun fits, set `QS_ENGINE_ROOT` to the absolute path of `paper/revision/engine` and run `uv sync --extra research --locked` there. The archived launch commands use Linux CPU affinity. To regenerate figures or check the quoted values, only the local archive and the plotting dependencies are needed.

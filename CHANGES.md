# Selected changes from PR #1

- Corrected the historical quench interpretation using the audit of actual fitted bond dimensions.
- Added the matched-record full-chain rescue, Fig. S3 and its citation. The finite-shot comparison uses the same outcome strings for the two fitting objectives.
- Scoped the four-site recovery statement to the ten random targets, clarified the abstract's per-qubit accuracy and added the frozen whole-state timing endpoints.
- Added the two-core controls and Fig. S4 to the supplement, with one main-text sentence covering both the execution speedup and the whole-chain accuracy advantage.
- Kept the existing Discussion and added one sentence about the rescue. Each added numerical result is linked to its source in paper/NUMBERS.md.

The adaptive gate is excluded because the development screen is unfinished and misses both hard quench cases. The evidence files are limited to the checkpoint audit, selected scores, protocols and resource checks needed for the manuscript and supplement.

## Final submission fixes for PR #2

- Archived the actual-bond audit, matched rescue records, shared starts, selected candidates, acquisition and selection metadata, source snapshots and SHA-256 manifests. Added reproducibility commands and the MIT licence notice with credit to hcekne.
- Archived the two-core summary, trials, cross-checks, execution order, preparation records, freeze manifest, launcher and table renderer. Recorded where the omitted raw outputs and their hashes can be found. Added file and line pointers to `paper/NUMBERS.md`.
- Updated the two data-availability statements to release `v1.1-submission` and cited the local evidence folder with the pinned quantumSwarms engine.
- Removed the 18 nominal cap-32 rows and the duplicate Mac Ising table, retained the scan table as S17 and updated the table generator. Corrected the mixed-state fidelity column labels in the generated tables. The quench table is now S29 and the two-core tables are S38–S40.
- Added the full-record rescue to the abstract and Introduction and verified the two N = 32, t = 2 targets against the archived preparation code and checkpoints.
- Clarified that the two-core candidate models match the serial relay byte for byte. Removed the supplement's “Review copy” line and obsolete table notes, and standardized the run names and `ibm_fez` typography.
- Added visible repository addresses to the evidence citation in both PDFs, with a direct link to the pinned engine commit.
- Rebuilt and checked both PDFs for release `v1.1-submission`.

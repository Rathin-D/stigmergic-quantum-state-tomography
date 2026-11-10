# Shared-MPS reconstruction: results and next steps

10 November 2026. [Programme](README.md) · [Protocol](INTEGRATED_PROTOCOL.md) ·
[Evidence](results/integrated-20261110/summary.json) ·
[Trial table](results/integrated-20261110/trials.csv) ·
[Quality/cost figure](results/integrated-20261110/quality-cost.png).

The manuscript now brings together scalable regional reconstruction, the
matched-record quench rescue, and a direct central-block comparison. The new
gapped complex control reaches **F=0.986795 in 46.01 attributed CPU seconds**,
providing a concrete example of efficient inference through the shared model.

## Paper integration

The updated manuscript and supplement include Fig. S3: full-record fitting
recovers **F=0.976979/0.980408** on two 32-qubit preparations, versus
0.001513/0.131655 from four-site marginal fitting at the same acquisition.
The source files, budgets and selection rules accompany the figure.

Experimental descriptions now state their target sets and verified tensor
sizes. The audit records 18 historical nominal-cap32 jobs with actual bonds at
most 16. Global fidelity appears alongside per-site scores, and the architecture
explicitly describes its shared tensors and boundary environments. Both PDFs
compile and the numerical sources are checked.

## Matched central-block and relay comparison

All four methods share records, initialization and complex bond-at-most8 shapes,
with a 240-process-CPU-second fitting ceiling. Central blocks optimize the entire
observed four-site objective using an exact masked gradient; the relay updates
local cores in a serially executed even/odd schedule.

| Preparation | Central blocks F | Fixed relay F | Full-record F | Gate hybrid F |
| --- | ---: | ---: | ---: | ---: |
| Integrable quench | 0.002067 | 0.001426 | **0.888087** | 0.002063 |
| Nonintegrable-field quench | 0.039651 | 0.176961 | **0.941209** | 0.032244 |
| Gapped complex control | 0.985327 | 0.986795 | **0.996740** | 0.986795 |

F is validation-selected whole-state squared fidelity. This development screen
uses three fixed preparations, replayed quench training, and fresh validation/test
readout. Its 240-second, cap8 configuration is separate from the earlier
600-second, cap16 rescue. Resource measurements describe fitting CPU work on this
host; the 1,024-qubit multicore benchmark has its own protocol.

## What the adaptive test tells us

The gate compares the relay prefix's eight-site predictions with a training-only
histogram predictor on reserved validation data. It retains the short prefix in
all three cases. On the gapped control, this gives fidelity within 0.01 of
always-full-record fitting with approximately **5.22x less fitting/gate CPU**.

The rule misses both hard quench reconstructions. The next improvement is therefore
specific: **add an informative nonlocal predictive check**, such as a small,
charged joint-likelihood probe. The shared-MPS backbone and full-record reference
provide the components for that experiment.

The fixed relay uses 149.02 CPU seconds on the gapped case and about 240 seconds
on each quench. Central blocks and full-record fits use about 240 seconds each.
Actual executed fitting CPU totals 2072.70 seconds; attributed arm costs total
2208.19 seconds because the common prefix is charged to both algorithms that use
it. Acquisition, initialization and selection work are recorded separately.

## Data and validation

Each case allocates 207,360 physical copies. Total new simulated acquisition is
290,304 copies, with 622,080 copies in the analysis allocation including replayed
training. Purpose-separated RNG streams, disjoint gate/selection validation and
frozen choices before final scoring are recorded in the protocol and ledgers.

Five new correctness tests pass. All 12 selected fidelities agree with independent
quimb contractions to 4.2e-15. The bundle retains records, candidates, source
versions, work metadata, checksums and diagnostic fixtures. The numerical
engine's earlier 952-test validation is linked through its pinned version.

## Next work

1. Large-chain central-block comparison complete: the [18-fit panel](LARGE_BLOCK_RESULTS.md)
   adds cached central fitting and identical-output two-worker speedups of 1.51–1.52×.
2. Replace the regional-only gate with a nonlocal predictive check, charging its
   computation and data access.
3. Confirm a useful adaptive policy on fresh targets and readouts.

[STATUS.md](STATUS.md) tracks these tasks. The current manuscript, figures and
results are ready for scientific review.

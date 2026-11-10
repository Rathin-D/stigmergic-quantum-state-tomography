# Ordered manuscript revision: results and decision

10 November 2026. [Programme](README.md) · [Frozen protocol](INTEGRATED_PROTOCOL.md)
· [Evidence](results/integrated-20261110/summary.json) ·
[Trial table](results/integrated-20261110/trials.csv) ·
[Quality/cost figure](results/integrated-20261110/quality-cost.png).

## 1. Manuscript corrections and rescue: complete for review

The main text now scopes the above-0.997 random-target result to its ten N22,
target-bond4 cases, identifies the 18 nominal-cap32 runs as actual-cap-at-most16
runs, states whole-state fidelity alongside large-chain per-site scores, and
describes boundary environments as part of shared-state coordination. Historical
tables remain unchanged. Imported results and their hashes are in `evidence/`.

The matched-record rescue appears in the main discussion and Fig. S3. It reports
both preparations, all physical-copy allocations, fixed complex model shapes,
validation-only selection and work caps. It is a separate finite-shot development
study, not a replacement for the original exact-data quench curves. Revised
manuscript/supplement PDFs compile with Tectonic0.17.0; the rescue page was
visually inspected and numerical imports checked against their source hashes.

## 2. Central block control: implemented and measured at N32

The new control optimizes each eight-site block using the **entire observed
four-site objective**, including how distant-window predictions respond to the
update. It uses an exact masked global gradient and cached kernel. This closes
one conceptual baseline gap in this development comparison, not the full N1024
same-node performance question. It is not asserted to be the fastest achievable
central block implementation.

All four arms share training records, initialization and actual bond-at-most8
shapes. Each has a 240-process-CPU-second fitting allowance, including setup;
unused work is not artificially consumed. The numerical relay's even/odd schedule
is executed serially here. This is not a distributed timing benchmark.

| Preparation | Central blocks F | Fixed local relay F | Always full-record F | Observed-gate hybrid F |
| --- | ---: | ---: | ---: | ---: |
| Seen integrable quench | 0.002067 | 0.001426 | **0.888087** | 0.002063 |
| Seen nonintegrable-field quench | 0.039651 | 0.176961 | **0.941209** | 0.032244 |
| New gapped complex control | 0.985327 | 0.986795 | **0.996740** | 0.986795 |

F is validation-selected whole-state squared fidelity. These are three fixed
preparations, one training acquisition each; the two quench training records are
replayed. No uncertainty across fresh target/readout replications is established.
The shorter joint fits use a different cap and budget from the earlier cap-16, 600-second
rescue: their 0.888/0.941 values do not supersede or contradict 0.977/0.980.

The central block control does not rescue these quench cases. A low four-site
objective after either block or global optimization still does not establish
global correctness. These finite fits do not prove non-identifiability or optimality.

## 3. Integrated validation gate: tested; recovery criterion fails

The frozen rule compares the shared-MPS prefix's eight-site predictions to a
training-only Jeffreys-smoothed histogram predictor on fresh gate observations.
It declines full-record refinement in all three cases:

| Preparation | Histogram log-score gain | Paired SE | Escalation |
| --- | ---: | ---: | --- |
| Integrable | -0.000074 | 0.002407 | no |
| Nonintegrable-field | -0.017772 | 0.002182 | no |
| Gapped complex | -0.049090 | 0.001497 | no |

The gate therefore misses both poor global quench states. This is a negative
result for this specific detector, not evidence that global recovery is impossible
or that all adaptive inference fails. A regional histogram is not a fidelity
certificate; its own sampling variance and lack of nonlocal information matter.
The separate GHZ-sign correctness fixture demonstrates an exact global blind spot.

On the gapped case, the hybrid reaches F=0.986795 with **46.01 attributed CPU s**,
compared with always-joint F=0.996740 at 240.04 seconds. It meets the within0.01 target on
that one case, with about 5.22x less fitting/gate CPU. The same policy fails badly
on both hard cases, so **no general adaptive resource advantage is claimed**.

Fixed-relay fitting costs 149.02 seconds on the gapped case and about 240 seconds on each quench;
central blocks and always-joint use about 240 seconds throughout. Selected early
checkpoints do not erase already spent computation. The common prefix executes
once and is charged to both relevant algorithms: actual executed fitting CPU
is 2072.70 seconds, while summed attributed arm costs are 2208.19 seconds. Acquisition, common
initialization and final selection have separate work records; referee scoring
is outside the claimed fitting cost. These are
fitting-work figures, not end-to-end experimental runtime or isolated wall time.

## Acquisition, correctness and preservation

All cases allocate 207,360 physical copies. Quench training replays 165,888 copies
per case; validation/test are fresh. The gapped control is newly prepared and
sampled. Total new simulated acquisition is **290,304 copies**, total analysis
allocation 622,080. Purpose-separated split_v1 streams and source/data hashes
are saved. Gate and selection use disjoint halves of validation; all selections
freeze before final-test/hidden-state scoring. No quantum provider/GPU calls occur.

The five new correctness tests cover exact masked gradients, frozen coordinates,
independent dense Born probabilities, gate statistics, raw-observation decisions,
GHZ-sign blindness and correctly hedged held-out log probabilities. A held-out API
wrapper error was caught before any selection succeeded; its failed logs are
preserved. The evaluation-only fix changes no fitting trajectories or protocol
rule. Exact launch source versions and the corrected evaluator are both archived.
The public numerical dependency had previously passed 952 tests; this is not a new
full-suite reproduction of that engine.

The hybrid runner can read archived whole records to build regional histograms;
worker restrictions are API discipline, not filesystem security. The full-record
flag describes whether full-record likelihood was invoked. Packet sizes are
array-content accounting, and conditional bit-packed record sizes are not measured
network transfers. No communication compression or topology advantage is established.

## Decision and remaining paper work

Keep the corrected shared-MPS methods paper as the main deliverable. Do not make
independent regional density assembly or another priority-mark policy a dependency.
The first adaptive rule **does not qualify for the proposed fresh confirmation
panel**, so no extra seeds or large sweeps are launched to rescue it.

The next adaptive design needs an informative nonlocal check, for example a small
**charged** joint-likelihood probe or measured correlations that distinguish the
remaining global explanations. It must preserve the shared model and compare
against always-joint and strong central blocks. This is a proposed repair, not an
implemented result in this screen.

Still required before strong new paper claims: reproduce the central block control
at the relevant large-chain sizes/hardware, establish novelty against published
block/tensor-network methods, and run fresh target/readout confirmation only after
a useful adaptive policy exists. Author order, credits/license and submission are
author decisions. Review PRs do not authorize journal submission.

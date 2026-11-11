# 32-qubit rescue: joint records versus local summaries

8 November 2026. **SIMULATED finite-shot development screen.**
[Frozen protocol](JOINT_MPS_PROTOCOL.md) · [Method and checks](JOINT_MPS_METHOD.md) ·
[Staged research plan](ADAPTIVE_CORRELATION_PLAN.md) ·
[Evidence](../../findings/recoverability/joint-mps-20261108/summary.json)

## Main result

The difficult 32-qubit integrable-quench reconstruction is recoverable from the
acquired full-register strings under the declared model and fitting budget.
Validation-selected whole-state squared fidelity reaches **0.976979**, versus
**0.001513** for open four-site marginal fitting. The methods share exactly the
same finite-shot records, actual tensor dimensions and training-derived starts.
Both have two 600-CPU-second starts. The local baseline is newly fitted to these
records; it is not the old exact-probability score reused as a comparator.

| Frozen development preparation, N=32, t=2 | Local F | Joint F | Joint minus local F | Local test NLL | Joint test NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Integrable | 0.001513 | 0.976979 | +0.975466 | 20.781319 | 19.469074 |
| Nonintegrable-field contrast | 0.131655 | 0.980408 | +0.848753 | 21.621333 | 20.598746 |

Each dataset has **207,360 total physical-copy units**: 165,888 training, 20,736
validation and 20,736 final test. Both methods reuse each dataset. NLL is nats per
whole-register shot; do not compare it numerically with four-site composite NLL.
The two acquisitions total **414,720** copies, shared across eight fits. They are
two already-seen development preparations, not a blinded transfer panel.

On the integrable case, local-minus-joint untouched test NLL is **1.312246**, with
conditional stratified paired SE **0.012193**. Those uncertainty units are full
shots, not overlapping windows. They describe this fixed preparation and these
selected candidates, not variation across arbitrary quantum states.
For the nonintegrable-field contrast the paired gain is **1.022587**, SE
**0.010657**. All four joint endpoints exceed 0.97 fidelity.

## The two starts and initialization

Both joint starts succeed on the difficult case:

| Integrable candidate | Whole-state F | Final-test NLL |
| --- | ---: | ---: |
| Local start 0 endpoint, validation-selected local | 0.001513 | 20.781319 |
| Local start 1 endpoint | 0.001245 | 20.776325 |
| Joint start 0 endpoint | 0.976414 | 19.470444 |
| Joint start 1 endpoint, validation-selected joint | 0.976979 | 19.469074 |
| Shared initializer 0 | 0.079796 | 22.147070 |
| Shared initializer 1 | 0.078704 | 22.138064 |

For the nonintegrable-field contrast, local endpoints reach F=0.131655/0.131129,
joint endpoints reach 0.980408/0.978018, and shared initializers reach
0.002462/0.002428. Validation selects start 0's endpoint in both arms.

These are **two numerical starts on one acquired dataset**, not two independent
readout repetitions. The local arm's selected endpoint does not have its best
test NLL: candidate selection correctly remains frozen at the validation choice.
Neither test prediction nor fidelity was used to choose or stop the fits.

Both initializers derive from training-count local tomography and a declared
rank-four spectral-support heuristic. Start 1 adds a fixed 2% complex tensor
perturbation. Every arm fits the same unrestricted complex MPS shapes, maximum
bond 16. It receives no target Hamiltonian, target coefficients, hard reality or
symmetry pooling. This is still a strong pure-MPS model assumption, not arbitrary
32-qubit density-matrix tomography. The trusted reference is the frozen TEBD MPS
checkpoint, not an assertion of exact physical time evolution.

## Why the local result is poor: a post-hoc diagnostic

After the primary integrable result was frozen and scored, we declared a
referee-only diagnostic on saved data. It adds no observations or fitting and
does not change the selected candidates.

| Selected integrable model | Local training composite NLL | Mean true local TV | Maximum true local TV | Global F |
| --- | ---: | ---: | ---: | ---: |
| Local fit | **2.54054896** | 0.010425 | 0.020059 | 0.001513 |
| Joint fit | 2.54101198 | **0.005333** | **0.010168** | 0.976979 |

True local TV averages complete four-site product-basis distributions over all
29 windows and 81 settings; the maximum uses the same window/setting units. These
are privileged diagnostics, never learner inputs. The local model achieves a
**lower local training loss** than the accurate joint model. Its global failure
therefore cannot be explained simply by failing to reach that joint model's
local-objective value. Yet it has worse true marginal prediction as well as much
worse global fidelity. This is consistent with finite-noise fitting and weak or
missing constraints in the reduced objective; it does not isolate a unique cause
or prove exact local indistinguishability for this target.

The privileged target's test NLL is 19.447101; the reconstructed joint model is
0.021972 nats/shot above that reference on these held-out observations. This
oracle comparison is an offline diagnostic, not a deployable stopping criterion.

The same diagnostic pattern holds for the contrast: local training composite NLL
is 2.70461803 for the local fit versus 2.70519800 for the joint fit, while mean
true local TV is 0.013161 versus 0.005229. The accurate joint state again has a
higher local training loss. These additional calculations remain **post-hoc**.

## Compute and validation

Frozen numerical source: **59e2617f4c16bab91ec494ddf01ac17dc4a69b53**. Protocol,
source/candidate/record hashes and runtime package versions accompany the evidence.
All primary fits end at the CPU cap, not certified numerical convergence. The
budget guard preserves the last accepted iterate and discards unfinished line
searches. Partial final gradient work is charged in CPU even if it cannot count
as a completed row/evaluation. There are no hardware/provider calls or GPUs.

For the integrable case, local endpoints complete **1,384/1,464** gradient
evaluations and **1,319/1,393** accepted iterations; joint endpoints complete
**61/68** gradients and **59/65** accepted iterations. Every start consumes about
600 CPU seconds, with a maximum observed overrun below 0.25 seconds on this case.
Count both starts when attributing method cost: approximately **20 CPU minutes
per method per preparation**, plus common preparation and selection work.
Common integrable initialization costs 8.04 CPU seconds; total preparation 12.60;
validation selection across both arms 13.19. These scopes exclude interpreter
startup and are not an end-to-end hardware-acquisition timing benchmark.

All eight fits together consume **4,801.49 CPU seconds** (80.02 CPU minutes),
within the declared budgets plus recorded single-step overruns. The contrast
completes 1,789/1,673 local gradients and 66/90 joint gradients. There are no
additional seeds, higher-shot attempts or optimizer continuations.

The primary numerical workers are pinned to one CPU each, at most three fitting
workers concurrently. The contrast overlaps the final primary local start on
freed cores. Independent correctness tests use separate cores. Source versions,
load, actual CPU/wall, RSS and every capped/failed fit are retained. Peak memory
includes implementation/runtime differences and is not a topology comparison.

Validation includes independent dense probabilities and directional derivatives
through N=8, gauge/scaling invariance, batching/subsets/impossible observations,
a no-dense-allocation N32 check, and the local uniform hedge. The complete
regression run at the frozen numerical source passed **931 tests**, lint and
repository integrity checks. Training-only directional checks on actual N32
initial/local/joint checkpoints have maximum discrepancy below 1.4e-9; likelihood
values agree with the independently canonicalized evaluator within 7.2e-15.
Referee auditing recounts the acquired rows, verifies source/record/candidate
hashes and validation argmin, recomputes prediction/paired SE, and cross-checks
fidelity with **quimb**, independently of the original overlap scorer.
After all scientific fits/scoring, input handling was hardened for boolean
measurement arrays (NumPy otherwise treats them as index masks). The screen's
stored uint8 inputs are unchanged by that conversion. An added regression covers
the boolean case. The full final check at **6beca62** passes **932 tests**, lint
and repository integrity checks; both full validation logs are saved. The focused
joint/dense physics checks also pass all 15 tests. Final validation was appended
after the evidence export, without changing any records or numerical results.

## What this establishes and what it leaves open

The >=0.95 stretch target is met on **both** development preparations.
The same measurement records support a good global reconstruction: the earlier
local collapse is not a blanket limitation of this acquisition design. Retaining
within-shot information and changing the fitting objective materially improves
this bounded pipeline. Full-record likelihood is established prior art; see
[Hu et al.](../literature/papers/measure-2024-experimental-parallel-tomography/README.md).

This is not a proof that no local estimator can recover the target. Both fits
remain time-capped. A different optimizer, covariance-aware local estimator,
data-driven bond selection/regularization, or wider/cyclic summaries could change
the local baseline. The known matched/oversized-model effects in the
[imported studies](../../benchmark/STATUS.md) make model selection a particularly
important control. Nor is this evidence yet for adaptive queries, decentralized
execution, 10x communication savings or a learner-visible fidelity certificate.

The preparations are already-seen development targets with one acquisition seed
each, perfect Born readout and a pure-MPS model. Fresh targets/readouts, noise
controls and uncertainty over preparations remain necessary before a general
paper claim. Do not add this gain to other experiments' fidelity improvements.

The next decisive question is now operational: can fixed or adaptively requested
cross-region observations preserve the full-record reference accuracy with fewer
total bytes? Use the [sharing plan](ADAPTIVE_CORRELATION_PLAN.md), retaining strong
simple summaries and an equally informed central learner as controls. Startup,
candidate/context/validation traffic, aligned-shot joins and final model output
must be charged. An accurate full-record reference is a prerequisite, not the
answer to that communication question.

## Reproduce

Use a checkout of the pinned numerical source and its research environment.
Each output folder must be new; raw outputs go under ignored `experiments/runs/`.

```bash
uv sync --extra research
uv run --extra research python scripts/research/joint_mps_rescue.py prepare \
  --folder experiments/runs/rescue-new/integrable --family integrable
uv run --extra research python scripts/research/run_joint_mps_rescue.py \
  --folder experiments/runs/rescue-new/integrable --cpus 0,1,2
uv run --extra research python scripts/research/joint_mps_rescue.py select \
  --folder experiments/runs/rescue-new/integrable
uv run --extra research python scripts/research/joint_mps_rescue.py score \
  --folder experiments/runs/rescue-new/integrable
```

Repeat the same declared commands for `chaotic` only as the protocol's bounded
contrast. After both comparisons, the evidence exporter independently verifies
and summarizes without refitting:

```bash
uv run --extra research python scripts/research/summarize_joint_mps_rescue.py \
  --runs experiments/runs/rescue-new --out findings/recoverability/rescue-new
```

The post-hoc diagnostic driver is a later analysis script, not part of the frozen
runner commit. Its exact code hash and source are preserved separately.
CPU-capped reruns can reach different iteration counts on different hosts or
library versions; the saved bundle is the exact numerical reference.

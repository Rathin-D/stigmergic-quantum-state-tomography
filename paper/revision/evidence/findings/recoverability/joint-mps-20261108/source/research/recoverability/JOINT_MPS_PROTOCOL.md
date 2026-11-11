# Matched-data 32-qubit rescue screen

**Declared 8 November 2026, before acquisition or N32 fitting outcomes.**
Evidence class: SIMULATED finite-shot Born readout. Development screen, not
independent confirmation or an agent/execution-topology comparison.
[Motivation and staged plan](ADAPTIVE_CORRELATION_PLAN.md).

## Gate 0 and the frozen first screen

Independent dense N8 probability/gradient checks and a no-dense-allocation N32
check validate the new analytic MPS joint objective. The throughput calibration
uses random bitstrings and old tensor shapes, without fitting or fidelity scoring.
On one pinned CPU, a full 165,888-row joint gradient costs about 4.86 CPU seconds;
the cached local gradient costs 0.187 seconds (first compilation 4.18 CPU seconds).
This motivates **full-batch L-BFGS for both objectives**, not a larger grid.
Calibration details and exact code hashes will accompany the evidence export.

Use the frozen integrable N32, t=2 simulated checkpoint from the
[audit](RESULTS.md). Acquire 81 periodic four-site Pauli settings, with 2,048
training, 256 validation and 256 final-test shots per setting. Totals: 165,888 +
20,736 + 20,736 = **207,360 physical copies**, shared by every fit. Separate
purpose streams `SeedSequence([20261108,purpose,family_index,0])`, split_v1.
Keep complete strings. Derive open four-site counts from the same training rows;
29 overlapping windows are correlated reuses, not 29 times more physical copies.

Initial model: the existing measured-count spectral heuristic, retained local
rank 4, maximum bond 16, four DMRG sweeps, seed 0. It accepts only training counts.
Start 1 is a fixed seeded complex 2%-relative per-tensor perturbation of start 0.
Right-canonicalize both without truncation and verify identical actual shapes.
Neither old exact-data fitted state nor target Hamiltonian/symmetries enter fits.
Record the actual shapes; no implicit bond growth is promised.

## Arms, work and selection

- **Local:** existing cached complex-MPS open four-site composite likelihood.
- **Joint:** normalized full-register Born likelihood, using the analytic batched
  MPS gradient. No dense state vector or full 2**32 histogram is constructed.

Both mix predictions with eta=1e-9 uniform probability over their respective
outcome spaces. The local fitter's historical default remains unchanged outside
this explicit opt-in. Both use L-BFGS-B, maxiter=4,000, maxfun=5,000, maxls=40,
maxcor=20, gtol=1e-7, ftol=1e-12. Each start has a **600-process-CPU-second**
budget including objective setup/compilation, with cooperative checks between
batches/evaluations. Preserve the last accepted iterate, never an interrupted
line-search point. Record any single-step cap overrun. An 1,800-second outer wall
timeout is a safety failure rather than a scored fit.

At most three one-core numerical workers. Record CPU, wall, evaluations, processed
records, peak RSS, affinity, thread settings and host load. Common initialization,
data preparation and validation are charged separately; unused work from a
converged local run is not artificially consumed. Same ceilings do not imply
equal actual CPU, evaluations or FLOPs. A kernel has no hard memory sandbox;
the launcher monitors workers and records a 4 GiB RSS safety termination as failure.

For each arm, select among its two endpoints and the two shared initial states
using **joint validation NLL only**, with deterministic candidate-order tie breaks.
Freeze all candidates, source hashes and the selection file before privileged
truth fidelity or final-test prediction is computed. The fitter receives training
data only; the selector receives validation; only the final referee opens the
held-out target/test. This is process/API discipline, not a security sandbox.

## Evaluation and bounded extension

Report every endpoint and selected model, initialization-only performance,
whole-state squared fidelity, untouched joint NLL and stratified paired shot-level
NLL uncertainty. Fidelity is a referee diagnostic, never a learner stopping rule.
The old F=0.001897 exact-probability run is motivation, not the matched local arm.

F >= 0.95 is a stretch target, not a selection threshold. Joint recovery with
poor local recovery motivates compact-sharing work. If both recover, reassess
the historical failure. If both fail, the rescue remains unresolved; optimizer
failure does not prove missing information or impossibility. Keep capped fits.
Do not claim a certified optimum, a novel full-record likelihood method, a
decentralized benefit or statistical generality from this single preparation.

After the integrable comparison works technically, permit **one** already-seen
nonintegrable N32 contrast, with identical settings/budgets and independent family
purpose streams. Maximum primary fitting allowance is 80 CPU minutes over eight
fits, plus recorded preparation/selection/referee work. No higher-shot run, extra
seed or optimizer follow-up is authorized by this protocol without a dated
amendment preserving the primary results.

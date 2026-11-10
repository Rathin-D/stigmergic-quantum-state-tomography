# Frozen integrated development screen

10 November 2026, before acquisition or new fitting. SIMULATED; no provider calls.
Ordered after the manuscript scope corrections and matched-record rescue import.

## Question and cases

Does a full-objective central block control change the interpretation of the local
relay, and can observed validation choose when a shared-MPS relay should escalate
to richer inference? This is a development decision, not an independent paper-ready
confirmation or a controlled N1024 timing replication.

Three fixed N32 cases: the two already-seen frozen integrable/nonintegrable quench
preparations from the public rescue; and one new gapped, locally complex-rotated
bounded-DMRG state from `make_transfer_target('complex_rotation',32,20261110)`.
The finite prepared MPS defines the target, not an asserted exact ground state.

Each uses 81 periodic four-site settings, 2048 training, 256 validation and 256
test shots per setting: 207,360 copies. Quench training replays 165,888 original
copies; their validation/test are fresh. The gapped control acquires all splits
fresh. Purpose streams are SeedSequence([20261110,purpose,case_index,0]), split_v1.
Validation's first 128 rows per setting are for the gate, last 128 for selection.
The test remains untouched until every choice freezes. No copy multiplication
by windows, regions or arms. Total new acquisition across cases: 290,304 copies;
total analysis allocation 622,080, including 331,776 replayed training copies.

## Models and four arms

All use one shared complex MPS with an explicit fixed maximum bond 8, selected
as a prior hypothesis from previous regularization work, not true target ranks.
Starts use only own training four-site counts, retained local rank4, four DMRG
sweeps, seed0; cap shapes are checked. No Hamiltonian, real/symmetry constraint,
hidden target, validation or outside exact probabilities enter fitting.

1. **Fixed local relay:** disjoint eight-site cores, even/odd phases. Same-phase
   proposals use the same snapshot and exact learned norm environments. Each
   worker sees only touching four-site counts, core/halo and environments.
   This development implementation executes proposals serially in one process;
   it emulates the schedule, not process/network parallel execution.
2. **Central blocks:** Gauss-Seidel eight-site sweeps, reversing order each sweep.
   Each block minimizes the entire observed four-site objective with all other
   parameters frozen, using its exact masked global gradient. Includes distant
   windows' response to the update. The full kernel is cached. This is a stronger
   objective control, not claimed to be the fastest possible block implementation.
3. **Always joint:** normalized full-record likelihood from the common start.
4. **Validation-guided hybrid:** the identical first 45 CPU seconds of the local
   relay, then a frozen observed-data gate. Stop at the prefix if no escalation;
   otherwise fit full-record likelihood for the remaining work allowance. This
   fallback has global training access and must be called a hybrid.

Each arm has a **240 process-CPU-second ceiling** including fitting setup. Local
turns have at most 12 CPU seconds/150 iterations; maximum40 sweeps. After at least
two complete sweeps, local/central blocks may stop if global training loss fails
to improve by 1e-8. The best training-loss pass is retained; validation does not
choose individual update directions. The prefix is charged at its actual CPU
cost, even if executed once and replayed into both arms. Gate CPU is charged to
the hybrid. Record actual work, overruns, compilation, memory and host load.
At most three one-thread numerical runs concurrently. No wall-time speed claim
on this shared host. Max primary attributed allowance: 48 CPU minutes.

L-BFGS-B: maxfun5000, maxiter4000 (150 per block turn), maxls40, maxcor20,
gtol1e-7, ftol1e-12. Same eta1e-9 uniform measurement hedge. On a cap retain the
last accepted iterate. All source/data hashes freeze before final scoring.

## Frozen observed gate

In each disjoint eight-site region, a training-only histogram predictor uses
Jeffreys pseudocount0.5 over the256 outcomes in each measured basis. Compare its
log prediction to the prefix MPS's eight-site marginal prediction on the gate
rows. Average within each physical shot over the four regions, retaining their
dependence. With equal allocation to the81 bases, use stratified paired standard
error across complete shots. Escalate only if histogram-minus-MPS log score gain
exceeds **both 0.005 nats and three paired standard errors**. This is a discrepancy
heuristic, not a calibrated quantum certificate; absence of a discrepancy does
not establish global fidelity or uniqueness. No threshold tuning after outcomes.

Histogram counts preserve longer correlations than four-site tables. Their
construction/access is part of the hybrid's work and is explicitly disclosed.
If full records are requested, charge their bit-packed byte count and record
global access. Local packet payloads and outputs are recorded separately; no
total communication saving is claimed without complete transport accounting.

## Evaluation and decision

Validation selection uses only the selection half: minimum full-record NLL among
common initial, retained endpoint and prefix where applicable. Freeze all files
and choices before test/target access. Report whole-state squared F separately
from predictive NLL, per-site rescaling and local scores. Report every capped or
failed arm and all cases; no new seeds to rescue the claim.

Stage2 baseline jobs finish before stage3 joint/hybrid jobs. Tests first establish
masked-gradient correctness against finite differences and the gate's response
on known predictive fixtures. A stage2 fit failure is fixed before stage3.

The hybrid is useful if it keeps joint-like accuracy on hard cases and avoids
unnecessary work on the easy control. F>=0.95 and within0.01 of always-joint are
development stretch targets, not selection inputs or achieved claims. Report
cost/quality tradeoffs even if central blocks win or the gate fails. Only a useful
development result justifies a new frozen target/readout confirmation panel.

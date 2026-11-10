# Frozen large-system central block benchmark

10 November 2026. SIMULATED exact-probability fitting. The primary comparison
extends the shared-state computational benchmark to N256,512,1024 on this host.

## Cases and methods

Ising g=1.5 at N256,512,1024, plus gapped XXZ Delta=1.5 at N1024. Trusted
preparation uses the manuscript's bounded-DMRG routines with cap32. The saved
finite MPS defines each target. Exact two-site Born tables are the common fitting
input; exact three-site tables are reserved for post-freeze predictive scoring.
Their weights1e6 per basis are numerical weights, not acquired physical copies.
Physical-copy total is0.

All starts use only two-site observations: the count-derived spectral initializer,
fit cap16, four DMRG sweeps, seed0 and the manuscript's explicit bond-padding
routine (epsilon1e-3). Padding uses split_v1
SeedSequence([20261110,4,N,family_index]). Actual dimensions, source hashes and
preparation work are saved before fitting. Every method reads identical files.

Five methods distinguish algorithm, scheduling and execution:

1. **Whole-chain:** full observed likelihood, compact padded-array tracing.
2. **Full-objective central blocks:** the manuscript's12-site cores
   with overlap2. Each optimizes the entire two-site likelihood, with derivatives
   taken only over the active core. Frozen outside tensors remain in the forward
   objective. This replaces the earlier full-gradient-then-mask implementation.
3. **Cached live central blocks:** sequential12-site/overlap2 sweeps, alternating
   direction. Touching-window objectives use live norm context maintained by an
   incremental prefix/suffix cache. This is the efficient central local-block
   competitor, using the same observation scope as regional workers.
4. **Frozen-context serial relay:** even/odd schedule with common context within
   each phase, executed centrally. Run at N1024 for both families.
5. **Frozen-context parallel relay:** identical packets, optimization and writeback
   order, executed by two single-thread worker processes. Run at every case.

The first, second, third and fifth methods give the three-size Ising curve; all
five run in the N1024 XXZ contrast. Total:18 primary method/case runs. Method order is shuffled before preparation using split_v1
SeedSequence([20261110,5,N,family_index]). Timing jobs are sequential, with no concurrent fitting launched by this benchmark. All jobs
have access to physical cores represented by logical CPUs0 and2 (distinct SMT
pairs on this host). Kernels use one BLAS/XLA thread; parallel workers are pinned
one per core. Record host load and parent/worker CPU and RSS during every run.

## Work and stopping

CPU ceiling =60*(N/256) seconds per method, including setup/JIT and worker startup.
Parallel work includes parent plus worker process CPU; a shared stop event is
checked by worker objectives. Single-kernel and teardown overruns are recorded.
Whole-chain fitting uses L-BFGS-B up to4000 iterations; block turns use at most30
iterations. Other settings: maxfun5000, maxls40, maxcor20, gtol1e-7, ftol1e-12,
eta1e-9 uniform probability hedge. Retain the last accepted optimizer iterate.

Blocks run at most four sweeps and may stop after at least two if training NLL
improvement is below1e-7. Retain the best observed training-loss pass, including
the common initial state. Save every pass and its work before reference scoring.
No fidelity, exact reference state or held-out table enters update/selection/stopping.
Maximum aggregate allowance is3120 CPU seconds (52 minutes); actual work can be
lower through convergence. No extra repetitions are chosen after fidelity scoring.

## Correctness and calibration before launch

Independent tests compare compact whole/block values and gradients with the
existing validated kernel and directional finite differences, and compare live
cached contexts with fresh contractions after overlapping forward/reverse updates.
A synthetic N128/chi16 throughput check gives warm gradient CPU times approximately
0.120s whole,0.112s full-objective block and0.0062s local packet. It performs no
tomography fit or fidelity scoring. That calibration motivates fixed short turns
and explicit CPU ceilings at larger N.

The end-to-end N64 smoke check runs before primary preparation/fitting. Technical
errors are fixed before primary jobs; all attempts and source versions are retained.

## Report

Freeze every candidate hash in the complete panel before opening trusted targets
or three-site evaluation tables. Report whole-state squared F, per-site F^(1/N),
held-out three-site KL, training loss, passes/updates, CPU and wall work, peak
parent/aggregate RSS and local packet sizes. Exact physical-copy total stays0.

Compare parallel/serial speed directly only where both complete the same work
with matching training outputs; show capped or different-quality endpoints beside
their accuracy. Wall observations come from a shared host and are reported with
load traces. The primary resource view is CPU work and quality at matched inputs.

Worker packets contain only scoped counts, core/halo tensors and learned norm
context. Record packet dimensions alongside worker task totals: packet size may
stay fixed while task count grows with N at fixed worker count. Coordinator global
data/model storage is measured separately. Packet bytes are array payloads.

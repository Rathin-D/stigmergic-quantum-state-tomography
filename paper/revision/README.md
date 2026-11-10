# Manuscript-centred revision programme

10 November 2026. Base manuscript: `5f4ca47`. This private review branch is the
working integration point. Historical result tables remain frozen.

The paper question is whether regional optimization of one shared MPS provides
a useful accuracy/resource tradeoff, and how observed validation can detect and
repair failures of short-window inference. Independent regional density assembly
and further marks tuning are supporting diagnostics, not prerequisites.

## Ordered work and acceptance

1. **Correct and strengthen the manuscript.** Scope the small random-state claim,
   remove nominal-cap arguments unsupported by actual tensor dimensions, import
   the matched-record rescue and add Fig. S3. Verify numerical imports, citations,
   figure generation and the compiled manuscripts before opening a review PR.
2. **Close the computational baseline gap at development scale.** Run an exact
   full-observation central block optimizer against the local relay from common
   training-derived starts. Same physical records, model shapes and CPU ceilings;
   fresh observed validation and final tests. This screen does not replace the
   same-node N1024 timing benchmark or prove a topology advantage.
3. **Test one integrated validation-guided hybrid.** A cheap relay prefix is tested
   against a training-only richer regional predictive histogram. A frozen rule
   can trigger full-record global refinement; its global access and costs must
   be explicit. Compare fixed relay, central blocks, always-joint and hybrid.
   Failure to save resources or preserve accuracy is a reported result.

No new large scaling sweep or Nature-level claim follows automatically. A fresh
confirmation panel is justified only after the development screen establishes a
technically sound, useful procedure. Submission still needs author approval,
credits/license completion and assessment of novelty by subject experts.

## Evidence and provenance

`evidence/` imports already executed public Quantum Swarm results, with source
commit and SHA256 in `evidence/IMPORT.json`. Import is not independent replication.
Numerical fitting uses the public MIT-licensed engine at
`hcekne/quantumSwarms@ff56fb9a6f53d027f373ec1c319afce36c967815`; the runner checks
the dependency commit. It does not silently replace this manuscript's historical
core. Use a separate checkout of that exact commit for reproduction.

New protocols, commands, results and remaining limitations belong here. Learners
receive training data only; validation decisions freeze before privileged scoring.
Shared-host CPU work is measured, but controlled wall-time scaling is not claimed.

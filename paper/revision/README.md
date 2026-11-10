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

## Reproduce new work

Check out the pinned public engine and run its `uv sync --extra research --locked`.
Set `QS_ENGINE_ROOT` to that checkout's absolute path and use its Python environment:

```bash
export QS_ENGINE_ROOT=/absolute/path/to/quantumSwarms-at-ff56fb9
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py prepare --case integrable --folder experiments/revision-new/integrable
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py fit --arm central_block --folder experiments/revision-new/integrable
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py fit --arm fixed_relay --folder experiments/revision-new/integrable
# Complete those baselines for integrable, chaotic and gapped_complex first.
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py fit --arm adaptive --folder experiments/revision-new/integrable
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py fit --arm joint --folder experiments/revision-new/integrable
# After all four arms in all three cases: freeze every selection before scoring.
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py freeze --folder experiments/revision-new/integrable
"$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/integrated_screen.py score --folder experiments/revision-new/integrable
```

The archived launch JSONs preserve all executed arguments/affinities. New output
folders refuse silent overwriting. Data/acquisition belong to `prepare`; fitting
does not open the trusted reference. This is process/API discipline, not a
filesystem security boundary. The hybrid runner can read archived full records
to form regional histograms even when its gate does not invoke full-record
likelihood. Its metadata's full-record flag describes likelihood use, not an
absence of filesystem access. Packet bytes are array-content accounting; no
network traffic, private storage or total communication reduction is measured.

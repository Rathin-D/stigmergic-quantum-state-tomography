# Shared-state tomography: manuscript and research programme

10 November 2026. [Results](RESULTS.md) · [Work status](STATUS.md) ·
[Frozen experiment protocol](INTEGRATED_PROTOCOL.md).

The completed [large-system central block benchmark](LARGE_BLOCK_RESULTS.md)
extends the controls to 256, 512 and 1,024 qubits. Its 18-fit panel compares whole-chain,
full-objective block, cached live block and regional relay fitting, including an
identical-schedule serial/parallel pair at 1,024 qubits.

Regional learners build one shared quantum-state model. The programme combines
fast local computation, informative readout correlations and predictive validation.

## Results to build on

- **Matched execution benefit:** two workers finish the same 1,024-qubit relay
  1.51–1.52× faster than serial execution, with byte-identical models and about
  7% extra CPU work. Regional packet size stays at 126,624 bytes across the
  Ising growth curve. The [report](LARGE_BLOCK_RESULTS.md) includes the strong
  central controls, full fidelity table and memory tradeoff.
- **Large-system reconstruction:** gapped-chain tests extend to 1,024 qubits;
  the frozen exact-data benchmark reports 5–13x faster fitting than the fastest
  tested whole-chain central optimizer on the same node.
- **High-fidelity rescue:** full-record fitting reaches F=0.976979/0.980408 on
  two 32-qubit quench preparations using the same acquired records as marginal fits.
- **Efficient regional inference:** the new complex gapped control reaches
  F=0.986795 in 46.01 fitting/gate CPU seconds, versus F=0.996740 at 240.04 seconds
  for full-record fitting.
- **Hardware prediction:** models fitted to published IBM data predict held-out
  correlations across 16–80 qubits near the estimated measurement precision.

## Work sequence

1. **Strengthen the paper:** integrate the rescue figure, clarify experimental
   scope and model dimensions, and produce reviewable manuscript PDFs. Complete.
2. **Extend the controls:** add the full-observation central block optimizer and
   compare four methods on matched 32-qubit records. Complete, including the
   18-fit large-system panel and matched serial/parallel execution controls.
3. **Improve adaptive inference:** the first gate preserves the efficient gapped
   estimate but misses the hard quench cases. Develop a nonlocal predictive check
   that selects when richer fitting context is useful.

The shared MPS is the main architecture. Independent regional density fits and
mark policies supply supporting diagnostics. Current data and decisions are in
[RESULTS.md](RESULTS.md); the next work items are in [STATUS.md](STATUS.md).

## Reproduction and sources

`evidence/IMPORT.json` pins the imported rescue results and source hashes.
New fitting uses the MIT-licensed public engine at
`hcekne/quantumSwarms@ff56fb9a6f53d027f373ec1c319afce36c967815`.
The result bundle preserves inputs, candidates, decisions, actual tensor shapes,
resource records and exact launch code. Scope and acquisition details accompany
each study. Training, gate validation, selection and final evaluation have explicit
roles in the frozen protocol.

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

The launch JSONs retain all commands and CPU affinities. The hybrid forms
regional histograms from archived readout strings; its full-record flag records
whether full-record likelihood is invoked. Packet figures describe array payloads.
[Validation records](VALIDATION.json) document numerical and PDF checks.

To reproduce the large-system panel in a new output directory:

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0,2 "$QS_ENGINE_ROOT/.venv/bin/python" paper/revision/scripts/run_large_blocks.py --root experiments/large-blocks-new
```

The launcher prepares four shared datasets, runs timing jobs sequentially,
freezes the complete panel and then evaluates it. Its protocol specifies CPU
ceilings, source versions, initialization, methods and resource accounting.

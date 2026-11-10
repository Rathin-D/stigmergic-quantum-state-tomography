# Stigmergic quantum state tomography

Code, result tables and figure scripts for the paper **"Stigmergic quantum state tomography"**.

Regional learners, each with access only to the measurement data of its own stretch of a qubit chain, update
disjoint parts of one shared matrix product state (MPS) and coordinate only through that shared state. This
repository contains everything needed to check the numbers in the paper and to regenerate its figures.

The [current revision programme](paper/revision/README.md) includes the
[large-system central controls and matched two-worker benchmarks](paper/revision/LARGE_BLOCK_RESULTS.md),
with full inputs, endpoints and generated manuscript tables.

## Layout

| Folder | Contents |
|---|---|
| `manuscript/` | The manuscript and Supplemental Material: LaTeX sources, bibliography, figure PDFs and the compiled PDFs (`manuscript/compiled/`) |
| `core/` | The `quantum_swarms` package: window-likelihood fitting, MPS start construction, whole-register readout simulation |
| `benchmark/guo_yang/` | All experiment scripts (central fit, relay, scaling, noisy-state benchmark, IBM ring fits, quench, timing) |
| `benchmark/guo_yang/results/` | The result tables cited in the paper. Each folder has a `FINDINGS.md` (setup, exact command, numbers, failures) and the raw summary tables |
| `paper/figures/` | One script per figure (`make_figN.py`), each reading only the committed result tables |
| `paper/NUMBERS.md` | Every number quoted in the paper, with the file and table it comes from |
| `paper/revision/` | Matched-record rescue, central-block controls, frozen protocols, new results and validation |
| `theory/` | Checks for the identifiability results (dimension count for the N >= 47 ambiguity, second-order flatness, shot law), with their data |
| `benchmark/paper_assets/style/` | The matplotlib style used by all figures |

## Install

Python 3.11 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python benchmark/guo_yang/test_mixed_fit.py --hans core      # should end with ALL OK
```

The original benchmark scripts use `--hans core` (the path of the core package).
Revision scripts use the [pinned numerical environment](paper/revision/README.md#reproduction-and-sources).

## Regenerate the figures

```bash
python paper/figures/make_fig2.py      # and make_fig3.py, make_fig4.py, ...
```

Each script writes `figN.pdf` and a PNG preview next to itself. Settings that may be changed (size, colours,
ranges, labels) are collected at the top of each script. `make_fig1.py` builds the schematic from
`fig1.svg` and `assets/shapes.html` and needs Playwright with Chromium for the PDF export.

## Where each result comes from

| Result in the paper | Results folder | Script |
|---|---|---|
| Recovery map, held-out diagnostic (Fig. 2) | `zone-20261103`, `followup-20261102`, `diagnose-20261102`, `boundary-20261103` | `overnight.py`, `mixed_sim_test.py` |
| Scaling to 1,024 qubits, finite shots, whole-register readout (Fig. 3a) | `scaling-mac-ising-shots-20261103`, `scaling-mac-ising-register-20261104`, `scaling-mac-ising-g1.5-20261103`, `scaling-mac-ising-gscan-20261103` | `scaling.py` |
| Timing benchmark, relay vs central on the same cores (Fig. 3b) | `frozen-speedup-20261105` (protocol written before timing: `protocol.json`) | `frozen_speedup.py`, `run_frozen.sh` |
| Critical chain, time to equal accuracy (Fig. 4d) | `scaling-brev-20261103` (parts 2-5, `time-to-accuracy/`) | `scaling.py`, `time_to_accuracy.py` |
| Guo-Yang pure-state benchmark | `paper-fig1-exact-L2-D16`, `reproduction-L2-D16-exact`, `relay-vs-central-exact-L2-D16` | `gy_benchmark.py` |
| Guo-Yang noisy-state benchmark (Fig. 3c), two-site study | `gy-noisy-20261103`, `gy-l2-starts-20261104` | `gy_noisy.py`, `gy_l2_starts.py`, `gy_l2_average.py` |
| IBM ring predictions (Fig. 4a,b) | `hardware-ibm-ring-20261103`, `hardware-ibm-scan-20261103`, `mixed-sim-ibm-20261103`, `ring-sim-20261103` | `ibm_ring.py`, `hardware_ibm.py`, `ring_fit.py` |
| Quench reconstruction (Fig. 4c) | `quench-20261104` | `overnight.py` (plan `quench`), `families.py` |
| Boundary communication studies (Supplement) | `comm-*` | `comm_test.py` |
| N256–1024 central-block and identical-output execution controls (Supplement) | `paper/revision/results/large-blocks-20261110` | `paper/revision/scripts/run_large_blocks.py` |

Labels used throughout the tables: SIMULATED (known target state) and MEASURED (IBM hardware data). Per-qubit
fidelity is F^(1/N); whole-state fidelity F is reported alongside it.

## External data

The IBM measurements are not redistributed here. They are published by Fischer et al. (arXiv:2510.25640) on
Zenodo (doi:10.5281/zenodo.20323161). `ibm_ring.py --help` shows where to place the downloaded files.

## Compute

Laptop runs used a 14-core Apple M-series machine (one study used an 8-core machine). The timing benchmark ran on
one node with an AMD EPYC 7B13 CPU (64 physical cores), each job pinned to the first K cores; see
`frozen-speedup-20261105/protocol.json`.

## Credits and license

Authors and credits: to be completed by the authors before the repository is made public.
License: to be added by the authors.

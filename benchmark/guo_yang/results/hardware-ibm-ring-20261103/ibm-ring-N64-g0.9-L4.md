REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 64, g = 0.9: RING-AWARE swarm fits (closed ring, all 64 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 2.95861 (+3.3e-03, 4.5e-05), kappa 2: 2.95532 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -2.5811. Correlator noise floor: 0.0109.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0203 | 1.000e+00 | 1.0000 | -3.6200 | 0.4457 | - | - |
| L4-b4-kappa1-central-s0 | -8.39e-01 | -1.08e+00 | 0.0163 | 6.449e-02 | 0.9581 | -2.5833 | 0.7140 | 743 | 10000 |
| L4-b4-kappa1-central-s1 | -8.39e-01 | -1.08e+00 | 0.0163 | 6.330e-02 | 0.9578 | -2.5835 | 0.7135 | 457 | 10000 |
| L4-b4-kappa1-relay10-s0 | -8.39e-01 | -1.08e+00 | 0.0164 | 4.923e-02 | 0.9540 | -2.5712 | 0.7103 | 298 | 9 |
| L4-b4-kappa1-relay10-s1 | -8.39e-01 | -1.08e+00 | 0.0162 | 5.549e-02 | 0.9558 | -2.5692 | 0.7113 | 220 | 7 |
| L4-b4-kappa2-central-s0 | -8.40e-01 | -1.09e+00 | 0.0117 | 2.737e-03 | 0.9119 | -2.5812 | 0.7759 | 724 | 8243 |
| L4-b4-kappa2-central-s1 | -8.40e-01 | -1.09e+00 | 0.0116 | 2.723e-03 | 0.9119 | -2.5812 | 0.7761 | 733 | 8341 |
| L4-b4-kappa2-relay10-s0 | -8.40e-01 | -1.09e+00 | 0.0117 | 2.819e-03 | 0.9123 | -2.5811 | 0.7761 | 1001 | 27 |
| L4-b4-kappa2-relay10-s1 | -8.40e-01 | -1.09e+00 | 0.0117 | 2.773e-03 | 0.9121 | -2.5814 | 0.7764 | 1231 | 39 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.8431
- L4-b4-kappa1-central: seed 0 vs 1: 0.8593
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.8422
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9898
- L4-b4-kappa2-central: seed 0 vs 1: 0.9909
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9898

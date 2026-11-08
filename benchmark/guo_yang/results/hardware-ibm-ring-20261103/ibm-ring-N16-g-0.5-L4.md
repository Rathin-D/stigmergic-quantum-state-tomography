REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 16, g = -0.5: RING-AWARE swarm fits (closed ring, all 16 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 3.41904 (+2.1e-03, 7.1e-05), kappa 2: 3.41697 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -1.7055. Correlator noise floor: 0.0118.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0181 | 1.000e+00 | 1.0000 | -2.5000 | 0.5105 | - | - |
| L4-b4-kappa1-central-s0 | -1.51e-01 | -2.37e-01 | 0.0136 | 4.918e-01 | 0.9566 | -1.7467 | 0.6794 | 174 | 9548 |
| L4-b4-kappa1-central-s1 | -1.51e-01 | -2.37e-01 | 0.0136 | 4.619e-01 | 0.9529 | -1.7536 | 0.6784 | 140 | 10000 |
| L4-b4-kappa2-central-s0 | -1.51e-01 | -2.39e-01 | 0.0128 | 2.154e-01 | 0.9085 | -1.7291 | 0.7578 | 221 | 10000 |
| L4-b4-kappa2-central-s1 | -1.51e-01 | -2.39e-01 | 0.0128 | 2.224e-01 | 0.9103 | -1.7291 | 0.7581 | 220 | 10000 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central: seed 0 vs 1: 0.7973
- L4-b4-kappa2-central: seed 0 vs 1: 0.9868

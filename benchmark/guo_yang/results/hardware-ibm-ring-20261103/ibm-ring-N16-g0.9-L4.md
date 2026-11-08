REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 16, g = 0.9: RING-AWARE swarm fits (closed ring, all 16 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 2.85893 (+2.8e-03, 8.1e-05), kappa 2: 2.85612 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -2.8345. Correlator noise floor: 0.0112.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0254 | 1.000e+00 | 1.0000 | -3.6200 | 0.5107 | - | - |
| L4-b4-kappa1-central-s0 | -5.97e-01 | -7.73e-01 | 0.0228 | 5.715e-01 | 0.9656 | -2.8339 | 0.7371 | 261 | 10000 |
| L4-b4-kappa1-central-s1 | -5.97e-01 | -7.73e-01 | 0.0219 | 5.614e-01 | 0.9646 | -2.8339 | 0.7330 | 251 | 10000 |
| L4-b4-kappa2-central-s0 | -5.98e-01 | -7.76e-01 | 0.0114 | 3.605e-01 | 0.9382 | -2.8321 | 0.7820 | 318 | 10000 |
| L4-b4-kappa2-central-s1 | -5.98e-01 | -7.76e-01 | 0.0114 | 3.617e-01 | 0.9384 | -2.8321 | 0.7814 | 247 | 7673 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central: seed 0 vs 1: 0.8915
- L4-b4-kappa2-central: seed 0 vs 1: 0.9917

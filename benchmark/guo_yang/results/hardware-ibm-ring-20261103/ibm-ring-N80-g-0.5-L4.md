REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 80, g = -0.5: RING-AWARE swarm fits (closed ring, all 80 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 3.42850 (+2.3e-03, 3.6e-05), kappa 2: 3.42618 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -1.4309. Correlator noise floor: 0.0116.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0175 | 1.000e+00 | 1.0000 | -2.5000 | 0.4375 | - | - |
| L4-b4-kappa1-central-s0 | -2.07e-01 | -3.26e-01 | 0.0126 | 1.938e-06 | 0.8484 | -1.4608 | 0.6474 | 1068 | 10000 |
| L4-b4-kappa1-central-s1 | -2.07e-01 | -3.26e-01 | 0.0124 | 4.144e-06 | 0.8565 | -1.4568 | 0.6471 | 891 | 10000 |
| L4-b4-kappa1-relay10-s0 | -2.07e-01 | -3.26e-01 | 0.0126 | 4.708e-05 | 0.8829 | -1.4603 | 0.6456 | 725 | 11 |
| L4-b4-kappa1-relay10-s1 | -2.07e-01 | -3.26e-01 | 0.0127 | 1.315e-05 | 0.8689 | -1.4526 | 0.6423 | 783 | 12 |
| L4-b4-kappa2-central-s0 | -2.07e-01 | -3.29e-01 | 0.0121 | 1.035e-06 | 0.8418 | -1.4334 | 0.7464 | 1228 | 10000 |
| L4-b4-kappa2-central-s1 | -2.07e-01 | -3.29e-01 | 0.0121 | 1.040e-06 | 0.8418 | -1.4336 | 0.7456 | 1229 | 10000 |
| L4-b4-kappa2-relay10-s0 | -2.07e-01 | -3.29e-01 | 0.0121 | 1.082e-06 | 0.8422 | -1.4319 | 0.7463 | 2105 | 27 |
| L4-b4-kappa2-relay10-s1 | -2.07e-01 | -3.29e-01 | 0.0121 | 8.499e-07 | 0.8397 | -1.4326 | 0.7460 | 2940 | 39 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.7467
- L4-b4-kappa1-central: seed 0 vs 1: 0.7799
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.7649
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9848
- L4-b4-kappa2-central: seed 0 vs 1: 0.9852
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9854

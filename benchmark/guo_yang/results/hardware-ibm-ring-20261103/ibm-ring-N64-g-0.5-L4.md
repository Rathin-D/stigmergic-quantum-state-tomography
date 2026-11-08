REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 64, g = -0.5: RING-AWARE swarm fits (closed ring, all 64 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 3.42893 (+1.9e-03, 3.8e-05), kappa 2: 3.42701 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -1.5054. Correlator noise floor: 0.0118.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0165 | 1.000e+00 | 1.0000 | -2.5000 | 0.4580 | - | - |
| L4-b4-kappa1-central-s0 | -1.92e-01 | -3.02e-01 | 0.0128 | 4.924e-03 | 0.9203 | -1.5290 | 0.6526 | 803 | 10000 |
| L4-b4-kappa1-central-s1 | -1.92e-01 | -3.02e-01 | 0.0125 | 7.102e-03 | 0.9256 | -1.5245 | 0.6550 | 735 | 10000 |
| L4-b4-kappa1-relay10-s0 | -1.92e-01 | -3.01e-01 | 0.0127 | 1.160e-02 | 0.9327 | -1.5114 | 0.6510 | 462 | 9 |
| L4-b4-kappa1-relay10-s1 | -1.92e-01 | -3.01e-01 | 0.0127 | 9.845e-03 | 0.9303 | -1.5168 | 0.6530 | 885 | 17 |
| L4-b4-kappa2-central-s0 | -1.92e-01 | -3.04e-01 | 0.0124 | 1.695e-04 | 0.8731 | -1.5071 | 0.7486 | 946 | 10000 |
| L4-b4-kappa2-central-s1 | -1.92e-01 | -3.04e-01 | 0.0123 | 1.443e-04 | 0.8709 | -1.5073 | 0.7487 | 947 | 10000 |
| L4-b4-kappa2-relay10-s0 | -1.92e-01 | -3.04e-01 | 0.0123 | 1.884e-04 | 0.8746 | -1.5055 | 0.7497 | 1799 | 29 |
| L4-b4-kappa2-relay10-s1 | -1.92e-01 | -3.04e-01 | 0.0123 | 1.718e-04 | 0.8733 | -1.5065 | 0.7494 | 2115 | 35 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.7551
- L4-b4-kappa1-central: seed 0 vs 1: 0.7741
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.8154
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9847
- L4-b4-kappa2-central: seed 0 vs 1: 0.9836
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9844

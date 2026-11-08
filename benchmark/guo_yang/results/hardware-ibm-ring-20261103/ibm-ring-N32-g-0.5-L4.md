REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 32, g = -0.5: RING-AWARE swarm fits (closed ring, all 32 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 3.41669 (+1.4e-03, 5.1e-05), kappa 2: 3.41528 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -1.7460. Correlator noise floor: 0.0115.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0167 | 1.000e+00 | 1.0000 | -2.5000 | 0.5178 | - | - |
| L4-b4-kappa1-central-s0 | -1.40e-01 | -2.22e-01 | 0.0126 | 2.447e-01 | 0.9570 | -1.7458 | 0.6896 | 314 | 9862 |
| L4-b4-kappa1-central-s1 | -1.40e-01 | -2.22e-01 | 0.0126 | 2.419e-01 | 0.9566 | -1.7492 | 0.6880 | 168 | 7110 |
| L4-b4-kappa1-relay10-s0 | -1.40e-01 | -2.21e-01 | 0.0127 | 2.740e-01 | 0.9604 | -1.7509 | 0.6864 | 267 | 15 |
| L4-b4-kappa1-relay10-s1 | -1.40e-01 | -2.21e-01 | 0.0127 | 2.673e-01 | 0.9596 | -1.7603 | 0.6867 | 541 | 28 |
| L4-b4-kappa2-central-s0 | -1.40e-01 | -2.23e-01 | 0.0122 | 4.653e-02 | 0.9086 | -1.7317 | 0.7633 | 382 | 10000 |
| L4-b4-kappa2-central-s1 | -1.40e-01 | -2.23e-01 | 0.0122 | 4.363e-02 | 0.9068 | -1.7327 | 0.7628 | 382 | 10000 |
| L4-b4-kappa2-relay10-s0 | -1.40e-01 | -2.23e-01 | 0.0122 | 4.725e-02 | 0.9090 | -1.7314 | 0.7635 | 1148 | 40 |
| L4-b4-kappa2-relay10-s1 | -1.40e-01 | -2.23e-01 | 0.0122 | 4.913e-02 | 0.9101 | -1.7304 | 0.7622 | 979 | 33 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.8245
- L4-b4-kappa1-central: seed 0 vs 1: 0.8538
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.8095
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9862
- L4-b4-kappa2-central: seed 0 vs 1: 0.9857
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9859

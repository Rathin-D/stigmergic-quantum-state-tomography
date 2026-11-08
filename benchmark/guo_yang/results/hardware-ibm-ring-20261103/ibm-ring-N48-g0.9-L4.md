REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 48, g = 0.9: RING-AWARE swarm fits (closed ring, all 48 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 2.92878 (+2.9e-03, 4.9e-05), kappa 2: 2.92592 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -2.6599. Correlator noise floor: 0.0110.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0209 | 1.000e+00 | 1.0000 | -3.6200 | 0.4661 | - | - |
| L4-b4-kappa1-central-s0 | -7.63e-01 | -9.84e-01 | 0.0172 | 1.539e-01 | 0.9618 | -2.6594 | 0.7242 | 582 | 10000 |
| L4-b4-kappa1-central-s1 | -7.63e-01 | -9.84e-01 | 0.0171 | 1.616e-01 | 0.9627 | -2.6594 | 0.7239 | 409 | 10000 |
| L4-b4-kappa1-relay10-s0 | -7.62e-01 | -9.84e-01 | 0.0173 | 1.581e-01 | 0.9623 | -2.6593 | 0.7201 | 247 | 9 |
| L4-b4-kappa1-relay10-s1 | -7.63e-01 | -9.84e-01 | 0.0173 | 1.603e-01 | 0.9626 | -2.6650 | 0.7223 | 246 | 9 |
| L4-b4-kappa2-central-s0 | -7.63e-01 | -9.87e-01 | 0.0118 | 2.110e-02 | 0.9228 | -2.6578 | 0.7781 | 678 | 10000 |
| L4-b4-kappa2-central-s1 | -7.63e-01 | -9.87e-01 | 0.0117 | 2.092e-02 | 0.9226 | -2.6578 | 0.7781 | 680 | 10000 |
| L4-b4-kappa2-relay10-s0 | -7.63e-01 | -9.87e-01 | 0.0118 | 2.180e-02 | 0.9234 | -2.6579 | 0.7784 | 1217 | 27 |
| L4-b4-kappa2-relay10-s1 | -7.63e-01 | -9.87e-01 | 0.0117 | 2.172e-02 | 0.9233 | -2.6576 | 0.7781 | 1433 | 40 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.8593
- L4-b4-kappa1-central: seed 0 vs 1: 0.8728
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.8708
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9905
- L4-b4-kappa2-central: seed 0 vs 1: 0.9910
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9901

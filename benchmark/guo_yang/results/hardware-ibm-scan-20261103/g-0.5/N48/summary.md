REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 48, g = -0.5, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.267 vs 0.278, 3-site 0.181 vs 0.253.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.42636 (+6.5e-04, 2.7e-05), kappa 2: 3.42570 (+0.0e+00, 0.0e+00), kappa 4: 3.42574 (+4.1e-05, 1.2e-05). Chosen kappa: 2.
Device energy density (final quarter): -1.5532.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.70075 | 0.0165 | 1.000e+00 | 1.0000 | 1.0000 | 0.278 | 0.253 | -2.5000 | - | - | - |
| L4-b8-kappa1-central-s0 | -1.76e-01 | -2.80e-01 | 3.42635 | 0.0135 | 1.251e-02 | 0.9128 | 1.0000 | 0.268 | 0.181 | -1.5521 | 598 | 20000 | - |
| L4-b8-kappa1-central-s1 | -1.76e-01 | -2.80e-01 | 3.42636 | 0.0135 | 8.828e-03 | 0.9062 | 1.0000 | 0.267 | 0.181 | -1.5516 | 530 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -1.76e-01 | -2.80e-01 | 3.42671 | 0.0138 | 1.780e-02 | 0.9195 | 1.0000 | 0.268 | 0.182 | -1.5519 | 64 | - | 4 |
| L4-b8-kappa1-relay12-s1 | -1.76e-01 | -2.80e-01 | 3.42657 | 0.0137 | 1.062e-02 | 0.9097 | 1.0000 | 0.268 | 0.181 | -1.5505 | 126 | - | 8 |
| L4-b8-kappa2-central-s0 | -1.76e-01 | -2.81e-01 | 3.42572 | 0.0125 | 1.686e-03 | 0.8754 | 0.8245 | 0.267 | 0.181 | -1.5505 | 438 | 13076 | - |
| L4-b8-kappa2-central-s1 | -1.76e-01 | -2.81e-01 | 3.42569 | 0.0126 | 1.651e-03 | 0.8751 | 0.8231 | 0.267 | 0.181 | -1.5505 | 607 | 15802 | - |
| L4-b8-kappa2-relay12-s0 | -1.77e-01 | -2.81e-01 | 3.42564 | 0.0125 | 1.739e-03 | 0.8760 | 0.8244 | 0.267 | 0.181 | -1.5491 | 183 | - | 9 |
| L4-b8-kappa2-relay12-s1 | -1.77e-01 | -2.81e-01 | 3.42566 | 0.0125 | 1.580e-03 | 0.8743 | 0.8213 | 0.267 | 0.181 | -1.5483 | 206 | - | 11 |
| L4-b8-kappa4-central-s0 | -1.76e-01 | -2.81e-01 | 3.42575 | 0.0126 | 1.453e-03 | 0.8727 | 0.8177 | 0.267 | 0.181 | -1.5509 | 648 | 13815 | - |
| L4-b8-kappa4-central-s1 | -1.76e-01 | -2.81e-01 | 3.42574 | 0.0126 | 1.431e-03 | 0.8725 | 0.8180 | 0.267 | 0.181 | -1.5506 | 895 | 17887 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0105
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0643
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.5163
- L4-b8-kappa2-central: seed 0 vs 1: 0.5406
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.5423
- L4-b8-kappa4-central: seed 0 vs 1: 0.6097

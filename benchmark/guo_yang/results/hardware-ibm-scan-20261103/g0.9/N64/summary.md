REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 64, g = 0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.617 vs 0.997, 3-site 0.512 vs 0.997.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 2.95810 (+5.7e-04, 2.6e-05), kappa 2: 2.95754 (+1.3e-05, 1.1e-05), kappa 4: 2.95753 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter): -2.5789.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 4.04947 | 0.0203 | 1.000e+00 | 1.0000 | 1.0000 | 0.997 | 0.997 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -8.43e-01 | -1.09e+00 | 2.95805 | 0.0155 | 5.270e-02 | 0.9551 | 1.0000 | 0.617 | 0.513 | -2.5790 | 430 | 20000 | - |
| L4-b8-kappa1-central-s1 | -8.43e-01 | -1.09e+00 | 2.95815 | 0.0155 | 5.063e-02 | 0.9545 | 1.0000 | 0.617 | 0.513 | -2.5790 | 428 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -8.43e-01 | -1.09e+00 | 2.95883 | 0.0178 | 5.963e-02 | 0.9569 | 1.0000 | 0.615 | 0.510 | -2.5710 | 74 | - | 7 |
| L4-b8-kappa1-relay12-s1 | -8.43e-01 | -1.09e+00 | 2.95850 | 0.0172 | 6.081e-02 | 0.9572 | 1.0000 | 0.618 | 0.514 | -2.5817 | 125 | - | 12 |
| L4-b8-kappa2-central-s0 | -8.43e-01 | -1.09e+00 | 2.95752 | 0.0124 | 2.329e-03 | 0.9096 | 0.8557 | 0.617 | 0.513 | -2.5789 | 388 | 13730 | - |
| L4-b8-kappa2-central-s1 | -8.43e-01 | -1.09e+00 | 2.95757 | 0.0126 | 1.769e-03 | 0.9057 | 0.8539 | 0.617 | 0.513 | -2.5790 | 403 | 14396 | - |
| L4-b8-kappa2-relay12-s0 | -8.43e-01 | -1.09e+00 | 2.95736 | 0.0121 | 2.584e-03 | 0.9111 | 0.8554 | 0.617 | 0.513 | -2.5792 | 160 | - | 11 |
| L4-b8-kappa2-relay12-s1 | -8.43e-01 | -1.09e+00 | 2.95739 | 0.0122 | 2.591e-03 | 0.9111 | 0.8564 | 0.617 | 0.513 | -2.5795 | 152 | - | 11 |
| L4-b8-kappa4-central-s0 | -8.43e-01 | -1.09e+00 | 2.95753 | 0.0122 | 2.349e-03 | 0.9097 | 0.8528 | 0.617 | 0.513 | -2.5790 | 464 | 10917 | - |
| L4-b8-kappa4-central-s1 | -8.43e-01 | -1.09e+00 | 2.95753 | 0.0124 | 2.052e-03 | 0.9078 | 0.8507 | 0.617 | 0.513 | -2.5790 | 360 | 8318 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0112
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0129
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.5833
- L4-b8-kappa2-central: seed 0 vs 1: 0.5505
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.5953
- L4-b8-kappa4-central: seed 0 vs 1: 0.8101

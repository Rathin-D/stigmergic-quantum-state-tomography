REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 80, g = -0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.253 vs 0.251, 3-site 0.172 vs 0.250.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.43855 (+7.6e-04, 2.0e-05), kappa 2: 3.43781 (+2.4e-05, 1.0e-05), kappa 4: 3.43779 (+0.0e+00, 0.0e+00). Chosen kappa: 4.
Device energy density (final quarter): -1.9917.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.83410 | 0.0130 | 1.000e+00 | 1.0000 | 1.0000 | 0.251 | 0.250 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -2.40e-01 | -3.92e-01 | 3.43854 | 0.0131 | 7.205e-07 | 0.8380 | 1.0000 | 0.253 | 0.172 | -1.9714 | 525 | 20000 | - |
| L4-b8-kappa1-central-s1 | -2.40e-01 | -3.92e-01 | 3.43856 | 0.0131 | 2.752e-05 | 0.8770 | 1.0000 | 0.253 | 0.172 | -1.9711 | 523 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -2.40e-01 | -3.92e-01 | 3.43862 | 0.0132 | 9.742e-07 | 0.8411 | 1.0000 | 0.253 | 0.172 | -1.9688 | 239 | - | 19 |
| L4-b8-kappa1-relay12-s1 | -2.40e-01 | -3.92e-01 | 3.43877 | 0.0132 | 2.378e-05 | 0.8754 | 1.0000 | 0.253 | 0.172 | -1.9680 | 126 | - | 10 |
| L4-b8-kappa2-central-s0 | -2.40e-01 | -3.93e-01 | 3.43780 | 0.0125 | 5.602e-07 | 0.8353 | 0.8051 | 0.253 | 0.172 | -1.9703 | 267 | 7709 | - |
| L4-b8-kappa2-central-s1 | -2.40e-01 | -3.93e-01 | 3.43782 | 0.0125 | 6.168e-07 | 0.8363 | 0.8060 | 0.253 | 0.172 | -1.9704 | 247 | 7028 | - |
| L4-b8-kappa4-central-s0 | -2.40e-01 | -3.93e-01 | 3.43780 | 0.0124 | 5.111e-07 | 0.8344 | 0.7934 | 0.253 | 0.172 | -1.9705 | 398 | 7431 | - |
| L4-b8-kappa4-central-s1 | -2.40e-01 | -3.93e-01 | 3.43777 | 0.0125 | 5.880e-07 | 0.8358 | 0.7925 | 0.253 | 0.172 | -1.9704 | 434 | 8101 | - |
| L4-b8-kappa4-relay12-s0 | -2.40e-01 | -3.93e-01 | 3.43772 | 0.0124 | 4.879e-07 | 0.8339 | 0.7884 | 0.253 | 0.172 | -1.9687 | 311 | - | 11 |
| L4-b8-kappa4-relay12-s1 | -2.40e-01 | -3.93e-01 | 3.43770 | 0.0124 | 4.954e-07 | 0.8340 | 0.7876 | 0.253 | 0.172 | -1.9687 | 313 | - | 11 |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0000
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0001
- L4-b8-kappa2-central: seed 0 vs 1: 0.0775
- L4-b8-kappa4-central-s0 vs L4-b8-kappa4-relay12-s0: 0.2770
- L4-b8-kappa4-central: seed 0 vs 1: 0.2958
- L4-b8-kappa4-relay12: seed 0 vs 1: 0.3666

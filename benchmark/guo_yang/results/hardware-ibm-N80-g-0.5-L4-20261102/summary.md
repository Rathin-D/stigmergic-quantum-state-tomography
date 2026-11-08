REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 80, g = -0.5, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.267 vs 0.278, 3-site 0.177 vs 0.253.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.42797 (+7.0e-04, 2.0e-05), kappa 2: 3.42730 (+4.0e-05, 8.8e-06), kappa 4: 3.42726 (+0.0e+00, 0.0e+00). Chosen kappa: 4.
Device energy density (final quarter): -1.4183.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.75790 | 0.0175 | 1.000e+00 | 1.0000 | 1.0000 | 0.278 | 0.253 | -2.5000 | - | - | - |
| L4-b8-kappa1-central-s0 | -2.08e-01 | -3.31e-01 | 3.42799 | 0.0134 | 1.161e-07 | 0.8190 | 1.0000 | 0.268 | 0.178 | -1.4210 | 1348 | 20000 | - |
| L4-b8-kappa1-central-s1 | -2.08e-01 | -3.31e-01 | 3.42795 | 0.0132 | 1.401e-05 | 0.8696 | 1.0000 | 0.268 | 0.178 | -1.4211 | 1275 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -2.08e-01 | -3.31e-01 | 3.42812 | 0.0133 | 1.793e-05 | 0.8723 | 1.0000 | 0.268 | 0.178 | -1.4157 | 255 | - | 8 |
| L4-b8-kappa1-relay12-s1 | -2.08e-01 | -3.31e-01 | 3.42817 | 0.0134 | 1.579e-05 | 0.8709 | 1.0000 | 0.268 | 0.178 | -1.4187 | 198 | - | 6 |
| L4-b8-kappa2-central-s0 | -2.08e-01 | -3.32e-01 | 3.42731 | 0.0124 | 1.090e-06 | 0.8423 | 0.8101 | 0.268 | 0.178 | -1.4202 | 1276 | 12276 | - |
| L4-b8-kappa2-central-s1 | -2.08e-01 | -3.32e-01 | 3.42730 | 0.0124 | 8.945e-07 | 0.8402 | 0.8089 | 0.268 | 0.178 | -1.4201 | 1040 | 11009 | - |
| L4-b8-kappa4-central-s0 | -2.08e-01 | -3.32e-01 | 3.42728 | 0.0124 | 1.014e-06 | 0.8415 | 0.7990 | 0.268 | 0.178 | -1.4202 | 1723 | 10958 | - |
| L4-b8-kappa4-central-s1 | -2.08e-01 | -3.32e-01 | 3.42725 | 0.0124 | 7.674e-07 | 0.8386 | 0.7959 | 0.268 | 0.178 | -1.4203 | 1371 | 8679 | - |
| L4-b8-kappa4-relay12-s0 | -2.08e-01 | -3.32e-01 | 3.42718 | 0.0123 | 7.369e-07 | 0.8382 | 0.7918 | 0.268 | 0.178 | -1.4184 | 599 | - | 9 |
| L4-b8-kappa4-relay12-s1 | -2.08e-01 | -3.32e-01 | 3.42719 | 0.0123 | 8.064e-07 | 0.8391 | 0.7931 | 0.268 | 0.178 | -1.4189 | 531 | - | 9 |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0000
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0001
- L4-b8-kappa2-central: seed 0 vs 1: 0.0950
- L4-b8-kappa4-central-s0 vs L4-b8-kappa4-relay12-s0: 0.2184
- L4-b8-kappa4-central: seed 0 vs 1: 0.2491
- L4-b8-kappa4-relay12: seed 0 vs 1: 0.4024

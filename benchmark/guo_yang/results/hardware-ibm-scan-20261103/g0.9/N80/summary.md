REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 80, g = 0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.610 vs 0.997, 3-site 0.506 vs 0.997.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 2.96828 (+5.3e-04, 2.1e-05), kappa 2: 2.96776 (+0.0e+00, 0.0e+00), kappa 4: 2.96778 (+2.6e-05, 9.5e-06). Chosen kappa: 2.
Device energy density (final quarter): -2.4567.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 4.22725 | 0.0199 | 1.000e+00 | 1.0000 | 1.0000 | 0.997 | 0.997 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -9.73e-01 | -1.26e+00 | 2.96831 | 0.0141 | 7.008e-04 | 0.9132 | 1.0000 | 0.609 | 0.506 | -2.4525 | 548 | 20000 | - |
| L4-b8-kappa1-central-s1 | -9.73e-01 | -1.26e+00 | 2.96826 | 0.0139 | 1.494e-03 | 0.9219 | 1.0000 | 0.609 | 0.506 | -2.4526 | 526 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -9.72e-01 | -1.26e+00 | 2.96854 | 0.0146 | 1.105e-03 | 0.9184 | 1.0000 | 0.608 | 0.505 | -2.4497 | 192 | - | 15 |
| L4-b8-kappa1-relay12-s1 | -9.72e-01 | -1.26e+00 | 2.96866 | 0.0151 | 1.272e-03 | 0.9200 | 1.0000 | 0.608 | 0.504 | -2.4456 | 165 | - | 13 |
| L4-b8-kappa2-central-s0 | -9.73e-01 | -1.26e+00 | 2.96774 | 0.0119 | 6.671e-05 | 0.8868 | 0.8498 | 0.610 | 0.506 | -2.4528 | 481 | 13657 | - |
| L4-b8-kappa2-central-s1 | -9.73e-01 | -1.26e+00 | 2.96778 | 0.0120 | 6.442e-05 | 0.8864 | 0.8516 | 0.610 | 0.506 | -2.4528 | 346 | 9952 | - |
| L4-b8-kappa2-relay12-s0 | -9.73e-01 | -1.26e+00 | 2.96760 | 0.0118 | 6.940e-05 | 0.8872 | 0.8482 | 0.610 | 0.506 | -2.4534 | 148 | - | 9 |
| L4-b8-kappa2-relay12-s1 | -9.73e-01 | -1.26e+00 | 2.96766 | 0.0118 | 6.889e-05 | 0.8871 | 0.8490 | 0.610 | 0.506 | -2.4535 | 339 | - | 18 |
| L4-b8-kappa4-central-s0 | -9.73e-01 | -1.26e+00 | 2.96779 | 0.0120 | 6.062e-05 | 0.8857 | 0.8448 | 0.610 | 0.506 | -2.4528 | 547 | 10313 | - |
| L4-b8-kappa4-central-s1 | -9.73e-01 | -1.26e+00 | 2.96777 | 0.0120 | 6.224e-05 | 0.8860 | 0.8460 | 0.610 | 0.506 | -2.4528 | 551 | 10220 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0004
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0018
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.3555
- L4-b8-kappa2-central: seed 0 vs 1: 0.3311
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.3866
- L4-b8-kappa4-central: seed 0 vs 1: 0.6726

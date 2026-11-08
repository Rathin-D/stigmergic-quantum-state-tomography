REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 32, g = 0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.706 vs 0.997, 3-site 0.622 vs 0.997.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 2.83507 (+8.4e-04, 3.8e-05), kappa 2: 2.83424 (+7.1e-06, 1.5e-05), kappa 4: 2.83423 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter): -2.8844.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.56323 | 0.0207 | 1.000e+00 | 1.0000 | 1.0000 | 0.997 | 0.997 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -5.56e-01 | -7.22e-01 | 2.83507 | 0.0167 | 3.944e-01 | 0.9713 | 1.0000 | 0.705 | 0.622 | -2.8768 | 218 | 20000 | - |
| L4-b8-kappa1-central-s1 | -5.56e-01 | -7.22e-01 | 2.83506 | 0.0161 | 3.913e-01 | 0.9711 | 1.0000 | 0.705 | 0.622 | -2.8768 | 213 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -5.56e-01 | -7.22e-01 | 2.83555 | 0.0176 | 3.708e-01 | 0.9695 | 1.0000 | 0.704 | 0.620 | -2.8715 | 86 | - | 19 |
| L4-b8-kappa1-relay12-s1 | -5.56e-01 | -7.22e-01 | 2.83531 | 0.0174 | 3.822e-01 | 0.9704 | 1.0000 | 0.705 | 0.621 | -2.8751 | 103 | - | 23 |
| L4-b8-kappa2-central-s0 | -5.56e-01 | -7.23e-01 | 2.83426 | 0.0118 | 1.459e-01 | 0.9416 | 0.9031 | 0.705 | 0.622 | -2.8767 | 297 | 20000 | - |
| L4-b8-kappa2-central-s1 | -5.56e-01 | -7.23e-01 | 2.83422 | 0.0117 | 1.426e-01 | 0.9409 | 0.9009 | 0.705 | 0.622 | -2.8767 | 296 | 20000 | - |
| L4-b8-kappa2-relay12-s0 | -5.56e-01 | -7.23e-01 | 2.83422 | 0.0124 | 1.616e-01 | 0.9446 | 0.9093 | 0.705 | 0.622 | -2.8768 | 100 | - | 17 |
| L4-b8-kappa2-relay12-s1 | -5.56e-01 | -7.23e-01 | 2.83422 | 0.0122 | 1.608e-01 | 0.9445 | 0.9095 | 0.705 | 0.622 | -2.8765 | 61 | - | 11 |
| L4-b8-kappa4-central-s0 | -5.56e-01 | -7.23e-01 | 2.83422 | 0.0116 | 1.421e-01 | 0.9408 | 0.8994 | 0.705 | 0.622 | -2.8767 | 414 | 20000 | - |
| L4-b8-kappa4-central-s1 | -5.56e-01 | -7.23e-01 | 2.83424 | 0.0117 | 1.431e-01 | 0.9411 | 0.8999 | 0.705 | 0.622 | -2.8767 | 415 | 20000 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.2492
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.2858
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.8641
- L4-b8-kappa2-central: seed 0 vs 1: 0.9263
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.8732
- L4-b8-kappa4-central: seed 0 vs 1: 0.9785

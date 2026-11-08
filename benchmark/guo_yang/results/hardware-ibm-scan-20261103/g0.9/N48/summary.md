REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 48, g = 0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.639 vs 0.997, 3-site 0.541 vs 0.997.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 2.92802 (+5.5e-04, 2.9e-05), kappa 2: 2.92746 (+0.0e+00, 0.0e+00), kappa 4: 2.92751 (+4.1e-05, 1.2e-05). Chosen kappa: 2.
Device energy density (final quarter): -2.6650.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.92164 | 0.0209 | 1.000e+00 | 1.0000 | 1.0000 | 0.997 | 0.997 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -7.65e-01 | -9.91e-01 | 2.92802 | 0.0162 | 1.441e-01 | 0.9604 | 1.0000 | 0.639 | 0.541 | -2.6604 | 320 | 20000 | - |
| L4-b8-kappa1-central-s1 | -7.65e-01 | -9.91e-01 | 2.92802 | 0.0164 | 1.420e-01 | 0.9601 | 1.0000 | 0.639 | 0.541 | -2.6604 | 320 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -7.65e-01 | -9.91e-01 | 2.92835 | 0.0173 | 1.506e-01 | 0.9613 | 1.0000 | 0.638 | 0.539 | -2.6564 | 54 | - | 7 |
| L4-b8-kappa1-relay12-s1 | -7.65e-01 | -9.91e-01 | 2.92839 | 0.0174 | 1.418e-01 | 0.9601 | 1.0000 | 0.637 | 0.539 | -2.6546 | 62 | - | 8 |
| L4-b8-kappa2-central-s0 | -7.65e-01 | -9.92e-01 | 2.92747 | 0.0123 | 1.898e-02 | 0.9207 | 0.8726 | 0.639 | 0.541 | -2.6602 | 354 | 16224 | - |
| L4-b8-kappa2-central-s1 | -7.65e-01 | -9.92e-01 | 2.92746 | 0.0123 | 1.968e-02 | 0.9214 | 0.8738 | 0.639 | 0.541 | -2.6603 | 382 | 17746 | - |
| L4-b8-kappa2-relay12-s0 | -7.65e-01 | -9.92e-01 | 2.92731 | 0.0122 | 2.056e-02 | 0.9223 | 0.8741 | 0.639 | 0.541 | -2.6607 | 127 | - | 13 |
| L4-b8-kappa2-relay12-s1 | -7.65e-01 | -9.92e-01 | 2.92733 | 0.0122 | 1.940e-02 | 0.9211 | 0.8726 | 0.639 | 0.541 | -2.6610 | 130 | - | 13 |
| L4-b8-kappa4-central-s0 | -7.65e-01 | -9.92e-01 | 2.92750 | 0.0124 | 1.920e-02 | 0.9210 | 0.8711 | 0.639 | 0.541 | -2.6603 | 449 | 14870 | - |
| L4-b8-kappa4-central-s1 | -7.65e-01 | -9.92e-01 | 2.92751 | 0.0124 | 1.941e-02 | 0.9212 | 0.8715 | 0.639 | 0.541 | -2.6603 | 404 | 13320 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0640
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0590
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.7568
- L4-b8-kappa2-central: seed 0 vs 1: 0.7818
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.7532
- L4-b8-kappa4-central: seed 0 vs 1: 0.9242

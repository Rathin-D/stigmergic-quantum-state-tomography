REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 16, g = -0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.252 vs 0.251, 3-site 0.187 vs 0.250.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.43278 (+1.7e-03, 6.6e-05), kappa 2: 3.43117 (+5.9e-05, 2.5e-05), kappa 4: 3.43111 (+0.0e+00, 0.0e+00). Chosen kappa: 4.
Device energy density (final quarter): -2.4345.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.71389 | 0.0141 | 1.000e+00 | 1.0000 | 1.0000 | 0.251 | 0.250 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -1.63e-01 | -2.73e-01 | 3.43269 | 0.0169 | 2.839e-03 | 0.6931 | 1.0000 | 0.252 | 0.188 | -2.4051 | 94 | 20000 | - |
| L4-b8-kappa1-central-s1 | -1.63e-01 | -2.73e-01 | 3.43286 | 0.0166 | 2.754e-01 | 0.9226 | 1.0000 | 0.252 | 0.188 | -2.4069 | 91 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -1.63e-01 | -2.73e-01 | 3.43300 | 0.0178 | 5.847e-02 | 0.8374 | 1.0000 | 0.252 | 0.189 | -2.4098 | 14 | - | 6 |
| L4-b8-kappa1-relay12-s1 | -1.63e-01 | -2.72e-01 | 3.43359 | 0.0183 | 8.075e-02 | 0.8545 | 1.0000 | 0.253 | 0.189 | -2.4094 | 10 | - | 4 |
| L4-b8-kappa2-central-s0 | -1.63e-01 | -2.75e-01 | 3.43118 | 0.0139 | 7.502e-02 | 0.8505 | 0.8116 | 0.252 | 0.187 | -2.3973 | 124 | 20000 | - |
| L4-b8-kappa2-central-s1 | -1.63e-01 | -2.75e-01 | 3.43116 | 0.0140 | 7.505e-02 | 0.8506 | 0.8160 | 0.252 | 0.187 | -2.3974 | 118 | 20000 | - |
| L4-b8-kappa4-central-s0 | -1.63e-01 | -2.75e-01 | 3.43111 | 0.0140 | 7.283e-02 | 0.8490 | 0.8082 | 0.252 | 0.187 | -2.3979 | 147 | 13656 | - |
| L4-b8-kappa4-central-s1 | -1.63e-01 | -2.75e-01 | 3.43112 | 0.0141 | 7.239e-02 | 0.8487 | 0.8079 | 0.252 | 0.187 | -2.3974 | 218 | 20000 | - |
| L4-b8-kappa4-relay12-s0 | -1.63e-01 | -2.75e-01 | 3.43099 | 0.0137 | 7.092e-02 | 0.8476 | 0.8028 | 0.252 | 0.187 | -2.3988 | 28 | - | 7 |
| L4-b8-kappa4-relay12-s1 | -1.63e-01 | -2.75e-01 | 3.43111 | 0.0140 | 7.186e-02 | 0.8483 | 0.8088 | 0.252 | 0.187 | -2.3957 | 35 | - | 9 |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0350
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.3750
- L4-b8-kappa2-central: seed 0 vs 1: 0.8271
- L4-b8-kappa4-central-s0 vs L4-b8-kappa4-relay12-s0: 0.8858
- L4-b8-kappa4-central: seed 0 vs 1: 0.8865
- L4-b8-kappa4-relay12: seed 0 vs 1: 0.9069

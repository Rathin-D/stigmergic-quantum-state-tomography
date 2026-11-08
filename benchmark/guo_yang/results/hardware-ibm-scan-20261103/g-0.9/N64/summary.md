REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 64, g = -0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.252 vs 0.251, 3-site 0.173 vs 0.250.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.43890 (+7.5e-04, 2.3e-05), kappa 2: 3.43817 (+1.3e-05, 1.1e-05), kappa 4: 3.43815 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter): -2.1011.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.80470 | 0.0128 | 1.000e+00 | 1.0000 | 1.0000 | 0.251 | 0.250 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -2.20e-01 | -3.61e-01 | 3.43887 | 0.0132 | 1.393e-03 | 0.9023 | 1.0000 | 0.252 | 0.173 | -2.0959 | 423 | 20000 | - |
| L4-b8-kappa1-central-s1 | -2.20e-01 | -3.61e-01 | 3.43893 | 0.0132 | 2.617e-03 | 0.9113 | 1.0000 | 0.252 | 0.173 | -2.0974 | 427 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -2.20e-01 | -3.61e-01 | 3.43901 | 0.0133 | 3.213e-03 | 0.9142 | 1.0000 | 0.252 | 0.173 | -2.0904 | 135 | - | 13 |
| L4-b8-kappa1-relay12-s1 | -2.20e-01 | -3.61e-01 | 3.43884 | 0.0133 | 3.512e-03 | 0.9155 | 1.0000 | 0.252 | 0.173 | -2.0966 | 206 | - | 20 |
| L4-b8-kappa2-central-s0 | -2.20e-01 | -3.62e-01 | 3.43818 | 0.0125 | 1.239e-04 | 0.8689 | 0.8121 | 0.252 | 0.173 | -2.0953 | 293 | 10399 | - |
| L4-b8-kappa2-central-s1 | -2.20e-01 | -3.62e-01 | 3.43816 | 0.0125 | 1.153e-04 | 0.8679 | 0.8108 | 0.252 | 0.173 | -2.0952 | 219 | 7842 | - |
| L4-b8-kappa2-relay12-s0 | -2.20e-01 | -3.62e-01 | 3.43813 | 0.0125 | 1.256e-04 | 0.8691 | 0.8133 | 0.252 | 0.173 | -2.0941 | 155 | - | 11 |
| L4-b8-kappa2-relay12-s1 | -2.20e-01 | -3.62e-01 | 3.43813 | 0.0125 | 1.310e-04 | 0.8696 | 0.8151 | 0.252 | 0.173 | -2.0946 | 148 | - | 11 |
| L4-b8-kappa4-central-s0 | -2.20e-01 | -3.62e-01 | 3.43818 | 0.0125 | 9.477e-05 | 0.8652 | 0.8040 | 0.252 | 0.173 | -2.0957 | 459 | 10469 | - |
| L4-b8-kappa4-central-s1 | -2.20e-01 | -3.62e-01 | 3.43813 | 0.0124 | 9.398e-05 | 0.8651 | 0.8021 | 0.252 | 0.173 | -2.0958 | 360 | 8232 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0014
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0030
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.2648
- L4-b8-kappa2-central: seed 0 vs 1: 0.2900
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.2531
- L4-b8-kappa4-central: seed 0 vs 1: 0.4862

REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 32, g = -0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.253 vs 0.251, 3-site 0.188 vs 0.250.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.42837 (+8.6e-04, 3.6e-05), kappa 2: 3.42751 (+0.0e+00, 0.0e+00), kappa 4: 3.42754 (+3.2e-05, 1.6e-05). Chosen kappa: 2.
Device energy density (final quarter): -2.4625.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.69626 | 0.0137 | 1.000e+00 | 1.0000 | 1.0000 | 0.251 | 0.250 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -1.61e-01 | -2.66e-01 | 3.42836 | 0.0139 | 3.787e-02 | 0.9028 | 1.0000 | 0.253 | 0.188 | -2.4420 | 213 | 20000 | - |
| L4-b8-kappa1-central-s1 | -1.61e-01 | -2.66e-01 | 3.42838 | 0.0139 | 3.393e-02 | 0.8997 | 1.0000 | 0.253 | 0.188 | -2.4425 | 216 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -1.61e-01 | -2.65e-01 | 3.42848 | 0.0143 | 4.013e-02 | 0.9044 | 1.0000 | 0.253 | 0.188 | -2.4343 | 71 | - | 16 |
| L4-b8-kappa1-relay12-s1 | -1.61e-01 | -2.65e-01 | 3.42850 | 0.0148 | 3.533e-02 | 0.9008 | 1.0000 | 0.253 | 0.188 | -2.4381 | 54 | - | 12 |
| L4-b8-kappa2-central-s0 | -1.61e-01 | -2.66e-01 | 3.42754 | 0.0127 | 2.052e-02 | 0.8856 | 0.8451 | 0.253 | 0.188 | -2.4389 | 290 | 20000 | - |
| L4-b8-kappa2-central-s1 | -1.61e-01 | -2.66e-01 | 3.42748 | 0.0127 | 1.979e-02 | 0.8846 | 0.8416 | 0.253 | 0.188 | -2.4389 | 161 | 11466 | - |
| L4-b8-kappa2-relay12-s0 | -1.61e-01 | -2.66e-01 | 3.42746 | 0.0127 | 1.974e-02 | 0.8846 | 0.8404 | 0.253 | 0.188 | -2.4366 | 61 | - | 11 |
| L4-b8-kappa2-relay12-s1 | -1.61e-01 | -2.67e-01 | 3.42744 | 0.0127 | 1.865e-02 | 0.8830 | 0.8377 | 0.253 | 0.188 | -2.4370 | 58 | - | 11 |
| L4-b8-kappa4-central-s0 | -1.61e-01 | -2.66e-01 | 3.42755 | 0.0127 | 1.799e-02 | 0.8820 | 0.8380 | 0.253 | 0.188 | -2.4394 | 397 | 20000 | - |
| L4-b8-kappa4-central-s1 | -1.61e-01 | -2.66e-01 | 3.42754 | 0.0127 | 1.837e-02 | 0.8826 | 0.8376 | 0.253 | 0.188 | -2.4390 | 255 | 13126 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0327
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.1405
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.7140
- L4-b8-kappa2-central: seed 0 vs 1: 0.7205
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.7571
- L4-b8-kappa4-central: seed 0 vs 1: 0.8033

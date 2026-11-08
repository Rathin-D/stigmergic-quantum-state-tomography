REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 64, g = -0.5, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.267 vs 0.278, 3-site 0.178 vs 0.253.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.42839 (+7.3e-04, 2.3e-05), kappa 2: 3.42769 (+3.1e-05, 1.1e-05), kappa 4: 3.42766 (+0.0e+00, 0.0e+00). Chosen kappa: 4.
Device energy density (final quarter): -1.5044.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.72743 | 0.0165 | 1.000e+00 | 1.0000 | 1.0000 | 0.278 | 0.253 | -2.5000 | - | - | - |
| L4-b8-kappa1-central-s0 | -1.91e-01 | -3.03e-01 | 3.42839 | 0.0134 | 1.157e-03 | 0.8997 | 1.0000 | 0.267 | 0.179 | -1.5057 | 610 | 20000 | - |
| L4-b8-kappa1-central-s1 | -1.91e-01 | -3.03e-01 | 3.42839 | 0.0135 | 9.052e-05 | 0.8646 | 1.0000 | 0.267 | 0.179 | -1.5056 | 543 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -1.91e-01 | -3.03e-01 | 3.42838 | 0.0135 | 2.911e-03 | 0.9128 | 1.0000 | 0.267 | 0.179 | -1.5053 | 323 | - | 19 |
| L4-b8-kappa1-relay12-s1 | -1.91e-01 | -3.02e-01 | 3.42840 | 0.0134 | 3.230e-03 | 0.9143 | 1.0000 | 0.267 | 0.179 | -1.5036 | 317 | - | 19 |
| L4-b8-kappa2-central-s0 | -1.91e-01 | -3.03e-01 | 3.42770 | 0.0126 | 1.352e-04 | 0.8701 | 0.8171 | 0.267 | 0.179 | -1.5048 | 797 | 14212 | - |
| L4-b8-kappa2-central-s1 | -1.91e-01 | -3.03e-01 | 3.42768 | 0.0126 | 1.455e-04 | 0.8711 | 0.8178 | 0.267 | 0.179 | -1.5048 | 487 | 10825 | - |
| L4-b8-kappa4-central-s0 | -1.91e-01 | -3.03e-01 | 3.42766 | 0.0126 | 1.112e-04 | 0.8674 | 0.8076 | 0.267 | 0.179 | -1.5050 | 758 | 9300 | - |
| L4-b8-kappa4-central-s1 | -1.91e-01 | -3.03e-01 | 3.42766 | 0.0126 | 1.035e-04 | 0.8664 | 0.8070 | 0.267 | 0.179 | -1.5050 | 1032 | 13012 | - |
| L4-b8-kappa4-relay12-s0 | -1.91e-01 | -3.03e-01 | 3.42755 | 0.0126 | 1.028e-04 | 0.8663 | 0.8031 | 0.267 | 0.179 | -1.5028 | 309 | - | 9 |
| L4-b8-kappa4-relay12-s1 | -1.91e-01 | -3.03e-01 | 3.42758 | 0.0126 | 1.025e-04 | 0.8663 | 0.8041 | 0.267 | 0.179 | -1.5030 | 225 | - | 9 |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0012
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0110
- L4-b8-kappa2-central: seed 0 vs 1: 0.2970
- L4-b8-kappa4-central-s0 vs L4-b8-kappa4-relay12-s0: 0.4386
- L4-b8-kappa4-central: seed 0 vs 1: 0.4585
- L4-b8-kappa4-relay12: seed 0 vs 1: 0.6070

REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 16, g = 0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.692 vs 0.997, 3-site 0.604 vs 0.997.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 2.86793 (+1.9e-03, 8.0e-05), kappa 2: 2.86605 (+0.0e+00, 0.0e+00), kappa 4: 2.86608 (+2.5e-05, 2.2e-05). Chosen kappa: 2.
Device energy density (final quarter): -2.8231.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.67038 | 0.0254 | 1.000e+00 | 1.0000 | 1.0000 | 0.997 | 0.997 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -6.08e-01 | -7.99e-01 | 2.86800 | 0.0238 | 5.858e-01 | 0.9671 | 1.0000 | 0.693 | 0.605 | -2.8240 | 100 | 20000 | - |
| L4-b8-kappa1-central-s1 | -6.08e-01 | -7.99e-01 | 2.86786 | 0.0234 | 5.887e-01 | 0.9674 | 1.0000 | 0.693 | 0.605 | -2.8241 | 98 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -6.07e-01 | -7.99e-01 | 2.86817 | 0.0239 | 5.817e-01 | 0.9667 | 1.0000 | 0.693 | 0.605 | -2.8255 | 53 | - | 23 |
| L4-b8-kappa1-relay12-s1 | -6.07e-01 | -7.98e-01 | 2.86921 | 0.0258 | 5.794e-01 | 0.9665 | 1.0000 | 0.692 | 0.604 | -2.8252 | 24 | - | 10 |
| L4-b8-kappa2-central-s0 | -6.08e-01 | -8.01e-01 | 2.86609 | 0.0129 | 3.364e-01 | 0.9342 | 0.8887 | 0.693 | 0.605 | -2.8238 | 129 | 20000 | - |
| L4-b8-kappa2-central-s1 | -6.08e-01 | -8.01e-01 | 2.86602 | 0.0122 | 3.515e-01 | 0.9367 | 0.8909 | 0.693 | 0.605 | -2.8238 | 124 | 20000 | - |
| L4-b8-kappa2-relay12-s0 | -6.08e-01 | -8.01e-01 | 2.86603 | 0.0123 | 3.551e-01 | 0.9373 | 0.8938 | 0.693 | 0.605 | -2.8239 | 63 | - | 23 |
| L4-b8-kappa2-relay12-s1 | -6.08e-01 | -8.02e-01 | 2.86598 | 0.0124 | 3.675e-01 | 0.9393 | 0.8957 | 0.693 | 0.605 | -2.8238 | 49 | - | 18 |
| L4-b8-kappa4-central-s0 | -6.08e-01 | -8.01e-01 | 2.86609 | 0.0121 | 3.523e-01 | 0.9369 | 0.8904 | 0.693 | 0.605 | -2.8238 | 232 | 20000 | - |
| L4-b8-kappa4-central-s1 | -6.08e-01 | -8.01e-01 | 2.86606 | 0.0122 | 3.505e-01 | 0.9366 | 0.8904 | 0.693 | 0.605 | -2.8238 | 224 | 20000 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.4940
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.6482
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.9374
- L4-b8-kappa2-central: seed 0 vs 1: 0.9591
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.9403
- L4-b8-kappa4-central: seed 0 vs 1: 0.9805

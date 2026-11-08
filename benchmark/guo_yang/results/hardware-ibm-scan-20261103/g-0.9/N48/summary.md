REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 48, g = -0.9, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.252 vs 0.251, 3-site 0.175 vs 0.250.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.43735 (+6.8e-04, 2.9e-05), kappa 2: 3.43669 (+2.2e-05, 1.3e-05), kappa 4: 3.43667 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter): -2.1687.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.77757 | 0.0131 | 1.000e+00 | 1.0000 | 1.0000 | 0.251 | 0.250 | -3.6200 | - | - | - |
| L4-b8-kappa1-central-s0 | -2.09e-01 | -3.41e-01 | 3.43735 | 0.0131 | 1.232e-02 | 0.9125 | 1.0000 | 0.252 | 0.176 | -2.1630 | 323 | 20000 | - |
| L4-b8-kappa1-central-s1 | -2.09e-01 | -3.41e-01 | 3.43736 | 0.0131 | 3.162e-03 | 0.8870 | 1.0000 | 0.252 | 0.176 | -2.1638 | 318 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -2.09e-01 | -3.41e-01 | 3.43764 | 0.0133 | 5.684e-03 | 0.8979 | 1.0000 | 0.252 | 0.176 | -2.1676 | 46 | - | 6 |
| L4-b8-kappa1-relay12-s1 | -2.09e-01 | -3.41e-01 | 3.43785 | 0.0134 | 4.243e-03 | 0.8924 | 1.0000 | 0.253 | 0.176 | -2.1645 | 31 | - | 4 |
| L4-b8-kappa2-central-s0 | -2.09e-01 | -3.42e-01 | 3.43671 | 0.0124 | 1.545e-03 | 0.8738 | 0.8236 | 0.252 | 0.175 | -2.1617 | 313 | 15006 | - |
| L4-b8-kappa2-central-s1 | -2.09e-01 | -3.42e-01 | 3.43666 | 0.0124 | 1.493e-03 | 0.8732 | 0.8227 | 0.252 | 0.175 | -2.1615 | 243 | 11555 | - |
| L4-b8-kappa2-relay12-s0 | -2.09e-01 | -3.42e-01 | 3.43657 | 0.0124 | 1.489e-03 | 0.8732 | 0.8201 | 0.252 | 0.175 | -2.1581 | 83 | - | 9 |
| L4-b8-kappa2-relay12-s1 | -2.09e-01 | -3.42e-01 | 3.43658 | 0.0124 | 1.415e-03 | 0.8723 | 0.8192 | 0.252 | 0.175 | -2.1581 | 87 | - | 9 |
| L4-b8-kappa4-central-s0 | -2.09e-01 | -3.42e-01 | 3.43665 | 0.0123 | 1.384e-03 | 0.8719 | 0.8166 | 0.252 | 0.175 | -2.1615 | 345 | 11520 | - |
| L4-b8-kappa4-central-s1 | -2.09e-01 | -3.42e-01 | 3.43668 | 0.0123 | 1.359e-03 | 0.8715 | 0.8163 | 0.252 | 0.175 | -2.1615 | 332 | 11405 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0005
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.0798
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.4593
- L4-b8-kappa2-central: seed 0 vs 1: 0.4178
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.4993
- L4-b8-kappa4-central: seed 0 vs 1: 0.5864

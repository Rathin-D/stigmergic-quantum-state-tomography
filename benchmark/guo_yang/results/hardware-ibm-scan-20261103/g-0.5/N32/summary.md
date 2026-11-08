REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 32, g = -0.5, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.271 vs 0.278, 3-site 0.193 vs 0.253.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.41738 (+9.5e-04, 3.7e-05), kappa 2: 3.41643 (+5.7e-06, 1.4e-05), kappa 4: 3.41643 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter): -1.7427.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.64640 | 0.0167 | 1.000e+00 | 1.0000 | 1.0000 | 0.278 | 0.253 | -2.5000 | - | - | - |
| L4-b8-kappa1-central-s0 | -1.38e-01 | -2.21e-01 | 3.41733 | 0.0142 | 2.489e-03 | 0.8291 | 1.0000 | 0.271 | 0.193 | -1.7244 | 333 | 20000 | - |
| L4-b8-kappa1-central-s1 | -1.38e-01 | -2.21e-01 | 3.41743 | 0.0139 | 1.442e-02 | 0.8759 | 1.0000 | 0.271 | 0.193 | -1.7251 | 296 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -1.38e-01 | -2.21e-01 | 3.41750 | 0.0142 | 4.425e-02 | 0.9072 | 1.0000 | 0.271 | 0.193 | -1.7190 | 68 | - | 10 |
| L4-b8-kappa1-relay12-s1 | -1.38e-01 | -2.21e-01 | 3.41749 | 0.0140 | 3.202e-02 | 0.8980 | 1.0000 | 0.271 | 0.193 | -1.7198 | 54 | - | 8 |
| L4-b8-kappa2-central-s0 | -1.38e-01 | -2.22e-01 | 3.41647 | 0.0126 | 1.959e-02 | 0.8844 | 0.8447 | 0.271 | 0.193 | -1.7216 | 625 | 17340 | - |
| L4-b8-kappa2-central-s1 | -1.38e-01 | -2.22e-01 | 3.41640 | 0.0126 | 1.878e-02 | 0.8832 | 0.8424 | 0.271 | 0.193 | -1.7217 | 426 | 18418 | - |
| L4-b8-kappa2-relay12-s0 | -1.39e-01 | -2.22e-01 | 3.41638 | 0.0126 | 1.879e-02 | 0.8832 | 0.8405 | 0.271 | 0.193 | -1.7209 | 112 | - | 13 |
| L4-b8-kappa2-relay12-s1 | -1.38e-01 | -2.22e-01 | 3.41638 | 0.0126 | 1.853e-02 | 0.8828 | 0.8406 | 0.271 | 0.192 | -1.7203 | 102 | - | 13 |
| L4-b8-kappa4-central-s0 | -1.38e-01 | -2.22e-01 | 3.41642 | 0.0126 | 1.803e-02 | 0.8821 | 0.8400 | 0.271 | 0.193 | -1.7217 | 716 | 14899 | - |
| L4-b8-kappa4-central-s1 | -1.38e-01 | -2.22e-01 | 3.41643 | 0.0126 | 1.879e-02 | 0.8832 | 0.8409 | 0.271 | 0.193 | -1.7215 | 879 | 20000 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0781
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.1782
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.7697
- L4-b8-kappa2-central: seed 0 vs 1: 0.7514
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.7876
- L4-b8-kappa4-central: seed 0 vs 1: 0.8479

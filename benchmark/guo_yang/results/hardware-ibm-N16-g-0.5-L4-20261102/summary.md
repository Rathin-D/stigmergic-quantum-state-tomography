REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 16, g = -0.5, 4-site windows, bond 8; pure (kappa = 1) and mixed (kappa > 1) swarm fits. MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ideal state's (negative = describes the device better).

Device noise check (local purity, data vs ideal): 2-site 0.270 vs 0.278, 3-site 0.191 vs 0.253.
Selection (fixed before fitting): smallest kappa whose validation loss on 5-site windows is within 2 standard errors (paired over bases) of the best kappa's. Per shot (minus best, standard error): kappa 1: 3.42010 (+1.5e-03, 7.0e-05), kappa 2: 3.41858 (+2.3e-05, 2.4e-05), kappa 4: 3.41855 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter): -1.6869.

| model | held-out excess 4-site | 5-site | VALID 5-site | correlator RMS | <ideal|rho|ideal> | per qubit | purity per qubit | 2-site purity | 3-site purity | energy density | fit s | iterations | relay passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal ground state (exact) | +0.00e+00 | +0.00e+00 | 3.65178 | 0.0181 | 1.000e+00 | 1.0000 | 1.0000 | 0.278 | 0.253 | -2.5000 | - | - | - |
| L4-b8-kappa1-central-s0 | -1.50e-01 | -2.42e-01 | 3.42014 | 0.0172 | 2.776e-01 | 0.9230 | 1.0000 | 0.270 | 0.193 | -1.7115 | 240 | 20000 | - |
| L4-b8-kappa1-central-s1 | -1.50e-01 | -2.42e-01 | 3.42006 | 0.0192 | 2.986e-01 | 0.9272 | 1.0000 | 0.270 | 0.193 | -1.7120 | 242 | 20000 | - |
| L4-b8-kappa1-relay12-s0 | -1.50e-01 | -2.42e-01 | 3.42050 | 0.0183 | 2.090e-01 | 0.9068 | 1.0000 | 0.271 | 0.195 | -1.7159 | 38 | - | 6 |
| L4-b8-kappa1-relay12-s1 | -1.50e-01 | -2.42e-01 | 3.42034 | 0.0187 | 1.390e-01 | 0.8840 | 1.0000 | 0.271 | 0.195 | -1.7161 | 37 | - | 6 |
| L4-b8-kappa2-central-s0 | -1.50e-01 | -2.44e-01 | 3.41857 | 0.0161 | 7.354e-02 | 0.8495 | 0.8129 | 0.270 | 0.192 | -1.7067 | 324 | 20000 | - |
| L4-b8-kappa2-central-s1 | -1.50e-01 | -2.44e-01 | 3.41859 | 0.0162 | 7.340e-02 | 0.8494 | 0.8137 | 0.270 | 0.192 | -1.7067 | 332 | 20000 | - |
| L4-b8-kappa2-relay12-s0 | -1.50e-01 | -2.44e-01 | 3.41847 | 0.0159 | 7.046e-02 | 0.8472 | 0.8053 | 0.270 | 0.192 | -1.7075 | 71 | - | 9 |
| L4-b8-kappa2-relay12-s1 | -1.50e-01 | -2.44e-01 | 3.41852 | 0.0161 | 7.294e-02 | 0.8491 | 0.8143 | 0.270 | 0.192 | -1.7075 | 81 | - | 11 |
| L4-b8-kappa4-central-s0 | -1.50e-01 | -2.44e-01 | 3.41853 | 0.0160 | 7.013e-02 | 0.8470 | 0.8056 | 0.270 | 0.192 | -1.7073 | 549 | 20000 | - |
| L4-b8-kappa4-central-s1 | -1.50e-01 | -2.44e-01 | 3.41858 | 0.0160 | 7.208e-02 | 0.8484 | 0.8083 | 0.270 | 0.192 | -1.7068 | 554 | 20000 | - |

Agreement, tr(rho1 rho2) / sqrt(tr rho1^2 tr rho2^2):
- L4-b8-kappa1-central: seed 0 vs 1: 0.0852
- L4-b8-kappa1-relay12: seed 0 vs 1: 0.6539
- L4-b8-kappa2-central-s0 vs L4-b8-kappa2-relay12-s0: 0.8546
- L4-b8-kappa2-central: seed 0 vs 1: 0.8169
- L4-b8-kappa2-relay12: seed 0 vs 1: 0.8212
- L4-b8-kappa4-central: seed 0 vs 1: 0.9006

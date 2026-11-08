REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 32, g = 0.9: RING-AWARE swarm fits (closed ring, all 32 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 2.83547 (+2.5e-03, 5.5e-05), kappa 2: 2.83296 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -2.8842. Correlator noise floor: 0.0109.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0207 | 1.000e+00 | 1.0000 | -3.6200 | 0.5192 | - | - |
| L4-b4-kappa1-central-s0 | -5.55e-01 | -7.19e-01 | 0.0173 | 4.133e-01 | 0.9728 | -2.8792 | 0.7386 | 414 | 10000 |
| L4-b4-kappa1-central-s1 | -5.55e-01 | -7.19e-01 | 0.0171 | 4.010e-01 | 0.9718 | -2.8798 | 0.7388 | 380 | 10000 |
| L4-b4-kappa1-relay10-s0 | -5.55e-01 | -7.18e-01 | 0.0176 | 4.203e-01 | 0.9733 | -2.8855 | 0.7380 | 268 | 11 |
| L4-b4-kappa1-relay10-s1 | -5.55e-01 | -7.18e-01 | 0.0175 | 4.212e-01 | 0.9733 | -2.8852 | 0.7387 | 268 | 11 |
| L4-b4-kappa2-central-s0 | -5.55e-01 | -7.21e-01 | 0.0113 | 1.484e-01 | 0.9421 | -2.8777 | 0.7819 | 407 | 8322 |
| L4-b4-kappa2-central-s1 | -5.55e-01 | -7.21e-01 | 0.0112 | 1.472e-01 | 0.9419 | -2.8777 | 0.7815 | 486 | 10000 |
| L4-b4-kappa2-relay10-s0 | -5.55e-01 | -7.21e-01 | 0.0114 | 1.571e-01 | 0.9438 | -2.8775 | 0.7823 | 602 | 27 |
| L4-b4-kappa2-relay10-s1 | -5.55e-01 | -7.21e-01 | 0.0113 | 1.505e-01 | 0.9425 | -2.8775 | 0.7820 | 436 | 25 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.8947
- L4-b4-kappa1-central: seed 0 vs 1: 0.9071
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.9030
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9909
- L4-b4-kappa2-central: seed 0 vs 1: 0.9921
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9917

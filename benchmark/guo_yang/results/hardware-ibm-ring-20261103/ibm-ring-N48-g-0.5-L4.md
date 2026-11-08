REAL HARDWARE DATA, IBM ibm_fez (Fischer et al. 2025), N = 48, g = -0.5: RING-AWARE swarm fits (closed ring, all 48 windows of 4 qubits, bond 4). MEASURED; every number on the final quarter of the test shots. Held-out excess = model's loss minus the exact ring target's.

Selection (fixed before fitting): smallest kappa within 2 standard errors (paired over bases) of the best validation loss on 5-site windows. Per shot (minus best, standard error): kappa 1: 3.42704 (+2.0e-03, 4.9e-05), kappa 2: 3.42503 (+0.0e+00, 0.0e+00). Chosen kappa: 2.
Device energy density (final quarter, all ring terms): -1.5548. Correlator noise floor: 0.0117.

| model | held-out excess 4-site | 5-site | correlator RMS | <target|rho|target> | per qubit | energy | 5-qubit fidelity with measured | fit s | iterations / passes |
|---|---|---|---|---|---|---|---|---|---|
| target (exact ring ground state) | +0.00e+00 | +0.00e+00 | 0.0165 | 1.000e+00 | 1.0000 | -2.5000 | 0.4742 | - | - |
| L4-b4-kappa1-central-s0 | -1.77e-01 | -2.79e-01 | 0.0124 | 6.611e-02 | 0.9450 | -1.5699 | 0.6584 | 520 | 8509 |
| L4-b4-kappa1-central-s1 | -1.77e-01 | -2.79e-01 | 0.0124 | 5.480e-02 | 0.9413 | -1.5725 | 0.6563 | 426 | 10000 |
| L4-b4-kappa1-relay10-s0 | -1.77e-01 | -2.79e-01 | 0.0127 | 7.294e-02 | 0.9469 | -1.5770 | 0.6573 | 177 | 8 |
| L4-b4-kappa1-relay10-s1 | -1.77e-01 | -2.79e-01 | 0.0126 | 6.592e-02 | 0.9449 | -1.5779 | 0.6586 | 372 | 16 |
| L4-b4-kappa2-central-s0 | -1.78e-01 | -2.81e-01 | 0.0122 | 2.774e-03 | 0.8846 | -1.5549 | 0.7513 | 657 | 9241 |
| L4-b4-kappa2-central-s1 | -1.78e-01 | -2.81e-01 | 0.0122 | 2.652e-03 | 0.8837 | -1.5548 | 0.7513 | 695 | 10000 |
| L4-b4-kappa2-relay10-s0 | -1.78e-01 | -2.81e-01 | 0.0122 | 2.835e-03 | 0.8850 | -1.5538 | 0.7518 | 972 | 35 |
| L4-b4-kappa2-relay10-s1 | -1.78e-01 | -2.81e-01 | 0.0122 | 2.855e-03 | 0.8851 | -1.5541 | 0.7521 | 795 | 29 |

Local agreement (mean 5-qubit fidelity between two models; 1 = same local states):
- L4-b4-kappa1-central-s0 vs L4-b4-kappa1-relay10-s0: 0.7532
- L4-b4-kappa1-central: seed 0 vs 1: 0.8550
- L4-b4-kappa1-relay10: seed 0 vs 1: 0.7870
- L4-b4-kappa2-central-s0 vs L4-b4-kappa2-relay10-s0: 0.9833
- L4-b4-kappa2-central: seed 0 vs 1: 0.9849
- L4-b4-kappa2-relay10: seed 0 vs 1: 0.9844

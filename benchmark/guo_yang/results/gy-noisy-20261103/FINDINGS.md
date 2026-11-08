# Noisy states in Guo-Yang's Fig. 3 setting (SIMULATED)

Run: `gy_noisy.py --hans ../hans --jobs 2` on the Mac, 2026-11-03 (about 30 min). Target: Heisenberg ground state
(open, D0 = 16) with one noise channel (eps = 0.01; depolarizing also 0.05) on every qubit; EXACT window data;
our mixed model, bond 16, partner size kappa; central fit from the data-built start (two relay checks). f = their
normalized Hilbert-Schmidt fidelity; Uhlmann fidelity at N = 10. Table: `summary.md`.

## Results
- Their stated benchmark (text of the paper): 4-site windows give f > 0.985 for depolarizing noise up to N = 20.
  Ours, same setting: N = 20 f = 0.9917 (kappa = 2, their Kraus dimension) and 0.9976 (kappa = 4); N = 10: 0.9973 /
  0.9994. At N = 40 (beyond their sizes): 0.978 / 0.986.
- 4-site windows, other channels, kappa = 2: N = 20 f = 0.9974 (bit flip), 0.9990 (amplitude damping), 0.9991
  (phase damping); N = 40: 0.984 / 0.993 / 0.992.
- 2-site windows (their main setting) are much weaker: N = 20 f = 0.90-0.97 (depolarizing 0.897), N = 40 0.68-0.91.
  These fits stop after 500-2,000 iterations with held-out KL 4e-5 to 3e-4, so part of the loss may be the fit
  (to check). Their L = 2 values must be read off their Fig. 3 for a comparison; not done yet.
- Partner size 4 (= the true number of Kraus operators for depolarizing noise) beats 2 with 4-site windows,
  clearly at stronger noise (eps = 0.05: N = 20 0.963 vs 0.881).
- Pure model on noisy data (control, L = 2): f = 0.951 / 0.878 / 0.719 at N = 10 / 20 / 40, below the mixed model.
- Relay vs central (L = 2, depolarizing 0.01, kappa = 2): N = 20 0.915 vs 0.897; N = 40 0.673 vs 0.680.
- Failures: N = 20 and 40, amplitude damping, L = 2: the data-built start's eigen-solver (ARPACK) did not converge;
  no fit. To rerun with another start seed.

## Rerun, 2-site windows, best of 3 starts (Mac, 2026-11-04, 11 min)
`gy_noisy.py --hans ../hans --jobs 2` after commit 9fff117: method "central3" = three data-built starts, the fit
with the lowest TRAINING loss is kept (no truth used in the choice); failed start-ups retried with other seeds.
Rows below are from the end of the log; the full table is `summary-20261104.md`. N = 20, amplitude damping,
L = 2 is still missing (the start-up fails even with retries).

| N | noise | eps | kappa | f, one start (3 Nov) | f, best of 3 | purity fit / truth (best of 3) | held-out KL |
|---|---|---|---|---|---|---|---|
| 10 | DP | 0.01 | 2 | 0.97338 | 0.97338 | 0.852 / 0.819 | 2.4e-04 |
| 10 | AD | 0.01 | 2 | 0.98709 | 0.98838 | 0.900 / 0.905 | 6.7e-05 |
| 20 | BF | 0.01 | 2 | 0.92206 | 0.92862 | 0.686 / 0.673 | 1.8e-04 |
| 20 | PD | 0.01 | 2 | 0.97179 | 0.97202 | 0.950 / 0.905 | 4.1e-05 |
| 20 | DP | 0.01 | 2 | 0.89733 | 0.91755 | 0.687 / 0.670 | 2.1e-04 |
| 20 | DP | 0.01 | 4 | 0.91961 | 0.92611 | 0.745 / 0.670 | 1.9e-04 |
| 20 | DP | 0.05 | 2 | 0.57480 | 0.57480 | 0.193 / 0.136 | 1.8e-03 |
| 40 | BF | 0.01 | 2 | 0.76326 | 0.74211 | 0.531 / 0.453 | 3.3e-04 |
| 40 | AD | 0.01 | 2 | failed (start-up) | 0.86166 | 0.653 / 0.670 | 9.3e-05 |
| 40 | PD | 0.01 | 2 | 0.90847 | 0.90559 | 0.926 / 0.819 | 3.2e-05 |
| 40 | DP | 0.01 | 2 | 0.68003 | 0.76145 | 0.615 / 0.449 | 2.0e-04 |
| 40 | DP | 0.01 | 4 | 0.57170 | 0.77012 | 0.524 / 0.449 | 1.7e-04 |
| 40 | DP | 0.05 | 2 | 0.31403 | 0.31403 | 0.089 / 0.019 | 2.4e-03 |

Reading (negative first):
- Better starts help only a little: gains of 0.00-0.02 at N = 20, larger at N = 40 for depolarizing noise
  (0.68 -> 0.76, and 0.57 -> 0.77 with kappa = 4). Bit flip at N = 40 got slightly WORSE (0.763 -> 0.742): the
  lowest training loss is not always the highest fidelity.
- The 2-site results stay far below the 4-site ones (N = 20 depolarizing 0.918 vs 0.992; N = 40 0.76 vs 0.978).
  (CORRECTED below after reading Guo-Yang's Fig. 3: 2-site data limits both methods, but they get more out of the
  same 2-site data than we do, so part of our L = 2 gap IS our fit, not the data.) The fits come out too pure
  (N = 40 depolarizing: purity 0.615 vs 0.449 true), and the held-out error is 5-10x the 4-site one.
- Amplitude damping at N = 40 now has a result (0.862); the start-up retry fixed the ARPACK failure there. N = 20
  AD at L = 2 still fails.

## Comparison with Guo-Yang's own Fig. 3 (arXiv:2307.16381v3, read off the figure)
Values read by eye from Fig3.pdf in their arXiv source, rendered at 400 dpi (about +-0.002). Same setting:
Heisenberg ground state, D0 = 16, eps = 0.01, exact local data, their Kraus dimension d_kappa = our partner size
kappa. Check that the targets agree: their purities (panel e) DP 0.67, BF 0.675, AD 0.82, PD 0.905; ours 0.6704,
0.6732, 0.8188, 0.9048. Same states.

| N | noise | L | kappa | Guo-Yang f | ours f (best) | who is better |
|---|---|---|---|---|---|---|
| 20 | DP | 2 | 2 | 0.956 | 0.918 | them (infidelity 0.044 vs 0.082) |
| 20 | BF | 2 | 2 | 0.956 | 0.929 | them |
| 20 | AD | 2 | 2 | 0.969 | no result (start-up fails) | them |
| 20 | PD | 2 | 2 | 0.978 | 0.972 | them, slightly |
| 20 | DP | 2 | 1 (pure model) | 0.939 | 0.878 | them |
| 10 | DP | 2 | 2 | 0.988 | 0.973 | them |
| 20 | DP | 4 | 2 | 0.990 | 0.9917 (0.9976 with kappa = 4) | ours, slightly (2.4x smaller infidelity with kappa 4) |
| 20 | BF | 4 | 2 | 0.993 | 0.9974 | ours (2.7x smaller infidelity) |
| 20 | AD | 4 | 2 | 0.992 | 0.9990 | ours (8x) |
| 20 | PD | 4 | 2 | 0.991 | 0.9991 | ours (10x) |
| 10 | DP | 4 | 2 | 0.9995 | 0.9973 | them |
| 22 / 40 | DP | 4 | 2 | 0.987 (N = 22) | 0.978 (N = 40) | not comparable (different N) |

Reading (negative first):
- With 2-site windows (their main setting, and the one their text calls hard) we are clearly WORSE than Guo-Yang
  at every point: N = 20 depolarizing 0.918 vs 0.956, and at N = 10 0.973 vs 0.988. Same data, same model
  family, so this is our fit: a different loss (we fit outcome counts by likelihood, they fit the local density
  matrices directly) and a different start (our data-built start; theirs a product state), and our L = 2 fits stop
  after 500-600 iterations at a point the optimizer cannot improve. Best of 3 data-built starts did not close it.
- With 4-site windows at N = 20 we are better on all four channels (2.4x to 10x smaller infidelity), behind only at
  N = 10 depolarizing (0.9973 vs 0.9995).
- Their explanation of the L = 2 weakness (local data cannot tell mixing from noise apart from mixing from
  entanglement with the rest of the chain) holds for both methods: both improve strongly from L = 2 to L = 4.
- Paper: report both sides. The honest claim is "matches or beats their published L = 4 results; behind them at
  L = 2". Before writing, test whether a product-state start or random starts close the L = 2 gap (cheap, Mac).

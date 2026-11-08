# IBM ring data with ring-aware fits (MEASURED): g = -0.5, 0.9, -0.9 at N = 16-80 (complete 2026-11-03 21:10)

Data: IBM ibm_fez (Fischer et al. 2025), periodic chains of N qubits prepared towards the ring ground state at
coupling g. Fits: `ibm_ring.py` - closed ring, all N windows of 4 qubits, bond 4, hidden partner kappa = 1 and 2,
central fit and ring relay (stretch width 10), two start seeds. Every number is on the final quarter of the test
shots (never used for fitting or selection). Run on the Mac, 2026-11-03. Tables: `scaling.md` (overview) and one file per (N, g).

## Results
- Partner size: kappa = 2 is chosen in every case by the rule fixed before fitting (smallest kappa within 2 standard
  errors of the best 5-site validation loss); the device states are measurably mixed.
- Reproducibility (the check the ring simulation showed is meaningful for ring fits): mean 5-qubit fidelity between
  two fits is 0.983-0.991 for kappa = 2 (seed vs seed and central vs relay), but only 0.75-0.89 for kappa = 1.
  So the mixed ring fits give the same state from different starts; the pure fits do not.
- Correlations: kappa = 2 correlator error 0.0113-0.0128, at the noise floor (0.0109 at N = 64, g = 0.9); kappa = 1 is
  above it at g = 0.9 (0.016-0.022).
- Energy: kappa = 2 reproduces the device energy density within 0.000-0.024 (e.g. N = 64, g = 0.9: -2.5812 vs
  -2.5811); kappa = 1 is off by up to 0.03-0.05 at g = -0.5.
- 5-qubit states vs measured (linear inversion of held-out 5-qubit data): kappa = 2 0.75-0.78, kappa = 1 0.64-0.74,
  the ideal ring ground state 0.45 (N = 64, g = 0.9). The ceiling set by shot noise in the inversion is not yet
  computed for the ring runs; compare ratios, not absolute values.
- Overlap of the fitted device state with the ideal ring ground state, per qubit (kappa = 2): 0.84-0.94 (e.g. N = 64,
  g = 0.9: whole-state 2.7e-3, per qubit 0.912). This is now free of the closing-link ambiguity that biased the
  open-chain estimate.
- Relay vs central: same scores within the seed spread at every N (e.g. N = 80, g = -0.5, kappa = 2: correlator RMS
  0.0121 both, energy -1.4335 vs -1.4322, device -1.4309).

## Complete scan (all three g, N = 16-80; numbers for kappa = 2 unless stated)
- kappa = 2 chosen in all 15 (g, N) cases.
- Fit-to-fit agreement (seed vs seed, central vs relay): 0.983-0.991 for kappa = 2 in every case; 0.73-0.89 for
  kappa = 1. Relay and central give the same scores within the seed spread at every N (kappa = 2).
- Correlator RMS 0.0113-0.0129 (noise floor about 0.011).
- Energy vs device: g = -0.5 within 0.0001-0.024; g = 0.9 within 0.0001-0.007; g = -0.9 within 0.0013-0.024
  (the largest gaps, 0.015-0.024, at g = -0.9 for N = 16, 32, 80: kappa = 1 is sometimes closer there).
- Overlap with the ideal ring ground state, per qubit: 0.836-0.943; it falls with N at every g (g = -0.9: 0.909 at
  N = 16 and 32, 0.882 at 48, 0.868 at 64, 0.836 at 80).
- 5-qubit fidelity with the measured (linearly inverted) 5-qubit states: kappa = 2 0.744-0.782, kappa = 1
  0.638-0.739, at every (g, N). Shot-noise ceiling for the ring runs not yet computed.

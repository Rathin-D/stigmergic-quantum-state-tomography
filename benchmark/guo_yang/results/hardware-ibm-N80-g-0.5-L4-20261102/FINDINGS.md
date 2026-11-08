# IBM ibm_fez, N = 80, g = -0.5, 4-site windows, bond 8: first look (MEASURED, frozen fits; run still going)

Run: `python benchmark/guo_yang/ibm_mixed.py --hans ../hans --scan 80,16,32,48,64 --g -0.5 --L 4 --jobs 3`
on the user's Mac (qs-mixed). Central fits kappa 1, 2, 4 and pure relays finished; kappa-4 relays still running
when this was written. Numbers from ibm_inspect.py on the staged frozen files (inspect-output.txt), final quarter.

- Noise check: local purity data vs target, 2-site 0.267 vs 0.278, 3-site 0.177 vs 0.253.
- Every fit predicts held-out shots far better than the target state: -0.208 per shot (4-site), -0.331 (pure) /
  -0.332 (kappa 2, 4) per shot (5-site windows, never fitted).
- Fidelity with the target: pure central 1.2e-7 and 1.4e-5 (per qubit 0.82, 0.87); pure relay 1.6-1.8e-5 (0.87);
  kappa 2 and 4 about 1e-6 (0.84). Purity per qubit: kappa 2 0.81, kappa 4 0.80.
- Fits are not unique: pure seeds agree 0.0000, pure relay seeds 0.0001, kappa 2 0.095, kappa 4 0.25.
  One pure central seed hit the 20000-iteration cap.
- The device is far from the target: median measured <ZXZ> -0.52 (target -0.89), median <ZZ> 0.25 (target 0.33).
- A defect: chain positions 4-7 (array columns 6, 5, 7, 4 in the block-of-4 ring rule) are uncorrelated with
  everything (|ZZ| <= 0.08 with any qubit, <ZXZ> about 0), so this looks like faulty qubits rather than a misplaced
  block (a misplaced block would correlate strongly somewhere else). Weaker correlations also recur at block
  boundaries (every fourth bond). The inferred ring order was not found; the block-of-4 rule was used (10 weak
  triples at g = -0.9).
Reading: at N = 80 the IBM data show the same pattern as the 51-ion data: fits describe the device much better than
the target does, but local data do not single out one global state, and the device is far from the target. Not
yet a clean global-reconstruction demonstration; smaller N and other g values still to come.

## Final run summary (summary.md, results.json)
Chosen partner size 4 (pure 7.0e-4 per shot worse, 35 standard errors; size 2 4e-5 worse, 4.5 standard errors).
kappa-4 relay: held-out equal to central (validation 3.42718-3.42719 vs 3.42725-3.42728), 531-599 s vs 1371-1723 s;
agreement central vs relay 0.22, relay seeds 0.40, central seeds 0.25: at 80 qubits (with the faulty block) the
mixed fits are NOT consistent with each other, unlike N = 16.

## Correlations by distance (ibm_correlations.py; correlations-by-distance.txt), final quarter
RMS error, all Pauli pairs (noise floor / zero model / target / pure central / mixed kappa 4 central / relay):
d 1: 0.011 / 0.084 / 0.049 / 0.014 / 0.014 / 0.014; d 2-3: 0.012 / 0.024 / 0.022 / 0.014 / 0.014 / 0.014;
d 4-7: 0.012 / 0.012 / 0.012 / 0.017 / 0.013 / 0.013; d 8-20: 0.012 for everything (no measurable correlation).
Short range near the noise floor for all fits; mixed fits at the floor at medium range, pure fits slightly above.

## 5-qubit density matrices from the measured test shots (joshi_local_fidelity.py; local-fidelity.md)
Ratio (1 = as consistent as shot noise allows), 76 windows: target 0.62; pure 0.92; mixed kappa 2 and 4 central
0.95, kappa 4 relay 0.954-0.956. F(model, measured): target 0.48, pure 0.77, mixed 0.79 (0.954 per qubit).
Compare 51 ions: best ratio 0.85.

## What the source paper computed (arXiv:2510.25640 abstract, checked 2026-11-02)
Quantum subspace expansion with classical shadows: ground-state energy recovery and mitigated local order
parameters up to 80 qubits. No fidelity, entanglement or state reconstruction. Our models reproduce the RAW device
energy (N = 80: device -1.418, mixed fits -1.420; N = 16: -1.687 vs -1.707); their numbers are error-mitigated
estimates of the target's properties, a different quantity.

## Correction (2026-11-03)
The <target|rho|target> values above are NOT the device's preparation fidelity: the simulation in
mixed-sim-ibm-20261103 shows that open-chain windows cannot fix the ring's closing link, which caps the mixed fit's
overlap with the ring target at about 1/4 even for perfect data. Seed agreement also does not imply closeness to the
true state (noise-free mixed fits agree at 1.0000 with fidelity 0.25).

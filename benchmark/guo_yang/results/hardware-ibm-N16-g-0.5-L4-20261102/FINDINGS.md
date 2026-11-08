# IBM ibm_fez, N = 16, g = -0.5, 4-site windows, bond 8 (MEASURED; ibm_mixed.py on the user's Mac)

Full table: summary.md (final quarter of the test shots). Ring order clean (inferred and rule orders agree, no weak
triples); no faulty qubits: measured <ZZ> 0.22-0.33 and <ZXZ> -0.40 to -0.69 on every link (target 0.33, -0.89).
Noise check: local purity data vs target 2-site 0.270 vs 0.278, 3-site 0.191 vs 0.253.

- Partner size chosen: 2 (pure is 1.5e-3 per shot worse on validation 5-site windows, about 21 standard errors;
  size 4 within one standard error of size 2).
- Held-out (5-site, never fitted): every fit 0.24 per shot better than the target; mixed 0.002 better than pure.
- Mixed fits agree with each other: kappa 2 seeds 0.82, kappa 2 relay seeds 0.82, kappa 2 central vs relay 0.85,
  kappa 4 seeds 0.90. Pure fits do not: central seeds 0.085, relay seeds 0.65.
- <target|rho|target>: mixed (kappa 2 and 4) 0.070-0.074, i.e. 0.85 per qubit, consistent across all mixed fits;
  pure fits report 0.14-0.30 (0.88-0.93 per qubit) and disagree. The simulation showed pure fits overstate this
  number and mixed fits are closer (though still somewhat high at limited shots).
- Purity per qubit (mixed): 0.81. Energy density: device -1.687 (final quarter), mixed fits -1.707, pure -1.712 to
  -1.716, target -2.500.
- Relay (kappa 2) matches the central fit (validation 3.41847 / 3.41852 vs 3.41857 / 3.41859) in 71-81 s against
  324-332 s; all central fits hit the 20000-iteration cap.
Reading: at 16 qubits the mixed swarm gives a consistent reconstruction of a noisy device state (independent fits
and relay vs central agree at 0.82-0.90), estimates the preparation fidelity at about 0.07, and the relay matches
the central fit at a quarter of the time. Agreement between fits is necessary, not proof of correctness.

## Correlations by distance (ibm_correlations.py; correlations-by-distance.txt), final quarter
RMS error, all Pauli pairs (noise floor / zero model / target / pure central / mixed kappa 2 central / kappa 2 relay):
d 1: 0.012 / 0.093 / 0.034 / 0.013 / 0.013 / 0.013; d 2-3: 0.012 / 0.024 / 0.019 / 0.015 / 0.015 / 0.015;
d 4-7: 0.012 / 0.012 / 0.012 / 0.019 / 0.014 / 0.013; d 8-15: 0.012 / 0.020 / 0.014 / 0.018 / 0.020 / 0.020.
Measured connected ZZ falls by about 3x per site (0.27, 0.074, 0.020, 0.011) like the target's (0.33, 0.11, 0.037,
0.012): the state has short-range correlations only. Short range is reproduced to near the noise floor; the pure
fits invent spurious correlations at distance 4-12 (ZZ up to +0.025), the mixed fits do not. Distances 8-15 on the
open chain include ring neighbours (positions 0 and 15 are adjacent on the ring); the open-chain fits do not use
windows across the closing link and miss those, the ring-built target captures them.

## 5-qubit density matrices from the measured test shots (joshi_local_fidelity.py; local-fidelity.md)
Ratio F(model, measured) / F(model, own simulated shots) (1 = as consistent as shot noise allows), 12 windows:
target 0.73; pure 0.90 (relay 0.90); mixed kappa 2 central 0.95, relay 0.955-0.957; kappa 4 0.95.
F(model, measured): target 0.56, pure 0.75, mixed 0.79-0.80 (0.955 per qubit).

## Correction (2026-11-03)
The <target|rho|target> values above are NOT the device's preparation fidelity: the simulation in
mixed-sim-ibm-20261103 shows that open-chain windows cannot fix the ring's closing link, which caps the mixed fit's
overlap with the ring target at about 1/4 even for perfect data. Seed agreement also does not imply closeness to the
true state (noise-free mixed fits agree at 1.0000 with fidelity 0.25).

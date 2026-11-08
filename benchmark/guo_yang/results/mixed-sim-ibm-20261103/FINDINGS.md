# IBM situation in simulation (SIMULATED; mixed_sim_test.py --truth wolf, user's Mac, 2026-11-02/03)

Truth: 10-qubit ring state of hardware_ibm.wolf_ring_mps at g = -0.5 (written as an open chain of bond 4), without
noise and with local depolarizing noise p = 0.12 (matched to the IBM device's loss of local purity). Data: exact,
or 1,618 training shots per 4-site pattern (IBM numbers; windows sampled independently). Windows on the OPEN chain
only, as in ibm_mixed.py (no window across the ring's closing link). Bond 8, partner size 1, 2, 4, two start seeds,
relay width 6 (40 passes). Fidelity = Uhlmann fidelity with the true state (dense).

## Main finding (NEGATIVE, important for the IBM analysis): the ring closure is not determined by open-chain windows
Noise-free truth, exact data:
- pure fits: fidelity 0.003 and 0.55, seeds agree 0.16, held-out excess 1e-6 to 5e-6 (they fit the data);
- mixed fits (kappa 2 and 4, central and relay): fidelity exactly 0.250, purity exactly 0.250, seeds agree 1.0000.
The local data on the open chain cannot fix how the two chain ends are joined in the ring (two-dimensional bond
index at each end, four sectors). The mixed model returns the equal mixture of the four sectors every time; the
pure model picks an arbitrary superposition. Any whole-state comparison with the ring target is therefore capped:
fidelity <= 1/4 for the mixed fits (per qubit 0.25^(1/N): 0.917 at N = 16, 0.983 at N = 80), and <ideal|rho|ideal>
of the fit is about 1/4 of the device's.

## With noise p = 0.12 (truth fidelity with the ideal ring state 0.390)
| data | kappa 1 (pure) | kappa 2 central / relay | kappa 4 central / relay |
|---|---|---|---|
| exact | 0.045, 0.034 | 0.388, 0.402 / 0.401, 0.455 | 0.456, 0.454 / 0.557, 0.567 |
| IBM shots | 0.046, 0.030 | 0.273, 0.257 / 0.275, 0.273 | 0.317, 0.304 / 0.323, 0.336 |
(two seeds each). <ideal|rho|ideal> reported by the fits 0.10-0.13 against 0.39 true: the factor of about 1/4 above.
Seed agreement (Uhlmann between seeds): IBM shots kappa 2 0.58 / 0.56, kappa 4 0.72 / 0.66; pure 0.45.
- Mixed fits are 6-10x closer to the truth than pure fits; the relay matches or beats the central fit.
- Seed agreement is NOT fidelity: noise-free mixed fits agree perfectly (1.0000) with fidelity 0.25, and with noise
  fits agreeing at 0.72 are at fidelity 0.31. Agreement shows the data fix the fit, not that the fit is the state.
- IBM shot numbers cost about a third of the fidelity reachable with exact data.

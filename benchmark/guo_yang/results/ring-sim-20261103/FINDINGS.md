# Ring-aware fits on a simulated 10-qubit ring (SIMULATED)

Truth: the IBM-like periodic chain (g = -0.5, bond 2) on a ring of 10 qubits; noisy version = local depolarizing
noise p = 0.12 written as a hidden partner of size 4. Data: all 10 ring windows of 4 qubits, all 81 Pauli settings,
exact probabilities or 1,618 shots per window and setting. Fits: ring model (`ring_fit.py`), bond 4, partner size
kappa = 1 or 2, central fit and sequential ring relay (stretch width 3), two start seeds. Run: `ring_sim_test.py`
on the Mac, 2026-11-03. Tables: `summary.md`, `results.json`.

## Results
- Noise-free, exact data: fidelity 1.0000 for every arm, kappa and seed; seed-to-seed agreement 1.0000.
  The open-chain fits capped at 0.25 here (4-fold ambiguity of the closing link); using windows across the link
  removes it, as predicted.
- Noise-free, shots: fidelity 0.998 (per site 0.9998); agreement between seeds 0.998-0.999.
- Noisy (p = 0.12), exact data:
  - kappa = 1 (pure model): fidelity 0.26-0.27; <ideal|rho|ideal> 0.68-0.70 vs the truth's 0.39, i.e. the pure
    fit reports the noisy state as far too close to the ideal one.
  - kappa = 2: central 0.55-0.58, relay 0.65-0.67 (per site 0.94-0.96); <ideal|rho|ideal> 0.375-0.406 vs 0.390.
    Not identified: the truth needs partner size 4, larger than the model's 2.
- Noisy, shots: the same picture (kappa = 2: 0.62-0.65).
- Agreement now tracks fidelity. With the ring model, agreement between start seeds is 1.0 only where the
  fidelity is 1.0, and drops to 0.46-0.64 where the fidelity is 0.27-0.67. With open-chain fits two seeds agreed
  1.0000 at fidelity 0.25, so agreement was not a usable check there; with ring fits it is.

## Consequence for the IBM ring data
Ring-aware fits remove the closing-link ambiguity; whether the device data then give a unique state can be judged by
seed agreement plus held-out loss. Partner size 2 is too small for p = 0.12 noise; for the device, choose kappa by
the held-out rule and report agreement.

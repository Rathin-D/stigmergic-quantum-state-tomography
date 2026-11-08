# Entanglement growth after a quench (SIMULATED), 2026-11-03/04

Run: `overnight.py --plan quench --parallel 3` on the second Mac (78 fits). State: exp(-iHt)|0...0> with
H = -sum Z Z + g sum X + hz sum Z (Pauli units): integrable (g = 1, hz = 0) and chaotic (g = 1.05, hz = 0.5);
exact time evolution (TEBD, bond cap 64; never reached). EXACT window data, all Pauli settings; central fit
(central-long), bond 16 (and 32 as a check); N = 32 (and 64). Every fit diagnosed. Full tables:
`overnight-summary.md`.

## Whole-state fidelity (N = 32, bond 16); S = entanglement at the middle cut (bits)

| t | S integrable / chaotic | L = 2 int / ch | L = 3 int / ch | L = 4 int / ch |
|---|---|---|---|---|
| 0.25 | 0.005 / 0.006 | 0.9992 / 0.9993 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 0.5 | 0.100 / 0.128 | 0.9950 / 0.9940 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 0.75 | 0.349 / 0.464 | 0.9774 / 0.5900 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 1 | 0.601 / 0.803 | 0.4667 / 0.8997 | 0.9996 / 0.9997 | 1.0000 / 1.0000 |
| 1.25 | 0.806 / 1.054 | 0.0067 / 0.0001 | 0.9754 / 0.9797 | 0.9996 / 0.9997 |
| 1.5 | 1.036 / 1.342 | 0.0065 / 0.0000 | 0.5945 / 0.1826 | 0.9986 / 0.9995 |
| 2 | 1.498 / 1.902 | 0.0012 / 0.0000 | 0.0291 / 0.0003 | 0.0028 / 0.8652 |
| 2.5 | 1.962 / 2.439 | 0.0015 / 0.0000 | 0.0012 / 0.0001 | 0.0027 / 0.0015 |
| 3 | 2.413 / 2.921 | 0.0000 / 0.0000 | 0.0001 / 0.0000 | 0.0007 / 0.0000 |

## Results
- Sharp breakdown in time, set by the window size: recovery is essentially exact up to a time t* and collapses
  within about 0.25-0.5 time units after it. t* (integrable, fidelity crossing 0.9): about 0.9 (L = 2), 1.4 (L = 3),
  1.75 (L = 4), i.e. t* grows linearly with L, roughly t* ~ L / 2. The fastest quasi-particles of this chain move at
  v = 2 sites per unit time, so the breakdown comes when they have crossed about one window (v t* ~ L): a light-cone
  limit (to be compared with the literature and the theory session).
- It is not the bond: bond 32 gives exactly the same fidelities as bond 16 at every time, and at the breakdown the
  true state's own bond is 6-11, below 16. The entanglement at breakdown is small (0.6 / 1.0 / 1.5 bits for L = 2 / 3
  / 4), far from the volume law (16 bits possible at N = 32). The limit is what the windows can see, not how much
  entanglement the model can hold.
- It is missing information, and the held-out check sees it: every failed fit matches its training data as well as
  the truth (excess training loss <= 3e-6, mostly about 1e-8), but its held-out KL on (L+1)-site windows jumps from
  1e-9-1e-6 (success) to 1e-4-1e-2 (failure). So the method signals its own breakdown without knowing the true state.
- Integrable vs chaotic: with 4-site windows the chaotic state survives longer (t = 2: 0.865 vs 0.003; N = 64:
  0.767 vs 0.000) although its entanglement grows faster (1.90 vs 1.50 bits at t = 2). With 2-site windows it is the
  other way (t = 0.75: 0.59 vs 0.98; t = 1: 0.90 vs 0.47). A possible reading (to check): integrable dynamics
  carries correlations ballistically in quasi-particle pairs, producing two-point correlations at distance about
  2 v t that small windows cannot see, while chaotic dynamics spreads information into many-body correlations.
- N dependence: per-site fidelity at the same t is about the same at N = 32 and 64 (chaotic t = 2: 0.9955 vs 0.9959).

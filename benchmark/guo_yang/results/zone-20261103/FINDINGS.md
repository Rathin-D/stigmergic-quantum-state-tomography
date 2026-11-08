# Zone map: whole-state fidelity vs bond chi, window size L and chain length N (SIMULATED)

Setup: random complex Gaussian MPS targets of bond chi (`random_target` in comm_test.py), 3 targets per cell,
EXACT window probabilities (no shot noise), all 3^L Pauli bases. Fit: MPS of bond 16, central-long (L-BFGS, up to
20,000 iterations) from the data-built start. Run: `overnight.py` plan `zone` on the Mac (finished 2026-11-03 10:42).
135 fits. Full per-job tables: `overnight-summary.md`.

Diagnostics: excess training loss (fit minus truth, same data) <= 1e-7 in all 135 fits. So every fidelity loss
below is a property of the data plus the fit model (bond 16), not an optimizer failure. Held-out KL max 2.7e-3.

## Whole-state fidelity, min-max over 3 targets
L = 3 (3-site windows)

| bond | N=16 | N=24 | N=32 | N=48 | N=64 |
|---|---|---|---|---|---|
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 0.993-0.998 | 0.987-0.993 | 0.977-0.989 | 0.970-0.980 | 0.957-0.965 |
| 4 | 0.941-0.981 | 0.881-0.925 | 0.753-0.856 | 0.676-0.751 | 0.620-0.651 |
| 5 | 0.785-0.818 | 0.333-0.696 | 0.127-0.543 | 0.009-0.252 | 0.005-0.119 |

L = 4 (4-site windows)

| bond | N=16 | N=24 | N=32 | N=48 | N=64 |
|---|---|---|---|---|---|
| 4 | 1.000 | 1.000 | 0.999-1.000 | 0.999 | 0.997-0.998 |
| 5 | 1.000 | 0.999 | 0.998-0.999 | 0.995-0.996 | 0.993-0.995 |
| 6 | 0.999 | 0.996-0.997 | 0.990-0.992 | 0.979-0.987 | 0.971-0.976 |
| 7 | 0.997-0.998 | 0.983-0.987 | 0.949-0.961 | 0.906-0.920 | 0.852-0.861 |
| 8 | 0.994-0.997 | 0.908-0.957 | 0.774-0.892 | 0.644-0.777 | 0.434-0.624 |

## Per-site infidelity -ln(F)/N, mean over targets, units of 1e-4

| L | bond | N=16 | N=24 | N=32 | N=48 | N=64 |
|---|---|---|---|---|---|---|
| 3 | 2 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 |
| 3 | 3 | 3.1 | 4.5 | 5.4 | 5.4 | 6.2 |
| 3 | 4 | 24 | 40 | 62 | 68 | 71 |
| 3 | 5 | 138 | 282 | 364 | 539 | 545 |
| 4 | 4 | 0.10 | 0.19 | 0.17 | 0.22 | 0.34 |
| 4 | 5 | 0.23 | 0.44 | 0.55 | 0.91 | 0.93 |
| 4 | 6 | 0.44 | 1.5 | 2.8 | 3.4 | 4.2 |
| 4 | 7 | 1.5 | 6.3 | 14 | 19 | 24 |
| 4 | 8 | 2.9 | 30 | 61 | 76 | 94 |

## Reading (plain words; to be tested by the theory session)
- Negative first: beyond bond 2 (L = 3) the bond-16 fit never recovers the state exactly, even with exact data,
  and the loss grows with N. Even L = 4, bond 4 (exactly at the counting bound 2^L = chi^2) drops to 0.997 at N = 64.
- The per-site infidelity is not constant in N: it rises with N and appears to level off by N = 48-64 (e.g. L = 3,
  bond 4: 24 -> 68 -> 71). A constant per-site value would mean the whole-state fidelity decays like exp(-c N).
- Each step of one in the bond multiplies the per-site infidelity by about 3-8 at N = 64.
- The theory session found (one case so far, N = 22, L = 3, chi = 4) that a fit with bond equal to chi recovers the
  state (F = 0.99999) where bond 16 gives 0.877, with held-out KL separating the two. If that holds, most of this
  map measures the cost of an oversized fit bond, not a limit of the data. This map is therefore the
  "fit bond 16" baseline; the fit-bond = chi comparison is pending.

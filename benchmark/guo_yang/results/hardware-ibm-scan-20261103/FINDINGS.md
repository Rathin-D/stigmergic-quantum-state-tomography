# IBM ibm_fez, all chain lengths and three g values (MEASURED; ibm_mixed.py, user's Mac, 2026-11-02/03)

Runs: g = -0.5 in qs-mixed (N = 80, 16, 32, 48, 64), g = 0.9 and g = -0.9 in qs-bench (N = 16, 80, 32, 48, 64).
4-site windows, bond 8, partner sizes 1, 2, 4 (two seeds), relay width 12 with early stop, final-quarter scores.
Per-N tables: g*/N*/summary.md; over N: g*/scaling.md. Open-chain windows only (see the caveat).

## Every N and g (mixed fits, chosen partner size)
- Held-out loss on 5-site windows (never fitted) beats the exact target by 0.22-0.39 per shot (g = -0.5, -0.9) and
  0.80-1.26 per shot (g = 0.9); the mixed model always beats the pure one (by 0.001-0.002 per shot).
- Correlator RMS error 0.012-0.013 at every N and g (noise floor about 0.011-0.012); pure fits 0.013-0.025.
- Energy density of the fits equals the device's measured value within 0.001-0.02 at every N and g
  (e.g. g = 0.9, N = 80: device -2.457, mixed relay -2.454).
- Relay = central on held-out data at every N; relay time 0.2-0.6 of the central fit's (sequential relay).
- Chosen partner size: 2 at most points, 4 at g = -0.5 (N = 64, 80) and g = -0.9 (N = 16, 80).
- Device noise check (2-site purity, data vs target): g = 0.9 0.61-0.71 vs 0.997 (near-product target, device
  clearly mixed); g = -0.5 0.267-0.271 vs 0.278; g = -0.9 0.252-0.253 vs 0.251 (target itself locally mixed).

## Agreement between central and relay fits (whole state; per qubit in brackets)
| N | g = 0.9 | g = -0.5 | g = -0.9 |
|---|---|---|---|
| 16 | 0.94 (0.996) | 0.86 (0.990) | 0.89 (0.993) |
| 32 | 0.86 (0.995) | 0.77 (0.992) | 0.71 (0.990) |
| 48 | 0.76 (0.994) | 0.52 (0.986) | 0.46 (0.984) |
| 64 | 0.58 (0.992) | 0.44 (0.987) | 0.27 (0.980) |
| 80 | 0.36 (0.987) | 0.22 (0.981) | 0.28 (0.984) |
Per qubit the fits agree at 0.98-0.996 at every size; the whole-state agreement falls with N as any per-qubit
difference compounds.

## Fidelity with the target (mixed fits, per qubit) and the ring caveat
g = 0.9: 0.94 (N = 16) to 0.89 (N = 80); g = -0.5: 0.85-0.88; g = -0.9: 0.83-0.88.
CAVEAT (mixed-sim-ibm-20261103): open-chain windows cannot fix the ring's closing link; in simulation this caps the
mixed fit's overlap with a ring state at 1/4 even for perfect data. These per-qubit numbers are therefore biased
low by up to a factor 0.25^(1/N) (0.917 at N = 16, 0.983 at N = 80) and are NOT a measure of the device's
preparation fidelity. Using windows across the closing link (a ring-aware fit) would remove this.

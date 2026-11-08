# Ising g-scan on the Mac (SIMULATED), partial: g = 1 (N = 64-4,096) and g = 1.25 (N = 64-1,024)

2-site exact data, bond 16, stretch width 12, Mac (14 cores), run shared the machine with the IBM ring fits, so wall
times are upper bounds. Tables: `g1.md`, `g1.25.md`. (g = 1.5 to N = 1,024: `../scaling-mac-ising-g1.5-20261103`.)

- Critical chain (g = 1) is clearly harder: per-site fidelity 0.9965 (N = 64) and 0.9930-0.9940 (N = 256-4,096), vs
  0.99967-0.99979 at g = 1.25 and 0.9999 at g = 1.5. Its excess training loss is 1.2-2.3e-6 (vs about 1e-7 off
  criticality), so part of the loss may be optimizer convergence; held-out KL 1.2-2.3e-4.
- Reading (to be checked by the theory session): the ground state of a nearest-neighbour Hamiltonian is fixed by its
  2-site windows, but the closeness bound scales with 1/gap, and the gap closes at g = 1, so the data constrain the
  state only weakly there.
- At g = 1 the relay is slightly better than the central fit at every N >= 256 (per site 0.99399 vs 0.99301 at
  N = 1,024).
- Speed-up vs relay-1 on 14 cores: 4.5x (g = 1) and 5.9x (g = 1.25) with 12 stitchers at N = 1,024. N = 4,096 at g = 1:
  central 11,662 s, relay-12 837 s (14x faster than central).
- Decision 2026-11-03: the paper's 1D scaling stops at N = 1,024; the N = 4,096 row is kept only as a note.

## Added 2026-11-03 20:00: g = 2 (N = 64-1,024) and g = 1.5 at N = 4,096
- g = 2 (deep in the paramagnet): per-site fidelity 0.99997-0.99998 central, 0.99992-0.99997 relay; at N = 1,024
  the relay is better than the central fit (whole-state 0.939 vs 0.896). Speed-up relay-12 vs relay-1: 5.9x.
- g = 1.5 at N = 4,096 (kept only as a note, outside the 1,000-qubit cap): central 0.999674 per site in 1,983 s,
  relay-12 0.999851 in 513 s.
- The g = 1.5 rows at N = 1,024 show "nan" fidelity (the old overflow in the scorer; the fits are fine): to be
  rescored with `scaling.py ... --g 1.5 --rescore`.
- Per-site fidelity by g at N = 1,024 (central / relay): g = 1: 0.99301 / 0.99399; g = 1.25: 0.99974 / 0.99968;
  g = 1.5: 0.999871 / 0.999872 (Brev calibration run); g = 2: 0.99989 / 0.99994. The critical point is the hard case.

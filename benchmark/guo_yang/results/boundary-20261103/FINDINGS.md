# Recovery boundary for 4-site windows, pinned (SIMULATED; overnight.py --plan boundary, user's Mac, 2026-11-02/03)

Exact data, random MPS targets, central-long fit, one start per target. Together with paper-20261102 part C
(targets 0-2) this gives 10 targets at bonds 6, 7, 8 for N = 22.

| bond | N = 22 fidelity (10 targets) | N = 40 fidelity (3 targets) |
|---|---|---|
| 5 | 0.9991-0.9993 (3, paper batch) | - |
| 6 | 0.9959-0.9979 | 0.984-0.990 |
| 7 | 0.979-0.992 | 0.924-0.935 |
| 8 | 0.900-0.970 | 0.711-0.857 |
Excess training loss 1.5e-8 to 3.4e-8 for every fit: all losses of fidelity are the data not singling out the state.
Held-out KL (5-site): bond 6 3e-6 to 1e-5, bond 7 1e-5 to 5e-5, bond 8 4e-5 to 2e-4.

Reading:
- 4-site windows at bond 7 (= 2^(L-1) - 1) reach 0.98-0.99 at N = 22, the same level as 3-site windows at bond 3
  (= 2^(L-1) - 1; 0.988-0.994). At bond 2^(L-1) both window sizes drop clearly (3-site bond 4: 0.88-0.94; 4-site
  bond 8: 0.90-0.97). So chi < 2^(L-1) marks the same point for L = 3 and 4: where the loss of fidelity turns steep.
- The boundary is gradual: fidelity falls continuously with bond (4-site, N = 22: 0.9998, 0.999, 0.997, 0.987, 0.94
  for bond 4 to 8).
- The loss grows with N faster than linearly in the number of sites at fixed bond: per-site fidelity at bond 6 is
  0.99986 at N = 22 and 0.99967 at N = 40; at bond 8 0.9973 vs 0.9914. A boundary stated as a whole-state fidelity
  threshold therefore moves to smaller bond as N grows; chi < 2^(L-1) is where the decline steepens at both sizes.

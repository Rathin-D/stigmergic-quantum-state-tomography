# Time to equal accuracy (SIMULATED), xxz-d0.5-L2-exact-w12, N = 1024

Relay (relay-12): per-site 0.990039, excess training loss 3.77e-04, 113 s. Old central fit: per-site 0.996135, excess training loss 1.64e-06, 7801 s. Times below are fit times (scoring excluded, compile included); a time is the first checkpoint at or past the goal, so it is accurate to the checkpoint spacing.

| fit | goal | by per-site fidelity (uses the true state) | by excess training loss (data only) | final per-site | final excess loss | total fit s | iterations |
|---|---|---|---|---|---|---|---|
| relay timed again here | - | - | - | 0.990039 | 3.77e-04 | 62 | 4 passes |
| polish | reach relay | 0 s | 0 s | 0.994336 | 2.55e-06 | 2283 | 5951 |
| polish | reach old central | not reached | not reached | 0.994336 | 2.55e-06 | 2283 | 5951 |
| central | reach relay | 500 s | 200 s | 0.996135 | 1.64e-06 | 7488 | 20000 |
| central | reach old central | 7488 s | 7488 s | 0.996135 | 1.64e-06 | 7488 | 20000 |

Reading:
- Speed-up at the relay's accuracy: central needs 500 s to reach what the relay reached in 62 s -> 8.1x.
- Relay + polish to the old central fit's accuracy: 62 s + not reached.
- All times in this table come from one session on one machine (keep it otherwise idle).

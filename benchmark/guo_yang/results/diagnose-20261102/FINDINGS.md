# Diagnosis, 2026-11-02: random bond-4 states are limited by missing information at 3-site windows

SIMULATED. Mac run (qs-diag clone, commit 5fc0607), 40 jobs, all ok, 2 h 4 min. N = 22, exact data, 10 independent
random complex bond-4 targets, one start each, 300 iterations per turn, 40 passes. Per-run numbers: data.txt.
Excess training loss = fit's objective minus the true state's objective on the same data (truth's own loss about
1.95 nats at L = 3, 2.59 at L = 4). Held-out = mean KL on (L+1)-site data never used in fitting.

| data | method | fidelity mean (min-max) | excess training loss (max) | held-out KL mean |
|---|---|---|---|---|
| 3-site | central (converged) | 0.876 (0.783-0.950) | 4.7e-8 | 3.7e-4 |
| 3-site | relay, width 6 | 0.825 (0.747-0.906) | 4.1e-8 | 4.2e-4 |
| 3-site | relay, width 12 | 0.826 (0.650-0.928) | 7.2e-8 | 4.4e-4 |
| 4-site | central (converged) | 0.9997 (0.9995-0.9998) | 1.8e-8 | 4.8e-7 |
| 4-site | relay, width 6 | 0.9967 (0.9952-0.9978) | 1.7e-7 | 3.3e-6 |
| 4-site | relay, width 12 | 0.9979 (0.9961-0.9990) | 1.9e-7 | 3.1e-6 |

1. With 3-site data every fit, central and relay, reproduces the data as well as the true state does (excess loss
   at most 7e-8 against a loss of 1.95) yet has fidelity 0.65-0.95. The 3-site data are explained equally well by
   many different states; they mispredict 4-site data (held-out KL 2e-4 to 7e-4). This is missing information
   (practical non-identifiability), not a stuck optimizer.
2. With 4-site data the same targets are recovered almost exactly: central 0.9995-0.9998 on all 10, relay 0.995-0.999.
3. The relay's large random-state gap at 3-site data (0.05 mean, up to 0.2) is therefore not a cooperation
   failure: both methods land on data-equivalent wrong states, and which one depends on the path. Once the data
   determine the state (4-site), the relay is within 0.002-0.003 of the central fit (all 10 targets).
4. Consistent with the standard counting rule for injective MPS: windows of L sites with 2^L >= chi^2 (here
   2^4 = 16 = 4^2) fix the state. Prediction for step 4 (3-site data): random bond 2 (8 >= 4) recovered well,
   random bond 8 (8 < 64) not.
5. Bears on the review: full first-order Jacobian rank at 3 sites (Hans's 50-qubit check) does not prevent this;
   the data can still be satisfied equally well by far-apart states. Also likely explains Hans's 50-qubit
   random-state relay collapse (3-site data).
6. Cost: 4-site data need 81 measurement patterns instead of 27.

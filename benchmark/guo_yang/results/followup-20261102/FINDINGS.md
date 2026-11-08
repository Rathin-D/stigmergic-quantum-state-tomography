# Follow-up batch (second review), 2026-11-02: fixed total budget and threshold targets

SIMULATED. Mac run (qs-diag clone, commit a58baa7), 59 jobs, none failed, about 2 h. Central fit only (20,000-
iteration cap), N = 22, every fit scored with excess training loss and held-out KL. Summary: overnight-summary.md.

## F1: 3-site vs 4-site windows at the SAME total number of copies (27 x 3c = 81 x c)
| state | total copies | 3-site windows: fidelity mean (min-max) | 4-site windows |
|---|---|---|---|
| random bond 4 (5 targets) | 81,000 | 0.715 (0.643-0.756) | 0.845 (0.815-0.863) |
| random bond 4 (5 targets) | 810,000 | 0.852 (0.756-0.887) | 0.944 (0.934-0.953) |
| quench t = 1.5 (3 starts) | 81,000 | 0.191 (0.182-0.200) | 0.810 (0.810-0.811) |
| quench t = 1.5 (3 starts) | 810,000 | 0.581 (0.557-0.594) | 0.912 (0.911-0.913) |
4-site windows win at equal cost in every case, by 0.09-0.13 (random) and 0.33-0.62 (quench). The advantage of
larger windows is not an artefact of giving them more data. The t = 1.5 quench is recovered once 4-site windows
are used (0.91 at 810,000 copies), so its failure with 3-site data was missing information.

## F2: threshold, exact data, 7 more independent random targets per point (targets 3-9)
| windows | bond | 2^L vs bond^2 | fidelity mean (min-max) | held-out KL mean |
|---|---|---|---|---|
| 3-site | 2 | 8 >= 4 | 1.0000 (0.9999-1.0000) | 4e-8 |
| 3-site | 3 | 8 < 9 | 0.990 (0.985-0.996) | 2e-5 |
| 3-site | 4 | 8 < 16 | 0.860 (0.783-0.950) | 4e-4 |
| 4-site | 4 | 16 = 16 | 0.9997 (0.9995-0.9998) | 5e-7 |
| 4-site | 5 | 16 < 25 | 0.9992 (0.9985-0.9994) | 1e-6 |
Every fit matches the data as well as the truth (excess loss <= 2e-8), so all differences are about whether the
data single out the state.
- The counting rule 2^L >= bond^2 is NOT the recovery boundary: bond 3 with 3-site windows (0.990) and bond 5 with
  4-site windows (0.9992) are recovered although they break it. Consistent with the reviewers' point that the count
  is necessary for injectivity, not a recovery threshold.
- The real boundary lies between bond 3 and 4 for 3-site windows; for 4-site windows above 5. The paper batch
  (part C: bond 6 and 8 with 4-site windows) will locate it. Two candidate rules to test: bond^2 < 2^(L+1)
  (predicts 4-site failure at bond 6) or bond <= 2^(L-1) - 1 (predicts failure at bond 8).
- Recovery degrades gradually (bond 3: small ambiguity, held-out KL 2e-5) rather than switching off sharply.

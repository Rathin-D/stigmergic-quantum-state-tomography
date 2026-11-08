SIMULATED. Guo-Yang Fig. 3 setting, 2-site windows, eps = 0.01, partner size 2, bond 16, exact data. f = their normalized Hilbert-Schmidt fidelity. 'train excess' = training likelihood loss minus the true state's (data only). Tight = gtol 1e-12, ftol 1e-15. rdm = their loss (squared distance of 2-site density matrices). Guo-Yang values read off their Fig. 3 (+-0.002).

| N | noise | variant | f | Guo-Yang f | purity fit / truth | train excess | held-out KL | iterations | stop reason | s |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | DP | data | 0.97332 | 0.988 | 0.8528 / 0.8188 | 1.35e-10 | 2.64e-04 | 453 | CONVERGENCE: RELATIVE REDUCTION OF F <=  | 20 |
| 10 | DP | data-tight | 0.97331 | 0.988 | 0.8528 / 0.8188 | 1.07e-13 | 2.64e-04 | 700 | CONVERGENCE: RELATIVE REDUCTION OF F <=  | 25 |
| 10 | DP | rand0-tight | 0.98425 | 0.988 | 0.8142 / 0.8188 | 7.75e-14 | 8.18e-05 | 589 | CONVERGENCE: RELATIVE REDUCTION OF F <=  | 24 |
| 10 | DP | rdm-plus | 0.98495 | 0.988 | 0.7560 / 0.8188 | 2.00e-15 | 6.70e-05 | 523 | CONVERGENCE: RELATIVE REDUCTION OF F <=  | 23 |

Choosing among the variants. By training loss: uses only the 2-site data, but when every fit reproduces the data (training excess near 0) this choice is noise. By held-out KL: needs 3-site data (extra measurements, not in Guo-Yang's 2-site budget). The spread of f over variants that all fit the data shows how far the 2-site data leave the state undetermined.

| N | noise | chosen by training loss | chosen by held-out 3-site KL | f range over variants | highest f (uses truth) | Guo-Yang f |
|---|---|---|---|---|---|---|
| 10 | DP | rdm-plus 0.98495 | rdm-plus 0.98495 | 0.97331 - 0.98495 | rdm-plus | 0.988 |

# Why we are behind Guo-Yang with 2-site windows (SIMULATED)

Script: `gy_l2_starts.py` (commit after 552190e). Question: same states and same 2-site data, yet Guo-Yang's Fig. 3
gives f = 0.956 (depolarizing, N = 20) and we get 0.918. The methods differ in tolerance, start and loss; the
script changes one at a time.

## Preview (cloud machine, 2 cores, N = 10, depolarizing eps = 0.01, 4 of the 7 variants; full run on the Mac to come)
`preview-N10-DP-cloud.md`.

| variant | f | training excess (2-site data) | held-out KL (3-site) | purity fit / truth |
|---|---|---|---|---|
| data-built start (as before) | 0.97332 | 1.4e-10 | 2.6e-04 | 0.853 / 0.819 |
| data-built start, tight tolerance | 0.97331 | 1.1e-13 | 2.6e-04 | 0.853 / 0.819 |
| random start, tight | 0.98425 | 7.8e-14 | 8.2e-05 | 0.814 / 0.819 |
| their loss + product start, tight | 0.98495 | 2.0e-15 | 6.7e-05 | 0.756 / 0.819 |
| Guo-Yang Fig. 3 | 0.988 | | | |

- Tolerance is not the cause (0.97332 vs 0.97331).
- Every fit reproduces the 2-site data essentially exactly (training excess 1e-10 to 1e-15), yet f ranges from
  0.973 to 0.985 depending on the start. So 2-site data do NOT determine this noisy state: there is a family of
  states that all fit it, and the start decides which one the fit lands on. Our data-built start lands on a worse
  member; random or product starts land closer to the truth (and close to Guo-Yang's 0.988).
- Choosing by training loss cannot separate these fits (all near zero). The held-out 3-site error does rank them
  in the same order as f (2.6e-4 > 8.2e-5 > 6.7e-5), but it needs 3-site measurements, which are not in Guo-Yang's
  2-site budget.
- Link to the paper's identifiability section: this is a direct, measured example of non-identifiability from
  2-site data, and of the held-out check flagging it.

## Full run (second Mac, ctparies, 2026-11-04, 6 min): all 7 variants, N = 10 and 20, four channels
Summary table from the end of the log (the full per-variant table is in experiments/runs/gy-l2-starts/summary.md
on that Mac; only its last rows were copied here).

| N | noise | chosen by training loss | chosen by held-out 3-site KL | f range over the 7 variants | highest f (uses truth) | Guo-Yang f (read off) |
|---|---|---|---|---|---|---|
| 10 | DP | rdm-data 0.97040 | rdm-plus 0.98496 | 0.97040 - 0.98496 | rdm-plus | 0.988 |
| 10 | BF | rdm-data 0.98232 | rdm-plus 0.98490 | 0.98232 - 0.98533 | rand0-tight | - |
| 10 | AD | rdm-plus 0.98773 | rand0-tight 0.98921 | 0.98715 - 0.98928 | rand1-tight | - |
| 10 | PD | rdm-plus 0.99417 | rdm-data 0.99465 | 0.99285 - 0.99501 | rand0-tight | - |
| 20 | DP | rdm-data 0.91549 | rdm-plus 0.92915 | 0.91381 - 0.93582 | rand0-tight | 0.956 |
| 20 | BF | rdm-data 0.93426 | rdm-plus 0.92828 | 0.92118 - 0.93722 | rand1-tight | 0.956 |
| 20 | AD | rdm-plus 0.96092 | rand0-tight 0.95667 | 0.95588 - 0.96092 | rdm-plus | 0.969 |
| 20 | PD | rdm-plus 0.97574 | data-tight 0.97219 | 0.97183 - 0.97899 | rand0-tight | 0.978 |

N = 20, PD, all variants (from the log): data-tight 0.97219, plus-tight 0.97636, rand0-tight 0.97899, rand1-tight
0.97520, rdm-data 0.97211, rdm-plus 0.97574; training excess 1e-14 to 3e-12 for all.

Reading (negative first):
- At N = 20 the gap to Guo-Yang is NOT closed for depolarizing and bit flip: best of all 7 variants 0.936 and 0.937
  vs their 0.956; the held-out choice gives 0.929 / 0.928. Amplitude damping now has results (0.956-0.961 vs their
  0.969; before, the start-up failed). Phase damping is level (0.972-0.979 vs 0.978).
- At N = 10 the preview holds: other starts close most of the gap (depolarizing 0.985 vs 0.988).
- Every variant reproduces the 2-site data almost exactly, and f varies by up to 0.02 between them: the 2-site data
  leave the noisy state undetermined, and the start (not the loss or the tolerance) decides most of the spread.
  Training loss cannot choose (all near zero); the held-out 3-site error chooses better than training loss in 5 of 8
  cases but needs extra measurements.
- What remains different from Guo-Yang is their optimizer (local gradient steps per tensor) and possibly its
  implicit preference among the equally good fits; not tested (data freeze).
- Paper: supplement table; the main-text sentence stays "with 2-site windows we are behind them", now with the range
  0.92-0.94 vs 0.956 (depolarizing, N = 20) across starts and losses.

## Average of the equally good fits (second Mac, 2026-11-04; `gy_l2_average.py`, uses the saved fits only)
Rule fixed before looking at the truth: equal-weight average of ALL saved fits (they all reproduce the 2-site data
almost exactly; the set of states that agree with the data is convex, so the average agrees too). The
"non-data starts" column is a subset chosen after the N = 10 preview; report it only as secondary.

| N | noise | fits | f of each fit (min - max) | f of the average, all fits | f, average of non-data starts | purity avg / truth | Guo-Yang f |
|---|---|---|---|---|---|---|---|
| 10 | DP | 7 | 0.97040 - 0.98496 | 0.98511 | 0.98597 | 0.8056 / 0.8188 | 0.988 |
| 10 | BF | 7 | 0.98232 - 0.98533 | 0.98567 | 0.98604 | 0.8010 / 0.8204 | - |
| 10 | AD | 7 | 0.98715 - 0.98928 | 0.98863 | 0.98894 | 0.8940 / 0.9048 | - |
| 10 | PD | 7 | 0.99285 - 0.99501 | 0.99584 | 0.99575 | 0.9586 / 0.9512 | - |
| 20 | DP | 7 | 0.91381 - 0.93582 | 0.94025 | 0.93591 | 0.6602 / 0.6704 | 0.956 |
| 20 | BF | 7 | 0.92118 - 0.93722 | 0.93776 | 0.93559 | 0.6660 / 0.6732 | 0.956 |
| 20 | AD | 4 | 0.95588 - 0.96092 | 0.96082 | 0.96082 | 0.7874 / 0.8188 | 0.969 |
| 20 | PD | 7 | 0.97183 - 0.97899 | 0.97764 | 0.97841 | 0.9403 / 0.9048 | 0.978 |

Reading (negative first):
- The gap to Guo-Yang at N = 20 is NOT closed: depolarizing 0.940 vs 0.956, bit flip 0.938 vs 0.956, amplitude
  damping 0.961 vs 0.969. Phase damping is level (0.978 vs 0.978).
- But averaging is the best no-truth rule we have: the average of all fits is better than EVERY single fit in 5 of
  8 cases (N = 10 DP, BF, PD; N = 20 DP, BF) and within 0.0015 of the best single fit in the other 3. At N = 20
  depolarizing it roughly halves the gap: 0.918 (one data-built start) -> 0.940 (average), vs 0.956.
- The average's purity is closer to the truth's than the single fits' (e.g. N = 20 DP 0.660 vs 0.670): averaging
  mixes the directions the data do not fix, which is what the true noisy state also does.
- Paper (supplement, one sentence in the main text): "With 2-site windows the data leave the noisy state
  undetermined; averaging fits that reproduce the data gives f = 0.940 (depolarizing, N = 20) vs 0.956 for
  Guo-Yang; with 4-site windows our fits are better on all four channels." Data freeze: no further 2-site work.

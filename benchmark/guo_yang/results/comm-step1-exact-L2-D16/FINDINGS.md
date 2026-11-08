# Communication test step 1, exact data, N = 22: reading (2026-11-01)

SIMULATED, exact two-site data, critical Ising chain, 5 seeds. Script comm_test.py at a4dcbaa.

1. References agree: original relay 0.9848, metered full relay 0.9834 (within seed spread). The Schmidt-gauge
   rewrite does not change the result. Reproduces the earlier --relay-test value (0.985).
2. Messages matter: with no weights (rank 0) fidelity collapses to 0.06; one weight gives 0.56.
3. Threshold: 4 weights (rank 4, loss 0.0024) or 16-bit numbers (loss 0.0000) stay within 0.005 of full.
   Rank 2 and 3 lose about 0.01 on average, with wide seed spread (rank 2: 0.936-0.984).
4. 8-bit and 4-bit messages fail on some seeds only (min 0.82) while others reach 0.98: the mean is pulled by
   outliers. Needs per-seed / median look (now printed).
5. C_min = 17,920 boundary bits over 200 turns, about 45 bits per message. Boundary messages are only 0.2%
   of all traffic (7.86 M bits); the tensors sent to and from each stitcher dominate. Communication savings
   therefore have to come from the tensors (next step), not the boundary summaries.
6. Not yet tested: whether loss follows the weight actually dropped. The table compared with the target's
   middle cut, which is not where messages are sent, and the model's own weights at those cuts were not logged.
   The script now logs the message error (trace distance, = dropped weight for rank cuts) per message and the
   target's dropped weight at every message cut. Rerun (about 3 min) to test the hypothesis.
7. Caveat: the model bonds are 3-5, so rank 3 and 4 only truncate the few cuts with bond 4-5.

Status: partial go. A clear threshold exists (needs 2-4 weights, 16 bits); quantitative link to dropped
weight still open.

## Follow-up changes (2026-11-01, after external review)

Added: precision 10/12/14 bits; rank and precision cut together (rank 3/4 x 8/12/16 bits); paired per-seed
loss (same seed = same start) with worst seed and count of seeds losing more than delta; a robust C_min
(every seed within delta). Bits stay a modelled payload (values x bits + kept indices), labelled as such.

Smoke test only (N = 10, 1 pass, 10 iterations, 2 seeds; not a result): 8-bit and 10-bit messages gave
identical fidelities seed for seed, and rank 3/4 at 8 bits matched them exactly, while 12 bits was fine.
Hypothesis to check on the real run: the failures come from very small weights rounding to zero (the 8- and
10-bit formats cannot represent numbers below about 1.5e-5), i.e. range, not rounding precision.

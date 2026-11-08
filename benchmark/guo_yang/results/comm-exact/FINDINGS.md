# Comm step 1 with the fixed version (original gauge): reading, 2026-11-01

Covers results/comm-exact, comm-shots1000, comm-shots100000. SIMULATED, N = 22 critical Ising, two-site data,
5 seeds, 40 passes, commit d51d112. Earlier folders (*-schmidt, comm-step1-exact-L2-D16) are superseded.

1. Fix confirmed: full = original in all three (0.9847/0.9848, 0.8741/0.8738, 0.9871/0.9874).
2. Threshold, clean and in order now. Exact data: rank 0/1/2/3/4 loss 0.82 / 0.52 / 0.019 / 0.0001 / 0;
   4-bit 0.022; 8 bits and up 0. 100k shots: 0.88 / 0.73 / 0.013 / 0.0007 / 0; 4-bit 0.015; 8 bits and up 0.
   The 8-bit failures seen before were an artefact of the Schmidt-gauge version.
3. Candidate law: for rank cuts with loss above the noise, paired loss / mean message error = 6.2 (exact r2),
   5.9 / 5.8 / 7.5 (1000 shots r2/r3/r4), 5.8 / 4.0 (100k r2/r3). About 6 across three data sets, i.e. about
   1.2 x (5 message cuts x weight dropped per message). It saturates for large drops (ranks 0-1).
   Hypothesis: loss ~ sum over cuts of the weight dropped, the relay analogue of the MPS truncation bound
   1 - F <= 2 x sum of discarded weights. Test: change the number of cuts (stretch width, N).
4. Rounding is much cheaper than dropping: 8-bit messages have about the same message error (1.6e-3) as rank 2
   but cost 10-30x less (loss/error 0.2-0.5). Losing a Schmidt direction is what hurts; small relative errors
   in the weights barely matter. 4-bit (error-to-loss ratio 1.3-3) also zeroes weights below about 0.004.
5. C_min (mean within 0.005): exact 8,400 bits = about 26 bits per message (3 weights x 8 bits);
   100k shots 9,840 = about 31 bits per message. No sign that shot noise lowers the bits needed per weight:
   8 bits are needed and enough in all cases; the count follows the number of weights the model uses.
6. 1000 shots: bonds grow to 7-9 (so ranks cut much more), but seed-to-seed noise is 0.01-0.02, larger than
   delta; some compressed arms beat full by 0.008. C_min there is not reliable without more seeds.
7. Boundary messages remain under 0.2% of all traffic.

Status of go/no-go: GO, in the form "loss tracks the weight dropped, about 6x, across data sets".

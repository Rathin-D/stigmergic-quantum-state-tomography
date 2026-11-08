# Law test (number of message cuts), exact data: reading 2026-11-01

paired loss / (cuts x mean message error), rank 2: 2.09 (5 cuts, N22 w6), 0.52 (11 cuts, N22 w4), 4.24 (12 cuts, N50).
Plain loss / message error, rank 2: 10.5, 5.7, 51. Neither is constant: the 'about 6x' pattern from 5 seeds does
not survive 10 seeds and other cut counts. With 10 seeds, rank 2 at N22 w6 loses 0.046 (worst seed 0.158), not
0.019: large seed-to-seed spread.

What holds: a threshold. 3 weights per message are enough at N22 w6 (loss 0.0002) and N50 (0.0004); at w4, 3
weights still lose 0.007 (4/10 seeds beyond 0.005).

Caveats: the averaged message error is a poor predictor when cuts differ a lot (N50 model bonds are 2 in the
middle, 3-5 near the ends, so most messages are untouched and the average is diluted). The relay itself is
weaker with narrow stretches (w4 0.975 vs w6 0.985) and much weaker at N50 (0.854; the data-built start uses
bond 2 in the middle while the target needs about 4). Step 2 (bond growth) is needed before the law can be
tested properly. Per-cut errors (not averaged) should be logged next.

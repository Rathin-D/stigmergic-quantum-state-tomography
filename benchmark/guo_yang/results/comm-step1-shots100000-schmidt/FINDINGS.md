# Comm step 1, 100,000 shots per pattern, Schmidt-gauge version: reading (2026-11-01)

1. Gauge artefact: Hans's original relay 0.9874 beats the Schmidt-form "full" relay 0.9759 on every seed
   (gap 0.0115; with exact data the gap was 0.0014, within spread). Rewriting the shared chain each turn changes
   the optimizer's path and costs accuracy under shot noise. Fixed: --gauge original (now default) keeps Hans's
   gauge and converts only the compressed message; uncompressed it equals Hans's message to 1e-16, and the
   smoke test gives full = original exactly. All conclusions below are relative to the Schmidt "full" and must
   be re-checked with the fixed version.
2. Rank: losses 0.37 / 0.023 / 0.0096 / 0.0000 for 1 / 2 / 3 / 4 weights, against target weight dropped at the
   message cuts 0.70 / 8.8e-3 / 1.3e-3 / 3.5e-5. Loss falls more slowly than dropped weight from 2 to 3 weights,
   then vanishes at 4. Not a simple proportional law. Rank 4 is trivially full at most cuts: model bonds are 4.
3. Precision: 8 bits enough here (loss -0.0002), 4 bits not (0.05). With exact data 8 bits failed on some seeds;
   consistent with the hypothesis that tiny weights rounding to zero, not precision, caused those failures.
4. C_min about 34 bits per message (10,880 bits over 320 messages), vs about 56 with exact data.
5. Noise floor: the smoke test of the fixed version shows tiny message changes move the result by about
   +-0.002 (optimizer path sensitivity). delta = 0.005 is only about 2x this floor; use paired seeds.

## Second run, same version plus paired/finer arms (2026-11-01, folder reused, old arms resumed)

Non-monotonic: 10 bits (paired loss 0.0125, one seed 0.917) is worse than 8 bits (-0.0002); rank 4 at 16 bits
(loss 0.005, 3/5 seeds beyond delta, message error 1.6e-5) is worse than rank 4 at 64 bits (0.0000). Losses of
0.005-0.01 appear at message errors around 1e-5, so in this version, below about 1e-3 message error, the outcome
is set by optimizer path sensitivity, not by information. Recheck with --gauge original.

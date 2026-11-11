# Historical quench fit dimensions, 4 November 2026

SIMULATED exact Born probabilities. The original scan used seed 0 for the pure fits. The [historical audit](historical-audit.json) records the requested cap and every actual bond for each fitted chain, along with the SHA-256 of the [original overnight summary](../../../../../../benchmark/guo_yang/results/quench-20261104/overnight-summary.md). All 18 jobs requesting cap 32 used actual bonds at most 16. The supplement omits those jobs from the exact-data quench table.

From the repository root, verify the audited dimensions against the original per-job bond lists:

```bash
python paper/revision/verify_evidence.py
```

The original plan is `python benchmark/guo_yang/overnight.py --hans core --plan quench` with the manuscript's core installed. The overnight summary names each original run folder in its last column. The archived per-job dimension lists suffice to repeat the audit.

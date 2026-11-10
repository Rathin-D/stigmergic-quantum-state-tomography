"""Build a scoped supplemental table from frozen validation-selected outcomes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
rows = json.loads((ROOT / 'paper/revision/results/integrated-20261110/summary.json').read_text())['trials']
lookup = {(r['case'], r['arm']): r for r in rows}
lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
         r'\begin{tabular}{lrrrr}', r'\hline',
         r'Case & Central blocks & Fixed relay & Full record & Gate hybrid \\', r'\hline']
for case, label in [('integrable', 'Integrable'), ('chaotic', 'Nonintegrable'), ('gapped_complex', 'Gapped complex')]:
    values = [lookup[case, arm]['fidelity'] for arm in ['central_block', 'fixed_relay', 'joint', 'adaptive']]
    lines.append(label + ' & ' + ' & '.join(f'{v:.6f}' for v in values) + r' \\')
lines += [r'\hline', r'\end{tabular}',
          r'\caption{Separate finite-shot N32 development screen: validation-selected whole-state squared fidelity, fixed maximum bond 8, and a 240-process-CPU-second ceiling per arm. The gate declines refinement in all three cases; it is not a global certificate. Two quench training acquisitions are replayed, with fresh validation/test; the complex gapped control is new. These are one-acquisition development cases, not independent target replications.}',
          r'\end{table}']
(ROOT / 'manuscript/revision_integrated.tex').write_text('\n'.join(lines) + '\n')

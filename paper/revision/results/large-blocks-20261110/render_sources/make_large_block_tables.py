"""Render manuscript tables directly from the frozen large-block result bundle."""

import argparse
import json
import math
from pathlib import Path

LABELS = {"whole": "Whole chain", "full_blocks": "Full-objective blocks",
          "live_blocks": "Cached live blocks", "serial_relay": "Serial relay",
          "parallel_relay": "Two-worker relay"}


def scientific(value, log_value=None):
    if value == 0 and log_value is not None:
        exponent = math.floor(log_value / math.log(10))
        mantissa = f"{math.exp(log_value - exponent * math.log(10)):.2f}"
    else:
        mantissa, exponent = f"{value:.2e}".split('e')
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def generate(root, output):
    data = json.loads((root / "summary.json").read_text())
    checks = json.loads((root / "crosschecks.json").read_text())
    rows = sorted(data["rows"], key=lambda r: (r["family"] != "ising", r["n"], list(LABELS).index(r["method"])))
    lines = [r"{\small", r"\begin{longtable}{@{}llrrrrr@{}}",
             r"\caption{Large-system central controls on one two-core allocation. SIMULATED exact two-site data, fit cap $16$, identical input and start within each case. $F$ is whole-state squared fidelity; $f=F^{1/N}$. CPU is fitting parent-plus-worker work; wall is fitting elapsed time. KL scores three-site predictions after freezing.}\label{tab-large-controls}\\",
             r"\toprule Case & Method & $F$ & $f$ & CPU (s) & Wall (s) & KL (nats) \\",
             r"\midrule\endfirsthead",
             r"\toprule Case & Method & $F$ & $f$ & CPU (s) & Wall (s) & KL (nats) \\",
             r"\midrule\endhead\bottomrule\endfoot"]
    for r in rows:
        family = "Ising" if r["family"] == "ising" else "XXZ"
        fidelity = (f"{r['whole_state_fidelity']:.6f}" if r["whole_state_fidelity"] >= 1e-4
                    else scientific(r["whole_state_fidelity"], r["log_whole_state_fidelity"]))
        lines.append(f"{family} {r['n']:,} & {LABELS[r['method']]} & {fidelity} & {r['per_site_fidelity']:.6f} & "
                     f"{r['total_cpu_seconds']:.1f} & {r['wall_seconds']:.1f} & {scientific(r['heldout_three_site_kl'])} " + r"\\")
    lines += [r"\end{longtable}", r"}"]
    pair_f = {r["case"]: r["whole_state_fidelity"] for r in checks["matched_schedule_checkpoints"]}
    pairs = [p for p in data["controlled_pairs"] if p["matching_completed_prefix"]]
    if pairs:
        lines += [r"\begin{table}[htbp]\centering\small",
                  r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
                  r"Case & Pass & Turns & $F$ & Serial (s) & Parallel (s) & Wall ratio & CPU ratio \\\midrule"]
        for pair in pairs:
            p = pair["matching_completed_prefix"]
            case = pair["case"].replace("ising", "Ising").replace("xxz", "XXZ").replace('-', ' ')
            fidelity = pair_f[pair["case"]]
            score = f"{fidelity:.6f}" if fidelity >= 1e-4 else scientific(fidelity)
            lines.append(f"{case} & {p['pass']} & {p['block_turns']} & {score} & "
                         f"{p['serial_wall_seconds']:.1f} & {p['parallel_wall_seconds']:.1f} & "
                         f"{p['serial_over_parallel_wall']:.2f} & {p['parallel_over_serial_cpu']:.2f} " + r"\\")
        lines += [r"\bottomrule\end{tabular}",
                  r"\caption{Execution control at the longest shared, fully visited pass prefix, selected from training/work metadata. Checkpoint bytes and per-block optimizer evaluations, iterations and stop reasons match. Wall ratio is serial/parallel; CPU ratio is parallel/serial. Clocks are recorded at pass evaluation, before writing that checkpoint.}",
                  r"\label{tab-matched-execution}\end{table}"]
    lines += [r"\begin{table}[htbp]\centering\small",
              r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
              r"Case & Packet (KiB) & All counts (KiB) & All tensors (MiB) & Worker RSS (MiB) & Turns \\\midrule"]
    for r in rows:
        if r["method"] == "parallel_relay":
            case = f"{'Ising' if r['family'] == 'ising' else 'XXZ'} {r['n']:,}"
            lines.append(f"{case} & {r['max_regional_packet_bytes']/1024:.2f} & {r['global_count_bytes']/1024:.2f} & "
                         f"{r['global_initial_tensor_bytes']/2**20:.2f} & {r['peak_worker_process_rss_bytes']/2**20:.1f} & "
                         f"{r['completed_updates']} " + r"\\")
    lines += [r"\bottomrule\end{tabular}",
              r"\caption{Regional input scope and measured resources. Packet size is the maximum core/halo, boundary and count array payload. Global columns describe the common coordinator input. Worker RSS is the largest recorded per-process peak, including runtime memory. Turns are all recorded block calls in the two-worker run.}",
              r"\label{tab-regional-scope}\end{table}"]
    output.write_text('\n'.join(lines) + '\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.root, args.output)

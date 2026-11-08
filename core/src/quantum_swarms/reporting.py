"""Standalone plots and local HTML for reviewing saved artifacts."""

import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def run_report(output, result, trajectory):
    global_scores = result.get("referee_global_fidelities", {})
    global_note = (
        "Global MPS referee fidelities: "
        + ", ".join(f"{k}={v:.6f}" for k, v in global_scores.items())
        + f". Stitcher update steps: {result['stitcher_update_steps']}.\n\n"
        if global_scores
        else ""
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    grid = np.array([row["pheromone"] for row in trajectory])
    image = axes[0].imshow(grid.T, origin="lower", aspect="auto", interpolation="nearest")
    axes[0].set(xlabel="Round index", ylabel="Patch window", title="Observed pheromone history")
    fig.colorbar(image, ax=axes[0], label="Pheromone")
    axes[1].plot(
        [row["shots"] for row in trajectory], [row["window_coverage"] for row in trajectory]
    )
    axes[1].set(xlabel="Measurement shots", ylabel="Visited windows", title="Coverage")
    fig.savefig(output / "trajectory.png", dpi=150)
    plt.close(fig)
    text = (
        f"# {result['strategy']} / {result['state']} / seed {result['seed']}\n\n"
        f"Qubits: {result['qubits']}; shots: {result['shots']}; "
        f"coverage: {result['window_coverage']}/{result['qubits'] - 2} windows.\n\n"
        f"Post-run referee mean patch TV: {result['referee_mean_patch_tv']:.6f} (lower is better). "
        "This measures local predictions, not global reconstruction fidelity.\n\n"
        + global_note
        + f"Diagnostic: {result['diagnostic']['verdict']}. "
        "Policies are deterministic code with seeded random choices; LLM tokens: 0.\n\n"
        "![Pheromone and coverage](trajectory.png)\n\n"
        "See config.json, provenance.json, events.jsonl, result.json and checksums.json.\n"
    )
    (output / "report.md").write_text(text)
    payload = html.escape(json.dumps(result, indent=2))
    (output / "report.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Quantum Swarm run</title>'
        "<style>body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px;"
        "background:#f5f7fb;color:#13243b}img{width:100%}pre{overflow:auto;background:white;"
        "padding:20px}a{color:#1748b6}</style><h1>Quantum Swarm experiment</h1>"
        "<p>Saved deterministic simulation. Local prediction error is separate from global fidelity.</p>"
        f'<img alt="Pheromone and measurement coverage over rounds" src="trajectory.png"><pre>{payload}</pre>'
        '<p><a href="events.jsonl">Event log</a> · <a href="provenance.json">Provenance</a></p></html>'
    )


def benchmark_report(output: Path, results):
    fields = [
        "strategy",
        "seed",
        "qubits",
        "shots",
        "window_coverage",
        "setting_coverage",
        "referee_mean_patch_tv",
        "referee_global_fidelity",
        "wall_seconds",
        "llm_tokens",
    ]
    with (output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    groups = {}
    for result in results:
        groups.setdefault(result["strategy"], []).append(result)
    summaries = {}
    for strategy, rows in groups.items():
        values = np.array([r["referee_mean_patch_tv"] for r in rows])
        summaries[strategy] = {
            "n": len(rows),
            "mean_patch_tv": float(values.mean()),
            "std_patch_tv": float(values.std(ddof=1)) if len(rows) > 1 else 0.0,
            "min_patch_tv": float(values.min()),
            "max_patch_tv": float(values.max()),
        }
        scores = [r.get("referee_global_fidelity") for r in rows]
        if all(s is not None for s in scores):
            summaries[strategy]["mean_global_fidelity"] = float(np.mean(scores))
            summaries[strategy]["std_global_fidelity"] = (
                float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
            )
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for i, (_strategy, rows) in enumerate(groups.items()):
        values = [r["referee_mean_patch_tv"] for r in rows]
        axes[0].scatter([i] * len(rows), values, alpha=0.7)
        axes[0].plot(i, np.mean(values), "k_", markersize=20)
        axes[1].scatter([i] * len(rows), [r["wall_seconds"] for r in rows], alpha=0.7)
    for axis in axes:
        axis.set_xticks(range(len(groups)), groups, rotation=25, ha="right")
    axes[0].set(ylabel="Mean local TV (lower is better)", title="Every seed and strategy mean")
    axes[1].set(ylabel="Wall time (s)", title="Measured compute cost")
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)
    global_mode = all(r.get("referee_global_fidelity") is not None for r in results)
    if global_mode:
        fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for i, (_strategy, rows) in enumerate(groups.items()):
            scores = [r["referee_global_fidelity"] for r in rows]
            axis.scatter([i] * len(rows), scores)
            axis.plot(i, np.mean(scores), "k_", markersize=20)
        axis.set_xticks(range(len(groups)), groups, rotation=25, ha="right")
        axis.set(
            ylabel="Global MPS fidelity (higher is better)", title="All seeds and strategy means"
        )
        fig.savefig(output / "global-fidelity.png", dpi=180)
        plt.close(fig)
    lines = [
        "# Equal-budget benchmark",
        "",
        "Local tomography benchmark; no global reconstruction claim.",
        "Each dot is one seed; bars mark means. Standard deviations describe seed spread, not confidence intervals.",
        "",
        "| Strategy | Seeds | Mean patch TV | Sample std |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {name} | {s['n']} | {s['mean_patch_tv']:.6f} | {s['std_patch_tv']:.6f} |"
        for name, s in summaries.items()
    )
    if global_mode:
        lines[2] = "Global MPS reconstruction benchmark with local error and measured compute."
        lines.extend(
            [
                "",
                "![Global reconstruction](global-fidelity.png)",
                "",
                "Global means and sample deviations are in summary.json; per-seed fidelities are in results.csv.",
                "Board-off selects the first scout's global candidate in advance; all private-model scores remain in raw results.",
                "Uniform/single-agent gradient steps touch the full chain; swarm steps repair local blocks. Equal step counts do not imply equal compute.",
            ]
        )
    lines.extend(
        [
            "",
            "![Comparison](comparison.png)",
            "",
            "Raw results: results.csv; per-run logs are in child directories.",
            "Board-off uses private scout estimators with a fixed first-eligible owner for each evaluation patch.",
            "The other policies share count-derived patch estimators. This ablation removes sharing and marks together;",
            "a separate marks-only ablation is needed to attribute gains specifically to stigmergy.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))

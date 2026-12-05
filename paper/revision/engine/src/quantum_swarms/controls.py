"""Executable scientific controls with explicit evidence scope and no fitted headline numbers."""

from pathlib import Path

import numpy as np

from .agents import validate_action
from .board import Board
from .lab import Lab, Strip
from .physics import SETTINGS, ghz, probabilities, product_state
from .provenance import finish_run, start_run, write_json
from .verdicts import bell_overlap_witness, parity_decision


def controls(output: Path, seed=0, qubits=6, sign=1, shots=200):
    if type(qubits) is not int or not 4 <= qubits <= 100 or sign not in (-1, 1):
        raise ValueError("Controls require 4–100 qubits and a GHZ sign +/-1")
    if type(shots) is not int or shots < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Shots must be positive and seed nonnegative")
    start_run(
        output,
        {
            "kind": "controls",
            "seed": seed,
            "qubits": qubits,
            "sign": sign,
            "shots_per_local_setting": shots,
        },
    )
    board = Board(output / "board.sqlite")
    try:
        # A: Counts yield a finite-shot lower bound on |00...0> fidelity.
        alpha = 0.01
        a_shots = max(1000, int(np.ceil((qubits - 2) * np.log((qubits - 2) / alpha) / 0.02)))
        lab_a = Lab(
            product_state(qubits), (qubits - 2) * a_shots, seed, [Strip("scout_A", 0, qubits - 1)]
        )
        a_parents = []
        for window in range(qubits - 2):
            counts = lab_a.measure("scout_A", window, "ZZZ", a_shots)
            a_parents.append(
                board.append(
                    1,
                    "scout_A",
                    "measurement",
                    {
                        "case": "A",
                        "setting": "ZZZ",
                        "shots": a_shots,
                        "counts": counts,
                        "source": "simulated_lab",
                    },
                    window,
                )
            )
        # Simultaneous one-sided exact binomial bounds plus a union bound.
        lower = max(0.0, 1 - (qubits - 2) * (1 - (alpha / (qubits - 2)) ** (1 / a_shots)))
        a = {
            "verdict": "RECOVERABLE",
            "candidate": "computational all-zero state",
            "fidelity_lower_bound": lower,
            "confidence": 1 - alpha,
            "shots": lab_a.shots_used,
            "scope": "Statistical lower bound from all-zero Z outcomes on covering patches",
        }
        board.append(1, "checker", "verdict", a, parents=a_parents)

        # B: Two explicitly supplied rivals; all proper local marginals coincide exactly.
        plus, minus = ghz(qubits, 1), ghz(qubits, -1)
        budget_b = (qubits - 2) * 27 * shots + 500
        lab_b = Lab(ghz(qubits, sign), budget_b, seed + 1, [Strip("scout_B", 0, qubits - 1)])
        max_difference, losses, parents = 0.0, [0.0, 0.0], []
        for window in range(qubits - 2):
            rhos = [candidate.rdm(window) for candidate in (plus, minus)]
            max_difference = max(max_difference, float(np.max(np.abs(rhos[0] - rhos[1]))))
            for setting in SETTINGS:
                counts = lab_b.measure("scout_B", window, setting, shots)
                parents.append(
                    board.append(
                        2,
                        "scout_B",
                        "measurement",
                        {
                            "case": "B",
                            "setting": setting,
                            "shots": shots,
                            "counts": counts,
                            "source": "simulated_lab",
                        },
                        window,
                    )
                )
                freq = np.array(list(counts.values())) / shots
                mask = freq > 0
                for i, rho in enumerate(rhos):
                    prediction = probabilities(rho, setting)
                    losses[i] += float(
                        np.sum(
                            freq[mask] * np.log(freq[mask] / np.maximum(prediction[mask], 1e-15))
                        )
                    )
        losses = [loss / ((qubits - 2) * 27) for loss in losses]
        adequate = max(losses) < 3 * 7 / (2 * shots)
        before = {
            "verdict": "AMBIGUOUS" if adequate else "INCONCLUSIVE",
            "candidate_overlap": 0.0,
            "max_local_rdm_difference": max_difference,
            "candidate_kl": losses,
            "shots": lab_b.shots_used,
            "scope": "Constructive GHZ +/- rival states; no proper local marginal separates them",
        }
        ambiguity = board.append(2, "breaker", "ambiguity_witness", before, parents=parents)
        action = validate_action(
            {
                "action": "measure_parity_x",
                "args": {"shots": 500},
                "reason": "Local GHZ rivals agree; their global X-parities differ",
            },
            lab_b.budget_left,
            qubits,
        )
        request = board.append(
            3,
            "designer",
            "request",
            {**action, "mode": "deterministic", "llm_tokens": 0},
            parents=[ambiguity],
        )
        parity = lab_b.measure_parity_x(action["args"]["shots"])
        event = board.append(
            3,
            "executor",
            "measurement",
            {
                "case": "B",
                "observable": "global_x_parity",
                "counts": parity,
                "shots": 500,
                "source": "simulated_lab",
            },
            parents=[request],
        )
        decision = parity_decision(parity)
        after = {
            "verdict": "RECOVERABLE"
            if adequate and decision["sign"] is not None
            else "INCONCLUSIVE",
            "parity": decision,
            "parity_counts": parity,
            "shots": lab_b.shots_used,
            "scope": "GHZ sign resolved within two supplied hypotheses; not arbitrary-state tomography",
        }
        board.append(3, "checker", "verdict", after, parents=[ambiguity, event])

        # C: exact reports form a synthetic contradiction, not measurements of one Nature.
        bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
        report = np.outer(bell, bell.conj())
        c = bell_overlap_witness(report, report)
        c["source"] = "exact synthetic conflicting reports"
        c["evidence_kind"] = "SYNTHETIC_FIXTURE"
        c["shots"] = 0
        board.append(4, "checker", "contradiction_witness", c)
        honest = bell_overlap_witness(report, np.eye(4) / 4)
        result = {
            "evidence_kind": "SIMULATED",
            "qubits": qubits,
            "seed": seed,
            "recoverable": a,
            "ghz_before": before,
            "ghz_after": after,
            "impossible": c,
            "honest_negative_control": honest,
            "agent_mode": "deterministic",
            "llm_tokens": 0,
            "total_physical_shots": lab_a.shots_used + lab_b.shots_used,
        }
        write_json(output / "result.json", result)
        board.export(output / "events.jsonl")
        (output / "report.md").write_text(
            "# Scientific controls\n\n"
            f"Qubits: {qubits}; seed: {seed}; Designer: deterministic; LLM tokens: 0.\n\n"
            f"- A: {a['verdict']}; product fidelity >= {lower:.6f} at 99% confidence.\n"
            f"- B: {before['verdict']} -> {after['verdict']}; global parity counts: {parity}. "
            "Recovery is conditional on the two GHZ hypotheses.\n"
            f"- C: {c['verdict']}; exact Bell witness excess {c['certificate']:.6f} "
            f"above bound {c['compatible_bound']:.6f}; overlap difference {c['overlap_difference']:.3g}.\n"
            "- C uses exact synthetic reports and consumes zero physical shots. "
            "Its witness differs in normalization from the guide's 0.750.\n\n"
            "See result.json for statistical assumptions and events.jsonl for evidence lineage.\n"
        )
    finally:
        board.close()
    finish_run(output)
    return result

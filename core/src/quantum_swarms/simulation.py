"""Sequential executor for autonomous local policies; no hidden scores during decisions."""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .agents import STRATEGIES, select_measurement
from .board import Board
from .lab import Lab, MeasurementPort, Strip, home_strips
from .model import PatchModel, fit_pure_state
from .physics import SETTINGS, make_state, probabilities
from .provenance import finish_run, start_run, write_json
from .verdicts import diagnose_fits


@dataclass(frozen=True)
class Config:
    state: str = "ising"
    qubits: int = 6
    strategy: str = "stigmergic"
    seed: int = 0
    state_seed: int = 1729
    rounds: int = 30
    measurements_per_round: int = 5
    shots: int = 200
    evaporation: float = 0.2
    floor: float = 0.05
    deposit_scale: float = 10.0
    noise_gate: float = 1.0
    readout_error: float = 0.0
    faulty_actor: str = "scout_B"
    fit_restarts: int = 0
    fit_steps: int = 80
    model_backend: str = "local"
    bond_dimension: int = 4
    stitchers: int = 3
    repair_steps: int = 8
    learning_rate: float = 0.03
    repair_schedule: str = "local"
    # Hybrid replaces individual stitcher calls N, 2N, ... with global repairs.
    global_repair_every: int = 5
    rng_scheme: str = "split_v1"

    @property
    def budget(self):
        return self.rounds * self.measurements_per_round * self.shots

    def validate(self):
        if self.strategy not in STRATEGIES:
            raise ValueError("Unknown strategy")
        if self.model_backend not in ("local", "mps"):
            raise ValueError("model_backend must be local or mps")
        if not isinstance(self.rng_scheme, str) or self.rng_scheme not in ("split_v1", "legacy"):
            raise ValueError("rng_scheme must be split_v1 or legacy")
        if not isinstance(self.repair_schedule, str) or self.repair_schedule not in (
            "local",
            "global",
            "hybrid",
        ):
            raise ValueError("repair_schedule must be local, global or hybrid")
        if type(self.global_repair_every) is not int or self.global_repair_every < 1:
            raise ValueError("global_repair_every must be a positive integer")
        if self.model_backend == "mps" and self.fit_restarts:
            raise ValueError("Dense restart diagnostics are separate from MPS stitching runs")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        for name in ("bond_dimension", "stitchers", "repair_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not all(
            np.isfinite(x)
            for x in (
                self.evaporation,
                self.readout_error,
                self.floor,
                self.deposit_scale,
                self.noise_gate,
            )
        ):
            raise ValueError("Numerical parameters must be finite")
        for name in ("qubits", "rounds", "measurements_per_round", "shots", "fit_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 3 <= self.qubits <= 100:
            raise ValueError("Chain length must be between 3 and 100")
        if any(
            type(x) is not int or x < 0 for x in (self.seed, self.state_seed, self.fit_restarts)
        ):
            raise ValueError("Seeds and restart count must be nonnegative integers")
        if self.fit_restarts > 8 or (self.fit_restarts and self.qubits > 8):
            raise ValueError("Dense fitting supports at most 8 qubits and 8 restarts")
        if self.fit_restarts and self.strategy == "board_off":
            raise ValueError("Global fitting would violate board-off isolation; use local metrics")
        if not 0 <= self.evaporation <= 1 or not 0 <= self.readout_error <= 1:
            raise ValueError("Evaporation and readout error must be probabilities")
        if not self.floor > 0 or self.deposit_scale < 0 or self.noise_gate < 0:
            raise ValueError("Invalid pheromone parameters")


def random_streams(seed, scheme):
    """Stable role domains prevent repair draws from shifting scout randomness.

    Explicit role IDs are part of split_v1: adding a role must not renumber them.
    Different adaptive policies can still choose different measurements. This isolates
    random-number consumption; it does not force their observations to match.
    """
    if scheme == "legacy":
        scout = np.random.default_rng(seed)
        metadata = {
            "scheme": scheme,
            "root_seed": seed,
            "bit_generator": type(scout.bit_generator).__name__,
            "role_seeds": {
                "scout_decisions": seed,
                "repair_windows": seed,
                "measurement_outcomes": seed + 10000,
            },
            "shared_scout_repair_generator": True,
            "derivation": "Original shared default_rng(seed); Lab default_rng(seed + 10000)",
        }
        return scout, scout, seed + 10000, metadata
    if scheme != "split_v1":
        raise ValueError("Unknown RNG scheme")
    roles = {"scout_decisions": 0, "repair_windows": 1, "measurement_outcomes": 2}
    seeds = {
        name: int(
            np.random.SeedSequence(seed, spawn_key=(role,)).generate_state(1, dtype=np.uint64)[0]
        )
        for name, role in roles.items()
    }
    scout = np.random.default_rng(seeds["scout_decisions"])
    repair = np.random.default_rng(seeds["repair_windows"])
    metadata = {
        "scheme": scheme,
        "root_seed": seed,
        "bit_generator": type(scout.bit_generator).__name__,
        "role_ids": roles,
        "role_seeds": seeds,
        "shared_scout_repair_generator": False,
        "derivation": "SeedSequence(root_seed, spawn_key=(role_id,)).generate_state(1, uint64)",
    }
    return scout, repair, seeds["measurement_outcomes"], metadata


def model_initialization_seeds(seed, scheme, scopes):
    """Domain 3 reserves independent MPS starts without adjacent-run index overlap."""
    indices = {scope: index for index, scope in enumerate(scopes)}
    if scheme == "legacy":
        seeds = {scope: seed + index for scope, index in indices.items()}
        domain = None
        derivation = "Original root_seed + model_index"
    elif scheme == "split_v1":
        domain = 3
        seeds = {
            scope: int(
                np.random.SeedSequence(seed, spawn_key=(domain, index)).generate_state(
                    1, dtype=np.uint64
                )[0]
            )
            for scope, index in indices.items()
        }
        derivation = "SeedSequence(root_seed, spawn_key=(3, model_index)).generate_state(1, uint64)"
    else:
        raise ValueError("Unknown RNG scheme")
    return seeds, {
        "backend": "mps",
        "domain_id": domain,
        "scope_indices": indices,
        "scope_seeds": seeds,
        "derivation": derivation,
    }


def run(config: Config, output: Path):
    config.validate()
    # Trusted executor holds Nature. Policy code receives only observed counts and marks.
    if config.state == "ising" and config.qubits > 10 and config.model_backend == "mps":
        from .mps_backend import ising_mps

        state = ising_mps(config.qubits)
    else:
        state = make_state(config.state, config.qubits, config.state_seed)
    start_run(output, asdict(config))
    started = time.perf_counter()
    board = Board(output / "board.sqlite")
    n_windows = config.qubits - 2
    centralized = config.strategy in ("uniform", "single_agent")
    strips = (
        (Strip("single_agent", 0, config.qubits - 1),)
        if centralized
        else home_strips(config.qubits)
    )
    if config.readout_error and config.faulty_actor not in {s.actor for s in strips}:
        board.close()
        raise ValueError(
            "Faulty actor must be present in this strategy; central baselines use single_agent"
        )
    scout_rng, repair_rng, measurement_seed, rng_metadata = random_streams(
        config.seed, config.rng_scheme
    )
    lab = Lab(
        state,
        config.budget,
        measurement_seed,
        strips,
        {config.faulty_actor: config.readout_error},
    )
    ports = {s.actor: MeasurementPort(lab, s.actor) for s in strips}
    private = config.strategy == "board_off"
    keys = [s.actor for s in strips] if private else ["shared"]
    if config.model_backend == "mps":
        model_seeds, initialization = model_initialization_seeds(
            config.seed, config.rng_scheme, keys
        )
    else:
        model_seeds = {}
        initialization = {
            "backend": config.model_backend,
            "domain_id": None,
            "scope_indices": {},
            "scope_seeds": {},
            "derivation": "Local patch models have no stochastic initialization",
        }
    rng_metadata["model_initialization"] = initialization
    # Complete the seed plan before logging it; later execution does not mutate it.
    board.append(0, "executor", "rng_streams", rng_metadata)
    if config.model_backend == "mps":
        from .mps_backend import GlobalMPSModel

        models = {
            key: GlobalMPSModel(
                config.qubits, config.bond_dimension, model_seeds[key], config.learning_rate
            )
            for key in keys
        }
    else:
        models = {key: PatchModel(n_windows) for key in keys}
    visits = {key: np.zeros((n_windows, 27), dtype=int) for key in keys}
    marks = {key: np.full(n_windows, config.floor) for key in keys}
    lineage = {key: [None] * n_windows for key in keys}
    measurements, trajectory = [], []
    repair_calls, global_repairs, tensor_block_updates = 0, 0, 0
    try:
        for step in range(config.rounds * config.measurements_per_round):
            round_number = step // config.measurements_per_round + 1
            strip = strips[step % len(strips)]
            key = strip.actor if private else "shared"
            model, levels, counts_seen = models[key], marks[key], visits[key]
            window, setting_id = select_measurement(
                config.strategy, strip.windows, counts_seen, levels, scout_rng, step
            )
            setting = SETTINGS[setting_id]
            parent = lineage[key][window]
            decision = board.append(
                round_number,
                strip.actor,
                "decision",
                {
                    "setting": setting,
                    "policy": config.strategy,
                    "visible_marks": {str(w): float(levels[w]) for w in strip.windows},
                    "visible_visits": {str(w): int(counts_seen[w].sum()) for w in strip.windows},
                    "visibility": "own_history" if private else "shared_board",
                },
                window,
                [parent] if parent else [],
            )
            predicted = model.predict(window, setting)
            counts = ports[strip.actor].measure(window, setting, config.shots)
            record = {
                "window": window,
                "setting": setting,
                "shots": config.shots,
                "counts": counts,
                "source": "simulated_lab",
                "actor": strip.actor,
            }
            event = board.append(
                round_number, strip.actor, "measurement", record, window, [decision]
            )
            empirical = np.array(list(counts.values())) / config.shots
            discrepancy = float(np.abs(empirical - predicted).sum() / 2)
            # Heuristic TV noise gate. This is not the website's proposed exact Z-score gate.
            excess = max(0.0, discrepancy - config.noise_gate * np.sqrt(7 / (4 * config.shots)))
            levels[window] += config.deposit_scale * excess
            mark_event = board.append(
                round_number,
                "environment",
                "mark",
                {
                    "reporter": strip.actor,
                    "scope": key,
                    "tv_discrepancy": discrepancy,
                    "deposit": config.deposit_scale * excess,
                    "level": float(levels[window]),
                },
                window,
                [event],
            )
            lineage[key][window] = mark_event
            counts_seen[window, setting_id] += 1
            model.update(window, setting, counts)
            measurements.append(record)
            if (step + 1) % config.measurements_per_round == 0:
                if config.model_backend == "mps":
                    for stitcher in range(config.stitchers):
                        model_key = keys[(round_number + stitcher - 1) % len(keys)]
                        levels = marks[model_key]
                        # Hybrid counts individual stitcher calls across the whole run,
                        # including calls on different private models: N, 2N, ... are global.
                        repair_calls += 1
                        scheduled_global = config.repair_schedule == "global" or (
                            config.repair_schedule == "hybrid"
                            and repair_calls % config.global_repair_every == 0
                        )
                        if centralized or scheduled_global:
                            repair_window = None
                            repair_selection = (
                                "strategy_global" if centralized else "schedule_global"
                            )
                        else:
                            allowed = (
                                next(s.windows for s in strips if s.actor == model_key)
                                if private
                                else range(n_windows)
                            )
                            allowed = np.array(list(allowed))
                            weights = (
                                levels[allowed]
                                if config.strategy != "random"
                                else np.ones(len(allowed))
                            )
                            repair_window = int(
                                repair_rng.choice(allowed, p=weights / weights.sum())
                            )
                            repair_selection = (
                                "uniform_local"
                                if config.strategy == "random"
                                else "mark_weighted_local"
                            )
                        selected_sites = (
                            list(range(config.qubits))
                            if repair_window is None
                            else list(
                                range(
                                    max(0, repair_window - 1),
                                    min(config.qubits, repair_window + 4),
                                )
                            )
                        )
                        parents = (
                            [lineage[model_key][repair_window]]
                            if repair_window is not None and lineage[model_key][repair_window]
                            else []
                        )
                        loss = models[model_key].repair(repair_window, config.repair_steps)
                        global_repairs += int(repair_window is None)
                        block_updates = len(selected_sites) * config.repair_steps
                        tensor_block_updates += block_updates
                        board.append(
                            round_number,
                            f"stitcher_{stitcher}",
                            "candidate_repair",
                            {
                                "model_scope": model_key,
                                "steps": config.repair_steps,
                                "nll_per_shot": loss,
                                "repair_window": repair_window,
                                "repair_call": repair_calls,
                                "repair_schedule": config.repair_schedule,
                                "global_repair_every": config.global_repair_every,
                                "repair_selection": repair_selection,
                                "selected_tensor_sites": selected_sites,
                                "tensor_block_updates": block_updates,
                                "total_tensor_block_updates": tensor_block_updates,
                                # The current backend differentiates the full likelihood
                                # before applying the selected parameter-update mask.
                                "gradient_scope": "all_observed_windows_of_model_scope",
                                "total_model_update_steps": models[model_key].update_steps,
                                "candidate_kind": "global_MPS",
                            },
                            repair_window,
                            parents,
                        )
                for levels in marks.values():
                    levels[:] = np.maximum(config.floor, levels * (1 - config.evaporation))
                trajectory.append(
                    {
                        "round": round_number,
                        "shots": lab.shots_used,
                        "window_coverage": int(np.count_nonzero(sum(visits.values()).sum(axis=1))),
                        "mean_pheromone": float(np.mean(list(marks.values()))),
                        "pheromone": np.mean(list(marks.values()), axis=0).tolist(),
                    }
                )
                board.append(
                    round_number,
                    "environment",
                    "evaporation",
                    {"rate": config.evaporation, "floor": config.floor},
                )

        # All Nature-dependent scoring happens after every policy decision is complete.
        errors = []
        for window in range(n_windows):
            owner = next(s.actor for s in strips if window in s.windows)
            model = models[owner if private else "shared"]
            rho = state.rdm(window)
            errors.extend(
                float(np.abs(model.predict(window, s) - probabilities(rho, s)).sum() / 2)
                for s in SETTINGS
            )
        verdict = {"verdict": "INCONCLUSIVE", "reason": "No global restart diagnostic requested"}
        fidelities = []
        fit_details = []
        global_fidelities = {}
        if config.model_backend == "mps":
            for key, model in models.items():
                candidate = model.candidate()
                global_fidelities[key] = state.fidelity(candidate)
                np.savez_compressed(
                    output / f"candidate-{key}.npz",
                    **{f"site_{i}": a for i, a in enumerate(candidate.tensors)},
                )
        if config.fit_restarts:
            fits = [
                fit_pure_state(config.qubits, measurements, config.seed * 100 + i, config.fit_steps)
                for i in range(config.fit_restarts)
            ]
            verdict = diagnose_fits(fits, kl_limit=3 * 7 / (2 * config.shots))
            fit_details = [
                {"kl": fit.kl, "converged": fit.converged, "iterations": fit.iterations}
                for fit in fits
            ]
            board.append(config.rounds, "checker", "fit_diagnostic", verdict)
            np.savez_compressed(
                output / "candidates.npz", **{f"fit_{i}": f.state for i, f in enumerate(fits)}
            )
            truth = state.to_dense()
            fidelities = [float(abs(np.vdot(truth, f.state)) ** 2) for f in fits]

        totals = sum(visits.values())
        result = {
            "strategy": config.strategy,
            "seed": config.seed,
            "rng_scheme": config.rng_scheme,
            "rng_streams": rng_metadata,
            "state": config.state,
            "qubits": config.qubits,
            "shots": lab.shots_used,
            "measurements": len(measurements),
            "window_coverage": int(np.count_nonzero(totals.sum(axis=1))),
            "setting_coverage": int(np.count_nonzero(totals)),
            "referee_mean_patch_tv": float(np.mean(errors)),
            "referee_fidelities": fidelities,
            "fit_diagnostics": fit_details,
            "referee_global_fidelities": global_fidelities,
            "referee_global_fidelity": next(iter(global_fidelities.values()), None),
            "global_candidate_selection": "shared candidate"
            if not private
            else "fixed first scout; all private scores retained",
            "model_backend": config.model_backend,
            "stitcher_update_steps": sum(getattr(m, "update_steps", 0) for m in models.values()),
            "repair_schedule": ("global" if centralized else config.repair_schedule)
            if config.model_backend == "mps"
            else None,
            "stitcher_repair_calls": repair_calls,
            "stitcher_global_repairs": global_repairs,
            "stitcher_local_repairs": repair_calls - global_repairs,
            "stitcher_tensor_block_updates": tensor_block_updates,
            "evidence_kind": "SIMULATED",
            "diagnostic": verdict,
            "wall_seconds": time.perf_counter() - started,
            "llm_tokens": 0,
            "agent_mode": "deterministic",
            "evaluation": "exact post-run probabilities, no evaluation shots",
            "model": "shared global variational MPS"
            if config.model_backend == "mps"
            else "local PSD-projected linear inversion; optional dense pure-state MLE",
        }
        assert lab.shots_used == config.budget
        board.export(output / "events.jsonl")
        write_json(output / "trajectory.json", trajectory)
        write_json(output / "result.json", result)
    finally:
        board.close()
    from .reporting import run_report

    run_report(output, result, trajectory)
    finish_run(output)
    return result

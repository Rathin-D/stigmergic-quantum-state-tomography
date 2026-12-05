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

# Which signal guides scouts (measurement) and stitchers (repair).
# shared: one surprise mark for both (original behaviour).
# dual: surprise mark for scouts, accumulated fit-residual mark for stitchers.
# measure_only: surprise mark for scouts, uniform repair.
# repair_only: curiosity-only scouts (marks at floor), fit-residual mark for stitchers.
# residual_measure: scouts follow the fit-residual mark (plus curiosity), uniform repair.
# residual_coverage: coverage first. Scouts only consider windows whose least-measured
#   setting is at the strip minimum; residual marks choose among those (repeats go to
#   misfit windows without ever skipping coverage). Uniform repair.
MARK_MODES = (
    "shared",
    "dual",
    "measure_only",
    "repair_only",
    "residual_measure",
    "residual_coverage",
)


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
    # Himani: number of independent global MPS candidates trained on the same board counts.
    ensemble_size: int = 1
    # Himani H2: one charged global X-parity escalation after the patch budget (0 = off).
    parity_check_shots: int = 0
    parity_refit_steps: int = 400
    # Himani H3 control: N plain global refit steps per candidate, no parity term or shots.
    global_polish_steps: int = 0
    # Imported from rathin/hybrid-reconstruction (8c17039, 0b18124): replace stitcher
    # calls with whole-chain repairs every k rounds (all stitchers when global_repair_all).
    global_repair_all: bool = False
    mark_mode: str = "shared"
    repair_deposit_scale: float = 10.0
    repair_gate: float = 1.0
    # Canonical Hans fast path; historical Himani configs select False explicitly.
    fast_predict: bool = True

    @property
    def budget(self):
        """Local patch shots. The optional parity escalation is charged on top."""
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
            "legacy_round",
        ):
            raise ValueError("repair_schedule must be local, global, hybrid or legacy_round")
        if type(self.global_repair_every) is not int or self.global_repair_every < 0:
            raise ValueError("global_repair_every must be a nonnegative integer")
        if self.repair_schedule == "hybrid" and self.global_repair_every == 0:
            raise ValueError("global_repair_every must be positive for the hybrid schedule")
        if type(self.global_repair_all) is not bool:
            raise ValueError("global_repair_all must be true or false")
        if self.global_repair_all and self.repair_schedule != "legacy_round":
            raise ValueError("global_repair_all requires the explicit legacy_round schedule")
        if self.mark_mode not in MARK_MODES:
            raise ValueError(f"mark_mode must be one of {MARK_MODES}")
        if self.mark_mode != "shared" and (
            self.model_backend != "mps" or self.strategy not in ("stigmergic", "board_off")
        ):
            raise ValueError("Non-shared mark modes need the mps backend and a marked strategy")
        if (
            not np.isfinite(self.repair_deposit_scale)
            or not np.isfinite(self.repair_gate)
            or self.repair_deposit_scale < 0
            or self.repair_gate < 0
        ):
            raise ValueError("Repair mark parameters must be finite and nonnegative")
        if self.model_backend == "mps" and self.fit_restarts:
            raise ValueError("Dense restart diagnostics are separate from MPS stitching runs")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if type(self.ensemble_size) is not int or not 1 <= self.ensemble_size <= 8:
            raise ValueError("ensemble_size must be an integer from 1 to 8")
        if self.ensemble_size > 1 and self.model_backend != "mps":
            raise ValueError("Candidate ensembles require the global MPS backend")
        if self.strategy in ("uncertainty", "uncertainty_trail") and self.ensemble_size < 2:
            raise ValueError("The uncertainty strategies need at least two candidates")
        if type(self.fast_predict) is not bool:
            raise ValueError("fast_predict must be true or false")
        for name in ("parity_check_shots", "parity_refit_steps", "global_polish_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (self.parity_check_shots or self.global_polish_steps) and self.model_backend != "mps":
            raise ValueError("The parity check and global polish need the global MPS backend")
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
    elif config.state == "ising_defect":
        from .mps_backend import ising_defect_mps

        state = ising_defect_mps(config.qubits)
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
        config.budget + config.parity_check_shots,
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
    ensemble_seeds = {}
    if config.model_backend == "mps":
        for index, key in enumerate(keys):
            ensemble_seeds[key] = [model_seeds[key]]
            for candidate in range(1, config.ensemble_size):
                extra = (
                    config.seed + index + 1000 * candidate
                    if config.rng_scheme == "legacy"
                    else int(
                        np.random.SeedSequence(
                            config.seed, spawn_key=(4, index, candidate)
                        ).generate_state(1, dtype=np.uint64)[0]
                    )
                )
                ensemble_seeds[key].append(extra)
        if config.ensemble_size > 1:
            initialization.update(
                ensemble_domain_id=4 if config.rng_scheme == "split_v1" else None,
                ensemble_scope_seeds=ensemble_seeds,
                ensemble_derivation=(
                    "Himani legacy: root_seed + scope_index + 1000 * candidate_index"
                    if config.rng_scheme == "legacy"
                    else "SeedSequence(root_seed, spawn_key=(4, scope_index, candidate_index)); "
                    "candidate0 retains the existing domain3 scope seed"
                ),
            )
    rng_metadata["model_initialization"] = initialization
    # Complete the seed plan before logging it; later execution does not mutate it.
    board.append(0, "executor", "rng_streams", rng_metadata)
    if config.model_backend == "mps":
        from .mps_backend import GlobalMPSModel

        # Candidate k=0 uses exactly the baseline seed, so ensemble_size=1 reproduces main.
        ensembles = {
            key: [
                GlobalMPSModel(
                    config.qubits,
                    config.bond_dimension,
                    member_seed,
                    config.learning_rate,
                    **({"fast_predict": False} if not config.fast_predict else {}),
                )
                for member_seed in ensemble_seeds[key]
            ]
            for key in keys
        }
    else:
        ensembles = {key: [PatchModel(n_windows)] for key in keys}

    def lead(key):
        """Candidate with the lowest last training loss; agent-visible, never the referee."""
        group = ensembles[key]
        losses = [
            m.last_loss if getattr(m, "last_loss", None) is not None else np.inf for m in group
        ]
        return group[int(np.argmin(losses))] if np.isfinite(min(losses)) else group[0]

    def pairwise_tv(group):
        probs = [m.all_probs() for m in group]
        total = np.zeros(probs[0].shape[:2])
        pairs = 0
        for a in range(len(probs)):
            for b in range(a + 1, len(probs)):
                total += 0.5 * np.abs(probs[a] - probs[b]).sum(axis=2)
                pairs += 1
        return total / pairs

    use_disagreement = config.strategy == "uncertainty"
    disagreement = {key: pairwise_tv(ensembles[key]) for key in keys} if use_disagreement else {}
    disagreement_log = []
    visits = {key: np.zeros((n_windows, 27), dtype=int) for key in keys}
    marks = {key: np.full(n_windows, config.floor) for key in keys}
    repair_marks = {key: np.full(n_windows, config.floor) for key in keys}
    measure_marked = config.mark_mode in ("shared", "dual", "measure_only")
    residual_marked = config.mark_mode in (
        "dual",
        "repair_only",
        "residual_measure",
        "residual_coverage",
    )
    residual_scouts = config.mark_mode in ("residual_measure", "residual_coverage")
    lineage = {key: [None] * n_windows for key in keys}
    measurements, trajectory = [], []
    repair_calls, global_repairs, tensor_block_updates = 0, 0, 0
    try:
        for step in range(config.rounds * config.measurements_per_round):
            round_number = step // config.measurements_per_round + 1
            strip = strips[step % len(strips)]
            key = strip.actor if private else "shared"
            model, levels, counts_seen = lead(key), marks[key], visits[key]
            trail = config.strategy == "uncertainty_trail"
            policy_inputs = (disagreement[key], config.deposit_scale) if use_disagreement else ()
            scout_levels = repair_marks[key] if residual_scouts else levels
            candidates = strip.windows
            if config.mark_mode == "residual_coverage":
                floor_level = counts_seen[list(strip.windows)].min(axis=1)
                candidates = tuple(
                    w
                    for w, low in zip(strip.windows, floor_level, strict=True)
                    if low == floor_level.min()
                )
            window, setting_id = select_measurement(
                "stigmergic" if trail else config.strategy,
                candidates,
                counts_seen,
                scout_levels,
                scout_rng,
                step,
                *policy_inputs,
            )
            local_disagreement = None
            if trail:
                # Disagreement pheromone: the scout inspects ONLY the window it is about to
                # measure (no global table), picks the most disputed setting there, and later
                # deposits that disagreement as a fading mark for other agents to follow.
                tables = [m.window_probs(window) for m in ensembles[key]]
                local = np.zeros(27)
                pairs = 0
                for a in range(len(tables)):
                    for b in range(a + 1, len(tables)):
                        local += 0.5 * np.abs(tables[a] - tables[b]).sum(axis=1)
                        pairs += 1
                local_disagreement = local / pairs
                near = np.flatnonzero(local_disagreement >= local_disagreement.max() - 1e-12)
                least = near[counts_seen[window, near] == counts_seen[window, near].min()]
                setting_id = int(scout_rng.choice(least))
            setting = SETTINGS[setting_id]
            parent = lineage[key][window]
            decision = board.append(
                round_number,
                strip.actor,
                "decision",
                {
                    "setting": setting,
                    "policy": config.strategy,
                    "visible_marks": {str(w): float(scout_levels[w]) for w in strip.windows},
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
            if local_disagreement is not None:
                # Trail marks carry committee disagreement, not shot-noise-prone surprise.
                excess = float(local_disagreement.max())
            deposit = config.deposit_scale * excess if (measure_marked or trail) else 0.0
            levels[window] += deposit
            mark_event = board.append(
                round_number,
                "environment",
                "mark",
                {
                    "reporter": strip.actor,
                    "scope": key,
                    "tv_discrepancy": discrepancy,
                    "deposit": deposit,
                    "mark_source": "committee_disagreement" if trail else "surprise",
                    "level": float(levels[window]),
                },
                window,
                [event],
            )
            lineage[key][window] = mark_event
            counts_seen[window, setting_id] += 1
            for member in ensembles[key]:
                member.update(window, setting, counts)
            measurements.append(record)
            if (step + 1) % config.measurements_per_round == 0:
                if residual_marked:
                    # Repair marks read only the candidate and the counts already received.
                    for key in keys:
                        excess, g_stat, settings_seen = lead(key).window_residuals(
                            config.repair_gate
                        )
                        deposits = config.repair_deposit_scale * excess
                        repair_marks[key] += deposits
                        board.append(
                            round_number,
                            "environment",
                            "repair_mark",
                            {
                                "scope": key,
                                "rule": "noise-gated likelihood-ratio misfit per shot",
                                "gate": config.repair_gate,
                                "g_statistic": [round(float(x), 6) for x in g_stat],
                                "settings_seen": [int(x) for x in settings_seen],
                                "deposit": [round(float(x), 6) for x in deposits],
                                "level": [round(float(x), 6) for x in repair_marks[key]],
                            },
                        )
                if config.model_backend == "mps":
                    for stitcher in range(config.stitchers):
                        model_key = keys[(round_number + stitcher - 1) % len(keys)]
                        # Hybrid counts individual stitcher calls across the whole run,
                        # including calls on different private models: N, 2N, ... are global.
                        repair_calls += 1
                        scheduled_global = config.repair_schedule == "global" or (
                            config.repair_schedule == "hybrid"
                            and repair_calls % config.global_repair_every == 0
                        )
                        if residual_marked and not residual_scouts:
                            levels = repair_marks[model_key]
                        elif config.mark_mode in (
                            "measure_only",
                            "residual_measure",
                            "residual_coverage",
                        ):
                            levels = np.ones(n_windows)
                        else:
                            levels = marks[model_key]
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
                        if (
                            config.repair_schedule == "legacy_round"
                            and config.global_repair_every
                            and round_number % config.global_repair_every == 0
                            and (stitcher == 0 or config.global_repair_all)
                        ):
                            # Historical rounds draw the local window BEFORE overriding
                            # its scope. Keep that draw, including shared legacy RNG use.
                            repair_window = None
                            repair_selection = "legacy_round_global"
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
                        # Every candidate gets the same repair window and steps.
                        losses = [
                            m.repair(repair_window, config.repair_steps)
                            for m in ensembles[model_key]
                        ]
                        global_repairs += int(repair_window is None)
                        block_updates = (
                            len(selected_sites) * config.repair_steps * len(ensembles[model_key])
                        )
                        tensor_block_updates += block_updates
                        board.append(
                            round_number,
                            f"stitcher_{stitcher}",
                            "candidate_repair",
                            {
                                "model_scope": model_key,
                                "steps": config.repair_steps,
                                "nll_per_shot": min(losses),
                                "candidate_nll_per_shot": losses,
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
                                "total_model_update_steps": sum(
                                    m.update_steps for m in ensembles[model_key]
                                ),
                                "candidate_count": len(ensembles[model_key]),
                                "repair_scope": "global" if repair_window is None else "local",
                                "candidate_kind": "global_MPS",
                            },
                            repair_window,
                            parents,
                        )
                    if use_disagreement:
                        for key_ in keys:
                            disagreement[key_] = pairwise_tv(ensembles[key_])
                        table = np.mean(list(disagreement.values()), axis=0)
                        disagreement_log.append(
                            {
                                "round": round_number,
                                "mean": float(table.mean()),
                                "max": float(table.max()),
                                "per_window_max": table.max(axis=1).tolist(),
                            }
                        )
                        board.append(
                            round_number,
                            "checker",
                            "candidate_disagreement",
                            {"mean_pairwise_tv": float(table.mean()), "max": float(table.max())},
                        )
                for levels in (*marks.values(), *repair_marks.values()):
                    levels[:] = np.maximum(config.floor, levels * (1 - config.evaporation))
                trajectory.append(
                    {
                        "round": round_number,
                        "shots": lab.shots_used,
                        "window_coverage": int(np.count_nonzero(sum(visits.values()).sum(axis=1))),
                        "mean_pheromone": float(np.mean(list(marks.values()))),
                        "pheromone": np.mean(list(marks.values()), axis=0).tolist(),
                        "repair_pheromone": np.mean(list(repair_marks.values()), axis=0).tolist(),
                    }
                )
                board.append(
                    round_number,
                    "environment",
                    "evaporation",
                    {"rate": config.evaporation, "floor": config.floor},
                )

        # Candidate selection is frozen here, BEFORE any Nature-dependent scoring, using only
        # agent-visible quantities: training loss on posted counts and candidate-candidate overlap.
        # H2: one charged global escalation. Candidates compare their OWN predicted parity
        # with the lab's measured value; only the measured counts enter, never Nature itself.
        online_update_steps = sum(
            getattr(member, "update_steps", 0) for group in ensembles.values() for member in group
        )
        parity_check = {}
        if config.global_polish_steps:
            # H3 control: the same global refit the parity arms trigger, without parity.
            for group in ensembles.values():
                for member in group:
                    member.fit_with_parity(0.0, config.global_polish_steps, weight=0.0)
            board.append(
                config.rounds,
                "stitcher_global",
                "global_polish",
                {"steps_per_candidate": config.global_polish_steps, "parity_term": False},
            )
        if config.parity_check_shots:
            observed = lab.measure_parity_x(config.parity_check_shots)
            shots_p = config.parity_check_shots
            measured = (observed["+1"] - observed["-1"]) / shots_p
            noise = float(np.sqrt(max(1 - measured**2, 1 / shots_p) / shots_p))
            tolerance = 3 * noise + 0.05
            escalation = board.append(
                config.rounds,
                "designer",
                "escalation_measurement",
                {
                    "observable": "global_x_parity",
                    "shots": shots_p,
                    "counts": observed,
                    "source": "simulated_lab",
                },
            )
            for key, group in ensembles.items():
                checks = []
                for index, member in enumerate(group):
                    before = member.parity()
                    flagged = abs(before - measured) > tolerance
                    action, after = "none", before
                    if flagged:
                        member.fit_with_parity(measured, config.parity_refit_steps)
                        after, action = member.parity(), "refit"
                        if abs(after - measured) > tolerance:
                            member.fit_with_parity(
                                measured,
                                2 * config.parity_refit_steps,
                                restart_seed=config.seed + 5000 + 100 * index,
                            )
                            after, action = member.parity(), "restart"
                    checks.append(
                        {
                            "index": index,
                            "predicted_before": before,
                            "flagged_confidently_wrong": bool(flagged),
                            "action": action,
                            "predicted_after": after,
                            "consistent_after": bool(abs(after - measured) <= tolerance),
                        }
                    )
                parity_check[key] = {
                    "measured": measured,
                    "noise_1se": noise,
                    "tolerance": tolerance,
                    "candidates": checks,
                }
                board.append(
                    config.rounds,
                    "checker",
                    "parity_check",
                    parity_check[key],
                    parents=[escalation],
                )

        models, selection = {}, {}
        for key, group in ensembles.items():
            if config.model_backend == "mps":
                losses = [m.train_loss() for m in group] if len(group) > 1 else [None]
                usable = (
                    [c["consistent_after"] for c in parity_check[key]["candidates"]]
                    if key in parity_check
                    else [True] * len(group)
                )
                if len(group) > 1:
                    ranked = [
                        loss if ok else np.inf for loss, ok in zip(losses, usable, strict=True)
                    ]
                    chosen = (
                        int(np.argmin(ranked))
                        if np.isfinite(min(ranked))
                        else int(np.argmin(losses))
                    )
                else:
                    # No ranking calculation is needed for the historical one-model path.
                    chosen = 0
                overlaps = [
                    float(group[a].candidate().fidelity(group[b].candidate()))
                    for a in range(len(group))
                    for b in range(a + 1, len(group))
                ]
                selection[key] = {
                    "rule": (
                        "lowest training NLL on posted counts"
                        if len(group) > 1
                        else "single available candidate"
                    )
                    + (", among parity-consistent candidates" if key in parity_check else ""),
                    "chosen_index": chosen,
                    "train_nll_per_shot": losses,
                    "candidate_pairwise_overlap": overlaps,
                    "min_candidate_agreement": min(overlaps) if overlaps else None,
                }
                for index, member in enumerate(group):
                    tensors = member.candidate().tensors
                    np.savez_compressed(
                        output / f"candidate-{key}-k{index}.npz",
                        **{f"site_{i}": a for i, a in enumerate(tensors)},
                    )
            else:
                chosen = 0
            models[key] = group[chosen]
        board.append(config.rounds, "checker", "candidate_selected", selection)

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
        all_candidate_fidelities = {}
        if config.model_backend == "mps":
            for key, model in models.items():
                candidate = model.candidate()
                global_fidelities[key] = state.fidelity(candidate)
                all_candidate_fidelities[key] = [
                    state.fidelity(m.candidate()) for m in ensembles[key]
                ]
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
            "mark_mode": config.mark_mode,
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
            "repair_schedule": ("global" if centralized else config.repair_schedule)
            if config.model_backend == "mps"
            else None,
            "stitcher_repair_calls": repair_calls,
            "stitcher_global_repairs": global_repairs,
            "stitcher_local_repairs": repair_calls - global_repairs,
            "stitcher_tensor_block_updates": tensor_block_updates,
            "stitcher_online_update_steps": online_update_steps,
            "postfit_update_steps": sum(
                getattr(m, "update_steps", 0) for group in ensembles.values() for m in group
            )
            - online_update_steps,
            "ensemble_size": config.ensemble_size,
            "patch_shots": config.budget,
            "escalation_shots": config.parity_check_shots,
            "global_polish_steps": config.global_polish_steps,
            "parity_check": parity_check,
            "candidate_selection": selection,
            "referee_all_candidate_fidelities": all_candidate_fidelities,
            "disagreement_trajectory": disagreement_log,
            "stitcher_update_steps": sum(
                getattr(m, "update_steps", 0) for group in ensembles.values() for m in group
            ),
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
        assert lab.shots_used == config.budget + config.parity_check_shots
        board.export(output / "events.jsonl")
        write_json(output / "trajectory.json", trajectory)
        write_json(output / "result.json", result)
    finally:
        board.close()
    from .reporting import run_report

    run_report(output, result, trajectory)
    finish_run(output)
    return result

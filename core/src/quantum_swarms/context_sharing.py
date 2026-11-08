"""Controlled boundary-context sharing with identical frozen MPS interfaces.

Fresh and stale numerical agents see only their own count rows, their core plus
immutable k-1 halos and two outside candidate contractions. Stale contractions are
captured for ALL regions from one common initial snapshot, never replaced by I/d.
A central reference optimizes precisely the same free tensor coordinates using the
complete observed four-window composite likelihood. No Nature or referee is accepted.

CPU stops are cooperative before/after gradients and return the last ACCEPTED finite
optimizer iterate, not an unaccepted line-search trial. The supervisor must separately
enforce a hard whole-process CPU/wall limit. CPU ceilings here are absolute process
CPU, including imports already consumed before this function starts.
"""

import time
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from .local_relay import _chain, boundary_messages, tensor_digest
from .window_fit import WindowLikelihood, checked_counts, make_local_packet

DEFAULT_CORES = ((0, 5), (9, 14), (18, 23))


class _BudgetStop(Exception):
    pass


class _Budget:
    def __init__(self, cpu_limit, wall_limit):
        if (
            not np.isfinite(cpu_limit)
            or cpu_limit <= 0
            or not np.isfinite(wall_limit)
            or wall_limit <= 0
        ):
            raise ValueError("CPU and wall limits must be positive finite seconds")
        self.cpu_limit = float(cpu_limit)
        self.wall_limit = float(wall_limit)
        self.started = time.monotonic()
        self.reason = None

    def check(self, phase):
        if time.process_time() >= self.cpu_limit:
            self.reason = f"CPU_BUDGET_STOP:{phase}"
        elif time.monotonic() - self.started >= self.wall_limit:
            self.reason = f"WALL_BUDGET_STOP:{phase}"
        if self.reason:
            raise _BudgetStop(self.reason)


def validate_cores(n, cores, width=4):
    """Free cores may not touch one another's read-only halos."""
    cores = tuple(tuple(core) for core in cores)
    free = set()
    for core in cores:
        if len(core) != 2 or any(type(i) is not int for i in core):
            raise ValueError("Each core needs integer inclusive endpoints")
        start, end = core
        if not 0 <= start <= end < n:
            raise ValueError("Core lies outside the MPS")
        sites = set(range(start, end + 1))
        if sites & free:
            raise ValueError("Free cores overlap")
        free |= sites
    if not cores or len(free) == n:
        raise ValueError("The study requires free cores and nonempty fixed buffers")
    for start, end in cores:
        halo = set(range(max(0, start - width + 1), min(n, end + width))) - set(
            range(start, end + 1)
        )
        if halo & free:
            raise ValueError("Every k-1 halo tensor must lie in an immutable buffer")
    return cores, tuple(sorted(free)), tuple(site for site in range(n) if site not in free)


class MaskedGlobalLikelihood:
    """Exact full-observation likelihood restricted to selected tensor coordinates.

    Reuses the verified full WindowLikelihood kernel and gathers only free gradient
    entries. Frozen-coordinate derivatives are computed too; their entire cost is
    charged, not represented as an optimized sparse-gradient implementation.
    """

    def __init__(self, tensors, counts, cores=DEFAULT_CORES):
        self.original = tuple(_chain(tensors, open_boundary=True))
        counts, width = checked_counts(counts, len(self.original), positive=True)
        if width != 4:
            raise ValueError("Masked reference requires four-site observations")
        self.cores, self.free_sites, self.fixed_sites = validate_cores(len(self.original), cores)
        self.problem = WindowLikelihood(
            make_local_packet(self.original, counts, 0, len(self.original) - 1)
        )
        indices, cursor = [], 0
        for site, tensor in enumerate(self.original):
            size = 2 * tensor.size
            if site in self.free_sites:
                indices.extend(range(cursor, cursor + size))
            cursor += size
        self.indices = np.asarray(indices, dtype=np.int64)
        self.initial_vector = self.problem.initial_vector[self.indices].copy()

    def expand(self, vector):
        vector = np.asarray(vector, dtype=float)
        if vector.shape != self.initial_vector.shape or not np.all(np.isfinite(vector)):
            raise ValueError("Invalid free-coordinate vector")
        full = self.problem.initial_vector.copy()
        full[self.indices] = vector
        return full

    def value_and_grad(self, vector):
        value, gradient = self.problem.value_and_grad(self.expand(vector))
        return value, gradient[self.indices]

    def tensors(self, vector):
        unpacked = self.problem.tensors(self.expand(vector))
        # Preserve exact original buffer bytes, including signed zeros.
        result = list(self.original)
        for site in self.free_sites:
            result[site] = unpacked[site]
        return tuple(result)

    @property
    def work(self):
        return {
            **self.problem.work,
            "gradient_scope": "full observed-window gradient computed; free coordinates gathered; all cost charged",
            "free_real_parameters": len(self.indices),
            "full_real_parameters_computed": len(self.problem.initial_vector),
        }


def _bounded_fit(problem, budget, maxiter, maxfun):
    if type(maxiter) is not int or type(maxfun) is not int or min(maxiter, maxfun) < 1:
        raise ValueError("Optimizer caps must be positive integers")
    accepted = problem.initial_vector.copy()
    accepted_steps = 0
    started, cpu = time.monotonic(), time.process_time()
    result = None
    stopped = False

    def objective(vector):
        budget.check("before_gradient")
        value, gradient = problem.value_and_grad(vector)
        budget.check("after_gradient")
        return value, gradient

    def callback(vector):
        nonlocal accepted, accepted_steps
        if not np.all(np.isfinite(vector)):
            raise ValueError("Nonfinite accepted optimizer iterate")
        accepted = np.asarray(vector).copy()
        accepted_steps += 1

    try:
        result = minimize(
            objective,
            problem.initial_vector,
            jac=True,
            method="L-BFGS-B",
            callback=callback,
            options={
                "maxiter": maxiter,
                "maxfun": maxfun,
                "gtol": 1e-7,
                "ftol": 1e-12,
                "maxls": 40,
            },
        )
        if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
            raise ValueError("Nonfinite optimizer endpoint")
        accepted = np.asarray(result.x).copy()
    except _BudgetStop:
        stopped = True
    actual_calls = (
        int(result.nfev)
        if result is not None
        else int(problem.work["completed_finite_gradient_evaluations"])
    )
    work = {
        **problem.work,
        "accepted_steps": accepted_steps,
        "budget_stop": stopped,
        "budget_stop_reason": budget.reason,
        "maxiter": maxiter,
        "maxfun": maxfun,
        "nit": int(result.nit) if result is not None else accepted_steps,
        "nfev": actual_calls,
        "success": bool(result.success) if result is not None else False,
        "status": str(result.message) if result is not None else budget.reason,
        "iteration_cap_reached": result is not None and int(result.nit) >= maxiter,
        "function_cap_reached": actual_calls >= maxfun,
        "function_cap_overrun": max(0, actual_calls - maxfun),
        "wall_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu,
        "bounded_stop_candidate": "last accepted finite iterate; never an unaccepted line-search trial",
    }
    return problem.tensors(accepted), work


def fit_context(
    tensors,
    counts,
    *,
    arm="fresh",
    cores=DEFAULT_CORES,
    passes=4,
    local_maxiter=40,
    local_maxfun=60,
    central_maxiter=400,
    central_maxfun=500,
    cpu_stop_seconds=45.0,
    wall_stop_seconds=75.0,
    checkpoint_callback=None,
):
    """Return endpoint, work and prescoring checkpoint dictionaries.

    `checkpoint_callback(name, tensors, metadata)` may persist unscored states only.
    Only initial/final are marked eligible; turn checkpoints are diagnostic. A caller
    may instead preregister final-only selection uniformly across all three arms.
    """
    if arm not in ("fresh", "stale", "central") or type(passes) is not int or passes < 1:
        raise ValueError("Invalid context arm or pass count")
    current = tuple(_chain(tensors, open_boundary=True))
    counts, width = checked_counts(counts, len(current), positive=True)
    if width != 4:
        raise ValueError("This final study fixes four-site windows")
    cores, free_sites, fixed_sites = validate_cores(len(current), cores, width)
    initial = current
    fixed_digest = tensor_digest([initial[i] for i in fixed_sites])
    budget = _Budget(cpu_stop_seconds, wall_stop_seconds)
    cpu_started = time.process_time()
    checkpoints, turns = [], []

    def snapshot(name, metadata):
        if tensor_digest([current[i] for i in fixed_sites]) != fixed_digest:
            raise ValueError("An immutable interface tensor changed")
        saved = tuple(np.array(tensor, copy=True) for tensor in current)
        for tensor in saved:
            tensor.setflags(write=False)
        metadata = {
            **metadata,
            "buffer_sha256": fixed_digest,
            "candidate_sha256": tensor_digest(saved),
            "process_cpu_seconds": time.process_time(),
            "elapsed_wall_seconds": time.monotonic() - budget.started,
            "referee_used": False,
            "test_used": False,
        }
        checkpoints.append({"name": name, "tensors": saved, "metadata": metadata})
        if checkpoint_callback is not None:
            checkpoint_callback(name, saved, metadata)

    snapshot("initial", {"eligible_for_selection": True, "kind": "common_post_warmup"})
    try:
        budget.check("before_model_setup")
        if arm == "central":
            problem = MaskedGlobalLikelihood(current, counts, cores)
            current, fit = _bounded_fit(problem, budget, central_maxiter, central_maxfun)
            turns.append({"kind": "central_masked_global", "optimizer": fit})
        else:
            # ALL stale contexts come from the same initial snapshot, before turn0.
            templates = {
                i: make_local_packet(initial, counts, *core) for i, core in enumerate(cores)
            }
            for sweep in range(passes):
                order = range(len(cores)) if sweep % 2 == 0 else reversed(range(len(cores)))
                for block in order:
                    budget.check("before_local_turn")
                    template = templates[block]
                    last = template.halo_start + len(template.tensors)
                    local_tensors = tuple(current[template.halo_start : last])
                    if arm == "fresh":
                        left, right = boundary_messages(current, template.halo_start, last - 1)
                    else:
                        left, right = template.left_boundary, template.right_boundary
                    packet = replace(
                        template, tensors=local_tensors, left_boundary=left, right_boundary=right
                    )
                    problem = WindowLikelihood(packet)
                    core, fit = _bounded_fit(problem, budget, local_maxiter, local_maxfun)
                    start, end = cores[block]
                    updated = list(current)
                    updated[start : end + 1] = core
                    current = tuple(updated)
                    record = {
                        "sweep": sweep,
                        "block": block,
                        "core": [start, end],
                        "context": "updated_exterior"
                        if arm == "fresh"
                        else "common_initial_exterior",
                        "left_context_sha256": tensor_digest([left[:, None, :]]),
                        "right_context_sha256": tensor_digest([right[:, None, :]]),
                        "optimizer": fit,
                        "local_count_windows": list(packet.windows),
                        "boundary_payload_bytes": left.nbytes + right.nbytes,
                    }
                    turns.append(record)
                    snapshot(
                        f"turn-{len(turns) - 1:03d}",
                        {
                            "eligible_for_selection": False,
                            "kind": "diagnostic_local_turn",
                            "sweep": sweep,
                            "block": block,
                            "budget_stop": fit["budget_stop"],
                        },
                    )
                    if fit["budget_stop"]:
                        raise _BudgetStop(fit["budget_stop_reason"])
    except _BudgetStop:
        pass
    snapshot(
        "final",
        {
            "eligible_for_selection": True,
            "kind": "fixed_last_accepted_endpoint",
            "budget_stop": budget.reason is not None,
        },
    )
    return (
        current,
        {
            "arm": arm,
            "status": "BUDGET_STOP" if budget.reason else "COMPLETED",
            "budget_stop_reason": budget.reason,
            "turns": turns,
            "free_cores": [list(core) for core in cores],
            "free_sites": list(free_sites),
            "fixed_sites": list(fixed_sites),
            "fixed_buffers_sha256": fixed_digest,
            "initial_snapshot_sha256": tensor_digest(initial),
            "cpu_stop_seconds_absolute": cpu_stop_seconds,
            "wall_stop_seconds_from_call": wall_stop_seconds,
            "call_cpu_seconds": time.process_time() - cpu_started,
            "process_cpu_seconds_at_return": time.process_time(),
            "wall_seconds": time.monotonic() - budget.started,
            "scope": "sequential numerical-agent information ablation; no process/decentralization-speed claim",
            "frozen_context_scope": "all stale L/R from common postwarmup snapshot; immutable actual halo/buffer tensors",
        },
        checkpoints,
    )

"""Candidate-boundary relay with genuinely local likelihood/gradient callables.

Adapted from Rathin's ``research/rathin/relay_fit.py`` at
093634afd9df3cb3a2cabc6f62074fbb53747eef. No Nature, lab, backend model, or
referee is accepted here. Only the coordinator sees the assembled learned MPS
and full observed counts; each worker receives a copied :class:`LocalPacket`.

``refreshed`` communicates current candidate halos and boundary contractions
before each sequential turn. ``isolated`` keeps a private core per worker and
initial halos/boundaries throughout, then assembles cores in the same last-writer
order. Overlap conflicts are overwrites, not averaging or a global refit. These
are in-process array-access restrictions, not a security sandbox or a claim of
distributed hardware. The comparison changes boundary, halo, and overlapping-core
communication together; it cannot isolate the causal effect of boundaries alone.
Input tensor payloads include both core and halo tensors. Payload bytes exclude
serialization/protocol overhead.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from .physics import SETTINGS, basis

RATHIN_SOURCE_COMMIT = "093634afd9df3cb3a2cabc6f62074fbb53747eef"


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _array(value, dtype=complex):
    result = np.array(value, dtype=dtype, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite local input")
    result.setflags(write=False)
    return result


def _chain(tensors, *, open_boundary):
    arrays = tuple(_array(t) for t in tensors)
    if not arrays or any(t.ndim != 3 or t.shape[1] != 2 or 0 in t.shape for t in arrays):
        raise ValueError("Expected nonempty qubit tensors with shape (left,2,right)")
    if any(a.shape[2] != b.shape[0] for a, b in zip(arrays[:-1], arrays[1:], strict=True)):
        raise ValueError("Adjacent tensor bonds must match")
    if open_boundary and (arrays[0].shape[0] != 1 or arrays[-1].shape[2] != 1):
        raise ValueError("Expected an open-boundary candidate")
    return arrays


def tensor_digest(tensors):
    """Hash copied complex128 tensor shapes and bytes, without any hidden state."""
    digest = hashlib.sha256()
    for t in tensors:
        array = np.ascontiguousarray(t, dtype=np.complex128)
        digest.update(json.dumps(list(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def strips(qubits, width, overlap):
    """Inclusive overlapping cores covering the chain, in left-to-right order."""
    _integer(qubits, "qubits", 3)
    _integer(width, "width", 1)
    _integer(overlap, "overlap")
    if overlap >= width:
        raise ValueError("overlap must be smaller than width")
    result, start = [], 0
    while True:
        end = min(qubits - 1, start + width - 1)
        result.append((start, end))
        if end == qubits - 1:
            return tuple(result)
        start = end + 1 - overlap


def _normalize(matrix):
    trace = np.trace(matrix)
    if not np.isfinite(trace) or trace.real <= 0 or abs(trace.imag) > 1e-9 * trace.real:
        raise ValueError("Candidate boundary has zero or invalid norm")
    return matrix / trace.real


def boundary_messages(tensors, halo_start, halo_end):
    """Coordinator-only normalized learned-candidate environments outside a halo."""
    arrays = _chain(tensors, open_boundary=True)
    if not 0 <= halo_start <= halo_end < len(arrays):
        raise ValueError("Halo outside chain")
    left = np.ones((1, 1), dtype=complex)
    for tensor in arrays[:halo_start]:
        left = _normalize(np.einsum("ab,asc,bsd->cd", left, tensor, tensor.conj()))
    right = np.ones((1, 1), dtype=complex)
    for tensor in reversed(arrays[halo_end + 1 :]):
        right = _normalize(np.einsum("asc,bsd,cd->ab", tensor, tensor.conj(), right))
    return _array(left), _array(right)


@dataclass(frozen=True)
class LocalPacket:
    """All worker inputs: local tensors/count rows, small boundaries, public indices."""

    qubits: int
    start: int
    end: int
    halo_start: int
    tensors: tuple[np.ndarray, ...]
    windows: tuple[int, ...]
    counts: np.ndarray
    left_boundary: np.ndarray
    right_boundary: np.ndarray

    def __post_init__(self):
        for key in ("qubits", "start", "end", "halo_start"):
            _integer(getattr(self, key), key, 3 if key == "qubits" else 0)
        arrays = _chain(self.tensors, open_boundary=False)
        halo_end = self.halo_start + len(arrays) - 1
        if not 0 <= self.halo_start <= self.start <= self.end <= halo_end < self.qubits:
            raise ValueError("Core/halo outside chain")
        if self.halo_start != max(0, self.start - 2) or halo_end != min(
            self.qubits - 1, self.end + 2
        ):
            raise ValueError("Only the core and its two-site halo may enter a local worker")
        windows = tuple(self.windows)
        if not windows or len(set(windows)) != len(windows):
            raise ValueError("Expected distinct local count windows")
        for window in windows:
            _integer(window, "window")
            if not (
                self.halo_start <= window <= halo_end - 2
                and window <= self.end
                and window + 2 >= self.start
            ):
                raise ValueError("Count window must fit halo and touch the worker core")
        if np.iscomplexobj(self.counts):
            raise ValueError("Local counts must be real")
        counts = _array(self.counts, float)
        if counts.shape != (len(windows), 27, 8) or np.any(counts < 0):
            raise ValueError("Expected nonnegative local counts (windows,27,8)")
        for key, size in (
            ("left_boundary", arrays[0].shape[0]),
            ("right_boundary", arrays[-1].shape[2]),
        ):
            boundary = _array(getattr(self, key))
            if boundary.shape != (size, size) or not np.allclose(boundary, boundary.conj().T):
                raise ValueError("Boundary must be a Hermitian matrix on the halo bond")
            if np.linalg.eigvalsh(boundary).min() < -1e-10:
                raise ValueError("Boundary must be positive semidefinite")
            object.__setattr__(self, key, _array(_normalize(boundary)))
        object.__setattr__(self, "tensors", arrays)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "counts", counts)

    @property
    def core_slice(self):
        return slice(self.start - self.halo_start, self.end - self.halo_start + 1)

    @property
    def payload(self):
        return {
            "tensor_payload_bytes": sum(t.nbytes for t in self.tensors),
            "boundary_payload_bytes": self.left_boundary.nbytes + self.right_boundary.nbytes,
            "count_payload_bytes": self.counts.nbytes,
            "local_tensor_sites": len(self.tensors),
            "differentiated_core_sites": self.end - self.start + 1,
            "count_windows": len(self.windows),
            "observed_count_sum": float(self.counts.sum()),
        }


def make_local_packet(tensors, counts, start, end):
    """Coordinator: copy only windows touching a core and its two-site halo."""
    arrays = _chain(tensors, open_boundary=True)
    qubits = len(arrays)
    _integer(start, "start")
    _integer(end, "end")
    if not start <= end < qubits or qubits < 3:
        raise ValueError("Core outside chain")
    full_counts = np.asarray(counts)
    if full_counts.shape != (qubits - 2, 27, 8):
        raise ValueError("Coordinator count shape must be (qubits-2,27,8)")
    a, b = max(0, start - 2), min(qubits - 1, end + 2)
    windows = tuple(range(max(0, start - 2), min(end, qubits - 3) + 1))
    left, right = boundary_messages(arrays, a, b)
    return LocalPacket(
        qubits, start, end, a, arrays[a : b + 1], windows, full_counts[list(windows)], left, right
    )


def _pack(tensors):
    return np.concatenate([part.ravel() for t in tensors for part in (t.real, t.imag)])


def _unpack(flat, shapes, xp=np):
    result, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        result.append(
            flat[offset : offset + size].reshape(shape)
            + 1j * flat[offset + size : offset + 2 * size].reshape(shape)
        )
        offset += 2 * size
    return result


@lru_cache(maxsize=32)
def _loss_kernel(shapes, core_first, core_last, windows, jit):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    rotations = jnp.asarray(np.stack([basis(s).conj().T for s in SETTINGS]))
    core_shapes = shapes[core_first:core_last]

    def loss(flat, frozen, counts, left_boundary, right_boundary):
        tensors = list(frozen)
        tensors[core_first:core_last] = _unpack(flat, core_shapes, jnp)
        left = [left_boundary]
        for tensor in tensors:
            env = jnp.einsum("ab,asc,bsd->cd", left[-1], tensor, tensor.conj())
            left.append(env / jnp.trace(env))
        right = [right_boundary]
        for tensor in reversed(tensors):
            env = jnp.einsum("asc,bsd,cd->ab", tensor, tensor.conj(), right[-1])
            right.append(env / jnp.trace(env))
        right.reverse()
        total = 0.0
        for k, window in enumerate(windows):
            block = left[window][:, :, None, None]
            for i in range(window, window + 3):
                tensor = tensors[i]
                block = jnp.einsum("cdPQ,cse,dtf->efPsQt", block, tensor, tensor.conj())
                e, f, p, s, q, t = block.shape
                block = block.reshape(e, f, p * s, q * t)
            rho = jnp.einsum("efPQ,ef->PQ", block, right[window + 3])
            rho = rho / jnp.trace(rho)
            probability = jnp.real(jnp.einsum("bij,jk,bik->bi", rotations, rho, rotations.conj()))
            total -= jnp.sum(counts[k] * jnp.log(jnp.clip(probability, 1e-12)))
        return total / jnp.maximum(counts.sum(), 1.0)

    value_gradient = jax.value_and_grad(loss)
    return jax.jit(value_gradient) if jit else value_gradient


class LocalBlockLikelihood:
    """Differentiates only core tensors; captured inputs are exclusively local."""

    def __init__(self, packet, *, jit=True):
        if not isinstance(packet, LocalPacket):
            raise TypeError("A LocalPacket is required; full models are not worker inputs")
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        self.packet = packet
        self.shapes = tuple(t.shape for t in packet.tensors[packet.core_slice])
        self.initial_vector = _pack(packet.tensors[packet.core_slice])
        self._arguments = (
            tuple(jnp.asarray(t) for t in packet.tensors),
            jnp.asarray(packet.counts),
            jnp.asarray(packet.left_boundary),
            jnp.asarray(packet.right_boundary),
        )
        self._kernel = _loss_kernel(
            tuple(t.shape for t in packet.tensors),
            packet.core_slice.start,
            packet.core_slice.stop,
            tuple(w - packet.halo_start for w in packet.windows),
            jit,
        )
        self.attempted_gradients = self.completed_finite_gradients = 0
        self.gradient_wall_seconds = 0.0
        self.history = []

    def value_and_grad(self, flat):
        vector = np.asarray(flat, dtype=float)
        if vector.shape != self.initial_vector.shape or not np.all(np.isfinite(vector)):
            raise ValueError("Invalid core parameter vector")
        self.attempted_gradients += 1
        started = time.perf_counter()
        try:
            value, gradient = self._kernel(vector, *self._arguments)
            value, gradient = float(value), np.asarray(gradient, dtype=float)
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                raise ValueError("Non-finite local likelihood or gradient")
            self.completed_finite_gradients += 1
            self.history.append(
                {
                    "evaluation": self.attempted_gradients,
                    "nll": value,
                    "gradient_inf_norm": float(np.max(np.abs(gradient))),
                }
            )
            return value, gradient
        finally:
            self.gradient_wall_seconds += time.perf_counter() - started

    def core_tensors(self, flat):
        return tuple(_array(t) for t in _unpack(np.asarray(flat), self.shapes))

    @property
    def work(self):
        core = len(self.shapes)
        halo = len(self.packet.tensors)
        return {
            "attempted_gradient_evaluations": self.attempted_gradients,
            "completed_finite_gradient_evaluations": self.completed_finite_gradients,
            "completed_finite_core_site_gradients": self.completed_finite_gradients * core,
            "completed_finite_likelihood_tensor_sites": self.completed_finite_gradients * halo,
            "failed_gradient_work": "unknown"
            if self.attempted_gradients > self.completed_finite_gradients
            else "none",
            "gradient_wall_seconds": self.gradient_wall_seconds,
        }


@dataclass
class LocalFitResult:
    tensors: tuple[np.ndarray, ...]
    statistics: dict


class LocalFitFailure(ValueError):
    def __init__(self, message, statistics):
        super().__init__(message)
        self.statistics = statistics


def fit_local_block(packet, *, maxiter=20, maxfun=100, gtol=1e-7, ftol=1e-12, maxls=40):
    """L-BFGS-B from local-only inputs; finite capped candidates remain candidates."""
    for key, value in (("maxiter", maxiter), ("maxfun", maxfun), ("maxls", maxls)):
        _integer(value, key, 1)
    for key, value in (("gtol", gtol), ("ftol", ftol)):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    problem = LocalBlockLikelihood(packet)
    options = dict(maxiter=maxiter, maxfun=maxfun, gtol=gtol, ftol=ftol, maxls=maxls)
    statistics = {"method": "L-BFGS-B", "options": options, **packet.payload}
    started = time.perf_counter()
    try:
        if packet.counts.sum() == 0:
            statistics.update(status="no_local_counts", success=False, nit=0, nfev=0, njev=0)
            tensors = problem.core_tensors(problem.initial_vector)
        else:
            result = minimize(
                problem.value_and_grad,
                problem.initial_vector,
                method="L-BFGS-B",
                jac=True,
                options=options,
            )
            if not (
                np.all(np.isfinite(result.x))
                and np.isfinite(result.fun)
                and np.all(np.isfinite(result.jac))
            ):
                raise ValueError("Optimizer returned non-finite local candidate")
            tensors = problem.core_tensors(result.x)
            statistics.update(
                status=int(result.status),
                success=bool(result.success),
                message=str(result.message),
                nit=int(result.nit),
                nfev=int(result.nfev),
                njev=int(result.njev),
                final_local_nll=float(result.fun),
                function_cap_overrun=max(0, int(result.nfev) - maxfun),
            )
    except Exception as error:
        statistics.update(problem.work, status="failed", error=f"{type(error).__name__}: {error}")
        statistics["fit_wall_seconds"] = time.perf_counter() - started
        statistics["history"] = problem.history
        raise LocalFitFailure(str(error), statistics) from error
    statistics.update(
        problem.work,
        fit_wall_seconds=time.perf_counter() - started,
        history=problem.history,
        candidate_tensor_sha256=tensor_digest(tensors),
    )
    return LocalFitResult(tensors, statistics)


@dataclass
class RelayResult:
    tensors: tuple[np.ndarray, ...]
    statistics: dict


def run_relay(
    initial_tensors,
    counts,
    *,
    width=20,
    overlap=4,
    regions=None,
    passes=2,
    maxiter=20,
    maxfun=100,
    communication="refreshed",
    local_fitter=fit_local_block,
):
    """Explicit coordinator; returns a fixed unscored assembly and per-turn ledgers.

    In isolated mode the coordinator stores private worker cores, never broadcasts
    another worker's changes, and performs final sequential last-writer assembly.
    A failed turn stops the plan and returns ``status='failed'``; its partial
    candidate is diagnostic only and must not replace a completed-run endpoint.
    """
    started = time.perf_counter()
    _integer(passes, "passes", 1)
    if communication not in ("refreshed", "isolated"):
        raise ValueError("communication must be refreshed or isolated")
    current = list(_chain(initial_tensors, open_boundary=True))
    if regions is None:
        plan = strips(len(current), width, overlap)
    else:
        plan = tuple(tuple(pair) for pair in regions)
        if not plan or any(len(pair) != 2 for pair in plan):
            raise ValueError("regions must contain inclusive start/end pairs")
        for start, end in plan:
            _integer(start, "region start")
            _integer(end, "region end")
            if not start <= end < len(current):
                raise ValueError("Region outside chain")
        if set().union(*(set(range(a, b + 1)) for a, b in plan)) != set(range(len(current))):
            raise ValueError("Regions must cover every candidate site")
    initial_boundary_started = time.perf_counter()
    snapshots = [make_local_packet(current, counts, start, end) for start, end in plan]
    initial_boundary_seconds = time.perf_counter() - initial_boundary_started
    private = [packet.tensors[packet.core_slice] for packet in snapshots]
    order = [
        index
        for p in range(passes)
        for index in (range(len(plan)) if p % 2 == 0 else reversed(range(len(plan))))
    ]
    records, status = [], "completed"
    for turn, worker in enumerate(order):
        start, end = plan[worker]
        boundary_started = time.perf_counter()
        if communication == "refreshed":
            packet = make_local_packet(current, counts, start, end)
        else:
            initial = snapshots[worker]
            local = list(initial.tensors)
            local[initial.core_slice] = private[worker]
            packet = LocalPacket(
                initial.qubits,
                start,
                end,
                initial.halo_start,
                tuple(local),
                initial.windows,
                initial.counts,
                initial.left_boundary,
                initial.right_boundary,
            )
        record = {
            "turn": turn,
            "worker": worker,
            "sender": "shared_candidate_board",
            "recipient": f"worker_{worker}",
            "pass_index": turn // len(plan),
            "message_version": turn if communication == "refreshed" else 0,
            "previous_completed_turns_visible": turn if communication == "refreshed" else 0,
            "data_input_freshness": "current local/halo candidate"
            if communication == "refreshed"
            else "initial halos/boundaries plus private core",
            "start": start,
            "end": end,
            "windows": list(packet.windows),
            "input_tensor_sha256": tensor_digest(packet.tensors),
            "left_boundary_sha256": hashlib.sha256(packet.left_boundary.tobytes()).hexdigest(),
            "right_boundary_sha256": hashlib.sha256(packet.right_boundary.tobytes()).hexdigest(),
            "local_counts_sha256": hashlib.sha256(packet.counts.tobytes()).hexdigest(),
            "boundary_preparation_wall_seconds": time.perf_counter() - boundary_started,
            "boundary_environment_site_contractions": packet.halo_start
            + len(current)
            - packet.halo_start
            - len(packet.tensors)
            if communication == "refreshed"
            else 0,
            **packet.payload,
        }
        try:
            fitted = local_fitter(packet, maxiter=maxiter, maxfun=maxfun)
            core = _chain(fitted.tensors, open_boundary=False)
            expected = packet.tensors[packet.core_slice]
            if tuple(t.shape for t in core) != tuple(t.shape for t in expected):
                raise ValueError("Worker returned a core with changed shapes")
            record["optimizer"] = fitted.statistics
            record["returned_core_bytes"] = sum(t.nbytes for t in core)
            private[worker] = core
            current[start : end + 1] = core
        except Exception as error:
            record["optimizer"] = getattr(error, "statistics", {"failed_gradient_work": "unknown"})
            record["error"] = f"{type(error).__name__}: {error}"
            status = "failed"
        records.append(record)
        if status == "failed":
            break
    tensors = tuple(current)
    return RelayResult(
        tensors,
        {
            "status": status,
            "kind": "SIMULATED_SAVED_DATA_LOCAL_RELAY",
            "rathin_source_commit": RATHIN_SOURCE_COMMIT,
            "communication": communication,
            "assembly": "sequential last-writer-wins on overlapping core tensors",
            "coordinator_access": "full observed counts and assembled learned candidate; no Nature",
            "worker_access": "local/halo tensors, allowed counts, two learned-candidate boundaries",
            "isolation": "initial boundaries and halo; private cores"
            if communication == "isolated"
            else "current candidate boundaries, halo and overlapping cores refreshed before each turn",
            "payload_scope": "logical numpy array bytes passed to workers; no actual network transport",
            "communication_intervention": "compound boundary, halo and overlapping-core refresh; not boundary-only",
            "input_tensor_payload_scope": "core plus halo tensors; halo_tensor_payload_bytes is a compatibility alias",
            "plan": [list(pair) for pair in plan],
            "turn_order": order,
            "planned_turns": len(order),
            "completed_turns": sum("error" not in r for r in records),
            "input_tensor_sha256": tensor_digest(initial_tensors),
            "candidate_tensor_sha256": tensor_digest(tensors),
            "candidate_fixed_before_any_referee": True,
            "referee_calls": 0,
            "additional_shots": 0,
            "wall_seconds": time.perf_counter() - started,
            "initial_boundary_preparation_wall_seconds": initial_boundary_seconds,
            "boundary_preparation_wall_seconds": initial_boundary_seconds
            + sum(r["boundary_preparation_wall_seconds"] for r in records),
            "tensor_payload_bytes": sum(r["tensor_payload_bytes"] for r in records),
            "input_tensor_payload_bytes": sum(r["tensor_payload_bytes"] for r in records),
            "halo_tensor_payload_bytes": sum(r["tensor_payload_bytes"] for r in records),
            "output_tensor_payload_bytes": sum(r.get("returned_core_bytes", 0) for r in records),
            "boundary_payload_bytes": sum(r["boundary_payload_bytes"] for r in records),
            "count_payload_bytes": sum(r["count_payload_bytes"] for r in records),
            "initial_worker_count_payload_bytes": sum(p.counts.nbytes for p in snapshots),
            "global_observed_count_bytes": np.asarray(counts).nbytes,
            "count_payload_scope": "local allowed count arrays supplied per callable turn; not events history",
            "attempted_gradient_evaluations": sum(
                r["optimizer"].get("attempted_gradient_evaluations", 0) for r in records
            ),
            "completed_finite_gradient_evaluations": sum(
                r["optimizer"].get("completed_finite_gradient_evaluations", 0) for r in records
            ),
            "site_gradient_proxy": sum(
                r["optimizer"].get("completed_finite_likelihood_tensor_sites", 0) for r in records
            ),
            "core_site_gradient_proxy": sum(
                r["optimizer"].get("completed_finite_core_site_gradients", 0) for r in records
            ),
            "site_gradient_proxy_scope": "halo sites times completed finite likelihood gradients; not FLOPs",
            "failed_gradient_work": "unknown" if status == "failed" else "none",
            "boundary_environment_site_contractions": sum(
                r["boundary_environment_site_contractions"] for r in records
            ),
            "initial_boundary_environment_site_contractions": sum(
                p.halo_start + len(current) - p.halo_start - len(p.tensors) for p in snapshots
            ),
            "turns": records,
        },
    )

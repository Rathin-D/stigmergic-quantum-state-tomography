"""Observed-count MPS fits for three- and four-qubit measurement windows.

The local likelihood follows Rathin's relay (research/rathin/relay_fit.py,
093634afd9df3cb3a2cabc6f62074fbb53747eef), generalized to k-1 halo sites and
cached, padded JAX scans. The coordinator sees the learned assembly and counts;
the worker callable sees only a WindowPacket. There is no lab or Nature access.
Returned tensors are fixed unscored endpoints; callers must persist before scoring.

Hard-real fitting requires explicitly real input tensors. It never silently takes
real parts of a complex MPS, which would generally change the represented state.
Symmetry pooling is a separate declared prior and does not create observations.
"""

import hashlib
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import minimize

from ._window_widths import allowed_window_widths
from .local_relay import (
    RATHIN_SOURCE_COMMIT,
    _array,
    _chain,
    _integer,
    _normalize,
    boundary_messages,
    strips,
    tensor_digest,
)
from .physics import basis


def settings(k):
    if type(k) is not int or k not in allowed_window_widths():
        raise ValueError(f"Measurement window width must be one of {allowed_window_widths()}")
    return _settings(k)


@lru_cache(maxsize=3)
def _settings(k):
    return tuple("".join(axes) for axes in product("XYZ", repeat=k))


def checked_counts(counts, qubits=None, *, positive=False):
    """Copy/validate count weights and infer k before importing optional JAX."""
    if np.iscomplexobj(counts):
        raise ValueError("Observed count weights must be real")
    array = _array(counts, float)
    if (array.ndim != 3 or array.shape[0] < 1
            or array.shape[2] not in tuple(2**k for k in allowed_window_widths())):
        raise ValueError("Expected complete counts shaped (N-k+1,3**k,2**k) at a supported width")
    k = array.shape[2].bit_length() - 1
    if array.shape[1] != 3**k or np.any(array < 0) or not np.isfinite(array.sum()):
        raise ValueError("Invalid setting dimension or nonnegative finite count weights")
    if qubits is not None and array.shape[0] != qubits - k + 1:
        raise ValueError("Count windows do not match candidate length")
    if positive and array.sum() <= 0:
        raise ValueError("A positive observed count weight is required")
    return array, k


def _two_bin_weight_correction(row, weight, *, rescale=True):
    """Escape reduction ties with bounded ULP changes, then tiny rescaling."""
    original = row.copy()
    order = np.argsort(original)[::-1]
    for first in order:
        for nudge in (np.inf, -np.inf):
            nudged = original[first]
            for _ in range(16):
                row[:] = original
                nudged = np.nextafter(nudged, nudge)
                row[first] = nudged
                if row[first] < 0 or not np.isfinite(row[first]):
                    continue
                residual = weight - row.sum()
                for second in order:
                    if first == second:
                        continue
                    center = original[second] + residual
                    for direction in (np.inf, -np.inf):
                        value = center
                        for _ in range(17):
                            row[second] = value
                            if value >= 0 and np.isfinite(value) and row.sum() == weight:
                                return True
                            value = np.nextafter(value, direction)
                    row[second] = original[second]
    if rescale and original.sum() > 0:
        # Repeated pooling can move several partial sums onto the same rounding
        # boundary. A near-unit scale changes only rounding-sized residuals.
        scale = weight / original.sum()
        for direction in (np.inf, -np.inf):
            factor = scale
            for _ in range(3):
                row[:] = original * factor
                if row.sum() == weight or _two_bin_weight_correction(row, weight, rescale=False):
                    return True
                factor = np.nextafter(factor, direction)
    row[:] = original
    return False


def _conserve_weights(counts, weights):
    # Adapted from Hans's symmetry_fit.conserve_row_weights. Correct only floating
    # summation residuals; each original row, including empty rows, keeps its weight.
    result = counts.copy()
    for index in np.ndindex(weights.shape):
        row, weight = result[index], weights[index]
        if weight == 0:
            row[:] = 0
            continue
        if row.sum() != weight:
            residual, corrected = weight - row.sum(), False
            for bin_id in np.argsort(row)[::-1]:
                original = row[bin_id]
                for direction in (np.inf, -np.inf):
                    value = original + residual
                    for _ in range(17):
                        row[bin_id] = value
                        if value >= 0 and row.sum() == weight:
                            corrected = True
                            break
                        value = np.nextafter(value, direction)
                    if corrected:
                        break
                if corrected:
                    break
                row[bin_id] = original
            if not corrected:
                _two_bin_weight_correction(row, weight)
        if row.sum() != weight or np.any(row < 0) or not np.all(np.isfinite(row)):
            raise ValueError("Unable to preserve an original count row's weight")
    return result


def transform_counts(counts, real=True, spin_flip=True, reflection=True):
    """Conditional symmetry pooling; retain every original window/setting weight.

    Real density: flip outcome bits on Y axes. Global-X density invariance: flip
    Y/Z outcome bits, without choosing a parity sector. Reflection reverses the
    window, setting axes and outcome bits. Reflected rows pool shot-weighted
    frequencies; zero-shot rows stay zero. Fractional weights are not new shots.
    """
    for name, flag in (("real", real), ("spin_flip", spin_flip), ("reflection", reflection)):
        if type(flag) is not bool:
            raise ValueError(f"{name} must be boolean")
    raw, k = checked_counts(counts)
    names, outcomes = settings(k), np.arange(2**k)
    pooled = raw.copy()
    for sid, setting in enumerate(names):
        masks = {0}
        generators = []
        if real:
            generators.append(sum(1 << (k - 1 - a) for a, p in enumerate(setting) if p == "Y"))
        if spin_flip:
            generators.append(sum(1 << (k - 1 - a) for a, p in enumerate(setting) if p in "YZ"))
        for generator in generators:
            masks |= {mask ^ generator for mask in tuple(masks)}
        pooled[:, sid] = sum(raw[:, sid, outcomes ^ mask] for mask in sorted(masks)) / len(masks)
    if reflection:
        before, visited = pooled.copy(), set()
        reverse = np.array([int(f"{b:0{k}b}"[::-1], 2) for b in outcomes])
        lookup = {name: sid for sid, name in enumerate(names)}
        for window in range(raw.shape[0]):
            for sid, name in enumerate(names):
                row = (window, sid)
                if row in visited:
                    continue
                other = (raw.shape[0] - 1 - window, lookup[name[::-1]])
                visited.update((row, other))
                first, second = before[row], before[other]
                a, b = first.sum(), second.sum()
                if a + b > 0:
                    common = (first + second[reverse]) / (a + b)
                    pooled[row], pooled[other] = a * common, b * common[reverse]
    return _conserve_weights(pooled, raw.sum(axis=-1))


def _hard_real(tensors, flag):
    if type(flag) is not bool:
        raise ValueError("hard_real must be boolean")
    if flag and any(np.any(t.imag != 0) for t in tensors):
        raise ValueError(
            "hard_real requires explicitly real input tensors; project deliberately first"
        )


@dataclass(frozen=True)
class WindowPacket:
    """Worker input capability: local tensors/rows plus two candidate boundaries."""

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
        for name in ("qubits", "start", "end", "halo_start"):
            _integer(getattr(self, name), name, 3 if name == "qubits" else 0)
        arrays = _chain(self.tensors, open_boundary=False)
        counts, k = checked_counts(self.counts)
        last = self.halo_start + len(arrays) - 1
        if not self.halo_start <= self.start <= self.end <= last < self.qubits:
            raise ValueError("Invalid core/halo bounds")
        if self.halo_start != max(0, self.start - k + 1) or last != min(
            self.qubits - 1, self.end + k - 1
        ):
            raise ValueError("Only core plus k-1 halo sites may enter a worker")
        windows = tuple(self.windows)
        if len(windows) != counts.shape[0] or len(set(windows)) != len(windows):
            raise ValueError("Local count windows must be distinct and match rows")
        for window in windows:
            _integer(window, "window")
            if not (
                self.halo_start <= window <= last - k + 1
                and window <= self.end
                and window + k - 1 >= self.start
            ):
                raise ValueError("Count window must fit halo and touch core")
        for name, size in (
            ("left_boundary", arrays[0].shape[0]),
            ("right_boundary", arrays[-1].shape[2]),
        ):
            value = _array(getattr(self, name))
            if value.shape != (size, size) or not np.allclose(value, value.conj().T):
                raise ValueError("Invalid Hermitian boundary on the halo bond")
            if np.linalg.eigvalsh(value).min() < -1e-10:
                raise ValueError("Boundary must be positive semidefinite")
            object.__setattr__(self, name, _array(_normalize(value)))
        object.__setattr__(self, "tensors", arrays)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "windows", windows)

    @property
    def k(self):
        return self.counts.shape[2].bit_length() - 1

    @property
    def core_slice(self):
        return slice(self.start - self.halo_start, self.end - self.halo_start + 1)

    @property
    def payload(self):
        return {
            "input_tensor_payload_bytes": sum(t.nbytes for t in self.tensors),
            "boundary_payload_bytes": self.left_boundary.nbytes + self.right_boundary.nbytes,
            "count_payload_bytes": self.counts.nbytes,
            "local_tensor_sites": len(self.tensors),
            "core_sites": self.end - self.start + 1,
            "count_windows": len(self.windows),
            "window_width": self.k,
        }


def make_local_packet(tensors, counts, start, end):
    """Coordinator constructs a copied local packet; workers never receive full data."""
    arrays = _chain(tensors, open_boundary=True)
    counts, k = checked_counts(counts, len(arrays))
    _integer(start, "start")
    _integer(end, "end")
    if not start <= end < len(arrays):
        raise ValueError("Core outside candidate")
    a, b = max(0, start - k + 1), min(len(arrays) - 1, end + k - 1)
    windows = tuple(range(max(0, start - k + 1), min(end, len(arrays) - k) + 1))
    left, right = boundary_messages(arrays, a, b)
    return WindowPacket(
        len(arrays), start, end, a, arrays[a : b + 1], windows, counts[list(windows)], left, right
    )


def _pack(tensors, hard_real):
    return np.concatenate(
        [part.ravel() for t in tensors for part in ((t.real,) if hard_real else (t.real, t.imag))]
    )


def _unpack(flat, shapes, hard_real):
    result, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        tensor = flat[offset : offset + size].reshape(shape)
        if not hard_real:
            tensor = tensor + 1j * flat[offset + size : offset + 2 * size].reshape(shape)
        result.append(tensor)
        offset += size * (1 if hard_real else 2)
    return result


@lru_cache(maxsize=48)
def _kernel(shapes, first, stop, windows, k, hard_real, jit, eta=0.0):
    import jax
    import jax.numpy as jnp

    bond = max(max(s[0], s[2]) for s in shapes)
    rotations = jnp.asarray(np.stack([basis(name).conj().T for name in settings(k)]))
    indices = jnp.asarray(windows)

    def loss(flat, frozen, counts, left_boundary, right_boundary):
        arrays = list(frozen)
        arrays[first:stop] = _unpack(flat, shapes[first:stop], hard_real)
        arrays = jnp.stack(
            [jnp.pad(t, ((0, bond - t.shape[0]), (0, 0), (0, bond - t.shape[2]))) for t in arrays]
        )
        left_boundary = jnp.pad(left_boundary, ((0, bond - left_boundary.shape[0]),) * 2)
        right_boundary = jnp.pad(right_boundary, ((0, bond - right_boundary.shape[0]),) * 2)

        def forward(env, tensor):
            env = jnp.einsum("ab,asc,bsd->cd", env, tensor, tensor.conj())
            env = env / jnp.trace(env)
            return env, env

        def backward(env, tensor):
            env = jnp.einsum("asc,bsd,cd->ab", tensor, tensor.conj(), env)
            env = env / jnp.trace(env)
            return env, env

        _, left = jax.lax.scan(forward, left_boundary, arrays)
        _, right = jax.lax.scan(backward, right_boundary, arrays[::-1])
        left = jnp.concatenate((left_boundary[None], left))
        right = jnp.concatenate((right[::-1], right_boundary[None]))

        def patch(window):
            block = left[window][:, :, None, None]
            for offset in range(k):
                tensor = arrays[window + offset]
                block = jnp.einsum("cdPQ,cse,dtf->efPsQt", block, tensor, tensor.conj())
                e, f, p, s, q, t = block.shape
                block = block.reshape(e, f, p * s, q * t)
            rho = jnp.einsum("efPQ,ef->PQ", block, right[window + k])
            return rho / jnp.trace(rho)

        rho = jax.vmap(patch)(indices)
        p = jnp.real(jnp.einsum("bij,wjk,bik->wbi", rotations, rho, rotations.conj()))
        if eta:
            return -jnp.sum(counts * jnp.log(
                (1 - eta) * jnp.maximum(p, 0) + eta / 2**k
            )) / jnp.maximum(counts.sum(), 1.0)
        return -jnp.sum(counts * jnp.log(jnp.clip(p, 1e-12))) / jnp.maximum(counts.sum(), 1.0)

    operation = jax.value_and_grad(loss)
    return jax.jit(operation) if jit else operation


class WindowLikelihood:
    """Local-only core gradient, with padded scans but no padded free parameters."""

    def __init__(self, packet, *, hard_real=False, jit=True, eta=0.0):
        if not isinstance(packet, WindowPacket):
            raise TypeError("Worker requires a WindowPacket")
        if not 0 <= eta < 1:
            raise ValueError("eta must be in [0,1)")
        _hard_real(packet.tensors, hard_real)
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        self.packet, self.hard_real = packet, hard_real
        self.shapes = tuple(t.shape for t in packet.tensors[packet.core_slice])
        self.initial_vector = _pack(packet.tensors[packet.core_slice], hard_real)
        self._args = (
            tuple(jnp.asarray(t) for t in packet.tensors),
            jnp.asarray(packet.counts),
            jnp.asarray(packet.left_boundary),
            jnp.asarray(packet.right_boundary),
        )
        self._operation = _kernel(
            tuple(t.shape for t in packet.tensors),
            packet.core_slice.start,
            packet.core_slice.stop,
            tuple(w - packet.halo_start for w in packet.windows),
            packet.k,
            hard_real,
            jit,
            float(eta),
        )
        self.attempted = self.completed = 0
        self.gradient_seconds = 0.0
        self.history = []

    def value_and_grad(self, flat):
        vector = np.asarray(flat, dtype=float)
        if vector.shape != self.initial_vector.shape or not np.all(np.isfinite(vector)):
            raise ValueError("Invalid finite core parameter vector")
        self.attempted += 1
        started = time.perf_counter()
        try:
            value, gradient = self._operation(vector, *self._args)
            value, gradient = float(value), np.asarray(gradient, dtype=float)
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                raise ValueError("Non-finite window likelihood or gradient")
            self.completed += 1
            self.history.append(
                {
                    "evaluation": self.attempted,
                    "nll": value,
                    "gradient_inf_norm": float(np.max(np.abs(gradient))),
                }
            )
            return value, gradient
        finally:
            self.gradient_seconds += time.perf_counter() - started

    def tensors(self, flat):
        return tuple(_array(t) for t in _unpack(np.asarray(flat), self.shapes, self.hard_real))

    @property
    def work(self):
        return {
            "attempted_gradient_evaluations": self.attempted,
            "completed_finite_gradient_evaluations": self.completed,
            "site_gradient_proxy": self.completed * len(self.packet.tensors),
            "core_site_gradient_proxy": self.completed * len(self.shapes),
            "failed_gradient_work": "unknown" if self.completed < self.attempted else "none",
            "gradient_wall_seconds": self.gradient_seconds,
        }


class WindowFitFailure(ValueError):
    def __init__(self, message, work):
        super().__init__(message)
        self.work = work


def _limits(maxiter, maxfun):
    _integer(maxiter, "maxiter", 1)
    _integer(maxfun, "maxfun", 1)
    return dict(maxiter=maxiter, maxfun=maxfun, maxls=40, gtol=1e-7, ftol=1e-12)


def fit_block(packet, *, maxiter, maxfun, hard_real=False):
    """Fit a local-only packet, returning just its optimized core and work."""
    options = _limits(maxiter, maxfun)
    if not isinstance(packet, WindowPacket):
        raise TypeError("Worker requires a WindowPacket")
    _hard_real(packet.tensors, hard_real)
    started = time.perf_counter()
    problem = WindowLikelihood(packet, hard_real=hard_real)
    work = {
        "method": "L-BFGS-B",
        "options": options,
        "hard_real": hard_real,
        "parameter_count": int(problem.initial_vector.size),
        **packet.payload,
    }
    try:
        if packet.counts.sum() == 0:
            fixed = problem.tensors(problem.initial_vector)
            work.update(
                status="no_local_counts",
                success=False,
                nit=0,
                nfev=0,
                njev=0,
                iteration_cap_reached=False,
                function_cap_reached=False,
                function_cap_overrun=0,
            )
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
                raise ValueError("Optimizer returned a non-finite endpoint")
            fixed = problem.tensors(result.x)
            work.update(
                status=int(result.status),
                success=bool(result.success),
                message=str(result.message),
                nit=int(result.nit),
                nfev=int(result.nfev),
                njev=int(result.njev),
                final_training_nll=float(result.fun),
                iteration_cap_reached=int(result.nit) >= maxiter,
                function_cap_reached=int(result.nfev) >= maxfun,
                function_cap_overrun=max(0, int(result.nfev) - maxfun),
            )
    except Exception as error:
        work.update(
            problem.work,
            status="failed",
            error=f"{type(error).__name__}: {error}",
            history=problem.history,
            wall_seconds=time.perf_counter() - started,
        )
        raise WindowFitFailure(str(error), work) from error
    work.update(
        problem.work,
        history=problem.history,
        wall_seconds=time.perf_counter() - started,
        candidate_tensor_sha256=tensor_digest(fixed),
        output_tensor_payload_bytes=sum(t.nbytes for t in fixed),
    )
    return fixed, work


def fit_global(tensors, counts, maxiter, maxfun, hard_real=False):
    """Fit all actual MPS tensor parameters using the supplied observed count array."""
    _limits(maxiter, maxfun)
    arrays = _chain(tensors, open_boundary=True)
    counts, k = checked_counts(counts, len(arrays), positive=True)
    _hard_real(arrays, hard_real)
    packet = make_local_packet(arrays, counts, 0, len(arrays) - 1)
    fixed, work = fit_block(packet, maxiter=maxiter, maxfun=maxfun, hard_real=hard_real)
    work.update(
        kind="SIMULATED_REPLAY_OBSERVED_WINDOW_FIT",
        fitter="global",
        qubits=len(arrays),
        window_width=k,
        input_tensor_sha256=tensor_digest(arrays),
        counts_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
        global_observed_count_bytes=counts.nbytes,
        additional_shots=0,
        referee_calls=0,
        candidate_fixed_before_any_referee=True,
        site_gradient_proxy_scope="sites times finite gradients; not FLOPs",
        rathin_source_commit=RATHIN_SOURCE_COMMIT,
    )
    return fixed, work


def fit_relay(
    tensors, counts, width=14, overlap=4, passes=2, maxiter=75, maxfun=120, hard_real=False
):
    """Refreshed sequential local updates; one learned assembly, no global polish.

    The coordinator broadcasts current local/halo tensors and two candidate
    boundaries. This is a compound communication intervention, not boundary-only.
    Cores overlap and later turns overwrite shared tensors. Payloads are logical
    callable array bytes, without network overhead or a communication-saving claim.
    """
    started = time.perf_counter()
    _limits(maxiter, maxfun)
    _integer(passes, "passes", 1)
    current = list(_chain(tensors, open_boundary=True))
    counts, k = checked_counts(counts, len(current), positive=True)
    _hard_real(current, hard_real)
    plan = strips(len(current), width, overlap)
    order = [
        index
        for p in range(passes)
        for index in (range(len(plan)) if p % 2 == 0 else reversed(range(len(plan))))
    ]
    records = []
    for turn, worker in enumerate(order):
        a, b = plan[worker]
        prepared = time.perf_counter()
        packet = make_local_packet(current, counts, a, b)
        record = {
            "turn": turn,
            "worker": worker,
            "start": a,
            "end": b,
            "pass_index": turn // len(plan),
            "sender": "shared_candidate_board",
            "recipient": f"worker_{worker}",
            "message_version": turn,
            "previous_completed_turns_visible": turn,
            "windows": list(packet.windows),
            "input_tensor_sha256": tensor_digest(packet.tensors),
            "local_counts_sha256": hashlib.sha256(packet.counts.tobytes()).hexdigest(),
            "left_boundary_sha256": hashlib.sha256(packet.left_boundary.tobytes()).hexdigest(),
            "right_boundary_sha256": hashlib.sha256(packet.right_boundary.tobytes()).hexdigest(),
            "boundary_preparation_wall_seconds": time.perf_counter() - prepared,
            "boundary_environment_site_contractions": len(current) - len(packet.tensors),
            **packet.payload,
        }
        try:
            core, record["optimizer"] = fit_block(
                packet, maxiter=maxiter, maxfun=maxfun, hard_real=hard_real
            )
        except WindowFitFailure as error:
            record["optimizer"] = error.work
            records.append(record)
            raise WindowFitFailure(
                str(error),
                {
                    "status": "failed",
                    "turns": records,
                    "completed_turns": turn,
                    "failed_gradient_work": "unknown",
                    "wall_seconds": time.perf_counter() - started,
                },
            ) from error
        current[a : b + 1] = core
        record["output_tensor_payload_bytes"] = sum(t.nbytes for t in core)
        records.append(record)
    fixed = tuple(current)
    totals = {
        name: sum(r["optimizer"][name] for r in records)
        for name in (
            "attempted_gradient_evaluations",
            "completed_finite_gradient_evaluations",
            "site_gradient_proxy",
            "core_site_gradient_proxy",
            "nfev",
            "njev",
            "nit",
        )
    }
    payloads = {
        name: sum(r[name] for r in records)
        for name in (
            "input_tensor_payload_bytes",
            "output_tensor_payload_bytes",
            "boundary_payload_bytes",
            "count_payload_bytes",
            "boundary_preparation_wall_seconds",
            "boundary_environment_site_contractions",
        )
    }
    return fixed, {
        "kind": "SIMULATED_REPLAY_OBSERVED_WINDOW_FIT",
        "fitter": "local_relay",
        "status": "completed",
        "hard_real": hard_real,
        "qubits": len(current),
        "window_width": k,
        "width": width,
        "overlap": overlap,
        "passes": passes,
        "plan": [list(pair) for pair in plan],
        "turn_order": order,
        "planned_turns": len(order),
        "completed_turns": len(records),
        "turns": records,
        "global_observed_count_bytes": counts.nbytes,
        "input_tensor_sha256": tensor_digest(tensors),
        "counts_sha256": hashlib.sha256(counts.tobytes()).hexdigest(),
        "candidate_tensor_sha256": tensor_digest(fixed),
        "wall_seconds": time.perf_counter() - started,
        "additional_shots": 0,
        "referee_calls": 0,
        "candidate_fixed_before_any_referee": True,
        "failed_gradient_work": "none",
        "rathin_source_commit": RATHIN_SOURCE_COMMIT,
        "site_gradient_proxy_scope": "halo sites times finite gradients; not FLOPs",
        "payload_scope": "logical array bytes per worker call; input tensors include core and halo",
        "communication_intervention": "current candidate boundaries, halo and overlapping cores",
        "iteration_cap_reached": any(r["optimizer"]["iteration_cap_reached"] for r in records),
        "function_cap_reached": any(r["optimizer"]["function_cap_reached"] for r in records),
        "function_cap_overrun": sum(r["optimizer"]["function_cap_overrun"] for r in records),
        **totals,
        **payloads,
    }

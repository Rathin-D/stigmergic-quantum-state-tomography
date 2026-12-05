"""Scoped persistent execution of one versioned block algorithm.

The coordinator owns the assembly. Spawned workers retain only assigned regional
count rows; each turn sends scoped tensors and candidate environments. This is an
explicit execution comparison, not a security sandbox or leaderless protocol.
No worker re-canonicalizes a boundary bond: inherited coordinate bases and a shared
basis epoch are required, and stale/foreign-basis commits are rejected.
"""

import hashlib
import multiprocessing as mp
import os
import pickle
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, Thread

import numpy as np

from .local_relay import _chain, tensor_digest
from .window_fit import WindowPacket, checked_counts, fit_block, make_local_packet


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def core_plan(qubits, core_width=10):
    if type(qubits) is not int or type(core_width) is not int or qubits < 4 or core_width < 1:
        raise ValueError("Invalid qubits/core width")
    return tuple((a, min(qubits - 1, a + core_width - 1)) for a in range(0, qubits, core_width))


def _scope(packet):
    return {
        "qubits": packet.qubits,
        "start": packet.start,
        "end": packet.end,
        "halo_start": packet.halo_start,
        "windows": packet.windows,
        "count_digest": _digest(packet.counts),
        "counts": packet.counts,
    }


def _wire_packet(packet):
    # Counts are deliberately omitted after one initial installation.
    return {
        "qubits": packet.qubits,
        "start": packet.start,
        "end": packet.end,
        "halo_start": packet.halo_start,
        "windows": packet.windows,
        "tensors": packet.tensors,
        "left_boundary": packet.left_boundary,
        "right_boundary": packet.right_boundary,
    }


def _rehydrate(scope, data):
    for key in ("qubits", "start", "end", "halo_start", "windows"):
        if scope[key] != data[key]:
            raise ValueError("Task exceeds the installed regional scope")
    return WindowPacket(**data, counts=scope["counts"])


@dataclass(frozen=True)
class Proposal:
    block_id: int
    version: int
    basis_epoch: str
    input_digest: str
    start: int
    end: int
    tensors: tuple
    work: dict
    resources: dict


def _perform(scopes, tasks, options, delay=0, architecture="workers"):
    if delay:
        time.sleep(max(0.0, delay - time.perf_counter()))
    result = []
    for task in tasks:
        packet = _rehydrate(scopes[task["block_id"]], task["packet"])
        started, cpu = time.perf_counter(), time.process_time()
        if options.get("noop", False):
            tensors = packet.tensors[packet.core_slice]
            work = {"kind": "SYNTHETIC_FIXTURE_NOOP", "nfev": 0, "nit": 0}
        else:
            tensors, work = fit_block(
                packet,
                maxiter=options["maxiter"],
                maxfun=options["maxfun"],
                hard_real=options["hard_real"],
            )
        result.append(
            Proposal(
                task["block_id"],
                task["version"],
                task["basis_epoch"],
                task["input_digest"],
                packet.start,
                packet.end,
                tuple(tensors),
                work,
                {
                    "cpu_seconds": time.process_time() - cpu,
                    "cpu_scope": "worker_process_interval"
                    if architecture == "workers"
                    else "serial_nonoverlapping_process_interval"
                    if architecture == "serial"
                    else "central_overlapping_process_interval_not_additive",
                    "wall_seconds": time.perf_counter() - started,
                    "started_monotonic": started,
                    "finished_monotonic": time.perf_counter(),
                    "pid": os.getpid(),
                    "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                },
            )
        )
    return result


def _worker_main(connection, scopes, affinity):
    if affinity and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, affinity)
    while True:
        message = pickle.loads(connection.recv_bytes())
        if message["kind"] == "close":
            break
        try:
            result = _perform(scopes, message["tasks"], message["options"], message["delay"])
            reply = {"ok": True, "proposals": result}
        except Exception as error:
            reply = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "fit_work": getattr(error, "work", None),
            }
        reply["process"] = {
            "pid": os.getpid(),
            "cpu_seconds": time.process_time(),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        connection.send_bytes(pickle.dumps(reply, protocol=5))
    connection.close()


class ScopedExecutor:
    """Persistent scoped workers, equally parallel central threads, or serial calls.

    Observation scopes are installed once, assigned in contiguous logical-block
    groups to a fixed number of actual workers. `.fit` returns all batch proposals;
    the caller commits only after every proposal and its version are checked.
    """

    def __init__(self, packets, *, architecture="central", workers=2, cpu_affinity=None):
        if (
            architecture not in ("central", "workers", "serial")
            or type(workers) is not int
            or workers < 1
        ):
            raise ValueError("Invalid architecture/worker count")
        if not packets or any(not isinstance(p, WindowPacket) for p in packets.values()):
            raise ValueError("Install explicit scoped WindowPackets")
        self.architecture, self.workers = architecture, workers
        self.started, self.cpu_started = time.perf_counter(), time.process_time()
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.child_cpu_started = child.ru_utime + child.ru_stime
        self.initial_scopes = {key: _scope(value) for key, value in packets.items()}
        ids = sorted(packets)
        self.owners = {key: min(workers - 1, i * workers // len(ids)) for i, key in enumerate(ids)}
        self.scopes = [
            {key: self.initial_scopes[key] for key in ids if self.owners[key] == owner}
            for owner in range(workers)
        ]
        self.affinity = tuple(cpu_affinity or sorted(os.sched_getaffinity(0)))
        if not self.affinity or not set(self.affinity).issubset(os.sched_getaffinity(0)):
            raise ValueError("Requested worker affinity exceeds the explicit parent allocation")
        self.context = mp.get_context("spawn")
        self.processes, self.connections, self.live_resources = {}, {}, {}
        self.request_bytes = self.reply_bytes = self.install_bytes = 0
        self.restart_count, self.closed = 0, False
        self.fault_events = []
        self.sampled_peak_total_rss_kib = 0
        self.sampled_peak_rss_by_pid = {}
        self.monitor_stop = Event()
        self.thread_pool = (
            ThreadPoolExecutor(max_workers=workers) if architecture == "central" else None
        )
        if architecture == "workers":
            for owner in range(workers):
                self._spawn(owner)
        else:
            self.install_bytes = sum(len(pickle.dumps(scope, protocol=5)) for scope in self.scopes)
        self.monitor = Thread(target=self._monitor_memory, daemon=True)
        self.monitor.start()

    def _monitor_memory(self):
        while not self.monitor_stop.is_set():
            total = 0
            pids = [os.getpid()] + [p.pid for p in list(self.processes.values()) if p.pid]
            for pid in pids:
                try:
                    with open(f"/proc/{pid}/status") as status:
                        line = next(line for line in status if line.startswith("VmRSS:"))
                    rss = int(line.split()[1])
                except (OSError, StopIteration):
                    continue
                total += rss
                self.sampled_peak_rss_by_pid[pid] = max(
                    self.sampled_peak_rss_by_pid.get(pid, 0), rss
                )
            self.sampled_peak_total_rss_kib = max(self.sampled_peak_total_rss_kib, total)
            self.monitor_stop.wait(0.02)

    def _spawn(self, owner):
        parent, child = self.context.Pipe()
        chunks = np.array_split(self.affinity, self.workers)
        affinity = tuple(int(x) for x in chunks[owner]) or self.affinity
        process = self.context.Process(
            target=_worker_main, args=(child, self.scopes[owner], affinity)
        )
        process.start()
        child.close()
        self.processes[owner], self.connections[owner] = process, parent
        self.install_bytes += len(pickle.dumps(self.scopes[owner], protocol=5))

    def fit(
        self,
        tasks,
        *,
        version,
        basis_epoch,
        maxiter,
        maxfun,
        hard_real=False,
        fault=None,
        noop=False,
    ):
        if self.closed or type(version) is not int or version < 0 or not basis_epoch:
            raise ValueError("Invalid execution/version state")
        grouped = {i: [] for i in range(self.workers)}
        for block_id, packet in tasks:
            if block_id not in self.initial_scopes:
                raise ValueError("Unknown block scope")
            scope = self.initial_scopes[block_id]
            if _digest(packet.counts) != scope["count_digest"]:
                raise ValueError("Installed observations cannot change")
            data = _wire_packet(packet)
            _rehydrate(scope, data)
            grouped[self.owners[block_id]].append(
                {
                    "block_id": block_id,
                    "version": version,
                    "basis_epoch": basis_epoch,
                    "input_digest": tensor_digest(packet.tensors),
                    "packet": data,
                }
            )
        options = dict(maxiter=maxiter, maxfun=maxfun, hard_real=hard_real, noop=noop)
        fault_owner = self.owners[fault["block_id"]] if fault else None
        if fault and fault["mode"] not in ("slow", "drop"):
            raise ValueError("Unknown injected fault")
        futures, delayed, responses = {}, [], []
        fault_record = None
        if fault:
            fault_record = {
                "mode": fault["mode"],
                "owner": fault_owner,
                "requested_seconds": float(fault["seconds"]),
                "injected_monotonic": time.perf_counter(),
            }
            fault_record["unavailable_until_monotonic"] = fault_record[
                "injected_monotonic"
            ] + float(fault["seconds"])
            self.fault_events.append(fault_record)
        for owner, group in grouped.items():
            if not group:
                continue
            if fault and owner == fault_owner and fault["mode"] == "drop":
                if self.architecture == "workers":
                    self.processes[owner].terminate()
                    self.processes[owner].join()
                    self.connections[owner].close()
                    self.restart_count += 1
                delayed.append((owner, group))
                continue
            delay = (
                fault_record["unavailable_until_monotonic"] if fault and owner == fault_owner else 0
            )
            message = dict(kind="fit", tasks=group, options=options, delay=delay)
            encoded = pickle.dumps(message, protocol=5)
            self.request_bytes += len(encoded)
            if self.architecture == "workers":
                self.connections[owner].send_bytes(encoded)
            elif self.architecture == "serial":
                futures[owner] = _perform(self.scopes[owner], group, options, delay, "serial")
            else:
                futures[owner] = self.thread_pool.submit(
                    _perform, self.scopes[owner], group, options, delay, "central"
                )
        # The unaffected owner runs while the fault-zone task is unavailable.
        if delayed:
            time.sleep(max(0.0, fault_record["unavailable_until_monotonic"] - time.perf_counter()))
            fault_record["availability_released_monotonic"] = time.perf_counter()
            for owner, group in delayed:
                if self.architecture == "workers":
                    self._spawn(owner)
                message = dict(kind="fit", tasks=group, options=options, delay=0)
                encoded = pickle.dumps(message, protocol=5)
                self.request_bytes += len(encoded)
                if self.architecture == "workers":
                    self.connections[owner].send_bytes(encoded)
                elif self.architecture == "serial":
                    futures[owner] = _perform(self.scopes[owner], group, options, 0, "serial")
                else:
                    futures[owner] = self.thread_pool.submit(
                        _perform, self.scopes[owner], group, options, 0, "central"
                    )
        for owner, group in grouped.items():
            if not group:
                continue
            if self.architecture == "workers":
                if not self.connections[owner].poll(180):
                    raise TimeoutError("Scoped worker exceeded the per-batch safety wait")
                raw = self.connections[owner].recv_bytes()
                self.reply_bytes += len(raw)
                reply = pickle.loads(raw)
                self.live_resources[reply["process"]["pid"]] = reply["process"]
                if not reply["ok"]:
                    raise RuntimeError(
                        f"Scoped worker failed: {reply['error']}; work={reply['fit_work']}"
                    )
                responses.extend(reply["proposals"])
            else:
                proposals = (
                    futures[owner] if self.architecture == "serial" else futures[owner].result()
                )
                self.reply_bytes += len(pickle.dumps(proposals, protocol=5))
                responses.extend(proposals)
        return sorted(responses, key=lambda proposal: proposal.block_id)

    def summary(self):
        parent = time.process_time() - self.cpu_started
        if self.closed:
            child_cpu = self.final_child_cpu
        else:
            child_cpu = sum(r["cpu_seconds"] for r in self.live_resources.values())
        return {
            "architecture": self.architecture,
            "actual_workers": 1 if self.architecture == "serial" else self.workers,
            "configured_regional_owners": self.workers,
            "logical_blocks": len(self.initial_scopes),
            "wall_seconds": time.perf_counter() - self.started,
            "parent_cpu_seconds": parent,
            "children_cpu_seconds": child_cpu,
            "aggregate_cpu_seconds_estimate": parent + child_cpu,
            "aggregate_cpu_scope": "reaped_children_plus_parent"
            if self.closed
            else "live_children_through_last_report_plus_parent",
            "initial_and_recovery_scope_serialized_bytes": self.install_bytes,
            "task_serialized_bytes": self.request_bytes,
            "reply_serialized_bytes": self.reply_bytes,
            "transport_scope": "actual_pipe_payloads_for_workers; equivalent_pickle_payloads_for_central; spawn_bootstrap_excluded",
            "retained_count_bytes_by_worker": [
                sum(s["counts"].nbytes for s in scopes.values()) for scopes in self.scopes
            ],
            "retained_count_bytes_by_block": {
                str(k): s["counts"].nbytes for k, s in self.initial_scopes.items()
            },
            "observed_windows_by_worker": [
                sorted({w for s in scopes.values() for w in s["windows"]}) for scopes in self.scopes
            ],
            "worker_process_resources": list(self.live_resources.values()),
            "coordinator_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "worker_restart_count": self.restart_count,
            "fault_events": list(self.fault_events),
            "sampled_peak_concurrent_rss_kib": self.sampled_peak_total_rss_kib,
            "sampled_peak_rss_kib_by_pid": dict(self.sampled_peak_rss_by_pid),
            "memory_scope": "20ms /proc resident-set samples; shared pages counted per process; not proportional/private-set memory",
            "scope": "coordinator retains assembly/full counts; workers receive regional observations only",
        }

    def close(self):
        if self.closed:
            return self.summary()
        if self.thread_pool:
            self.thread_pool.shutdown(wait=True)
        for owner, process in self.processes.items():
            if process.is_alive():
                try:
                    self.connections[owner].send_bytes(pickle.dumps({"kind": "close"}, protocol=5))
                except (BrokenPipeError, EOFError, OSError):
                    process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            self.connections[owner].close()
        self.monitor_stop.set()
        self.monitor.join()
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.final_child_cpu = usage.ru_utime + usage.ru_stime - self.child_cpu_started
        self.closed = True
        return self.summary()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def commit_batch(current, proposals, tasks, *, version, basis_epoch):
    """Validate a full frozen batch before deterministic disjoint writes."""
    arrays = list(_chain(current, open_boundary=True))
    inputs = dict(tasks)
    if len(inputs) != len(tasks) or len(proposals) != len(inputs):
        raise ValueError("Duplicate/missing tasks or proposals")
    occupied, seen = set(), set()
    for proposal in proposals:
        if proposal.block_id in seen or proposal.block_id not in inputs:
            raise ValueError("Unknown/duplicate proposal")
        seen.add(proposal.block_id)
        packet = inputs[proposal.block_id]
        if proposal.version != version or proposal.basis_epoch != basis_epoch:
            raise ValueError("Stale or foreign bond-basis proposal")
        if proposal.input_digest != tensor_digest(packet.tensors):
            raise ValueError("Proposal does not match its frozen snapshot")
        if (proposal.start, proposal.end) != (packet.start, packet.end):
            raise ValueError("Proposal core differs from installed scope")
        sites = set(range(packet.start, packet.end + 1))
        if occupied & sites:
            raise ValueError("Overlapping core writes cannot be committed together")
        occupied |= sites
        if len(proposal.tensors) != len(sites):
            raise ValueError("Incorrect proposed core length")
        for old, new in zip(arrays[packet.start : packet.end + 1], proposal.tensors, strict=True):
            if old.shape != new.shape or not np.all(np.isfinite(new)):
                raise ValueError("Invalid core shape/nonfinite proposal")
    for proposal in sorted(proposals, key=lambda p: p.block_id):
        arrays[proposal.start : proposal.end + 1] = proposal.tensors
    return tuple(arrays)


def fit_scoped(
    tensors,
    counts,
    *,
    architecture="central",
    workers=2,
    core_width=10,
    passes=2,
    maxiter=10,
    maxfun=20,
    hard_real=False,
    fault=None,
    cpu_affinity=None,
    noop=False,
    checkpoint_callback=None,
):
    """Red/black frozen-batch updates; checkpoint every committed color batch.

    This Jacobi-within-color algorithm differs from the historical overlapping,
    sequential relay. Every architecture executes exactly this rule. Serial mode
    evaluates the SAME frozen batches consecutively, not a Gauss-Seidel sweep.

    ``checkpoint_callback(name, tensors, metadata)`` receives independent read-only
    copies at the initial state and immediately after every committed color batch.
    Commit timestamps originate at entry, include executor startup/cold compilation,
    and precede callback persistence; its cost is included in subsequent timestamps
    and the final call wall time. They are not file modification times. The caller
    must include any earlier initialization/import cost in its pipeline clock.
    """
    fit_started, fit_cpu_started = time.perf_counter(), time.process_time()
    if checkpoint_callback is not None and not callable(checkpoint_callback):
        raise ValueError("Checkpoint callback must be callable")
    current = tuple(_chain(tensors, open_boundary=True))
    counts, _ = checked_counts(counts, len(current), positive=True)
    plan = core_plan(len(current), core_width)
    installed = {i: make_local_packet(current, counts, *core) for i, core in enumerate(plan)}
    epoch = tensor_digest(current)
    checkpoints, records, checkpoint_times = [current], [], []
    version = 0

    def timestamp(name, *, sweep=None, color=None):
        committed = time.perf_counter()
        metadata = {
            "name": name,
            "kind": "initial" if sweep is None else "complete_color_batch",
            "version": version,
            "sweep": sweep,
            "color": color,
            "eligible_for_selection": True,
            "committed_monotonic": committed,
            "elapsed_wall_seconds": committed - fit_started,
            "parent_process_cpu_seconds_from_call": time.process_time() - fit_cpu_started,
            "cpu_scope": "single parent process clock; excludes child CPU; never sum overlapping proposal intervals",
            "candidate_sha256": tensor_digest(current),
            "referee_used": False,
        }
        if checkpoint_callback is not None:
            copied = tuple(np.array(tensor, copy=True) for tensor in current)
            for tensor in copied:
                tensor.setflags(write=False)
            checkpoint_callback(name, copied, dict(metadata))
        metadata["available_elapsed_wall_seconds"] = time.perf_counter() - fit_started
        metadata["callback_wall_seconds"] = (
            metadata["available_elapsed_wall_seconds"] - metadata["elapsed_wall_seconds"]
        )
        checkpoint_times.append(metadata)
        return metadata

    timestamp("initial")
    executor = ScopedExecutor(
        installed, architecture=architecture, workers=workers, cpu_affinity=cpu_affinity
    )
    try:
        for sweep in range(passes):
            for color in (0, 1):
                tasks = [
                    (i, make_local_packet(current, counts, *core))
                    for i, core in enumerate(plan)
                    if i % 2 == color
                ]
                if not tasks:
                    continue
                inject = fault if fault and version == fault.get("version", 0) else None
                proposals = executor.fit(
                    tasks,
                    version=version,
                    basis_epoch=epoch,
                    maxiter=maxiter,
                    maxfun=maxfun,
                    hard_real=hard_real,
                    fault=inject,
                    noop=noop,
                )
                current = commit_batch(
                    current, proposals, tasks, version=version, basis_epoch=epoch
                )
                version += 1
                checkpoint = timestamp(f"batch-{version:03d}", sweep=sweep, color=color)
                records.append(
                    {
                        "sweep": sweep,
                        "color": color,
                        "version": version - 1,
                        "checkpoint": checkpoint,
                        "proposals": [
                            {"block_id": p.block_id, "work": p.work, "resources": p.resources}
                            for p in proposals
                        ],
                    }
                )
                checkpoints.append(current)
    finally:
        accounting = executor.close()
    return (
        current,
        {
            "method": "red_black_scoped_blocks",
            "core_width": core_width,
            "passes": passes,
            "turns": records,
            "resources": accounting,
            "basis_protocol": "inherited shared coordinate epoch; no independent boundary recanonicalization",
            "snapshot_versions": version,
            "checkpoint_times": checkpoint_times,
            "fit_started_monotonic": fit_started,
            "call_wall_seconds": time.perf_counter() - fit_started,
            "checkpoint_clock_scope": "fit_scoped entry through actual commits, includes executor startup; available time includes callback copying/persistence",
        },
        checkpoints,
    )

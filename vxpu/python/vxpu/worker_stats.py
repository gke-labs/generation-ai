# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyright: strict

"""Per-session function execution statistics and thread-safe CPU/CUDA timers for TensorWorker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import enum
import time

import torch

from vxpu import speculative_loop, worker_pb2

# Number of pending CUDA timers before attempting a non-blocking drain.
DRAIN_EVERY: int = 8
# Hard cap on pending CUDA timers to bound event memory when CPU outruns GPU.
MAX_PENDING_CUDA_EVENTS: int = 256
# Maximum character length for recorded compile/fallback error summaries.
MAX_COMPILE_ERROR_LEN: int = 256


class CompileStatus(enum.Enum):
    """Compilation outcome observed for one session function."""

    UNSPECIFIED = "unspecified"
    DISABLED = "disabled"
    UNCOMPILED = "uncompiled"
    COMPILED = "compiled"
    EAGER_FALLBACK = "eager_fallback"


def format_compile_error(text: str, max_len: int = MAX_COMPILE_ERROR_LEN) -> str:
    """Normalizes whitespace and truncates a compile or fallback error message."""
    if max_len <= 0:
        return ""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[:max_len] if max_len <= 3 else collapsed[: max_len - 3].rstrip() + "..."


def format_compile_exception(exc: BaseException, max_len: int = MAX_COMPILE_ERROR_LEN) -> str:
    """Formats a compile or fallback exception into a concise single-line summary."""
    detail = str(exc).strip()
    return format_compile_error(f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__, max_len)


@dataclass(frozen=True, slots=True)
class CompileOutcome:
    """Compilation status, backend name, and bounded fallback error for a function."""

    status: CompileStatus = CompileStatus.UNSPECIFIED
    backend: str = ""
    error: str = ""


class OpTimer:
    """Measures operator or function duration eagerly on CPU/XLA or lazily via CUDA events.

    Safe for concurrent readers once stop() returns: another session's eviction
    may read elapsed_s() through Lineage while the owning session polls or drains
    the same timer.
    """

    def __init__(self, device: torch.device) -> None:
        self._t0 = time.perf_counter()
        self._events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self._start_ev: torch.cuda.Event | None = None
        self._stream: torch.cuda.Stream | None = None
        self._elapsed_s: float | None = None
        if device.type == "cuda" and torch.cuda.is_available():
            self._stream = torch.cuda.current_stream(device)
            self._start_ev = torch.cuda.Event(enable_timing=True)
            self._start_ev.record(self._stream)

    def stop(self) -> None:
        """Stops timing immediately after the timed operator or function finishes."""
        if self._start_ev is not None and self._stream is not None:
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record(self._stream)
            self._events = (self._start_ev, end_ev)
            self._start_ev = self._stream = None
        else:
            self._elapsed_s = max(0.0, time.perf_counter() - self._t0)

    @property
    def resolved_s(self) -> float | None:
        """Returns the resolved duration in seconds if already measured, else None."""
        return self._elapsed_s

    def is_ready(self) -> bool:
        """Reports whether elapsed_s() can return without synchronizing."""
        if self._elapsed_s is not None:
            return True
        events = self._events
        return events is None or events[1].query()

    def synchronize(self) -> None:
        """Waits for the CUDA end event when the duration is not yet resolved."""
        if self._elapsed_s is not None:
            return
        events = self._events
        if events is not None:
            events[1].synchronize()

    def elapsed_s(self) -> float:
        """Returns elapsed duration in seconds, synchronizing CUDA events once if needed."""
        elapsed = self._elapsed_s
        if elapsed is not None:
            return elapsed
        events = self._events
        if events is None:
            return self._elapsed_s or 0.0
        start_ev, end_ev = events
        if not end_ev.query():
            end_ev.synchronize()
        elapsed = max(0.0, float(start_ev.elapsed_time(end_ev)) / 1000.0)
        self._elapsed_s = elapsed
        self._events = None
        return elapsed


@dataclass
class FunctionStats:
    """Execution statistics for one function handle within a worker session."""

    handle: int
    name: str
    call_count: int = 0
    total_ms: float = 0.0
    last_ms: float = 0.0
    freed: bool = False
    compile_ms: float = 0.0
    warm_call_count: int = 0
    warm_total_ms: float = 0.0
    compile_status: CompileStatus = CompileStatus.UNSPECIFIED
    compile_backend: str = ""
    compile_error: str = ""
    speculation: worker_pb2.SpeculationRunStats | None = None

    @property
    def mean_ms(self) -> float:
        return self.total_ms / self.call_count if self.call_count > 0 else 0.0

    @property
    def warm_mean_ms(self) -> float:
        return self.warm_total_ms / self.warm_call_count if self.warm_call_count > 0 else 0.0


class SessionStatsTracker:
    """Tracks per-function call counts and latencies for one worker session.

    Callers must hold the owning session lock around all methods.
    """

    def __init__(self) -> None:
        self._records: dict[int, FunctionStats] = {}
        self._pending: deque[tuple[int, str, OpTimer, bool]] = deque()

    def register_function(
        self, handle: int, name: str, outcome: CompileOutcome = CompileOutcome()
    ) -> None:
        self._records[handle] = FunctionStats(handle=handle, name=name)
        self.set_compile_outcome(handle, outcome)

    def set_compile_outcome(self, handle: int, outcome: CompileOutcome) -> None:
        """Updates the recorded compile status, backend, and bounded error for a function."""
        rec = self._records.get(handle)
        if rec is None:
            return
        rec.compile_status = outcome.status
        if outcome.backend:
            rec.compile_backend = outcome.backend
        rec.compile_error = format_compile_error(outcome.error) if outcome.error else ""

    def record_speculation(
        self, handle: int, name: str, stats: worker_pb2.SpeculationRunStats
    ) -> None:
        """Accumulates raw speculative decoding stats for one function invocation."""
        rec = self._records.get(handle)
        if rec is None:
            rec = FunctionStats(handle=handle, name=name)
            self._records[handle] = rec
        if rec.speculation is None:
            rec.speculation = worker_pb2.SpeculationRunStats()
        speculative_loop.merge_speculation_stats(rec.speculation, stats)

    def mark_freed(self, handle: int) -> None:
        """Marks a freed function while keeping stats for called or pending work."""
        rec = self._records.get(handle)
        if rec is None:
            return
        rec.freed = True
        if rec.call_count == 0 and not any(h == handle for h, _, _, _ in self._pending):
            self._records.pop(handle, None)

    def commit_call(
        self,
        handle: int,
        name: str,
        timer: OpTimer,
        *,
        compiled: bool = False,
    ) -> None:
        """Commits a stopped timer into the session's per-function counters."""
        if (elapsed_s := timer.resolved_s) is not None and not any(
            h == handle for h, _, _, _ in self._pending
        ):
            self._accumulate(handle, name, elapsed_s * 1e3, compiled=compiled)
            return
        if len(self._pending) >= MAX_PENDING_CUDA_EVENTS - 1:
            self.drain(wait=False)
            if len(self._pending) >= MAX_PENDING_CUDA_EVENTS - 1:
                self._pending[len(self._pending) // 2][2].synchronize()
                self.drain(wait=False)
        elif len(self._pending) >= DRAIN_EVERY - 1:
            self.drain(wait=False)
        if (elapsed_s := timer.resolved_s) is not None and not any(
            h == handle for h, _, _, _ in self._pending
        ):
            self._accumulate(handle, name, elapsed_s * 1e3, compiled=compiled)
            return
        self._records.setdefault(handle, FunctionStats(handle=handle, name=name))
        self._pending.append((handle, name, timer, compiled))

    def drain(self, *, wait: bool) -> None:
        """Reads back pending CUDA timers.

        When wait is False, drains only timers already completed on the GPU.
        When wait is True, synchronizes and drains every pending timer.
        """
        if not self._pending:
            return
        if wait:
            self._pending[-1][2].synchronize()
        while self._pending:
            handle, name, timer, compiled = self._pending[0]
            if not wait and not timer.is_ready():
                break
            self._pending.popleft()
            self._accumulate(handle, name, timer.elapsed_s() * 1e3, compiled=compiled)

    def _accumulate(
        self,
        handle: int,
        name: str,
        elapsed_ms: float,
        *,
        compiled: bool = False,
    ) -> None:
        rec = self._records.get(handle)
        if rec is None:
            rec = FunctionStats(handle=handle, name=name, freed=True)
            self._records[handle] = rec
        rec.call_count += 1
        rec.total_ms += elapsed_ms
        rec.last_ms = elapsed_ms
        if compiled:
            rec.compile_ms += elapsed_ms
        else:
            rec.warm_call_count += 1
            rec.warm_total_ms += elapsed_ms

    def snapshot(self) -> list[FunctionStats]:
        """Drains pending timers and returns per-function stats ordered by handle."""
        self.drain(wait=True)
        out: list[FunctionStats] = []
        for h in sorted(self._records):
            rec = self._records[h]
            spec_copy: worker_pb2.SpeculationRunStats | None = None
            if rec.speculation is not None:
                spec_copy = worker_pb2.SpeculationRunStats()
                spec_copy.CopyFrom(rec.speculation)
            out.append(replace(rec, speculation=spec_copy))
        return out

    def clear(self) -> None:
        self._pending.clear()
        self._records.clear()

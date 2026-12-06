# pyright: strict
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
"""Raw GPU kernel trace capture for live decode steps.

This module captures raw GPU kernel timings from the actual running decode
path (including compiled CUDA-graph replays) using torch.profiler / CUPTI and
returns typed DecodeStepTrace and DecodeKernelProfile protobuf messages.
Attribution of kernels back to plan tree nodes lives in Go.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import statistics
import time
from typing import Protocol, TypeVar

import torch

from . import vxpu_pb2

SEGMENT_SCOPE_PREFIX = "vxpu.segment:"
PROFILER_BACKEND_CUPTI = "torch.profiler.cupti"

_T = TypeVar("_T")


class _KinetoEventProto(Protocol):
    """Minimal typed view of torch._C._profiler._KinetoEvent."""

    def name(self) -> str: ...
    def device_type(self) -> torch.profiler.DeviceType: ...
    def start_ns(self) -> int: ...
    def duration_ns(self) -> int: ...
    def correlation_id(self) -> int: ...
    def is_user_annotation(self) -> bool: ...
    def device_resource_id(self) -> int: ...


class _KinetoResultsProto(Protocol):
    """Minimal typed view of torch._C._profiler._ProfilerResult."""

    def events(self) -> Sequence[_KinetoEventProto]: ...


class _InnerProfilerProto(Protocol):
    """Minimal typed view of torch.autograd.profiler.profile."""

    @property
    def kineto_results(self) -> _KinetoResultsProto | None: ...


class _ProfilerProto(Protocol):
    """Minimal typed view of torch.profiler.profile."""

    @property
    def profiler(self) -> _InnerProfilerProto | None: ...


@dataclass(frozen=True)
class RawKernelSample:
    """One raw GPU kernel observation extracted from a profiler trace."""

    name: str
    segment: str
    start_us: float
    duration_us: float
    stream: int


def extract_kernels_from_kineto(
    events: Sequence[_KinetoEventProto],
) -> list[RawKernelSample]:
    """Extracts ordered GPU kernel samples and enclosing segment names from Kineto events."""
    segment_spans: list[tuple[int, int, str]] = []
    corr_to_segment: dict[int, str] = {}

    for ev in events:
        if ev.device_type() != torch.profiler.DeviceType.CPU:
            continue
        name = ev.name()
        if name.startswith(SEGMENT_SCOPE_PREFIX):
            start = int(ev.start_ns())
            dur = int(ev.duration_ns())
            segment_spans.append((start, start + dur, name[len(SEGMENT_SCOPE_PREFIX) :]))

    segment_spans.sort(key=lambda item: (item[0], item[1]))

    if segment_spans:
        for ev in events:
            if ev.device_type() != torch.profiler.DeviceType.CPU:
                continue
            corr = int(ev.correlation_id())
            if corr <= 0:
                continue
            ev_start = int(ev.start_ns())
            matched_segment = ""
            for span_start, span_end, seg_name in segment_spans:
                if span_start <= ev_start <= span_end:
                    matched_segment = seg_name
            if matched_segment:
                corr_to_segment[corr] = matched_segment

    default_segment = segment_spans[0][2] if len(segment_spans) == 1 else ""
    gpu_samples: list[tuple[float, int, RawKernelSample]] = []
    for idx, ev in enumerate(events):
        if ev.device_type() != torch.profiler.DeviceType.CUDA:
            continue
        ev_name = ev.name()
        if ev_name.startswith(SEGMENT_SCOPE_PREFIX) or ev.is_user_annotation():
            continue
        dur_us = float(ev.duration_ns()) / 1e3
        if dur_us <= 0.0:
            continue
        start_us = float(ev.start_ns()) / 1e3
        corr = int(ev.correlation_id())
        segment = corr_to_segment.get(corr, default_segment)
        gpu_samples.append(
            (
                start_us,
                idx,
                RawKernelSample(
                    name=ev_name,
                    segment=segment,
                    start_us=start_us,
                    duration_us=dur_us,
                    stream=int(ev.device_resource_id()),
                ),
            )
        )

    return _normalize_samples(gpu_samples)


def _normalize_samples(
    indexed: list[tuple[float, int, RawKernelSample]],
) -> list[RawKernelSample]:
    if not indexed:
        return []
    indexed.sort(key=lambda item: (item[0], item[1]))
    base_start = indexed[0][0]
    return [
        RawKernelSample(
            name=sample.name,
            segment=sample.segment,
            start_us=max(0.0, sample.start_us - base_start),
            duration_us=sample.duration_us,
            stream=sample.stream,
        )
        for _, _, sample in indexed
    ]


def build_step_trace(
    step_index: int,
    wall_ms: float,
    cuda_event_ms: float,
    samples: Sequence[RawKernelSample],
) -> vxpu_pb2.DecodeStepTrace:
    """Converts raw kernel samples for one decode step into a DecodeStepTrace proto."""
    events: list[vxpu_pb2.DecodeKernelEvent] = []
    kernel_sum_us = 0.0
    for order, sample in enumerate(samples):
        kernel_sum_us += sample.duration_us
        events.append(
            vxpu_pb2.DecodeKernelEvent(
                name=sample.name,
                segment=sample.segment,
                start_us=sample.start_us,
                duration_us=sample.duration_us,
                order=order,
                stream=sample.stream,
            )
        )
    return vxpu_pb2.DecodeStepTrace(
        step_index=step_index,
        wall_ms=wall_ms,
        cuda_event_ms=cuda_event_ms,
        kernel_sum_us=kernel_sum_us,
        events=events,
    )


def build_profile(
    plan_hash: str,
    device_name: str,
    steps: Sequence[vxpu_pb2.DecodeStepTrace],
    unprofiled_step_ms: Sequence[float] = (),
) -> vxpu_pb2.DecodeKernelProfile | None:
    """Builds a DecodeKernelProfile protobuf when at least one step captured GPU kernels."""
    non_empty_steps = [step for step in steps if len(step.events) > 0]
    if not non_empty_steps:
        return None
    measured_step_ms = (
        float(statistics.median(unprofiled_step_ms)) if unprofiled_step_ms else 0.0
    )
    return vxpu_pb2.DecodeKernelProfile(
        plan_hash=plan_hash,
        device=device_name,
        backend=PROFILER_BACKEND_CUPTI,
        measured_step_ms=measured_step_ms,
        steps=non_empty_steps,
    )


def profile_decode_step(
    step_fn: Callable[[], _T],
    device: str,
    step_index: int,
) -> tuple[_T, vxpu_pb2.DecodeStepTrace]:
    """Runs step_fn once under CUPTI profiling on CUDA and returns (result, DecodeStepTrace).

    Does not modify the compiled graph, CUDA graph capture, or executed kernels.
    """
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        raise RuntimeError(f"CUPTI decode profiling requires CUDA, got device={device!r}")

    torch.cuda.synchronize(device)
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    started = time.perf_counter()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        start_ev.record()
        result = step_fn()
        end_ev.record()
        torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - started) * 1e3
    cuda_event_ms = float(start_ev.elapsed_time(end_ev))

    samples = _extract_kineto_samples(prof)
    trace = build_step_trace(
        step_index=step_index,
        wall_ms=wall_ms,
        cuda_event_ms=cuda_event_ms,
        samples=samples,
    )
    return result, trace


def _extract_kineto_samples(prof: _ProfilerProto) -> list[RawKernelSample]:
    inner_profiler = prof.profiler
    if inner_profiler is None:
        return []
    kineto_results = inner_profiler.kineto_results
    if kineto_results is None:
        return []
    return extract_kernels_from_kineto(kineto_results.events())

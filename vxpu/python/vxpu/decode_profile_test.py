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
"""Unit tests for raw decode GPU kernel trace capture."""

from __future__ import annotations

from dataclasses import dataclass
import unittest

import torch

from . import decode_profile, testutil


@dataclass
class _FakeKinetoEvent:
    _name: str
    _device_type: torch.profiler.DeviceType
    _start_ns: int
    _duration_ns: int
    _corr_id: int
    _stream: int = 0
    _user_annotation: bool = False

    def name(self) -> str:
        return self._name

    def device_type(self) -> torch.profiler.DeviceType:
        return self._device_type

    def start_ns(self) -> int:
        return self._start_ns

    def duration_ns(self) -> int:
        return self._duration_ns

    def correlation_id(self) -> int:
        return self._corr_id

    def is_user_annotation(self) -> bool:
        return self._user_annotation

    def device_resource_id(self) -> int:
        return self._stream


class DecodeProfileTest(unittest.TestCase):
    def test_extract_kernels_from_kineto_correlates_segments_and_orders(self) -> None:
        events = [
            _FakeKinetoEvent(
                "vxpu.segment:submod_0", torch.profiler.DeviceType.CPU, 1_000_000, 500_000, 0
            ),
            _FakeKinetoEvent(
                "cudaGraphLaunch", torch.profiler.DeviceType.CPU, 1_100_000, 50_000, 11
            ),
            _FakeKinetoEvent(
                "vxpu.segment:submod_1", torch.profiler.DeviceType.CPU, 2_000_000, 500_000, 0
            ),
            _FakeKinetoEvent(
                "cudaGraphLaunch", torch.profiler.DeviceType.CPU, 2_100_000, 50_000, 22
            ),
            # Deliberately out of order to verify chronological sort and relative start_us.
            _FakeKinetoEvent(
                "int4_moe_down_proj_kernel",
                torch.profiler.DeviceType.CUDA,
                3_500_000,
                120_000,
                22,
                7,
            ),
            _FakeKinetoEvent(
                "int4_gemv_m1_kernel",
                torch.profiler.DeviceType.CUDA,
                3_000_000,
                80_000,
                11,
                7,
            ),
            # Zero-duration marker should be filtered out.
            _FakeKinetoEvent(
                "zero_dur_event",
                torch.profiler.DeviceType.CUDA,
                3_200_000,
                0,
                11,
                7,
            ),
            # CUDA-side user annotation mirroring record_function must not double-count.
            _FakeKinetoEvent(
                "vxpu.segment:submod_0",
                torch.profiler.DeviceType.CUDA,
                3_000_000,
                80_000,
                11,
                7,
                _user_annotation=True,
            ),
            # Generic CUDA user annotation must also be excluded.
            _FakeKinetoEvent(
                "custom_annotation",
                torch.profiler.DeviceType.CUDA,
                3_000_000,
                50_000,
                11,
                7,
                _user_annotation=True,
            ),
        ]

        samples = decode_profile.extract_kernels_from_kineto(events)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].name, "int4_gemv_m1_kernel")
        self.assertEqual(samples[0].segment, "submod_0")
        self.assertAlmostEqual(samples[0].start_us, 0.0)
        self.assertAlmostEqual(samples[0].duration_us, 80.0)
        self.assertEqual(samples[0].stream, 7)

        self.assertEqual(samples[1].name, "int4_moe_down_proj_kernel")
        self.assertEqual(samples[1].segment, "submod_1")
        self.assertAlmostEqual(samples[1].start_us, 500.0)
        self.assertAlmostEqual(samples[1].duration_us, 120.0)

        trace = decode_profile.build_step_trace(
            step_index=0,
            wall_ms=1.5,
            cuda_event_ms=1.1,
            samples=samples,
        )
        self.assertAlmostEqual(trace.kernel_sum_us, 200.0)
        self.assertEqual([ev.order for ev in trace.events], [0, 1])

        profile = decode_profile.build_profile(
            plan_hash="abc123",
            device_name="NVIDIA L4",
            steps=[trace],
            unprofiled_step_ms=[1.4, 1.2, 1.3],
        )
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertEqual(profile.plan_hash, "abc123")
        self.assertEqual(profile.device, "NVIDIA L4")
        self.assertEqual(profile.backend, decode_profile.PROFILER_BACKEND_CUPTI)
        self.assertAlmostEqual(profile.measured_step_ms, 1.3)
        self.assertEqual(len(profile.steps), 1)

    def test_build_profile_returns_none_for_zero_kernel_steps(self) -> None:
        empty_trace = decode_profile.build_step_trace(
            step_index=0,
            wall_ms=1.0,
            cuda_event_ms=0.0,
            samples=(),
        )
        self.assertIsNone(
            decode_profile.build_profile(
                plan_hash="cpu-plan",
                device_name="cpu",
                steps=[empty_trace],
            )
        )

    def test_profile_decode_step_rejects_cpu_device(self) -> None:
        with self.assertRaises(RuntimeError):
            decode_profile.profile_decode_step(lambda: 1, "cpu", step_index=0)

    @testutil.requires_cuda
    def test_profile_decode_step_captures_cuda_graph_replay_kernels(self) -> None:
        a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((512, 512), device="cuda", dtype=torch.bfloat16)

        # Warm up then capture a CUDA graph.
        torch.matmul(a, b, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.matmul(a, b, out=out)
            out.add_(1.0)
        torch.cuda.synchronize()

        def replay() -> torch.Tensor:
            with torch.profiler.record_function("vxpu.segment:submod_0"):
                graph.replay()
            return out

        _, trace = decode_profile.profile_decode_step(replay, "cuda:0", step_index=0)
        self.assertGreater(len(trace.events), 0)
        self.assertGreater(trace.kernel_sum_us, 0.0)
        self.assertGreater(trace.cuda_event_ms, 0.0)
        self.assertTrue(any(ev.segment == "submod_0" for ev in trace.events))
        self.assertFalse(
            any(ev.name.startswith(decode_profile.SEGMENT_SCOPE_PREFIX) for ev in trace.events)
        )


if __name__ == "__main__":
    unittest.main()

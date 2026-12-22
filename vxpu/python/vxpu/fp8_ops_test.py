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

"""Unit tests for vxpu.fp8_ops and the triton_kernel_wrap visit-cap guard."""

from __future__ import annotations

from collections import defaultdict
import importlib
import math
import subprocess
import sys
import time
import types
from typing import Any
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from vxpu import fp8_ops, testutil, worker_server


def _clear_cuda_kernel_cache() -> None:
    """Resets internal CUDA kernel cache state between loader unit tests."""
    setattr(fp8_ops, "_cuda_kernel", None)
    setattr(fp8_ops, "_cuda_kernel_permanent_unavailable", False)
    setattr(fp8_ops, "_cuda_kernel_retry_after", 0.0)


def _quantize_fp8_blocks(
    weight_f32: torch.Tensor,
    block_size: list[int] | None,
    scale_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a 2D [N, K] or 3D [E, N, K] float32 weight into FP8 + inverse scales."""
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    fp8_min = float(torch.finfo(torch.float8_e4m3fn).min)
    if block_size is None:
        max_abs = (
            weight_f32.abs().amax(dim=(-2, -1), keepdim=True)
            if weight_f32.ndim == 3
            else weight_f32.abs().amax()
        ).clamp(min=1e-6)
        inv_scale = (max_abs / fp8_max).to(torch.float32)
        if scale_dtype == torch.float8_e8m0fnu:
            inv_scale = torch.pow(2.0, torch.ceil(torch.log2(inv_scale.clamp(min=1e-30))))
            scale_stored = inv_scale.to(torch.float8_e8m0fnu)
        else:
            scale_stored = inv_scale.to(scale_dtype)
        w_q = (weight_f32 / scale_stored.to(torch.float32)).clamp(fp8_min, fp8_max).to(
            torch.float8_e4m3fn
        )
        return w_q, scale_stored

    block_n, block_k = block_size
    rows, cols = weight_f32.shape[-2], weight_f32.shape[-1]
    scale_n, scale_k = math.ceil(rows / block_n), math.ceil(cols / block_k)
    padded = F.pad(weight_f32, (0, scale_k * block_k - cols, 0, scale_n * block_n - rows))
    blocks = padded.reshape(*weight_f32.shape[:-2], scale_n, block_n, scale_k, block_k)
    inv_scale = (blocks.abs().amax(dim=(-3, -1)).clamp(min=1e-6) / fp8_max).to(torch.float32)
    if scale_dtype == torch.float8_e8m0fnu:
        inv_scale = torch.pow(2.0, torch.ceil(torch.log2(inv_scale.clamp(min=1e-30))))
        scale_stored = inv_scale.to(torch.float8_e8m0fnu)
    else:
        scale_stored = inv_scale.to(scale_dtype)
    q_blocks = (blocks / scale_stored.to(torch.float32).unsqueeze(-1).unsqueeze(-3)).clamp(
        fp8_min, fp8_max
    )
    w_q = q_blocks.reshape(*weight_f32.shape[:-2], scale_n * block_n, scale_k * block_k)[
        ..., :rows, :cols
    ].contiguous().to(torch.float8_e4m3fn)
    return w_q, scale_stored


def _naive_dequant(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: list[int] | None,
) -> torch.Tensor:
    """Elementwise float32 reference dequantization for test verification."""
    w = weight.to(torch.float32)
    s = scale_inv.to(torch.float32)
    if block_size is None:
        if s.ndim == 1 and w.ndim == 3 and s.shape[0] == w.shape[0]:
            s = s[:, None, None]
        return w * s
    block_n, block_k = block_size
    rows, cols = w.shape[-2], w.shape[-1]
    s_exp = s.repeat_interleave(block_n, dim=-2)[..., :rows, :].repeat_interleave(
        block_k, dim=-1
    )[..., :, :cols]
    return w * s_exp


class TestFineGrainedFP8Ops(unittest.TestCase):
    """Tests vxpu::finegrained_fp8_* ops across shapes, scales, and dtypes."""

    def _run_linear_cases(self, device: torch.device) -> None:
        gen = torch.Generator(device="cpu").manual_seed(101)
        cases: list[tuple[tuple[int, ...], int, int, list[int] | None, torch.dtype, torch.dtype]] = [
            ((4, 256), 256, 256, [128, 128], torch.float32, torch.bfloat16),
            ((2, 3, 128), 192, 128, [64, 64], torch.float32, torch.float16),
            ((3, 256), 256, 256, [128, 128], torch.float8_e8m0fnu, torch.bfloat16),
            ((2, 128), 128, 128, [64, 64], torch.float8_e8m0fnu, torch.float16),
            ((5, 96), 80, 96, None, torch.float32, torch.bfloat16),
            ((4, 96), 80, 96, None, torch.float8_e8m0fnu, torch.float16),
            ((3, 200), 150, 200, [128, 128], torch.float32, torch.bfloat16),
            ((2, 200), 150, 200, [128, 128], torch.float8_e8m0fnu, torch.float16),
            ((2, 48), 40, 48, [128, 128], torch.float32, torch.bfloat16),
            ((2, 70), 90, 70, [64, 64], torch.float8_e8m0fnu, torch.bfloat16),
        ]
        atol, rtol = (2e-1, 5e-2) if device.type == "cuda" else (2e-2, 2e-2)
        for in_shape, out_n, in_k, block_size, scale_dtype, act_dtype in cases:
            with self.subTest(
                device=device.type,
                in_shape=in_shape,
                out_n=out_n,
                block_size=block_size,
                scale_dtype=scale_dtype,
                act_dtype=act_dtype,
            ):
                x_cpu = torch.randn(in_shape, generator=gen).to(act_dtype)
                w_q, s = _quantize_fp8_blocks(
                    torch.randn((out_n, in_k), generator=gen), block_size, scale_dtype
                )
                expected = F.linear(x_cpu, _naive_dequant(w_q, s, block_size).to(act_dtype))
                got = torch.ops.vxpu.finegrained_fp8_linear(
                    x_cpu.to(device), w_q.to(device), s.to(device), block_size
                )
                self.assertEqual((got.device.type, got.dtype), (device.type, act_dtype))
                self.assertEqual(tuple(got.shape), (*in_shape[:-1], out_n))
                torch.testing.assert_close(got.cpu(), expected, atol=atol, rtol=rtol)

    def _run_batched_mm_cases(self, device: torch.device) -> None:
        gen = torch.Generator(device="cpu").manual_seed(202)
        cases: list[tuple[int, int, int, int, list[int] | None, torch.dtype, torch.dtype]] = [
            (4, 3, 256, 256, [128, 128], torch.float32, torch.bfloat16),
            (4, 6, 128, 128, [64, 64], torch.float32, torch.float16),
            (3, 5, 256, 256, [128, 128], torch.float8_e8m0fnu, torch.bfloat16),
            (3, 2, 128, 128, [64, 64], torch.float8_e8m0fnu, torch.float16),
            (4, 5, 80, 96, None, torch.float32, torch.bfloat16),
            (4, 3, 80, 96, None, torch.float8_e8m0fnu, torch.float16),
            (3, 4, 150, 200, [128, 128], torch.float32, torch.bfloat16),
            (3, 4, 40, 48, [128, 128], torch.float8_e8m0fnu, torch.bfloat16),
        ]
        atol, rtol = (2e-1, 5e-2) if device.type == "cuda" else (2e-2, 2e-2)
        for num_experts, num_tokens, out_n, in_k, block_size, scale_dtype, act_dtype in cases:
            with self.subTest(
                device=device.type,
                num_experts=num_experts,
                num_tokens=num_tokens,
                block_size=block_size,
                scale_dtype=scale_dtype,
                act_dtype=act_dtype,
            ):
                x_cpu = torch.randn((num_tokens, in_k), generator=gen).to(act_dtype)
                w_q, s = _quantize_fp8_blocks(
                    torch.randn((num_experts, out_n, in_k), generator=gen),
                    block_size,
                    scale_dtype,
                )
                expert_ids = torch.randint(0, num_experts, (num_tokens,), generator=gen, dtype=torch.int32)
                w_ref = _naive_dequant(w_q, s, block_size).to(act_dtype)
                expected = torch.stack(
                    [F.linear(x_cpu[i : i + 1], w_ref[int(expert_ids[i].item())]).squeeze(0) for i in range(num_tokens)],
                    dim=0,
                )
                got = torch.ops.vxpu.finegrained_fp8_batched_mm(
                    x_cpu.to(device), w_q.to(device), s.to(device), expert_ids.to(device), block_size
                )
                self.assertEqual((got.device.type, got.dtype), (device.type, act_dtype))
                self.assertEqual(tuple(got.shape), (num_tokens, out_n))
                torch.testing.assert_close(got.cpu(), expected, atol=atol, rtol=rtol)

    def _run_grouped_mm_cases(self, device: torch.device) -> None:
        gen = torch.Generator(device="cpu").manual_seed(303)
        cases: list[tuple[list[int], int, int, list[int] | None, torch.dtype, torch.dtype, torch.dtype]] = [
            ([2, 0, 3, 1], 256, 256, [128, 128], torch.float32, torch.bfloat16, torch.int32),
            ([1, 2, 0, 2], 128, 128, [64, 64], torch.float32, torch.float16, torch.float32),
            ([3, 1, 2], 256, 256, [128, 128], torch.float8_e8m0fnu, torch.bfloat16, torch.int32),
            ([0, 2, 1], 128, 128, [64, 64], torch.float8_e8m0fnu, torch.float16, torch.int32),
            ([2, 1, 0, 3], 80, 96, None, torch.float32, torch.bfloat16, torch.int32),
            ([1, 0, 2], 80, 96, None, torch.float8_e8m0fnu, torch.float16, torch.float32),
            ([2, 0, 1], 150, 200, [128, 128], torch.float32, torch.bfloat16, torch.int32),
            ([1, 2, 1], 40, 48, [128, 128], torch.float8_e8m0fnu, torch.bfloat16, torch.int32),
        ]
        atol, rtol = (2e-1, 5e-2) if device.type == "cuda" else (2e-2, 2e-2)
        for counts, out_n, in_k, block_size, scale_dtype, act_dtype, count_dtype in cases:
            num_experts, num_tokens = len(counts), sum(counts)
            with self.subTest(
                device=device.type,
                counts=counts,
                block_size=block_size,
                scale_dtype=scale_dtype,
                act_dtype=act_dtype,
            ):
                x_cpu = torch.randn((num_tokens, in_k), generator=gen).to(act_dtype)
                w_q, s = _quantize_fp8_blocks(
                    torch.randn((num_experts, out_n, in_k), generator=gen),
                    block_size,
                    scale_dtype,
                )
                tokens_per_expert = torch.tensor(counts, dtype=count_dtype)
                offsets = torch.cumsum(tokens_per_expert.to(torch.int32), dim=0, dtype=torch.int32)
                w_ref = _naive_dequant(w_q, s, block_size).to(act_dtype)
                parts: list[torch.Tensor] = []
                start = 0
                for e, count in enumerate(counts):
                    if count > 0:
                        parts.append(F.linear(x_cpu[start : start + count], w_ref[e]))
                        start += count
                got = torch.ops.vxpu.finegrained_fp8_grouped_mm(
                    x_cpu.to(device),
                    w_q.to(device),
                    s.to(device),
                    offsets.to(device),
                    tokens_per_expert.to(device),
                    block_size,
                )
                self.assertEqual((got.device.type, got.dtype), (device.type, act_dtype))
                self.assertEqual(tuple(got.shape), (num_tokens, out_n))
                torch.testing.assert_close(got.cpu(), torch.cat(parts, dim=0), atol=atol, rtol=rtol)

    def test_cpu_ops(self) -> None:
        cpu = torch.device("cpu")
        self._run_linear_cases(cpu)
        self._run_batched_mm_cases(cpu)
        self._run_grouped_mm_cases(cpu)

    @testutil.requires_cuda
    def test_cuda_ops(self) -> None:
        cuda = torch.device("cuda")
        self._run_linear_cases(cuda)
        self._run_batched_mm_cases(cuda)
        self._run_grouped_mm_cases(cuda)

    def test_batched_and_grouped_sentinel_and_scalar_scales(self) -> None:
        x = torch.randn((4, 32), dtype=torch.bfloat16)
        w = torch.randn((3, 16, 32)).to(torch.float8_e4m3fn)
        scalar_scale = torch.tensor(0.5, dtype=torch.float32)

        expert_ids = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
        out_batched = torch.ops.vxpu.finegrained_fp8_batched_mm(
            x, w, scalar_scale, expert_ids, None
        )
        self.assertTrue(torch.equal(out_batched[3], torch.zeros(16, dtype=torch.bfloat16)))

        offsets = torch.tensor([1, 2, 3], dtype=torch.int32)
        tpe = torch.tensor([1, 1, 1], dtype=torch.int32)
        out_grouped = torch.ops.vxpu.finegrained_fp8_grouped_mm(
            x, w, scalar_scale, offsets, tpe, None
        )
        self.assertTrue(torch.equal(out_grouped[3], torch.zeros(16, dtype=torch.bfloat16)))

    def test_empty_inputs_and_grouped_dtype_normalization(self) -> None:
        fake_kernel = mock.MagicMock()
        fake_kernel.matmul_grouped.return_value = torch.zeros((2, 16), dtype=torch.bfloat16)

        with (
            mock.patch.object(fp8_ops, "_can_use_cuda_kernel", return_value=True),
            mock.patch.object(fp8_ops, "_load_cuda_kernel", return_value=fake_kernel),
        ):
            # Zero-sized inputs return zeros directly without launching CUDA kernels.
            w2d = torch.empty((16, 32), dtype=torch.float8_e4m3fn)
            s2d = torch.ones((1, 1), dtype=torch.float32)
            w3d = torch.empty((3, 16, 32), dtype=torch.float8_e4m3fn)
            s3d = torch.ones((3, 1, 1), dtype=torch.float32)

            y_lin = torch.ops.vxpu.finegrained_fp8_linear(
                torch.empty((0, 32), dtype=torch.bfloat16), w2d, s2d, [128, 128]
            )
            y_bat = torch.ops.vxpu.finegrained_fp8_batched_mm(
                torch.empty((0, 32), dtype=torch.bfloat16),
                w3d,
                s3d,
                torch.empty((0,), dtype=torch.int32),
                [128, 128],
            )
            y_grp = torch.ops.vxpu.finegrained_fp8_grouped_mm(
                torch.empty((0, 32), dtype=torch.bfloat16),
                w3d,
                s3d,
                torch.zeros((3,), dtype=torch.int32),
                torch.zeros((3,), dtype=torch.float32),
                [128, 128],
            )
            self.assertEqual((tuple(y_lin.shape), y_lin.dtype), ((0, 16), torch.bfloat16))
            self.assertEqual((tuple(y_bat.shape), y_bat.dtype), ((0, 16), torch.bfloat16))
            self.assertEqual((tuple(y_grp.shape), y_grp.dtype), ((0, 16), torch.bfloat16))
            fake_kernel.matmul_2d.assert_not_called()
            fake_kernel.matmul_batched.assert_not_called()
            fake_kernel.matmul_grouped.assert_not_called()

            # Float32 tokens_per_expert and int64 offsets are normalized to int32 for CUDA.
            torch.ops.vxpu.finegrained_fp8_grouped_mm(
                torch.randn((2, 32), dtype=torch.bfloat16),
                w3d,
                s3d,
                torch.tensor([1, 1, 2], dtype=torch.int64),
                torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32),
                [128, 128],
            )
            fake_kernel.matmul_grouped.assert_called_once()
            _, kw = fake_kernel.matmul_grouped.call_args
            self.assertEqual(kw["offsets"].dtype, torch.int32)
            self.assertEqual(kw["tokens_per_expert"].dtype, torch.int32)

    def test_fake_tensor_and_dispatch_registration(self) -> None:
        with FakeTensorMode() as mode:
            x2d = mode.from_tensor(torch.empty((5, 128), dtype=torch.bfloat16))
            x3d = mode.from_tensor(torch.empty((2, 3, 128), dtype=torch.float16))
            w2d = mode.from_tensor(torch.empty((192, 128), dtype=torch.float8_e4m3fn))
            s2d = mode.from_tensor(torch.empty((2, 1), dtype=torch.float32))
            w3d = mode.from_tensor(torch.empty((4, 192, 128), dtype=torch.float8_e4m3fn))
            s3d = mode.from_tensor(torch.empty((4, 2, 1), dtype=torch.float8_e8m0fnu))
            expert_ids = mode.from_tensor(torch.empty((5,), dtype=torch.int32))
            offsets = mode.from_tensor(torch.empty((4,), dtype=torch.int32))
            tpe = mode.from_tensor(torch.empty((4,), dtype=torch.int32))

            y_lin = torch.ops.vxpu.finegrained_fp8_linear(x3d, w2d, s2d, [128, 128])
            y_bat = torch.ops.vxpu.finegrained_fp8_batched_mm(x2d, w3d, s3d, expert_ids, [128, 128])
            y_grp = torch.ops.vxpu.finegrained_fp8_grouped_mm(x2d, w3d, s3d, offsets, tpe, [128, 128])
            self.assertEqual((tuple(y_lin.shape), y_lin.dtype), ((2, 3, 192), torch.float16))
            self.assertEqual((tuple(y_bat.shape), y_bat.dtype), ((5, 192), torch.bfloat16))
            self.assertEqual((tuple(y_grp.shape), y_grp.dtype), ((5, 192), torch.bfloat16))

        if torch._C._get_privateuse1_backend_name() != "tpu":  # pyright: ignore[reportPrivateUsage]
            for op_name in (
                "vxpu::finegrained_fp8_linear",
                "vxpu::finegrained_fp8_batched_mm",
                "vxpu::finegrained_fp8_grouped_mm",
            ):
                table = torch._C._dispatch_dump(op_name)  # pyright: ignore[reportPrivateUsage]
                self.assertIn("CPU:", table)
                self.assertIn("CUDA:", table)
                self.assertIn("XLA:", table)
                self.assertNotIn("PrivateUse1:", table)

    def test_late_tpu_registration_via_torchtpu_import(self) -> None:
        script = "\n".join(
            [
                "import sys, types, torch",
                "from torch.utils.backend_registration import rename_privateuse1_backend",
                "from vxpu import fp8_ops, torchtpu_runtime",
                "ops = ('vxpu::finegrained_fp8_linear', 'vxpu::finegrained_fp8_batched_mm', 'vxpu::finegrained_fp8_grouped_mm')",
                "for op in ops:",
                "    assert 'PrivateUse1:' not in torch._C._dispatch_dump(op), op",
                "rename_privateuse1_backend('tpu')",
                "sys.modules['torch_tpu'] = types.ModuleType('torch_tpu')",
                "torchtpu_runtime._import_torch_tpu()",
                "for op in ops:",
                "    assert 'PrivateUse1:' in torch._C._dispatch_dump(op), op",
                "fp8_ops.ensure_registered()",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")

    def test_cuda_kernel_loader_caches_import_error_and_retries_transient(self) -> None:
        def _noop(*_args: object, **_kwargs: object) -> None:
            return None

        _clear_cuda_kernel_cache()
        try:
            # ImportError is permanently cached: only one import attempt runs.
            with mock.patch.object(
                fp8_ops.importlib,
                "import_module",
                side_effect=ImportError("no kernels"),
            ) as imp:
                self.assertIsNone(fp8_ops._load_cuda_kernel())  # pyright: ignore[reportPrivateUsage]
                self.assertIsNone(fp8_ops._load_cuda_kernel())  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(imp.call_count, 1)

            # Transient Hub/network error falls back during cooldown, then retries and succeeds.
            _clear_cuda_kernel_cache()
            fake_loaded = types.SimpleNamespace(
                matmul_2d=_noop,
                matmul_batched=_noop,
                matmul_grouped=_noop,
            )
            fake_kernels_mod = types.SimpleNamespace(
                get_kernel=mock.Mock(side_effect=[RuntimeError("503 Hub blip"), fake_loaded])
            )
            clock = [100.0]
            with (
                mock.patch.object(fp8_ops.importlib, "import_module", return_value=fake_kernels_mod),
                mock.patch.object(fp8_ops.time, "monotonic", side_effect=lambda: clock[0]),
            ):
                self.assertIsNone(fp8_ops._load_cuda_kernel())  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fake_kernels_mod.get_kernel.call_count, 1)
                # Within cooldown: does not hammer the Hub.
                clock[0] = 105.0
                self.assertIsNone(fp8_ops._load_cuda_kernel())  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fake_kernels_mod.get_kernel.call_count, 1)
                # Past cooldown: retries and caches the loaded kernel.
                clock[0] = 200.0
                self.assertIs(fp8_ops._load_cuda_kernel(), fake_loaded)  # pyright: ignore[reportPrivateUsage]
                self.assertIs(fp8_ops._load_cuda_kernel(), fake_loaded)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fake_kernels_mod.get_kernel.call_count, 2)
        finally:
            _clear_cuda_kernel_cache()


class TestTritonKernelWrapGuard(unittest.TestCase):
    """Tests worker_server's triton_kernel_wrap._find_arg_access_count visit-cap guard."""

    def _patched_tkw_copy(self) -> tuple[Any, Any]:
        tkw: Any = importlib.import_module("torch._higher_order_ops.triton_kernel_wrap")
        fake_mod = types.SimpleNamespace(
            Intermediate=tkw.Intermediate,
            Param=tkw.Param,
            OrderedSet=tkw.OrderedSet,
            TensorAccesses=tkw.TensorAccesses,
            _KERNEL_ACCESS_OPS=tkw._KERNEL_ACCESS_OPS,
            get_tma_stores=tkw.get_tma_stores,
            analyze_kernel_access=tkw.MemoizeWithCycleCheck(tkw.analyze_kernel_access.fn),
        )
        self.assertTrue(
            worker_server._patch_triton_kernel_wrap_access_count(fake_mod)  # pyright: ignore[reportPrivateUsage]
        )
        self.assertFalse(
            worker_server._patch_triton_kernel_wrap_access_count(fake_mod)  # pyright: ignore[reportPrivateUsage]
        )
        return tkw, fake_mod

    def test_diamond_dag_linear_time(self) -> None:
        tkw, fake_mod = self._patched_tkw_copy()
        Intermediate, Param, Op = tkw.Intermediate, tkw.Param, tkw.Op

        ops: dict[Any, list[Any]] = defaultdict(list)
        ops[Intermediate(0)].append(Op("tt.addptr", None, [Param(0)], Intermediate(0)))
        for depth in range(1, 41):
            prev = Intermediate(depth - 1)
            cur = Intermediate(depth)
            ops[cur].append(Op("arith.addi", None, [prev, prev], cur))
        ops[Intermediate(100)].append(Op("tt.load", None, [Param(1)], Intermediate(100)))
        ops[Intermediate(101)].append(
            Op("tt.store", None, [Intermediate(40), Intermediate(100)], Intermediate(101))
        )

        t0 = time.perf_counter()
        res = fake_mod.analyze_kernel_access(
            {"k": ops}, "k", 3, ("out", "inp", "unused"), frozenset({0, 1, 2})
        )
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertEqual({d.name for d in res.read_writes.writes}, {"out"})
        self.assertEqual({d.name for d in res.read_writes.reads}, {"inp"})
        self.assertFalse(res.can_fuse_epilogue)

    def test_epilogue_fusion_access_counts(self) -> None:
        tkw, fake_mod = self._patched_tkw_copy()
        Intermediate, Param, Op = tkw.Intermediate, tkw.Param, tkw.Op

        # Single write to Param(0) + read from Param(1) -> write_count == 1 -> fusible.
        ops_single: dict[Any, list[Any]] = defaultdict(list)
        ops_single[Intermediate(0)].append(Op("tt.addptr", None, [Param(0)], Intermediate(0)))
        ops_single[Intermediate(1)].append(Op("tt.load", None, [Param(1)], Intermediate(1)))
        ops_single[Intermediate(2)].append(
            Op("tt.store", None, [Intermediate(0), Intermediate(1)], Intermediate(2))
        )
        res_single = fake_mod.analyze_kernel_access(
            {"k": ops_single}, "k", 3, ("out", "inp", "unused"), frozenset({0, 1, 2})
        )
        self.assertEqual({d.name for d in res_single.read_writes.writes}, {"out"})
        self.assertEqual({d.name for d in res_single.read_writes.reads}, {"inp"})
        self.assertTrue(res_single.can_fuse_epilogue)

        # Read + write on the same output param -> not fusible.
        ops_rw: dict[Any, list[Any]] = defaultdict(list)
        ops_rw[Intermediate(0)].append(Op("tt.load", None, [Param(0)], Intermediate(0)))
        ops_rw[Intermediate(1)].append(Op("tt.store", None, [Param(0), Intermediate(0)], Intermediate(1)))
        fake_mod.analyze_kernel_access.reset()
        res_rw = fake_mod.analyze_kernel_access(
            {"k": ops_rw}, "k", 2, ("out", "unused"), frozenset({0, 1})
        )
        self.assertEqual({d.name for d in res_rw.read_writes.writes}, {"out"})
        self.assertEqual({d.name for d in res_rw.read_writes.reads}, {"out"})
        self.assertFalse(res_rw.can_fuse_epilogue)

    def test_noop_on_already_memoized_or_missing_module(self) -> None:
        def _already_fixed() -> None:
            def _find_arg_access_count() -> dict[int, int]:
                visited: set[int] = set()
                del visited
                return {}
            _find_arg_access_count()

        def _empty_tma_stores(*_args: object) -> set[object]:
            return set()

        already_fixed_mod = types.SimpleNamespace(
            Intermediate=object,
            Param=object,
            OrderedSet=set,
            TensorAccesses=object,
            _KERNEL_ACCESS_OPS={},
            get_tma_stores=_empty_tma_stores,
            analyze_kernel_access=types.SimpleNamespace(fn=_already_fixed, reset=lambda: None),
        )
        self.assertFalse(
            worker_server._patch_triton_kernel_wrap_access_count(already_fixed_mod)  # pyright: ignore[reportPrivateUsage]
        )
        self.assertIs(already_fixed_mod.analyze_kernel_access.fn, _already_fixed)
        self.assertFalse(
            worker_server._patch_triton_kernel_wrap_access_count(types.SimpleNamespace())  # pyright: ignore[reportPrivateUsage]
        )


if __name__ == "__main__":
    unittest.main()

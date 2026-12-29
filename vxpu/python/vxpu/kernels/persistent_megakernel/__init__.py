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

"""Persistent multi-stage CUDA mega-kernel PoC for b=1 decode."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from dataclasses import dataclass
import math
import statistics
from typing import Any, NamedTuple

import torch

from .._triton_util import launch_device_context, load_triton_kernels, next_pow2, require_cuda_triton

_NUM_WARPS, _BLOCK_H1, _BLOCK_H3, _TARGET_CTAS_PER_SM = 4, 1024, 256, 4
_ALLOWED_DTYPES: frozenset[torch.dtype] = frozenset((torch.bfloat16, torch.float16, torch.float32))
_megakernel, _stage1_kernel, _stage2_kernel, _stage3_kernel = load_triton_kernels(
    __package__, "persistent_decode_megakernel", "standalone_stage1_kernel", "standalone_stage2_kernel", "standalone_stage3_kernel",
)
_OCCUPANCY_CACHE: dict[tuple[int, int, int, int, int, int, torch.dtype], tuple[int, int]] = {}


@dataclass(frozen=True)
class DecodeBlockInputs:
    """Inputs and block-scaling parameters for the 3-stage b=1 decode block."""

    x: torch.Tensor
    pre_mix: torch.Tensor
    norm_w: torch.Tensor
    weight: torch.Tensor
    weight_scale_inv: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    eps: float = 1e-6
    block_n: int = 32
    block_k: int = 32

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.x, self.pre_mix, self.norm_w, self.weight, self.weight_scale_inv, self.post, self.comb)


@dataclass(frozen=True)
class MegaKernelWorkspace:
    """Pre-allocated L2 scratch and barrier buffers for single-launch CUDA graph replay."""

    scratch_x: torch.Tensor
    scratch_y: torch.Tensor
    barrier: torch.Tensor
    out: torch.Tensor

    @classmethod
    def allocate(cls, hidden: int, hc: int, dtype: torch.dtype, device: torch.device) -> MegaKernelWorkspace:
        """Allocates zero-initialized barrier state and L2 scratch buffers."""
        return cls(
            torch.empty((hidden,), dtype=dtype, device=device),
            torch.empty((hidden,), dtype=dtype, device=device),
            torch.zeros((4,), dtype=torch.int32, device=device),
            torch.empty((1, 1, hc, hidden), dtype=dtype, device=device),
        )


class BenchmarkResult(NamedTuple):
    """Latency and parity summary comparing 1-launch mega-kernel vs 3 separate launches."""

    megakernel_us: float
    separate_us: float
    speedup: float
    max_abs_diff: float
    grid_size: int
    max_active_ctas: int


def cap_grid_size(work_tiles: int, max_active_ctas: int) -> int:
    """Caps persistent grid size to max_active_ctas so all CTAs reside on SMs concurrently.

    Deadlock-safety invariant: a device-side grid barrier blocks every CTA until
    all launched CTAs arrive. Exceeding max_active_ctas deadlocks because queued
    CTAs cannot start until resident CTAs exit.
    """
    if work_tiles <= 0 or max_active_ctas <= 0:
        raise ValueError(f"work_tiles ({work_tiles}) and max_active_ctas ({max_active_ctas}) must be positive")
    return min(work_tiles, max_active_ctas)


def _validate(inp: DecodeBlockInputs, ws: MegaKernelWorkspace | None = None) -> tuple[int, int, int, int]:
    """Validates input shapes, dtypes, devices, block sizes, and optional workspace."""
    if inp.block_n <= 0 or inp.block_k <= 0 or (inp.block_k & (inp.block_k - 1)) != 0 or inp.block_k > 512:
        raise ValueError(f"block_n ({inp.block_n}) must be > 0 and block_k ({inp.block_k}) a power of 2 in [1, 512]")
    x = inp.x
    if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 1 or x.dtype not in _ALLOWED_DTYPES:
        raise ValueError(f"x must be (1, 1, hc, H) fp16/bf16/fp32, got {tuple(x.shape)} {x.dtype}")
    if any(t.device != x.device for t in inp.tensors()[1:]):
        raise ValueError(f"all input tensors must reside on x.device ({x.device})")
    hc, hidden = int(x.shape[2]), int(x.shape[3])
    if hc <= 0 or hidden <= 0 or inp.weight.ndim != 2 or inp.weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"invalid hc={hc}, H={hidden}, or weight={tuple(inp.weight.shape)} {inp.weight.dtype}")
    n, k = int(inp.weight.shape[0]), int(inp.weight.shape[1])
    expected_scale = (math.ceil(n / inp.block_n), math.ceil(k / inp.block_k))
    if (
        n != hidden or k != hidden
        or tuple(inp.weight_scale_inv.shape) != expected_scale or inp.weight_scale_inv.dtype != torch.float32
        or tuple(inp.pre_mix.shape) != (1, 1, hc) or tuple(inp.post.shape) != (1, 1, hc)
        or tuple(inp.comb.shape) != (1, 1, hc, hc) or tuple(inp.norm_w.shape) != (hidden,)
    ):
        raise ValueError(f"input shapes/dtypes do not match H={hidden}, hc={hc}, scale={expected_scale}")
    if ws is not None:
        for name, buf, shape in (("scratch_x", ws.scratch_x, (hidden,)), ("scratch_y", ws.scratch_y, (hidden,)), ("out", ws.out, (1, 1, hc, hidden))):
            if buf.device != x.device or not buf.is_contiguous() or tuple(buf.shape) != shape or buf.dtype != x.dtype:
                raise ValueError(f"workspace.{name} must be contiguous {shape} {x.dtype} on {x.device}")
        bar = ws.barrier
        if bar.device != x.device or not bar.is_contiguous() or bar.ndim != 1 or bar.numel() < 4 or bar.dtype != torch.int32:
            raise ValueError(f"workspace.barrier must be contiguous 1D int32 (>=4 elems) on {x.device}")
    return hidden, n, hc, expected_scale[1]


def _prepare(inp: DecodeBlockInputs, workspace: MegaKernelWorkspace | None) -> tuple[tuple[torch.Tensor, ...], MegaKernelWorkspace, int, int, int, int, int, int]:
    """Validates inputs/workspace, picks matvec tiles, and ensures contiguity."""
    hidden, n, hc, sk = _validate(inp, workspace)
    bn = 4 if (n <= 1536 or (inp.block_n % 8 != 0 and inp.block_n % 4 == 0)) else 8
    bk = min(512, max(inp.block_k, next_pow2(hidden, minimum=32)))
    ws = workspace if workspace is not None else MegaKernelWorkspace.allocate(hidden, hc, inp.x.dtype, inp.x.device)
    return tuple(t.contiguous() for t in inp.tensors()), ws, hidden, n, hc, sk, bn, bk


def _resolve_occupancy(inp: DecodeBlockInputs, tensors: tuple[torch.Tensor, ...], ws: MegaKernelWorkspace, bn: int, bk: int) -> tuple[int, int]:
    """Returns (target_ctas, max_active_ctas), caching driver occupancy outside graph capture."""
    hc, hidden = int(inp.x.shape[2]), int(inp.x.shape[3])
    sk = math.ceil(hidden / inp.block_k)
    key = (inp.x.device.index, hidden, hidden, hc, inp.block_n, inp.block_k, inp.x.dtype)
    if key in _OCCUPANCY_CACHE:
        return _OCCUPANCY_CACHE[key]
    cuda_mod: Any = torch.cuda
    num_sms = max(1, int(cuda_mod.get_device_properties(inp.x.device.index).multi_processor_count))
    if torch.cuda.is_current_stream_capturing():
        return num_sms, num_sms
    ctas_per_sm = 1
    try:
        compiled = _megakernel.warmup(
            *tensors, ws.scratch_x, ws.scratch_y, ws.barrier, ws.out, hidden, hidden, sk, inp.eps, num_sms,
            HC=hc, BLOCK_N_SCALE=inp.block_n, BLOCK_K_SCALE=inp.block_k, BN=bn, BK=bk,
            BLOCK_H1=_BLOCK_H1, BLOCK_H3=_BLOCK_H3, num_warps=_NUM_WARPS, num_stages=2, grid=(1,),
        )
        if callable(getattr(compiled, "_init_handles", None)):
            compiled._init_handles()
        fn_h, meta = getattr(compiled, "function", None), getattr(compiled, "metadata", None)
        if fn_h is not None and meta is not None:
            occ = ctypes.CDLL("libcuda.so.1").cuOccupancyMaxActiveBlocksPerMultiprocessor
            occ.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            occ.restype = ctypes.c_int
            blocks = ctypes.c_int(0)
            if int(occ(ctypes.byref(blocks), ctypes.c_void_p(int(fn_h)), int(meta.num_warps) * 32, int(meta.shared))) == 0 and blocks.value > 0:
                ctas_per_sm = int(blocks.value)
    except Exception:  # noqa: BLE001
        ctas_per_sm = 1
    res = (num_sms * min(ctas_per_sm, _TARGET_CTAS_PER_SM), num_sms * ctas_per_sm)
    _OCCUPANCY_CACHE[key] = res
    return res


def make_inputs(
    H: int = 5120, N: int = 5120, hc: int = 4, block_n: int = 32, block_k: int = 32,
    dtype: torch.dtype = torch.bfloat16, device: torch.device = torch.device("cpu"), seed: int = 0,
) -> DecodeBlockInputs:
    """Builds synthetic b=1 decode inputs matching DeepSeek-V4.1 block shapes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale_hi = 1.5 / math.sqrt(H)
    r: Callable[..., torch.Tensor] = lambda *shape: torch.randn(shape, generator=gen, dtype=torch.float32)
    return DecodeBlockInputs(
        r(1, 1, hc, H).to(device=device, dtype=dtype),
        torch.softmax(r(1, 1, hc), dim=-1).to(device),
        (1.0 + 0.1 * r(H)).to(device=device, dtype=dtype),
        r(N, H).to(torch.float8_e4m3fn).to(device),
        torch.empty((math.ceil(N / block_n), math.ceil(H / block_k)), dtype=torch.float32).uniform_(scale_hi * 0.2, scale_hi, generator=gen).to(device),
        torch.softmax(r(1, 1, hc), dim=-1).to(device),
        torch.softmax(r(1, 1, hc, hc), dim=-2).to(device),
        block_n=block_n, block_k=block_k,
    )


def reference_decode_block(inp: DecodeBlockInputs) -> torch.Tensor:
    """Computes hc_pre+RMSNorm -> fp8_block_matvec -> hc_post_residual in PyTorch."""
    _validate(inp)
    h_pre = torch.sum(inp.pre_mix.unsqueeze(-1) * inp.x.float(), dim=2).to(inp.x.dtype).float()
    normed = (h_pre * torch.rsqrt(h_pre.pow(2).mean(-1, keepdim=True) + inp.eps) * inp.norm_w.float()).to(inp.x.dtype)
    n, k = int(inp.weight.shape[0]), int(inp.weight.shape[1])
    scale = inp.weight_scale_inv.repeat_interleave(inp.block_n, dim=0)[:n, :].repeat_interleave(inp.block_k, dim=1)[:, :k]
    y = torch.matmul(normed.reshape(1, k).float(), (inp.weight.to(torch.float32) * scale).t()).to(inp.x.dtype)
    return (inp.post.unsqueeze(-1) * y.reshape(1, 1, n).float().unsqueeze(-2) + torch.sum(inp.comb.unsqueeze(-1) * inp.x.float().unsqueeze(-2), dim=2)).to(inp.x.dtype)


def run_megakernel(inp: DecodeBlockInputs, workspace: MegaKernelWorkspace | None = None) -> torch.Tensor:
    """Executes the 3-stage b=1 decode block in a single persistent CUDA kernel launch."""
    require_cuda_triton(inp.x, _megakernel)
    tensors, ws, hidden, n, hc, sk, bn, bk = _prepare(inp, workspace)
    target_ctas, max_ctas = _resolve_occupancy(inp, tensors, ws, bn, bk)
    num_ctas = cap_grid_size(max(math.ceil(n / bn), math.ceil(hidden / _BLOCK_H3)), min(target_ctas, max_ctas))
    with launch_device_context(inp.x.device, traced=False):
        _megakernel[(num_ctas,)](
            *tensors, ws.scratch_x, ws.scratch_y, ws.barrier, ws.out, hidden, n, sk, inp.eps, num_ctas,
            HC=hc, BLOCK_N_SCALE=inp.block_n, BLOCK_K_SCALE=inp.block_k, BN=bn, BK=bk,
            BLOCK_H1=_BLOCK_H1, BLOCK_H3=_BLOCK_H3, num_warps=_NUM_WARPS, num_stages=2,
        )
    return ws.out


def run_separate(inp: DecodeBlockInputs, workspace: MegaKernelWorkspace | None = None) -> torch.Tensor:
    """Executes the same 3 decode stages as 3 separate Triton CUDA launches."""
    require_cuda_triton(inp.x, _stage1_kernel, _stage2_kernel, _stage3_kernel)
    tensors, ws, hidden, n, hc, sk, bn, bk = _prepare(inp, workspace)
    x_c, pre_c, nw_c, w_c, sc_c, post_c, comb_c = tensors
    with launch_device_context(inp.x.device, traced=False):
        _stage1_kernel[(1,)](x_c, pre_c, nw_c, ws.scratch_x, hidden, inp.eps, HC=hc, BLOCK_H=_BLOCK_H1, num_warps=_NUM_WARPS)
        _stage2_kernel[(math.ceil(n / bn),)](
            ws.scratch_x, w_c, sc_c, ws.scratch_y, n, hidden, sk,
            BLOCK_N_SCALE=inp.block_n, BLOCK_K_SCALE=inp.block_k, BN=bn, BK=bk, num_warps=_NUM_WARPS, num_stages=2,
        )
        _stage3_kernel[(math.ceil(hidden / _BLOCK_H3),)](ws.scratch_y, x_c, post_c, comb_c, ws.out, hidden, HC=hc, BLOCK_H=_BLOCK_H3, num_warps=_NUM_WARPS)
    return ws.out


def benchmark_cuda_graph(
    H: int = 5120, N: int = 5120, hc: int = 4, *, block_n: int = 32, block_k: int = 32,
    dtype: torch.dtype = torch.bfloat16, warmup: int = 10, iters: int = 100, seed: int = 0,
) -> BenchmarkResult:
    """Benchmarks 1-launch persistent mega-kernel vs 3 separate CUDA-graphed launches."""
    def _time(fn: Callable[[], torch.Tensor]) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(5):
            s_ev: Any = torch.cuda.Event(enable_timing=True)
            e_ev: Any = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                g.replay()
            e_ev.record()
            torch.cuda.synchronize()
            samples.append((float(s_ev.elapsed_time(e_ev)) * 1000.0) / iters)
        return statistics.median(samples)

    dev = torch.device("cuda")
    inp = make_inputs(H=H, N=N, hc=hc, block_n=block_n, block_k=block_k, dtype=dtype, device=dev, seed=seed)
    ref = reference_decode_block(inp)
    ws_mega, ws_sep = MegaKernelWorkspace.allocate(H, hc, dtype, dev), MegaKernelWorkspace.allocate(H, hc, dtype, dev)
    mega_us, sep_us = _time(lambda: run_megakernel(inp, workspace=ws_mega)), _time(lambda: run_separate(inp, workspace=ws_sep))
    tensors, _, _, _, _, _, bn, bk = _prepare(inp, ws_mega)
    target_ctas, max_ctas = _resolve_occupancy(inp, tensors, ws_mega, bn, bk)
    grid_size = cap_grid_size(max(math.ceil(N / bn), math.ceil(H / _BLOCK_H3)), min(target_ctas, max_ctas))
    return BenchmarkResult(
        mega_us, sep_us, sep_us / mega_us if mega_us > 0 else 0.0,
        float((ws_mega.out.float() - ref.float()).abs().max().item()), grid_size, max_ctas,
    )

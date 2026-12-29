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

"""Inductor-fusible torch.library.triton_op prototype for b=1 fp8_block_linear matvec."""

from collections.abc import Callable
from dataclasses import dataclass
import re
import sys
from typing import Any, Optional, cast

import torch
import torch.nn.functional as F

from ..kernels._triton_util import (
    load_triton_kernel, next_pow2, register_triton_op, require_cuda_triton, wrap_triton,
)
from ..kernels.fp8_block_linear import (
    DEFAULT_BLOCK_K, DEFAULT_BLOCK_N, inputs, validate_fp8_block_linear_args,
)

_matvec_kernel: Any = load_triton_kernel(
    "vxpu.kernels.fp8_block_linear", "fp8_block_matvec_kernel"
)
_TRITON_KERNEL_RE = re.compile(r"async_compile\.triton\('([^']+)'")
_VXPU_EXTERN_RE = re.compile(r"torch\.ops\.vxpu\.fp8_block_linear\.default\(")


def _select_b1_tiles(N: int, K: int, block_n: int, block_k: int) -> tuple[int, int, int, int, int]:
    """Selects (BN, BK, BK_TAIL, num_warps, scale_mode) for b=1 FP8 matvec."""
    bk = 512 if K >= 512 else min(512, next_pow2(K, minimum=16))
    scale_mode = 1 if block_k % bk == 0 else (0 if block_k >= 16 and bk % block_k == 0 else 2)
    rem = K % bk
    bk_tail = 0
    if scale_mode == 0 and 0 < rem <= bk // 2:
        cand = next_pow2(rem, minimum=max(16, block_k))
        if cand < bk and cand % block_k == 0:
            bk_tail = cand
    bn = 4 if (N <= 1536 or (block_n % 8 != 0 and block_n % 4 == 0)) else 8
    return bn, bk, bk_tail, (2 if scale_mode != 2 else 4), scale_mode


def validate_b1_input(x: torch.Tensor, K: int) -> torch.Tensor:
    """Validates that x has one row of width K and returns a contiguous (1, K) view."""
    rows = x.numel() // K
    if rows != 1:
        raise ValueError(f"fp8_block_matvec prototype requires b=1 (1 row), got {rows} rows")
    x2 = x if x.ndim == 2 else x.reshape(1, K)
    return x2 if x2.is_contiguous() else x2.contiguous()


@register_triton_op("vxpu_poc::fp8_block_matvec")
def _fp8_block_matvec_op(
    x: torch.Tensor, weight: torch.Tensor, weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None, block_n: int = DEFAULT_BLOCK_N, block_k: int = DEFAULT_BLOCK_K,
) -> torch.Tensor:
    """Executes b=1 block-scaled FP8 matvec through wrap_triton so Inductor can inspect it."""
    require_cuda_triton(x, _matvec_kernel)
    K, N = validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    x2 = validate_b1_input(x, K)
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    sc_c = weight_scale_inv if weight_scale_inv.is_contiguous() else weight_scale_inv.contiguous()
    bias_arg = sc_c if bias is None else (bias if bias.is_contiguous() else bias.contiguous())
    y = torch.empty((1, N), dtype=x.dtype, device=x.device)
    bn, bk, bk_tail, num_warps, scale_mode = _select_b1_tiles(N, K, block_n, block_k)
    rem = K % bk
    kernel: Any = wrap_triton(_matvec_kernel, traced=True)
    kernel[((N + bn - 1) // bn,)](
        x2, w_c, sc_c, bias_arg, y, 1, N, K, int(sc_c.shape[1]),
        BLOCK_N_SCALE=block_n, BLOCK_K_SCALE=block_k, BN=bn, BK=bk, BK_TAIL=bk_tail,
        SCALE_MODE=scale_mode, UNIFORM_N_SCALE=(block_n % bn == 0),
        EVEN_K=(rem == 0), EVEN_TAIL=(bk_tail > 0 and rem == bk_tail),
        EVEN_N=(N % bn == 0), HAS_BIAS=(bias is not None), num_warps=num_warps, num_stages=2,
    )
    return y if x.ndim == 2 else y.reshape(tuple(x.shape[:-1]) + (N,))


def fp8_block_matvec(
    x: torch.Tensor, weight: torch.Tensor, weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None, block_n: int = DEFAULT_BLOCK_N, block_k: int = DEFAULT_BLOCK_K,
) -> torch.Tensor:
    """Calls the Inductor-visible vxpu_poc::fp8_block_matvec triton_op on CUDA."""
    require_cuda_triton(x, _matvec_kernel)
    K, _ = validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    validate_b1_input(x, K)
    poc_ns: Any = getattr(torch.ops, "vxpu_poc")
    return cast(torch.Tensor, poc_ns.fp8_block_matvec(x, weight, weight_scale_inv, bias, int(block_n), int(block_k)))


def rms_norm(x: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Computes RMSNorm in float32 and scales by norm_weight."""
    xf = x.to(torch.float32)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * norm_weight


def rms_norm_fp8_silu_mul(
    x: torch.Tensor, norm_weight: torch.Tensor, weight: torch.Tensor, weight_scale_inv: torch.Tensor,
    *, up: Optional[torch.Tensor] = None, scale: float = 0.5, use_triton_op: bool = True,
    bias: Optional[torch.Tensor] = None, block_n: int = DEFAULT_BLOCK_N, block_k: int = DEFAULT_BLOCK_K,
) -> torch.Tensor:
    """Runs RMSNorm -> fp8_block_matvec -> clamp -> silu -> mul via triton_op or custom_op."""
    normed = rms_norm(x, norm_weight)
    if use_triton_op:
        proj = fp8_block_matvec(normed, weight, weight_scale_inv, bias, block_n, block_k)
    else:
        vxpu_ns: Any = getattr(torch.ops, "vxpu")
        proj = cast(torch.Tensor, vxpu_ns.fp8_block_linear.default(normed, weight, weight_scale_inv, bias, block_n, block_k))
    gated = F.silu(proj.clamp(-6.0, 6.0))
    return gated * up if up is not None else gated * scale


@dataclass(frozen=True)
class CompileBenchResult:
    """Inductor codegen inspection and CUDA-graph latency summary for one compiled path."""

    name: str
    triton_kernels: tuple[str, ...]
    extern_vxpu_calls: int
    fused_epilogue: bool
    latency_us: float
    output: torch.Tensor


def benchmark_chain(
    name: str, fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...],
    *, epilogue_fusion: bool = False, warmup: int = 20, iters: int = 200,
) -> CompileBenchResult:
    """Compiles fn with reduce-overhead, inspects Inductor output_code, and times CUDA-graph replay."""
    inductor_mod: Any = getattr(torch, "_inductor")
    torch.compiler.reset()
    with inductor_mod.config.patch(epilogue_fusion_user_defined_triton_kernel=epilogue_fusion):
        ro = torch.compile(fn, mode="reduce-overhead")
        out, codes = cast(tuple[torch.Tensor, list[str]], inductor_mod.utils.run_and_get_code(ro, *args))
        for _ in range(2):
            torch.compiler.cudagraph_mark_step_begin()
            out = ro(*args)
        out_saved = out.clone()
        torch.compiler.reset()
        compiled = torch.compile(fn)
        _ = compiled(*args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _ = compiled(*args)
        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
    code = chr(10).join(codes)
    kernels = tuple(_TRITON_KERNEL_RE.findall(code))
    externs = len(_VXPU_EXTERN_RE.findall(code))
    fused = (
        externs == 0
        and any("fp8_block_matvec" in k for k in kernels)
        and not any("clamp" in k or "silu" in k for k in kernels)
    )
    return CompileBenchResult(name, kernels, externs, fused, start.elapsed_time(end) * 1000.0 / iters, out_saved)


def compare_paths(shape: str = "1x1024->1024", *, warmup: int = 20, iters: int = 200) -> dict[str, CompileBenchResult]:
    """Benchmarks opaque custom_op against triton_op for tensor-mul and scalar-mul epilogues."""
    from .. import ops as _ops  # Registers torch.ops.vxpu.fp8_block_linear.

    _ = _ops
    x, w, sc, bias, bn, bk = inputs(shape, device="cuda", seed=7)
    gen = torch.Generator(device="cpu").manual_seed(13)
    nw = torch.randn((int(w.shape[1]),), generator=gen, dtype=torch.float32).to("cuda", dtype=x.dtype)
    up = torch.randn((1, int(w.shape[0])), generator=gen, dtype=torch.float32).to("cuda", dtype=x.dtype)
    cases = (
        ("custom_op_mul_tensor", False, True, False),
        ("triton_op_mul_tensor", True, True, True),
        ("custom_op_mul_scalar", False, False, False),
        ("triton_op_mul_scalar_fused", True, False, True),
    )
    results: dict[str, CompileBenchResult] = {}
    for label, use_triton, use_up, fuse in cases:
        def _run(*t: torch.Tensor, _triton: bool = use_triton, _up: bool = use_up) -> torch.Tensor:
            return rms_norm_fp8_silu_mul(
                t[0], t[1], t[2], t[3], up=(t[4] if _up else None),
                use_triton_op=_triton, bias=bias, block_n=bn, block_k=bk,
            )

        args = (x, nw, w, sc, up) if use_up else (x, nw, w, sc)
        results[label] = benchmark_chain(label, _run, args, epilogue_fusion=fuse, warmup=warmup, iters=iters)
    return results


if __name__ == "__main__":
    for r in compare_paths(sys.argv[1] if len(sys.argv) > 1 else "1x1024->1024").values():
        print(
            f"{r.name:28s} | kernels={len(r.triton_kernels)} extern={r.extern_vxpu_calls} "
            f"fused={r.fused_epilogue!s:5s} | {r.latency_us:7.2f} us | {list(r.triton_kernels)}"
        )

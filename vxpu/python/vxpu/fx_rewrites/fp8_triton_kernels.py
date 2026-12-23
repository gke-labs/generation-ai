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

"""Self-contained block-scaled FP8 Triton kernels for executor FX rewrites.

Registers three internal ``vxpu_exec::`` custom ops with ``register_fake`` so
TorchInductor treats each fused FP8 kernel as a clean, CUDA-graph-capturable
opaque node across SM 8.9 (L4), SM 9.0 (H100), SM 10.0 (B200), and SM 12.0
(RTX PRO 6000) GPUs.
"""

from __future__ import annotations

import contextlib
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments keep pure-ATen execution.
    triton = None
    tl = None  # type: ignore[assignment]

BLOCK_SIZE = 128


def triton_available() -> bool:
    """Reports whether Triton and CUDA are available for FP8 kernel execution."""
    return triton is not None and torch.cuda.is_available()


def _device_ctx(device: torch.device) -> contextlib.AbstractContextManager[object]:
    """Avoids CUDA device switches during graph capture when already on device."""
    if device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


if triton is not None:

    @triton.jit
    def _quantize_act_1x128_kernel(
        x_ptr,
        xq_ptr,
        xs_ptr,
        stride_xm,
        stride_xqm,
        stride_xsm,
    ):
        """Quantizes one 128-element activation block to float8_e4m3fn + fp32 scale."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        k_offs = pid_k * 128 + tl.arange(0, 128)
        vals = tl.load(x_ptr + pid_m * stride_xm + k_offs).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vals), axis=0), 1e-12)
        scale = amax / 448.0
        q = tl.minimum(tl.maximum(tl.div_rn(vals, scale), -448.0), 448.0).to(tl.float8e4nv)
        tl.store(xq_ptr + pid_m * stride_xqm + k_offs, q)
        tl.store(xs_ptr + pid_m * stride_xsm + pid_k, scale)

    @triton.jit
    def _fp8_block_linear_kernel(
        xq_ptr,
        xs_ptr,
        w_ptr,
        s_ptr,
        bias_ptr,
        y_ptr,
        M,
        SK,
        stride_xqm,
        stride_xsm,
        stride_wn,
        stride_sn,
        stride_ym,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Block-scaled FP8 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BM + tl.arange(0, BM)
        n_offs = pid_n * BN + tl.arange(0, BN)
        m_mask = m_offs < M
        sn = (pid_n * BN) // 128

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, SK):
            k_offs = kb * 128 + tl.arange(0, 128)
            a = tl.load(
                xq_ptr + m_offs[:, None] * stride_xqm + k_offs[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            b = tl.load(w_ptr + n_offs[None, :] * stride_wn + k_offs[:, None])
            a_s = tl.load(xs_ptr + m_offs * stride_xsm + kb, mask=m_mask, other=0.0).to(
                tl.float32
            )
            w_s = tl.load(s_ptr + sn * stride_sn + kb).to(tl.float32)
            acc += tl.dot(a, b, out_dtype=tl.float32) * (a_s[:, None] * w_s)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + n_offs).to(tl.float32)
            acc += bias[None, :]

        tl.store(
            y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )

    @triton.jit
    def _fp8_block_indexed_matvec_kernel(
        x_ptr,
        w_bank_ptr,
        s_bank_ptr,
        ids_ptr,
        y_ptr,
        E,
        SK,
        stride_xm,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_ym,
        BN: tl.constexpr,
        HAS_IDS: tl.constexpr,
    ):
        """Indexed FP8 block-scaled matvec: Y[s] = W_bank[ids[s]] @ X[s]."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        if HAS_IDS:
            e = tl.load(ids_ptr + pid_s).to(tl.int64)
            e = tl.where(e < 0, e + E, e)
            valid_e = (e >= 0) & (e < E)
            e_safe = tl.where(valid_e, e, 0)
        else:
            valid_e = True
            e_safe = pid_s

        n_base = pid_n * BN
        sn = n_base // 128
        rows = n_base + tl.arange(0, BN)
        w_base = w_bank_ptr + e_safe * stride_we
        s_base = s_bank_ptr + e_safe * stride_se
        x_row = x_ptr + pid_s * stride_xm

        acc = tl.zeros((BN, 128), dtype=tl.float32)
        for kb in range(0, SK):
            k_offs = kb * 128 + tl.arange(0, 128)
            x_val = tl.load(x_row + k_offs).to(tl.float32)
            if HAS_IDS:
                w_s = tl.load(s_base + sn * stride_sn + kb, mask=valid_e, other=0.0).to(
                    tl.float32
                )
                w_mask = (rows[:, None] >= 0) & (k_offs[None, :] >= 0) & valid_e
                w_val = tl.load(
                    w_base + rows[:, None] * stride_wn + k_offs[None, :],
                    mask=w_mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                w_s = tl.load(s_base + sn * stride_sn + kb).to(tl.float32)
                w_val = tl.load(
                    w_base + rows[:, None] * stride_wn + k_offs[None, :]
                ).to(tl.float32)
            acc += w_val * (x_val * w_s)[None, :]

        out = tl.sum(acc, axis=1).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + pid_s * stride_ym + rows, out)

    @triton.jit
    def _fp8_block_grouped_mm_kernel(
        xq_ptr,
        xs_ptr,
        w_ptr,
        s_ptr,
        offs_ptr,
        tile_offs_ptr,
        y_ptr,
        S,
        E,
        SK,
        stride_xqm,
        stride_xsm,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_ym,
        BM: tl.constexpr,
        BN: tl.constexpr,
        LOG2_E: tl.constexpr,
    ):
        """Grouped block-scaled FP8 GEMM over variable expert row ranges."""
        pid_tile = tl.program_id(0)
        pid_n = tl.program_id(1).to(tl.int64)

        total_tiles = tl.load(tile_offs_ptr + (E - 1))
        if pid_tile >= total_tiles:
            return

        # Binary search for the smallest expert e with tile_offs[e] > pid_tile.
        lo = 0
        hi = E - 1
        for _ in tl.static_range(LOG2_E):
            mid = (lo + hi) >> 1
            go_left = tl.load(tile_offs_ptr + mid) > pid_tile
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, tl.minimum(mid + 1, hi))
        e = lo

        prev_idx = tl.maximum(e - 1, 0)
        prev_tiles = tl.where(e > 0, tl.load(tile_offs_ptr + prev_idx), 0)
        row_start = tl.where(e > 0, tl.load(offs_ptr + prev_idx), 0)
        row_end = tl.load(offs_ptr + e)

        local_tile = pid_tile - prev_tiles
        m_start = row_start + local_tile * BM
        m_offs = m_start.to(tl.int64) + tl.arange(0, BM)
        m_mask = (m_offs >= 0) & (m_offs < row_end.to(tl.int64)) & (m_offs < S)

        n_offs = pid_n * BN + tl.arange(0, BN)
        sn = (pid_n * BN) // 128
        e_i64 = e.to(tl.int64)
        w_base = w_ptr + e_i64 * stride_we
        s_base = s_ptr + e_i64 * stride_se

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, SK):
            k_offs = kb * 128 + tl.arange(0, 128)
            a = tl.load(
                xq_ptr + m_offs[:, None] * stride_xqm + k_offs[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            b = tl.load(w_base + n_offs[None, :] * stride_wn + k_offs[:, None])
            a_s = tl.load(xs_ptr + m_offs * stride_xsm + kb, mask=m_mask, other=0.0).to(
                tl.float32
            )
            w_s = tl.load(s_base + sn * stride_sn + kb).to(tl.float32)
            acc += tl.dot(a, b, out_dtype=tl.float32) * (a_s[:, None] * w_s)

        tl.store(
            y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )


def _select_block_m(m: int) -> int:
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    return 64


def _quantize_act_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes contiguous 2D (M, K) bf16/fp16 activations into 1x128 FP8 blocks."""
    m, k = int(x.shape[0]), int(x.shape[1])
    sk = k // BLOCK_SIZE
    xq = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((m, sk), dtype=torch.float32, device=x.device)
    if m > 0:
        _quantize_act_1x128_kernel[(m, sk)](
            x,
            xq,
            xs,
            x.stride(0),
            xq.stride(0),
            xs.stride(0),
            num_warps=4,
        )
    return xq, xs


_COMPUTE_DTYPES = (torch.bfloat16, torch.float16)
_SCALE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_INDEX_DTYPES = (torch.int32, torch.int64)


def _require_cuda_triton(tensor: torch.Tensor) -> None:
    if not triton_available():
        raise RuntimeError("vxpu_exec FP8 Triton kernels require CUDA and Triton")
    if not tensor.is_cuda:
        raise ValueError(f"vxpu_exec FP8 Triton kernels require CUDA tensors, got {tensor.device}")


def _validate_common_fp8_inputs(
    op_name: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    expected_weight_ndim: int,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> tuple[int, int]:
    """Validates common shapes, dtypes, and devices for block-FP8 ops (real and fake)."""
    if x.ndim != 2:
        raise ValueError(f"{op_name} requires 2D x, got shape {tuple(x.shape)}")
    if x.dtype not in _COMPUTE_DTYPES:
        raise ValueError(f"{op_name} requires bf16 or fp16 x, got {x.dtype}")
    if out_dtype is not None:
        if out_dtype not in _COMPUTE_DTYPES:
            raise ValueError(f"{op_name} requires bf16 or fp16 out_dtype, got {out_dtype}")
        if x.dtype != out_dtype:
            raise ValueError(f"{op_name} x dtype {x.dtype} does not match expected {out_dtype}")
    if weight.ndim != expected_weight_ndim:
        raise ValueError(
            f"{op_name} requires {expected_weight_ndim}D weight, got shape {tuple(weight.shape)}"
        )
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{op_name} requires float8_e4m3fn weight, got {weight.dtype}")
    if weight.device != x.device:
        raise ValueError(f"{op_name} weight device {weight.device} does not match x device {x.device}")

    n = weight.shape[-2]
    k = weight.shape[-1]
    if x.shape[1] != k:
        raise ValueError(f"{op_name} inner dimension mismatch: x has K={x.shape[1]}, weight has K={k}")
    if n <= 0 or k <= 0 or n % BLOCK_SIZE != 0 or k % BLOCK_SIZE != 0:
        raise ValueError(
            f"{op_name} requires positive N and K multiples of {BLOCK_SIZE}, got ({n}, {k})"
        )
    if expected_n < 0 or expected_k < 0:
        raise ValueError(
            f"{op_name} expected_n/expected_k must be non-negative, got ({expected_n}, {expected_k})"
        )
    if expected_n > 0 and n != expected_n:
        raise ValueError(f"{op_name} weight N={n} does not match expected_n={expected_n}")
    if expected_k > 0 and k != expected_k:
        raise ValueError(f"{op_name} weight K={k} does not match expected_k={expected_k}")

    lead = tuple(weight.shape[:-2])
    expected_scale_shape = (*lead, n // BLOCK_SIZE, k // BLOCK_SIZE)
    if scale_inv.dtype not in _SCALE_DTYPES:
        raise ValueError(f"{op_name} requires fp32/bf16/fp16 scale_inv, got {scale_inv.dtype}")
    if tuple(scale_inv.shape) != expected_scale_shape:
        raise ValueError(
            f"{op_name} requires scale_inv shape {expected_scale_shape}, got {tuple(scale_inv.shape)}"
        )
    if scale_inv.device != x.device:
        raise ValueError(
            f"{op_name} scale_inv device {scale_inv.device} does not match x device {x.device}"
        )
    return n, k


def _validate_linear_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> tuple[int, int]:
    n, k = _validate_common_fp8_inputs(
        "fp8_block_linear",
        x,
        weight,
        scale_inv,
        expected_weight_ndim=2,
        out_dtype=out_dtype,
        expected_n=expected_n,
        expected_k=expected_k,
    )
    if bias is not None:
        if bias.ndim != 1 or tuple(bias.shape) != (n,):
            raise ValueError(f"fp8_block_linear requires 1D bias ({n},), got {tuple(bias.shape)}")
        if bias.dtype != x.dtype:
            raise ValueError(f"fp8_block_linear bias dtype {bias.dtype} does not match x dtype {x.dtype}")
        if bias.device != x.device:
            raise ValueError(
                f"fp8_block_linear bias device {bias.device} does not match x device {x.device}"
            )
    return n, k


def _validate_indexed_matvec_inputs(
    x: torch.Tensor,
    w_bank: torch.Tensor,
    scale_bank: torch.Tensor,
    expert_ids: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> tuple[int, int]:
    n, k = _validate_common_fp8_inputs(
        "fp8_block_indexed_matvec",
        x,
        w_bank,
        scale_bank,
        expected_weight_ndim=3,
        out_dtype=out_dtype,
        expected_n=expected_n,
        expected_k=expected_k,
    )
    s = x.shape[0]
    e = w_bank.shape[0]
    if expert_ids is None:
        if e != s:
            raise ValueError(
                f"fp8_block_indexed_matvec without expert_ids requires w_bank.shape[0] == x.shape[0], "
                f"got {e} and {s}"
            )
    else:
        if expert_ids.ndim != 1 or expert_ids.shape[0] != s:
            raise ValueError(
                f"fp8_block_indexed_matvec requires 1D expert_ids ({s},), got {tuple(expert_ids.shape)}"
            )
        if expert_ids.dtype not in _INDEX_DTYPES:
            raise ValueError(
                f"fp8_block_indexed_matvec requires int32 or int64 expert_ids, got {expert_ids.dtype}"
            )
        if expert_ids.device != x.device:
            raise ValueError(
                f"fp8_block_indexed_matvec expert_ids device {expert_ids.device} does not match x device {x.device}"
            )
        if s > 0 and e <= 0:
            raise ValueError("fp8_block_indexed_matvec requires non-empty w_bank when x has rows")
    return n, k


def _validate_grouped_mm_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> tuple[int, int]:
    n, k = _validate_common_fp8_inputs(
        "fp8_block_grouped_mm",
        x,
        weight,
        scale_inv,
        expected_weight_ndim=3,
        out_dtype=out_dtype,
        expected_n=expected_n,
        expected_k=expected_k,
    )
    e = weight.shape[0]
    if offs.ndim != 1 or offs.shape[0] != e:
        raise ValueError(f"fp8_block_grouped_mm requires 1D offs ({e},), got {tuple(offs.shape)}")
    if offs.dtype != torch.int32:
        raise ValueError(f"fp8_block_grouped_mm requires int32 offs, got {offs.dtype}")
    if offs.device != x.device:
        raise ValueError(f"fp8_block_grouped_mm offs device {offs.device} does not match x device {x.device}")
    return n, k


@torch.library.custom_op("vxpu_exec::fp8_block_linear", mutates_args=())
def fp8_block_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> torch.Tensor:
    """Computes Y = X @ W^T (+ bias) on block-scaled (128x128) FP8 weights."""
    n_dim, k_dim = _validate_linear_inputs(
        x, weight, scale_inv, bias, out_dtype=out_dtype, expected_n=expected_n, expected_k=expected_k
    )
    _require_cuda_triton(x)
    m, n, k = int(x.shape[0]), int(n_dim), int(k_dim)

    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return y

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    s_c = scale_inv if scale_inv.is_contiguous() else scale_inv.contiguous()
    has_bias = bias is not None
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else x_c

    block_m = _select_block_m(m)
    block_n = 64
    sk = k // BLOCK_SIZE
    grid = ((m + block_m - 1) // block_m, n // block_n)

    with _device_ctx(x.device):
        xq, xs = _quantize_act_1x128(x_c)
        _fp8_block_linear_kernel[grid](
            xq,
            xs,
            w_c,
            s_c,
            b_c,
            y,
            m,
            sk,
            xq.stride(0),
            xs.stride(0),
            w_c.stride(0),
            s_c.stride(0),
            y.stride(0),
            BM=block_m,
            BN=block_n,
            HAS_BIAS=has_bias,
            num_warps=4,
            num_stages=2,
        )
    return y


@fp8_block_linear.register_fake
def _fp8_block_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> torch.Tensor:
    n, _ = _validate_linear_inputs(
        x, weight, scale_inv, bias, out_dtype=out_dtype, expected_n=expected_n, expected_k=expected_k
    )
    return x.new_empty((x.shape[0], n))


@torch.library.custom_op("vxpu_exec::fp8_block_indexed_matvec", mutates_args=())
def fp8_block_indexed_matvec(
    x: torch.Tensor,
    w_bank: torch.Tensor,
    scale_bank: torch.Tensor,
    expert_ids: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> torch.Tensor:
    """Computes Y[s] = W_bank[expert_ids[s]] @ X[s] without materializing gathered weights."""
    n_dim, k_dim = _validate_indexed_matvec_inputs(
        x,
        w_bank,
        scale_bank,
        expert_ids,
        out_dtype=out_dtype,
        expected_n=expected_n,
        expected_k=expected_k,
    )
    _require_cuda_triton(x)
    s, e, n, k = int(x.shape[0]), int(w_bank.shape[0]), int(n_dim), int(k_dim)

    y = torch.empty((s, n), dtype=x.dtype, device=x.device)
    if s == 0:
        return y

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = w_bank if w_bank.is_contiguous() else w_bank.contiguous()
    s_c = scale_bank if scale_bank.is_contiguous() else scale_bank.contiguous()
    has_ids = expert_ids is not None
    ids_c = (
        (expert_ids if expert_ids.is_contiguous() else expert_ids.contiguous())
        if expert_ids is not None
        else x_c
    )

    block_n = 16
    sk = k // BLOCK_SIZE
    with _device_ctx(x.device):
        _fp8_block_indexed_matvec_kernel[(s, n // block_n)](
            x_c,
            w_c,
            s_c,
            ids_c,
            y,
            e,
            sk,
            x_c.stride(0),
            w_c.stride(0),
            w_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            y.stride(0),
            BN=block_n,
            HAS_IDS=has_ids,
            num_warps=4,
        )
    return y


@fp8_block_indexed_matvec.register_fake
def _fp8_block_indexed_matvec_fake(
    x: torch.Tensor,
    w_bank: torch.Tensor,
    scale_bank: torch.Tensor,
    expert_ids: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> torch.Tensor:
    n, _ = _validate_indexed_matvec_inputs(
        x,
        w_bank,
        scale_bank,
        expert_ids,
        out_dtype=out_dtype,
        expected_n=expected_n,
        expected_k=expected_k,
    )
    return x.new_empty((x.shape[0], n))


@torch.library.custom_op("vxpu_exec::fp8_block_grouped_mm", mutates_args=())
def fp8_block_grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> torch.Tensor:
    """Computes grouped block-scaled FP8 matmul matching aten._grouped_mm(x, w.transpose(-1, -2), offs=offs)."""
    n_dim, k_dim = _validate_grouped_mm_inputs(
        x, weight, scale_inv, offs, out_dtype=out_dtype, expected_n=expected_n, expected_k=expected_k
    )
    _require_cuda_triton(x)
    s, e, n, k = int(x.shape[0]), int(weight.shape[0]), int(n_dim), int(k_dim)

    if s == 0:
        return torch.empty((0, n), dtype=x.dtype, device=x.device)
    if e == 0:
        return torch.zeros((s, n), dtype=x.dtype, device=x.device)

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    s_c = scale_inv if scale_inv.is_contiguous() else scale_inv.contiguous()
    offs_i32 = offs if offs.is_contiguous() else offs.contiguous()

    block_m = _select_block_m(s)
    block_n = 64
    sk = k // BLOCK_SIZE
    log2_e = max(0, (e - 1).bit_length())
    max_tiles = (s // block_m) + min(e, s)

    y = torch.zeros((s, n), dtype=x.dtype, device=x.device)
    with _device_ctx(x.device):
        # Clamp and enforce monotonicity on-device (no-op for valid offs in [0, S])
        # so tile_offs[E-1] <= max_tiles and all reads/writes remain strictly within [0, S)
        # without any host-device sync (preserving CUDA graph capturability).
        offs_safe = torch.cummax(offs_i32.clamp(0, s), dim=0).values
        zero = torch.zeros((1,), dtype=torch.int32, device=offs_safe.device)
        starts = torch.cat((zero, offs_safe[:-1]), dim=0)
        counts = offs_safe - starts
        tiles_per_expert = (counts + block_m - 1) // block_m
        tile_offs = torch.cumsum(tiles_per_expert, dim=0, dtype=torch.int32)

        xq, xs = _quantize_act_1x128(x_c)
        _fp8_block_grouped_mm_kernel[(max_tiles, n // block_n)](
            xq,
            xs,
            w_c,
            s_c,
            offs_safe,
            tile_offs,
            y,
            s,
            e,
            sk,
            xq.stride(0),
            xs.stride(0),
            w_c.stride(0),
            w_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            y.stride(0),
            BM=block_m,
            BN=block_n,
            LOG2_E=log2_e,
            num_warps=4,
            num_stages=2,
        )
    return y


@fp8_block_grouped_mm.register_fake
def _fp8_block_grouped_mm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    expected_n: int = 0,
    expected_k: int = 0,
) -> torch.Tensor:
    n, _ = _validate_grouped_mm_inputs(
        x, weight, scale_inv, offs, out_dtype=out_dtype, expected_n=expected_n, expected_k=expected_k
    )
    return x.new_empty((x.shape[0], n))

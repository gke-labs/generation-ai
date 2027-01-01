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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::hc_post_pre_rmsnorm."""

import importlib
from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import is_fake

from .. import _triton_util, variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_hc_post_pre_rmsnorm_args

HC_POST_PRE_RMSNORM_MAX_HC: int = 16
_SINGLE_PASS_MAX_N: int = 8192
_SPLIT_MIN_N: int = 1024
_SPLIT_N_MIN_H: int = 3072
_SPLIT_PART_BLOCK_N: int = 128
_SPLIT_NORM_BLOCK_N: int = 256
_DEVICE_INFO: dict[int, tuple[int, int]] = {}


def _detect_triton_pdl() -> bool:
    """Returns True when Triton exposes CUDA Programmatic Dependent Launch helpers."""
    try:
        cuda_extra: Any = importlib.import_module("triton.language.extra.cuda")
    except ImportError:
        return False
    return bool(hasattr(cuda_extra, "gdc_wait") and hasattr(cuda_extra, "gdc_launch_dependents"))


_HAS_TRITON_PDL: bool = _detect_triton_pdl()

_kernel, _hc4_kernel, _hc4_split_part_kernel, _hc4_split_norm_kernel = load_triton_kernels(
    __package__,
    "hc_post_pre_rmsnorm_kernel",
    "hc_post_pre_rmsnorm_hc4_kernel",
    "hc_post_pre_rmsnorm_hc4_split_part_kernel",
    "hc_post_pre_rmsnorm_hc4_split_norm_kernel",
)
_base_applies = make_triton_applies(
    _kernel, _hc4_kernel, _hc4_split_part_kernel, _hc4_split_norm_kernel
)


def _cuda_device_info(device: torch.device) -> tuple[int, int]:
    """Returns cached (sm_count, sm_major) for a CUDA device without forcing host sync."""
    cuda_mod: Any = torch.cuda
    idx = device.index if ":" in str(device) else int(cuda_mod.current_device())
    info = _DEVICE_INFO.get(idx)
    if info is None:
        props: Any = cuda_mod.get_device_properties(idx)
        info = (int(props.multi_processor_count), int(props.major))
        _DEVICE_INFO[idx] = info
    return info


def _applies(plan: Any, hc: int = 0, **kwargs: Any) -> bool:
    return bool(hc <= HC_POST_PRE_RMSNORM_MAX_HC and _base_applies(plan, **kwargs))


def _hc4_block_plan(hidden_size: int) -> tuple[int, int, bool]:
    """Splits non-power-of-two hidden sizes above 1024 into a full power-of-two head and tail."""
    is_pow2 = (hidden_size & (hidden_size - 1)) == 0
    if hidden_size > _SPLIT_MIN_N and not is_pow2:
        block0 = 1 << (hidden_size.bit_length() - 1)
        block1 = next_pow2(hidden_size - block0, minimum=16)
        return block0, block1, True
    return next_pow2(hidden_size, minimum=16), 16, False


def select_hc4_split_config(
    rows: int | torch.SymInt, hidden_size: int, sm_count: int
) -> tuple[int, int, int, int, int] | None:
    """Selects (split_part, block_part, split_norm, block_norm, pss_stride) for low-row HC=4.

    Returns None when rows is symbolic, when enough rows already keep SMs busy, or
    when hidden_size falls outside the split-N range where parallelizing across SMs
    beats single-CTA execution.
    """
    if type(rows) is not int or rows <= 0:
        return None
    if hidden_size < _SPLIT_N_MIN_H or hidden_size > _SINGLE_PASS_MAX_N:
        return None
    if rows * 11 > sm_count:
        return None
    split_part = (hidden_size + _SPLIT_PART_BLOCK_N - 1) // _SPLIT_PART_BLOCK_N
    split_norm = (hidden_size + _SPLIT_NORM_BLOCK_N - 1) // _SPLIT_NORM_BLOCK_N
    pss_stride = next_pow2(split_part, minimum=16)
    return split_part, _SPLIT_PART_BLOCK_N, split_norm, _SPLIT_NORM_BLOCK_N, pss_stride


def _run_hc_post_pre_rmsnorm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    wait_side_stream: bool = False,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused hc_post + hc_pre + RMSNorm eagerly or via wrap_triton."""
    require_cuda_triton(
        residual, _kernel, _hc4_kernel, _hc4_split_part_kernel, _hc4_split_norm_kernel
    )
    hc, hidden_size = validate_hc_post_pre_rmsnorm_args(y, residual, post, comb, pre_mix, weight, eps)
    if hc > HC_POST_PRE_RMSNORM_MAX_HC:
        raise ValueError(
            f"hc_post_pre_rmsnorm gpu_triton supports hc <= {HC_POST_PRE_RMSNORM_MAX_HC}, got {hc}"
        )
    if wait_side_stream and not is_fake(residual):
        _triton_util.wait_side_stream(residual.device)

    rows = residual.numel() // (hc * hidden_size)
    y2 = y.contiguous().reshape(rows, hidden_size)
    r3 = residual.contiguous().reshape(rows, hc, hidden_size)
    p2 = post.contiguous().reshape(rows, hc)
    c3 = comb.contiguous().reshape(rows, hc, hc)
    pre2 = pre_mix.contiguous().reshape(rows, hc)
    w = weight if weight.is_contiguous() else weight.contiguous()
    x_next = torch.empty((rows, hc, hidden_size), dtype=residual.dtype, device=residual.device)
    x_normed = torch.empty((rows, hidden_size), dtype=residual.dtype, device=residual.device)

    if type(rows) is not int or rows > 0:
        single_pass = hidden_size <= _SINGLE_PASS_MAX_N
        with launch_device_context(residual.device, traced=traced):
            if hc == 4 and single_pass:
                sm_count, sm_major = _cuda_device_info(residual.device)
                split_cfg = select_hc4_split_config(rows, hidden_size, sm_count)
                if split_cfg is not None:
                    split_part, block_part, split_norm, block_norm, pss_stride = split_cfg
                    partial_ss = torch.empty(
                        (rows, pss_stride), dtype=torch.float32, device=residual.device
                    )
                    # PyTorch's wrap_triton TTIR analyzer treats impure inline asm as
                    # mutating every input, which disables reduce-overhead CUDA Graphs.
                    # Enable PDL only on eager and direct CUDA Graph launches, which
                    # also covers tp_all_reduce_hc_post_pre_rmsnorm.
                    use_pdl = (not traced) and sm_major >= 9 and _HAS_TRITON_PDL
                    pdl_kwargs: dict[str, Any] = {"launch_pdl": True} if use_pdl else {}
                    part_kern: Any = wrap_triton(_hc4_split_part_kernel, traced=traced)
                    norm_kern: Any = wrap_triton(_hc4_split_norm_kernel, traced=traced)
                    part_kern[(rows, split_part)](
                        y2,
                        r3,
                        p2,
                        c3,
                        pre2,
                        x_next,
                        x_normed,
                        partial_ss,
                        hidden_size,
                        PSS_STRIDE=pss_stride,
                        BLOCK_N=block_part,
                        EVEN_N=(hidden_size % block_part == 0),
                        USE_PDL=use_pdl,
                        num_warps=1,
                        num_stages=1,
                        **pdl_kwargs,
                    )
                    norm_kern[(rows, split_norm)](
                        x_normed,
                        w,
                        partial_ss,
                        x_normed,
                        hidden_size,
                        1.0 / float(hidden_size),
                        float(eps),
                        SPLIT_N=split_part,
                        PSS_STRIDE=pss_stride,
                        BLOCK_N=block_norm,
                        EVEN_N=(hidden_size % block_norm == 0),
                        USE_PDL=use_pdl,
                        num_warps=1,
                        num_stages=1,
                        **pdl_kwargs,
                    )
                else:
                    kern4: Any = wrap_triton(_hc4_kernel, traced=traced)
                    block0, block1, has_tail = _hc4_block_plan(hidden_size)
                    if block0 >= 4096 and sm_count >= 128:
                        num_warps = 16
                    else:
                        num_warps = 4 if block0 <= 2048 else 8
                    kern4[(rows,)](
                        y2,
                        r3,
                        p2,
                        c3,
                        pre2,
                        w,
                        x_next,
                        x_normed,
                        hidden_size,
                        float(eps),
                        BLOCK0=block0,
                        BLOCK1=block1,
                        HAS_TAIL=has_tail,
                        num_warps=num_warps,
                    )
            else:
                kern: Any = wrap_triton(_kernel, traced=traced)
                block_n = next_pow2(hidden_size, minimum=16) if single_pass else 2048
                num_warps = 4 if block_n <= 2048 else 8
                kern[(rows,)](
                    y2,
                    r3,
                    p2,
                    c3,
                    pre2,
                    w,
                    x_next,
                    x_normed,
                    hidden_size,
                    float(eps),
                    HC=hc,
                    BLOCK_N=block_n,
                    SINGLE_PASS=single_pass,
                    num_warps=num_warps,
                )
    return x_next.reshape(residual.shape), x_normed.reshape((*residual.shape[:-2], hidden_size))


@register_triton_op("vxpu_triton::hc_post_pre_rmsnorm")
def _hc_post_pre_rmsnorm_triton_op(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_hc_post_pre_rmsnorm(
        y, residual, post, comb, pre_mix, weight, eps,
        wait_side_stream=wait_side_stream, traced=True,
    )


@variant(
    when="fused Triton CUDA Hyper-Connection post-residual mixing, pre-reduction, and RMSNorm",
    applies=_applies,
)
def gpu_triton(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused Hyper-Connection post-residual mixing, pre-reduction, and RMSNorm on CUDA."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.hc_post_pre_rmsnorm(
                y, residual, post, comb, pre_mix, weight, float(eps), bool(wait_side_stream)
            ),
        )
    return _run_hc_post_pre_rmsnorm(
        y, residual, post, comb, pre_mix, weight, eps,
        wait_side_stream=wait_side_stream, traced=False,
    )

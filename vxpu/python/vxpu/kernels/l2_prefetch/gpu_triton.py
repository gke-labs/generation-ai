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

"""Triton CUDA variant (gpu_triton) of vxpu::l2_prefetch."""

from typing import Any, cast

import torch

from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernel,
    make_triton_applies,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import BLOCK_SIZE, DEFAULT_NUM_CTAS, LINE_BYTES, NUM_WARPS, validate_l2_prefetch_args

_prefetch_kernel: Any = load_triton_kernel(__package__, "l2_prefetch_kernel")


def _run_l2_prefetch(
    tensor: torch.Tensor,
    num_ctas: int = DEFAULT_NUM_CTAS,
    *,
    traced: bool = False,
) -> torch.Tensor:
    require_cuda_triton(tensor, _prefetch_kernel)
    ctas = validate_l2_prefetch_args(tensor, num_ctas)
    flat = tensor.reshape(-1).view(torch.uint8)
    n_bytes: int | torch.SymInt = flat.numel()
    if not isinstance(n_bytes, torch.SymInt) and n_bytes == 0:
        return tensor.new_zeros((ctas,), dtype=torch.int32)

    out = tensor.new_empty((ctas,), dtype=torch.int32)
    kernel: Any = wrap_triton(_prefetch_kernel, traced=traced)
    with launch_device_context(tensor.device, traced=traced):
        kernel[(ctas,)](
            flat,
            out,
            n_bytes,
            BLOCK=BLOCK_SIZE,
            LINE_BYTES=LINE_BYTES,
            num_warps=NUM_WARPS,
        )
    return out


@register_triton_op("vxpu_triton::l2_prefetch")
def _l2_prefetch_triton_op(
    tensor: torch.Tensor,
    num_ctas: int = DEFAULT_NUM_CTAS,
) -> torch.Tensor:
    return _run_l2_prefetch(tensor, num_ctas, traced=True)


@variant(
    when="strided PTX prefetch.global.L2 Triton kernel with a small CTA grid",
    applies=make_triton_applies(_prefetch_kernel),
)
def gpu_triton(
    tensor: torch.Tensor,
    num_ctas: int = DEFAULT_NUM_CTAS,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Asynchronously prefetches tensor into GPU L2 cache on CUDA."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.l2_prefetch(tensor, int(num_ctas)))
    return _run_l2_prefetch(tensor, num_ctas, traced=False)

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

"""Custom op, selection context, fake, and no-op reference for vxpu::l2_prefetch."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import DEFAULT_NUM_CTAS, validate_l2_prefetch_args


@ops.register_op("vxpu::l2_prefetch", mutates_args=())  # read-only cache warm hint: capturable
def l2_prefetch(tensor: torch.Tensor, num_ctas: int = DEFAULT_NUM_CTAS) -> torch.Tensor:
    """Asynchronously warms a contiguous tensor into GPU L2 cache and returns a lightweight handle."""
    ctas = validate_l2_prefetch_args(tensor, num_ctas)
    if tensor.is_meta:
        return tensor.new_empty((ctas,), dtype=torch.int32)
    return cast(torch.Tensor, ops.select("vxpu::l2_prefetch", tensor, ctas).fn(tensor, ctas))


@ops.register_context("vxpu::l2_prefetch")
def _l2_prefetch_context(
    tensor: torch.Tensor,
    num_ctas: int = DEFAULT_NUM_CTAS,
) -> tuple[str, str, dict[str, Any]]:
    del num_ctas
    shape = "x".join(str(d) for d in tensor.shape) or "0"
    return tensor.device.type, shape, {"dtype": tensor.dtype}


@ops.register_fake("vxpu::l2_prefetch")
def _l2_prefetch_fake(
    tensor: torch.Tensor,
    num_ctas: int = DEFAULT_NUM_CTAS,
) -> torch.Tensor:
    ctas = validate_l2_prefetch_args(tensor, num_ctas)
    return tensor.new_empty((ctas,), dtype=torch.int32)


@plan.implementation(
    "vxpu::l2_prefetch",
    "reference",
    when="no-op fallback when CUDA Triton L2 prefetch is unavailable",
    reference=True,
)
def _l2_prefetch_reference(
    tensor: torch.Tensor,
    num_ctas: int = DEFAULT_NUM_CTAS,
) -> torch.Tensor:
    ctas = validate_l2_prefetch_args(tensor, num_ctas)
    return tensor.new_zeros((ctas,), dtype=torch.int32)

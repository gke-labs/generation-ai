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

"""Custom op, selection context, fake, and reference implementation for vxpu::tp_all_reduce_hc_post_pre_rmsnorm."""

from typing import Any, Optional, cast

import torch

from ... import ops, plan, tp_runtime
from ..hc_post_pre_rmsnorm import reference as _hc_reference
from ..hc_post_pre_rmsnorm import validate_hc_post_pre_rmsnorm_args

del _hc_reference


@ops.register_op("vxpu::tp_all_reduce_hc_post_pre_rmsnorm", mutates_args=())  # functional collective + pure tensor work: capturable
def tp_all_reduce_hc_post_pre_rmsnorm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
    prefetch_w0: Optional[torch.Tensor] = None,
    prefetch_w1: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sums y across TP ranks and computes fused HC post-residual, pre-reduction, and RMSNorm.

    When ``wait_side_stream`` is True on CUDA, forwards the side-stream join to
    ``hc_post_pre_rmsnorm`` so the all-reduce can overlap with side-stream work.
    Optional ``prefetch_w0`` and ``prefetch_w1`` warm downstream CUDA weights
    into L2 cache on a side stream during symmetric-memory all-reduce.
    """
    _, hidden_size = validate_hc_post_pre_rmsnorm_args(y, residual, post_mix, comb_mix, pre_mix, weight, eps)
    if residual.is_meta:
        return residual.new_empty(residual.shape), residual.new_empty((*residual.shape[:-2], hidden_size))
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        ops.select(
            "vxpu::tp_all_reduce_hc_post_pre_rmsnorm",
            y,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            weight,
            eps,
            wait_side_stream,
            prefetch_w0,
            prefetch_w1,
        ).fn(
            y,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            weight,
            eps,
            wait_side_stream,
            prefetch_w0,
            prefetch_w1,
        ),
    )


@ops.register_context("vxpu::tp_all_reduce_hc_post_pre_rmsnorm")
def _tp_all_reduce_hc_post_pre_rmsnorm_context(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
    prefetch_w0: Optional[torch.Tensor] = None,
    prefetch_w1: Optional[torch.Tensor] = None,
) -> tuple[str, str, dict[str, Any]]:
    del y, post_mix, comb_mix, pre_mix, weight, eps, wait_side_stream, prefetch_w0, prefetch_w1
    hc = int(residual.shape[-2]) if residual.ndim >= 2 else 0
    hidden_size = int(residual.shape[-1]) if residual.ndim >= 1 else 0
    shape = "x".join(str(d) for d in residual.shape)
    return residual.device.type, shape, {"hc": hc, "hidden_size": hidden_size}


@ops.register_fake("vxpu::tp_all_reduce_hc_post_pre_rmsnorm")
def _tp_all_reduce_hc_post_pre_rmsnorm_fake(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
    prefetch_w0: Optional[torch.Tensor] = None,
    prefetch_w1: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del wait_side_stream, prefetch_w0, prefetch_w1
    _, hidden_size = validate_hc_post_pre_rmsnorm_args(y, residual, post_mix, comb_mix, pre_mix, weight, eps)
    return residual.new_empty(residual.shape), residual.new_empty((*residual.shape[:-2], hidden_size))


@plan.implementation(
    "vxpu::tp_all_reduce_hc_post_pre_rmsnorm",
    "reference",
    when="unfused tp_all_reduce_sum followed by FP32 reference hc_post_pre_rmsnorm",
    reference=True,
)
def _tp_all_reduce_hc_post_pre_rmsnorm_reference(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
    prefetch_w0: Optional[torch.Tensor] = None,
    prefetch_w1: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_hc_post_pre_rmsnorm_args(y, residual, post_mix, comb_mix, pre_mix, weight, eps)
    reduced = tp_runtime.all_reduce_sum(y, prefetch_w0=prefetch_w0, prefetch_w1=prefetch_w1)
    ref = plan.reference_of("vxpu::hc_post_pre_rmsnorm")
    assert ref is not None
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        ref.fn(reduced, residual, post_mix, comb_mix, pre_mix, weight, eps, wait_side_stream),
    )

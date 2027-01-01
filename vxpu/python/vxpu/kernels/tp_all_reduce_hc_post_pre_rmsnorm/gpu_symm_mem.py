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

"""Fused symmetric-memory all-reduce into hc_post_pre_rmsnorm CUDA variant."""

from typing import Optional, cast

import torch

from ... import ops, tp_runtime
from .. import variant
from ..hc_post_pre_rmsnorm import validate_hc_post_pre_rmsnorm_args


@variant(
    when="runs symmetric-memory two_shot_all_reduce_ directly into hc_post_pre_rmsnorm without slot.clone()",
)
def gpu_symm_mem(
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
    """Runs symmetric-memory all-reduce in place and feeds the slot directly to hc_post_pre_rmsnorm."""
    validate_hc_post_pre_rmsnorm_args(y, residual, post_mix, comb_mix, pre_mix, weight, eps)

    def _consume(reduced: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if wait_side_stream:
            return cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.hc_post_pre_rmsnorm(
                    reduced, residual, post_mix, comb_mix, pre_mix, weight, eps, True
                ),
            )
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(reduced, residual, post_mix, comb_mix, pre_mix, weight, eps),
        )

    outs = tp_runtime.all_reduce_sum_into(
        y, _consume, prefetch_w0=prefetch_w0, prefetch_w1=prefetch_w1
    )
    return outs[0], outs[1]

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

"""Executor-side FX graph rewrite passes for DefineFunction graphs."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .. import plan
from .fp8_block_matmul import SLOT_META_KEY, SlotMetaLike, rewrite_fp8_block_matmul
from .fp8_triton_kernels import triton_available

_MIN_FP8_CUDA_CAPABILITY: tuple[int, int] = (8, 9)


def fx_rewrites_enabled(device: torch.device) -> bool:
    """Reports whether executor FX rewrites apply on device.

    Enables block-FP8 Triton fusion only on CUDA devices with native FP8 Tensor
    Core support (compute capability >= 8.9: L4, H100, B200, RTX PRO 6000),
    unless ``VXPU_DISABLE_FX_REWRITES`` is set.
    """
    if device.type != "cuda":
        return False
    if plan.env_flag("VXPU_DISABLE_FX_REWRITES", False)[0]:
        return False
    if not triton_available():
        return False
    try:
        cap = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return (int(cap[0]), int(cap[1])) >= _MIN_FP8_CUDA_CAPABILITY


def rewrite_op_graph(
    gm: torch.fx.GraphModule,
    *,
    device: torch.device,
    slot_meta: Sequence[SlotMetaLike | None] = (),
    example_inputs: Sequence[torch.Tensor] | None = None,
) -> int:
    """Runs executor-side FX rewrite passes on gm when enabled for device.

    Returns the total number of subgraphs rewritten. Leaves non-CUDA devices,
    older GPUs, and graphs with ``VXPU_DISABLE_FX_REWRITES=1`` untouched.
    """
    if not fx_rewrites_enabled(device):
        return 0
    return rewrite_fp8_block_matmul(gm, slot_meta=slot_meta, example_inputs=example_inputs)


__all__ = [
    "SLOT_META_KEY",
    "SlotMetaLike",
    "fx_rewrites_enabled",
    "rewrite_fp8_block_matmul",
    "rewrite_op_graph",
]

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

# pyright: strict

"""Routes transformers FineGrainedFP8 ops on RemoteTensors to logical ATen ops."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import functools
from typing import Any, cast

import torch
import torch.nn.functional as F

from . import remote, remote_pretrained

DictSpec = tuple[dict[str, Any], str, Callable[[Any], Any]]
DictPatch = tuple[dict[str, Any], str, Any, Any]

# Plain bool read by TorchDynamo as a constant without touching RemoteSession objects.
_use_int_histc: bool = False


@dataclass(frozen=True, slots=True)
class HookSpecs:
    """Target attribute and experts-mapping hooks for FineGrainedFP8."""

    attr_specs: list[remote_pretrained.HookSpec]
    dict_specs: list[DictSpec]


@dataclass(frozen=True, slots=True)
class HookBundle:
    """Installed attribute and experts-mapping hooks for later restoration."""

    attr_patches: list[remote_pretrained.HookPatch]
    dict_patches: list[DictPatch]


def set_remote_is_cuda(is_cuda: bool) -> None:
    """Records whether active remote sessions target CUDA workers."""
    global _use_int_histc
    _use_int_histc = is_cuda


def _has_remote(*values: object) -> bool:
    return any(isinstance(value, remote.RemoteTensor) for value in values)


def _compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    return tensor.dtype if tensor.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16


def _dequantize_fp8_weight(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Sequence[int] | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantizes FP8 weights with per-block or per-tensor scales via pure ATen ops."""
    if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise NotImplementedError(f"Remote FP8 logical ATen path supports FP8 weights only; got {weight.dtype}.")
    scale = weight_scale_inv.to(dtype)
    *lead, n, k = weight.shape
    if block_size is None:
        if scale.ndim < 2 or (scale.shape[-2] == 1 and scale.shape[-1] == 1):
            return weight.to(dtype) * scale
        sn, sk = scale.shape[-2], scale.shape[-1]
        if n % sn != 0 or k % sk != 0:
            return weight.to(dtype) * scale
        bn, bk = n // sn, k // sk
    else:
        bn, bk = int(block_size[0]), int(block_size[1])
    if n % bn == 0 and k % bk == 0:
        w = weight.to(dtype).reshape(*lead, n // bn, bn, k // bk, bk)
        return (w * scale.reshape(*lead, n // bn, 1, k // bk, 1)).reshape(*lead, n, k)
    scale_exp = scale.repeat_interleave(bn, dim=-2)[..., :n, :].repeat_interleave(bk, dim=-1)[..., :k]
    return weight.to(dtype) * scale_exp


def _remote_fp8_linear(
    ffp8: Any,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Sequence[int] | None,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    ref_fn: Callable[..., torch.Tensor] | None = getattr(ffp8, "_reference_fp8_linear", None)
    if ref_fn is not None and (block_size is not None or weight_scale_inv.numel() == 1):
        return ref_fn(input, weight, weight_scale_inv, block_size, bias)
    dtype = _compute_dtype(input)
    w = _dequantize_fp8_weight(weight, weight_scale_inv, block_size, dtype)
    return F.linear(input.to(dtype), w, bias.to(dtype) if bias is not None else None)


def _remote_fp8_grouped_matmul(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offsets: torch.Tensor,
    block_size: Sequence[int] | None,
) -> torch.Tensor:
    out_dtype = _compute_dtype(input)
    w = _dequantize_fp8_weight(weight, weight_scale_inv, block_size, torch.bfloat16)
    x = input.to(torch.bfloat16)
    if (rem := x.shape[-1] % 8) != 0:
        x = F.pad(x, (0, 8 - rem))
        w = F.pad(w, (0, 8 - rem))
    grouped_mm = cast(Callable[..., torch.Tensor], getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm"))
    return grouped_mm(x.contiguous(), w.contiguous().transpose(-2, -1), offs=offsets.to(torch.int32)).to(out_dtype)


def _remote_fp8_batched_matmul(
    ffp8: Any,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: Sequence[int] | None,
    num_experts: int,
) -> torch.Tensor:
    ref_fn: Callable[..., torch.Tensor] | None = getattr(ffp8, "_reference_batched_matmul", None)
    if ref_fn is not None and (block_size is not None or weight_scale_inv.shape[-2:] == (1, 1)):
        return ref_fn(input, weight, weight_scale_inv, expert_ids, block_size, num_experts)
    dtype = _compute_dtype(input)
    ids = expert_ids.clamp(0, num_experts - 1)
    w = _dequantize_fp8_weight(weight[ids], weight_scale_inv[ids], block_size, dtype)
    return torch.bmm(w, input.to(dtype).unsqueeze(-1)).squeeze(-1)


def _remote_experts_forward(
    ffp8: Any,
    module: Any,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    grouped: bool,
    allow_static: bool = False,
) -> torch.Tensor:
    if not allow_static and getattr(module, "activation_scheme", "dynamic") == "static":
        kind = "grouped_mm" if grouped else "batched_mm"
        raise NotImplementedError(f"{kind} experts dispatch does not support activation_scheme='static'.")
    num_top_k, num_tokens, hidden_dim = top_k_index.size(-1), hidden_states.size(0), hidden_states.size(-1)
    num_experts = int(module.num_experts)
    sample_weights = top_k_weights.reshape(-1)
    expert_ids = top_k_index.reshape(-1)
    has_gate = bool(module.has_gate)
    weight_up: torch.Tensor = module.gate_up_proj if has_gate else module.up_proj
    scale_up: torch.Tensor = module.gate_up_proj_scale_inv if has_gate else module.up_proj_scale_inv
    perm: torch.Tensor | None = None
    if grouped:
        expert_ids, perm = torch.sort(expert_ids)
        selected = hidden_states[perm // num_top_k]
        sample_weights = sample_weights[perm]
        # CPU workers lack an integer histc kernel, while CUDA accepts integer histc cleanly.
        histc_in = expert_ids.int() if _use_int_histc else expert_ids.float()
        offsets = torch.cumsum(torch.histc(histc_in, bins=num_experts, min=0, max=num_experts - 1), dim=0, dtype=torch.int32)
        proj = _remote_fp8_grouped_matmul(selected, weight_up, scale_up, offsets, module.block_size)
        proj = cast(torch.Tensor, module._apply_gate(proj) if has_gate else module.act_fn(proj))
        proj = _remote_fp8_grouped_matmul(proj, module.down_proj, module.down_proj_scale_inv, offsets, module.block_size)
    else:
        selected = hidden_states.repeat_interleave(num_top_k, dim=0)
        proj = _remote_fp8_batched_matmul(ffp8, selected, weight_up, scale_up, expert_ids, module.block_size, num_experts)
        proj = cast(torch.Tensor, module._apply_gate(proj) if has_gate else module.act_fn(proj))
        proj = _remote_fp8_batched_matmul(ffp8, proj, module.down_proj, module.down_proj_scale_inv, expert_ids, module.block_size, num_experts)
    if getattr(module, "has_post_expert_norm", False):
        proj = cast(torch.Tensor, module._apply_post_expert_norm(proj, expert_ids.clamp(0, num_experts - 1)))
    weighted = proj * sample_weights.to(proj.dtype).unsqueeze(-1)
    if getattr(module, "_is_expert_parallel", False):
        weighted = weighted.masked_fill((expert_ids >= num_experts).unsqueeze(-1), 0.0)
    if perm is not None:
        weighted = torch.empty_like(weighted).index_copy(0, perm, weighted)
    return weighted.view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)


def _wrap_linear(orig: Callable[..., Any], ffp8: Any, *, has_deepgemm_arg: bool) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        block_size: Sequence[int] | None = None,
        bias: torch.Tensor | None = None,
        activation_scale: torch.Tensor | None = None,
        allow_deepgemm: bool = True,
    ) -> Any:
        if _has_remote(input, weight, weight_scale_inv, bias):
            return _remote_fp8_linear(ffp8, input, weight, weight_scale_inv, block_size, bias)
        if has_deepgemm_arg:
            return orig(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)
        return orig(input, weight, weight_scale_inv, block_size, bias, activation_scale)

    return _wrapped


def _wrap_grouped_mm(orig: Callable[..., Any], *, has_tokens_arg: bool) -> Callable[..., Any]:
    if has_tokens_arg:

        @functools.wraps(orig)
        def _wrapped(
            input: torch.Tensor,
            weight: torch.Tensor,
            weight_scale_inv: torch.Tensor,
            offsets: torch.Tensor,
            tokens_per_expert: torch.Tensor,
            block_size: Sequence[int] | None,
        ) -> Any:
            if _has_remote(input, weight, weight_scale_inv, offsets):
                return _remote_fp8_grouped_matmul(input, weight, weight_scale_inv, offsets, block_size)
            return orig(input, weight, weight_scale_inv, offsets, tokens_per_expert, block_size)

        return _wrapped

    @functools.wraps(orig)
    def _wrapped_ref(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        offsets: torch.Tensor,
        block_size: Sequence[int] | None,
    ) -> Any:
        if _has_remote(input, weight, weight_scale_inv, offsets):
            return _remote_fp8_grouped_matmul(input, weight, weight_scale_inv, offsets, block_size)
        return orig(input, weight, weight_scale_inv, offsets, block_size)

    return _wrapped_ref


def _wrap_use_reference_path(orig: Callable[[torch.Tensor], bool]) -> Callable[[torch.Tensor], bool]:
    @functools.wraps(orig)
    def _wrapped(tensor: torch.Tensor) -> bool:
        return True if isinstance(tensor, remote.RemoteTensor) else bool(orig(tensor))

    return _wrapped


def _wrap_experts(
    orig: Callable[..., Any], ffp8: Any, *, grouped: bool, allow_static: bool = False
) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(
        self: Any, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> Any:
        down: object = getattr(self, "down_proj", None)
        is_fp8 = not (isinstance(down, torch.Tensor) and down.element_size() > 1)
        if is_fp8 and _has_remote(
            hidden_states, top_k_index, top_k_weights, down, getattr(self, "gate_up_proj", None), getattr(self, "up_proj", None)
        ):
            return _remote_experts_forward(
                ffp8, self, hidden_states, top_k_index, top_k_weights, grouped=grouped, allow_static=allow_static
            )
        return orig(self, hidden_states, top_k_index, top_k_weights)

    return _wrapped


def collect_hook_specs() -> HookSpecs | None:
    """Imports transformers FineGrainedFP8 outside any lock and builds hook specs."""
    try:
        from transformers.integrations import finegrained_fp8 as ffp8
    except ImportError:
        return None
    wrap_batched = functools.partial(_wrap_experts, ffp8=ffp8, grouped=False)
    wrap_grouped = functools.partial(_wrap_experts, ffp8=ffp8, grouped=True)
    candidates: list[tuple[object, str, Callable[[Any], Any]]] = [
        (ffp8, "fp8_linear", functools.partial(_wrap_linear, ffp8=ffp8, has_deepgemm_arg=True)),
        (ffp8, "finegrained_fp8_linear", functools.partial(_wrap_linear, ffp8=ffp8, has_deepgemm_arg=False)),
        (ffp8, "fp8_grouped_matmul", functools.partial(_wrap_grouped_mm, has_tokens_arg=True)),
        (ffp8, "_reference_grouped_matmul", functools.partial(_wrap_grouped_mm, has_tokens_arg=False)),
        (ffp8, "_use_reference_path", _wrap_use_reference_path),
        (ffp8, "fp8_batched_mm_experts_forward", wrap_batched),
        (ffp8, "fp8_grouped_mm_experts_forward", wrap_grouped),
    ]
    experts_cls: Any = getattr(ffp8, "FP8Experts", None)
    if experts_cls is not None:
        candidates.append((experts_cls, "forward", functools.partial(_wrap_experts, ffp8=ffp8, grouped=True, allow_static=True)))
    attr_specs = [spec for spec in candidates if hasattr(spec[0], spec[1])]

    dict_specs: list[DictSpec] = []
    experts_iface: Any = getattr(ffp8, "FP8ExpertsInterface", None)
    global_mapping: object = getattr(experts_iface, "_global_mapping", None) if experts_iface is not None else None
    if isinstance(global_mapping, dict):
        mapping = cast(dict[str, Any], global_mapping)
        if "batched_mm" in mapping:
            dict_specs.append((mapping, "batched_mm", wrap_batched))
        for key in ("grouped_mm", "deepgemm", "deepgemm_megamoe"):
            if key in mapping:
                dict_specs.append((mapping, key, wrap_grouped))
    return HookSpecs(attr_specs=attr_specs, dict_specs=dict_specs)


def install_hooks(specs: HookSpecs) -> HookBundle:
    """Installs FineGrainedFP8 hooks and returns restore records."""
    attr_patches = remote_pretrained.install_hooks(specs.attr_specs)
    dict_patches: list[DictPatch] = []
    for mapping, key, wrap in specs.dict_specs:
        if key in mapping:
            orig = mapping[key]
            installed = wrap(orig)
            mapping[key] = installed
            dict_patches.append((mapping, key, orig, installed))
    return HookBundle(attr_patches=attr_patches, dict_patches=dict_patches)


def restore_hooks(bundle: HookBundle) -> None:
    """Restores FineGrainedFP8 hooks that are still installed."""
    for mapping, key, orig, installed in reversed(bundle.dict_patches):
        if mapping.get(key) is installed:
            mapping[key] = orig
    remote_pretrained.restore_hooks(bundle.attr_patches)

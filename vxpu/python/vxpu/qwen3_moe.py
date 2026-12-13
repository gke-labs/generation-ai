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

"""Thin model adapter for Qwen3-MoE and dense Qwen3 architectures.

Keeps Qwen3-MoE and dense Qwen3 architecture, Hugging Face safetensors naming,
and packed INT4 (AWQ and GPTQ) layout details inside the export boundary so
engine.py, ops.py, lower.py, stepgraph.py, kernels/, and the Go planner stay
model-agnostic.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
import re
import struct
from typing import Any, cast

import safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ops, paged_kv, plan_pb2, speculation
from .rehydrate import repack_int4
from .speculation import DrafterSpec, DraftRuntime, ProgramCallable, SeparateModelDrafter

MODEL_TYPE: str = "qwen3_moe"
DENSE_MODEL_TYPE: str = "qwen3"
MODEL_TYPES: tuple[str, ...] = (MODEL_TYPE, DENSE_MODEL_TYPE)
_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16, "BF16": torch.bfloat16,
    "float16": torch.float16, "F16": torch.float16,
    "float32": torch.float32, "F32": torch.float32,
}
_EXPERT_DENSE_RE = re.compile(r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
_EXPERT_INT4_RE = re.compile(r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(qweight|qzeros|scales)$")
_PRESTACKED_EXPERT_INT4_RE = re.compile(r"^(model\.layers\.\d+\.mlp\.experts)\.(gate|up|down)_proj\.(qweight|qzeros|scales)$")


@dataclass(frozen=True)
class Int4QuantConfig:
    """Packed 4-bit weight quantization settings parsed from config.json."""

    quant_method: str
    group_size: int = 128
    bits: int = 4
    checkpoint_format: str = "gptq"
    zero_point: bool = True
    sym: bool = False
    desc_act: bool = False
    version: str = "gemm"


@dataclass(frozen=True)
class Qwen3MoeConfig:
    """Architecture settings parsed from a Qwen3-MoE or dense Qwen3 config.json."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 32768
    attention_bias: bool = False
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    tie_word_embeddings: bool = False
    dtype: torch.dtype = torch.bfloat16
    quant: Int4QuantConfig | None = None
    model_type: str = MODEL_TYPE


def handles(manifest: dict[str, Any]) -> bool:
    """Returns whether this adapter handles the manifest's model configuration."""
    config = cast(dict[str, Any], manifest.get("config") or {})
    if config.get("model_type") not in MODEL_TYPES:
        return False
    qc_raw = config.get("quantization_config")
    if isinstance(qc_raw, dict) and cast(dict[str, Any], qc_raw).get("quant_method") == "fp8":
        return False
    return True


def config_from_dict(raw: dict[str, Any]) -> Qwen3MoeConfig:
    """Parses a Hugging Face config.json dictionary into Qwen3MoeConfig."""
    model_type = str(raw.get("model_type") or MODEL_TYPE)
    hidden_size = int(raw["hidden_size"])
    num_heads = int(raw["num_attention_heads"])
    rope_raw = raw.get("rope_parameters")
    rope_theta = float(
        cast(dict[str, Any], rope_raw).get("rope_theta", raw.get("rope_theta", 10000.0))
        if isinstance(rope_raw, dict) else raw.get("rope_theta", 10000.0)
    )
    dtype_name = str(raw.get("dtype") or raw.get("torch_dtype") or "bfloat16")
    if dtype_name not in _DTYPES:
        raise ValueError(f"qwen3_moe: unsupported dtype {dtype_name!r}")

    quant: Int4QuantConfig | None = None
    qc_raw = raw.get("quantization_config")
    if isinstance(qc_raw, dict):
        qc = cast(dict[str, Any], qc_raw)
        method = str(qc.get("quant_method") or "").lower()
        if method in ("awq", "gptq"):
            bits = int(qc.get("bits", 4))
            if bits != 4:
                raise ValueError(f"qwen3_moe: expected 4-bit quantization, got bits={bits}")
            desc_act = bool(qc.get("desc_act", False))
            if desc_act:
                raise ValueError("qwen3_moe: GPTQ desc_act=True is not supported")
            group_size = int(qc.get("group_size", 128))
            if group_size <= 0 or group_size % 8 != 0:
                raise ValueError(f"qwen3_moe: group_size ({group_size}) must be a positive multiple of 8")
            zero_point = bool(qc.get("zero_point", True))
            sym = bool(qc.get("sym", False))
            version = str(qc.get("version") or "gemm").lower()
            if method == "awq":
                if not zero_point:
                    raise ValueError("qwen3_moe: AWQ zero_point=False is not supported")
                if version != "gemm":
                    raise ValueError(f"qwen3_moe: unsupported AWQ version {version!r}; only 'gemm' is supported")
                ckpt_fmt = ""
            else:
                ckpt_fmt = str(qc.get("checkpoint_format") or "gptq").lower()
                if ckpt_fmt not in ("gptq", "gptq_v2"):
                    raise ValueError(f"qwen3_moe: unsupported GPTQ checkpoint_format {ckpt_fmt!r}")
            quant = Int4QuantConfig(
                quant_method=method,
                group_size=group_size,
                bits=bits,
                checkpoint_format=ckpt_fmt,
                zero_point=zero_point,
                sym=sym,
                desc_act=desc_act,
                version=version,
            )
        elif method:
            raise ValueError(f"qwen3_moe: unsupported quantization method {method!r}")

    return Qwen3MoeConfig(
        vocab_size=int(raw["vocab_size"]),
        hidden_size=hidden_size,
        intermediate_size=int(raw.get("intermediate_size", hidden_size * 3)),
        moe_intermediate_size=int(raw.get("moe_intermediate_size", hidden_size)),
        num_hidden_layers=int(raw["num_hidden_layers"]),
        num_attention_heads=num_heads,
        num_key_value_heads=int(raw.get("num_key_value_heads") or num_heads),
        head_dim=int(raw.get("head_dim") or (hidden_size // num_heads)),
        num_experts=int(raw.get("num_experts", raw.get("num_local_experts", 0))),
        num_experts_per_tok=int(raw.get("num_experts_per_tok", 1)),
        norm_topk_prob=bool(raw.get("norm_topk_prob", False)),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        max_position_embeddings=int(raw.get("max_position_embeddings") or 32768),
        attention_bias=bool(raw.get("attention_bias", False)),
        decoder_sparse_step=int(raw.get("decoder_sparse_step", 1)),
        mlp_only_layers=tuple(int(i) for i in (raw.get("mlp_only_layers") or ())),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        dtype=_DTYPES[dtype_name],
        quant=quant,
        model_type=model_type,
    )


def unpack_int4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    layout: str,
    checkpoint_format: str = "gptq",
) -> torch.Tensor:
    """Unpacks and dequantizes 2D or 3D packed INT4 weights into float32 [..., K, N].

    Standard AutoGPTQ / GPTQModel v1 checkpoints (checkpoint_format == "gptq")
    store zero_point - 1 in qzeros, so this function adds 1 back when unpacking
    GPTQ v1 while leaving AWQ and gptq_v2 zero points unchanged.
    """
    if layout == "awq":
        even = torch.arange(0, 16, 4, device=qweight.device, dtype=torch.int32)
        odd = torch.arange(16, 32, 4, device=qweight.device, dtype=torch.int32)
        shifts = torch.stack((even, odd), dim=1).reshape(8)
        k_dim = int(qweight.shape[-2])
    elif layout == "gptq":
        shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
        k_dim = int(qweight.shape[-2]) * 8
    else:
        raise ValueError(f"qwen3_moe: unknown INT4 layout {layout!r}")
    prefix = qweight.shape[:-2]
    n_groups, n_dim = int(scales.shape[-2]), int(scales.shape[-1])
    w_q = (
        ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(*prefix, k_dim, n_dim)
        if layout == "awq"
        else ((qweight.unsqueeze(-2) >> shifts.view(8, 1)) & 0xF).reshape(*prefix, k_dim, n_dim)
    )
    z_q = ((qzeros.unsqueeze(-1) >> shifts) & 0xF).reshape(*prefix, n_groups, n_dim)
    if layout == "gptq" and checkpoint_format != "gptq_v2":
        z_q = z_q + 1
    w_groups = w_q.reshape(*prefix, n_groups, k_dim // n_groups, n_dim).float()
    return ((w_groups - z_q.unsqueeze(-2).float()) * scales.unsqueeze(-2).float()).reshape(*prefix, k_dim, n_dim)


class RMSNorm(nn.Module):
    """Applies root mean square normalization in float32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype), requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.to(torch.float32)
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(hidden_states.dtype)


class Int4Linear(nn.Module):
    """Linear projection backed by canonical packed INT4 weights dispatching through vxpu::int4_linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int,
        layout: str,
        scales_dtype: torch.dtype,
        checkpoint_format: str = "gptq",
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.checkpoint_format = checkpoint_format
        n_groups = in_features // group_size
        self.qweight = nn.Parameter(torch.empty((in_features // 8, out_features), dtype=torch.int32), requires_grad=False)
        self.qzeros = nn.Parameter(torch.empty((n_groups, out_features // 8), dtype=torch.int32), requires_grad=False)
        self.scales = nn.Parameter(torch.empty((n_groups, out_features), dtype=scales_dtype), requires_grad=False)
        self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features, dtype=scales_dtype), requires_grad=False) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = cast(torch.Tensor, ops.int4_linear(x, self.qweight, self.scales, self.qzeros))
        return out + self.bias.to(x.dtype) if self.bias is not None else out


def _int4_spec_from_keys(
    qw_key: str,
    sc_key: str,
    qz_key: str,
    in_features: int,
    out_features: int,
    tensors: dict[str, Any],
    quant: Int4QuantConfig | None,
    expected_leading: int | None = None,
) -> tuple[str, int, torch.dtype, str] | None:
    qw_meta = tensors.get(qw_key)
    if qw_meta is None:
        return None
    sc_meta = tensors.get(sc_key)
    qz_meta = tensors.get(qz_key)
    if sc_meta is None or qz_meta is None:
        raise ValueError(f"qwen3_moe: INT4 tensor {qw_key!r} requires both {sc_key!r} and {qz_key!r}")
    qw_shape = [int(d) for d in cast(list[int], qw_meta["shape"])]
    sc_shape = [int(d) for d in cast(list[int], sc_meta["shape"])]
    qz_shape = [int(d) for d in cast(list[int], qz_meta["shape"])]
    expected_rank = 3 if expected_leading is not None else 2
    if len(qw_shape) != expected_rank or len(sc_shape) != expected_rank or len(qz_shape) != expected_rank:
        raise ValueError(f"qwen3_moe: expected rank-{expected_rank} INT4 tensors for {qw_key!r}, got {qw_shape}")
    if expected_leading is not None and (
        qw_shape[0] != expected_leading or sc_shape[0] != expected_leading or qz_shape[0] != expected_leading
    ):
        raise ValueError(f"qwen3_moe: expected {expected_leading} experts in {qw_key!r}, got {qw_shape[0]}")

    is_awq = qw_shape[-2] == in_features and qw_shape[-1] == out_features // 8
    is_gptq = qw_shape[-2] == in_features // 8 and qw_shape[-1] == out_features
    if not is_awq and not is_gptq:
        raise ValueError(
            f"qwen3_moe: unexpected qweight shape {qw_shape} for {qw_key!r} "
            f"(in_features={in_features}, out_features={out_features})"
        )
    if quant is not None:
        layout = quant.quant_method
        if (layout == "awq" and not is_awq) or (layout == "gptq" and not is_gptq):
            raise ValueError(
                f"qwen3_moe: qweight {qw_key!r} shape {qw_shape} does not match quant_method={layout!r}"
            )
    else:
        layout = "awq" if is_awq else "gptq"

    n_groups = sc_shape[-2]
    if n_groups <= 0 or in_features % n_groups != 0:
        raise ValueError(f"qwen3_moe: invalid scales shape {sc_shape} for {sc_key!r} (in_features={in_features})")
    group_size = in_features // n_groups
    if sc_shape[-1] != out_features or qz_shape[-2] != n_groups or qz_shape[-1] != out_features // 8:
        raise ValueError(
            f"qwen3_moe: mismatched scales {sc_shape} or qzeros {qz_shape} for {qw_key!r} "
            f"(n_groups={n_groups}, out_features={out_features})"
        )
    ckpt_fmt = quant.checkpoint_format if quant is not None else ("gptq" if layout == "gptq" else "")
    return layout, group_size, _DTYPES[str(sc_meta["dtype"])], ckpt_fmt


def _int4_spec(
    prefix: str, in_features: int, out_features: int, tensors: dict[str, Any], quant: Int4QuantConfig | None
) -> tuple[str, int, torch.dtype, str] | None:
    return _int4_spec_from_keys(
        f"{prefix}.qweight", f"{prefix}.scales", f"{prefix}.qzeros", in_features, out_features, tensors, quant
    )


def _expert_int4_spec(
    layer_prefix: str, cfg: Qwen3MoeConfig, tensors: dict[str, Any]
) -> tuple[str, int, torch.dtype, str] | None:
    """Detects per-expert or pre-stacked 3D INT4 expert tensors for one MoE layer."""
    spec = _int4_spec(f"{layer_prefix}.experts.0.gate_proj", cfg.hidden_size, cfg.moe_intermediate_size, tensors, cfg.quant)
    if spec is not None:
        return spec
    spec = _int4_spec_from_keys(
        f"{layer_prefix}.experts.gate_qweight",
        f"{layer_prefix}.experts.gate_scales",
        f"{layer_prefix}.experts.gate_qzeros",
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        tensors,
        cfg.quant,
        expected_leading=cfg.num_experts,
    )
    if spec is not None:
        return spec
    return _int4_spec_from_keys(
        f"{layer_prefix}.experts.gate_proj.qweight",
        f"{layer_prefix}.experts.gate_proj.scales",
        f"{layer_prefix}.experts.gate_proj.qzeros",
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        tensors,
        cfg.quant,
        expected_leading=cfg.num_experts,
    )


def _make_linear(prefix: str, in_f: int, out_f: int, bias: bool, dtype: torch.dtype, tensors: dict[str, Any], quant: Int4QuantConfig | None) -> nn.Module:
    spec = _int4_spec(prefix, in_f, out_f, tensors, quant)
    if spec is not None:
        return Int4Linear(in_f, out_f, spec[1], spec[0], spec[2], checkpoint_format=spec[3], bias=bias)
    return nn.Linear(in_f, out_f, bias=bias, dtype=dtype)


class Qwen3MoeAttention(nn.Module):
    """Grouped-query self-attention with per-head QK-norm, RoPE, and paged KV cache."""

    def __init__(self, cfg: Qwen3MoeConfig, layer_idx: int, tensors: dict[str, Any]) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.num_kv_groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.head_dim, self.scaling = cfg.head_dim, cfg.head_dim**-0.5
        p, q_dim, kv_dim = f"model.layers.{layer_idx}.self_attn", cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = _make_linear(f"{p}.q_proj", cfg.hidden_size, q_dim, cfg.attention_bias, cfg.dtype, tensors, cfg.quant)
        self.k_proj = _make_linear(f"{p}.k_proj", cfg.hidden_size, kv_dim, cfg.attention_bias, cfg.dtype, tensors, cfg.quant)
        self.v_proj = _make_linear(f"{p}.v_proj", cfg.hidden_size, kv_dim, cfg.attention_bias, cfg.dtype, tensors, cfg.quant)
        self.o_proj = _make_linear(f"{p}.o_proj", q_dim, cfg.hidden_size, cfg.attention_bias, cfg.dtype, tensors, cfg.quant)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, cfg.dtype)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, cfg.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache_position: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.fused_qk_norm_rope(
                q, k, self.q_norm.weight, self.k_norm.weight, cos, sin, self.q_norm.variance_epsilon
            ),
        )
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        ops.paged_kv_write(k, v, k_pool, v_pool, block_table, cache_position)
        attn_out = cast(
            torch.Tensor,
            ops.paged_gqa_attention(q, k_pool, v_pool, block_table, cache_position, self.scaling),
        )
        return cast(torch.Tensor, self.o_proj(attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)))


class Qwen3MoeMLP(nn.Module):
    """Dense SwiGLU MLP used on non-sparse layers."""

    def __init__(self, cfg: Qwen3MoeConfig, layer_idx: int, tensors: dict[str, Any]) -> None:
        super().__init__()
        p = f"model.layers.{layer_idx}.mlp"
        self.gate_proj = _make_linear(f"{p}.gate_proj", cfg.hidden_size, cfg.intermediate_size, False, cfg.dtype, tensors, cfg.quant)
        self.up_proj = _make_linear(f"{p}.up_proj", cfg.hidden_size, cfg.intermediate_size, False, cfg.dtype, tensors, cfg.quant)
        self.down_proj = _make_linear(f"{p}.down_proj", cfg.intermediate_size, cfg.hidden_size, False, cfg.dtype, tensors, cfg.quant)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            isinstance(self.gate_proj, Int4Linear)
            and isinstance(self.up_proj, Int4Linear)
            and self.gate_proj.bias is None
            and self.up_proj.bias is None
        ):
            topk_ids = torch.zeros_like(x[..., :1], dtype=torch.int32)
            h = cast(
                torch.Tensor,
                ops.int4_moe_swiglu(
                    x,
                    topk_ids,
                    self.gate_proj.qweight.unsqueeze(0),
                    self.gate_proj.scales.unsqueeze(0),
                    self.gate_proj.qzeros.unsqueeze(0),
                    self.up_proj.qweight.unsqueeze(0),
                    self.up_proj.scales.unsqueeze(0),
                    self.up_proj.qzeros.unsqueeze(0),
                ),
            ).squeeze(-2)
            return cast(torch.Tensor, self.down_proj(h))
        return cast(torch.Tensor, self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


def _grouped_routing(
    hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sorts routed token-expert pairs by expert and builds int32 grouped_mm offsets."""
    top_k = top_k_index.shape[1]
    expert_ids_g, perm = torch.sort(top_k_index.reshape(-1))
    tok_idx = perm // top_k
    x_g = hidden_states.index_select(0, tok_idx)
    weights_g = top_k_weights.reshape(-1).index_select(0, perm)
    counts = torch.zeros(num_experts, device=expert_ids_g.device, dtype=torch.int64)
    counts.scatter_add_(0, expert_ids_g, torch.ones_like(expert_ids_g))
    return x_g, tok_idx, weights_g, torch.cumsum(counts, dim=0, dtype=torch.int32)


def _grouped_mm_bf16(x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Runs grouped_mm in bfloat16 (required across meta, CPU, and L4 CUDA) and restores x.dtype."""
    mm_fn: Any = getattr(F, "grouped_mm")
    return cast(torch.Tensor, mm_fn(x.to(torch.bfloat16), weight.to(torch.bfloat16), offs=offsets)).to(x.dtype)


def _eval_batched_experts(
    hidden_states: torch.Tensor, top_k_weights: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
) -> torch.Tensor:
    """Evaluates gathered SwiGLU expert weights [T*K, H, 2I] and [T*K, I, H] for 1-token decode."""
    tokens, hidden = hidden_states.shape
    top_k = top_k_weights.shape[1]
    x = hidden_states.repeat_interleave(top_k, dim=0)
    gu = torch.bmm(x.unsqueeze(1), w_gu.to(x.dtype)).squeeze(1)
    gate, up = gu.chunk(2, dim=-1)
    out = torch.bmm((F.silu(gate) * up).unsqueeze(1), w_dn.to(x.dtype)).squeeze(1)
    return (out.view(tokens, top_k, hidden) * top_k_weights.unsqueeze(-1)).sum(dim=1)


class DenseMoeExperts(nn.Module):
    """Stacked 3D BF16/FP16 expert bank using grouped_mm on prefill and bmm on decode."""

    def __init__(self, cfg: Qwen3MoeConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.grouped = False
        self.gate_up_proj = nn.Parameter(torch.empty(cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size, dtype=cfg.dtype), requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=cfg.dtype), requires_grad=False)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.grouped:
            x_g, tok_idx, weights_g, offsets = _grouped_routing(hidden_states, top_k_index, top_k_weights, self.num_experts)
            gate, up = _grouped_mm_bf16(x_g, self.gate_up_proj.transpose(1, 2), offsets).chunk(2, dim=-1)
            out_g = _grouped_mm_bf16((F.silu(gate) * up).contiguous(), self.down_proj.transpose(1, 2), offsets)
            out = torch.zeros_like(hidden_states)
            out.index_add_(0, tok_idx, out_g * weights_g.unsqueeze(-1))
            return out
        idx = top_k_index.reshape(-1)
        return _eval_batched_experts(hidden_states, top_k_weights, self.gate_up_proj.index_select(0, idx).transpose(1, 2), self.down_proj.index_select(0, idx).transpose(1, 2))


class Int4MoeExperts(nn.Module):
    """Stacked 3D packed INT4 expert bank dispatching through vxpu::int4_moe."""

    def __init__(
        self, cfg: Qwen3MoeConfig, layout: str, group_size: int, scales_dtype: torch.dtype, checkpoint_format: str
    ) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.layout = layout
        self.checkpoint_format = checkpoint_format
        self.grouped = False
        e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.gate_qweight = nn.Parameter(torch.empty((e, h // 8, i), dtype=torch.int32), requires_grad=False)
        self.gate_qzeros = nn.Parameter(torch.empty((e, h // group_size, i // 8), dtype=torch.int32), requires_grad=False)
        self.gate_scales = nn.Parameter(torch.empty((e, h // group_size, i), dtype=scales_dtype), requires_grad=False)
        self.up_qweight = nn.Parameter(torch.empty((e, h // 8, i), dtype=torch.int32), requires_grad=False)
        self.up_qzeros = nn.Parameter(torch.empty((e, h // group_size, i // 8), dtype=torch.int32), requires_grad=False)
        self.up_scales = nn.Parameter(torch.empty((e, h // group_size, i), dtype=scales_dtype), requires_grad=False)
        self.down_qweight = nn.Parameter(torch.empty((e, i // 8, h), dtype=torch.int32), requires_grad=False)
        self.down_qzeros = nn.Parameter(torch.empty((e, i // group_size, h // 8), dtype=torch.int32), requires_grad=False)
        self.down_scales = nn.Parameter(torch.empty((e, i // group_size, h), dtype=scales_dtype), requires_grad=False)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            ops.int4_moe(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.gate_qweight,
                self.gate_scales,
                self.gate_qzeros,
                self.up_qweight,
                self.up_scales,
                self.up_qzeros,
                self.down_qweight,
                self.down_scales,
                self.down_qzeros,
            ),
        )


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Top-k router softmax paired with dense or packed INT4 SwiGLU experts."""

    def __init__(self, cfg: Qwen3MoeConfig, layer_idx: int, tensors: dict[str, Any]) -> None:
        super().__init__()
        self.top_k, self.norm_topk_prob = cfg.num_experts_per_tok, cfg.norm_topk_prob
        p = f"model.layers.{layer_idx}.mlp"
        self.gate = _make_linear(f"{p}.gate", cfg.hidden_size, cfg.num_experts, False, cfg.dtype, tensors, cfg.quant)
        spec = _expert_int4_spec(p, cfg, tensors)
        self.experts: nn.Module = Int4MoeExperts(cfg, spec[0], spec[1], spec[2], spec[3]) if spec is not None else DenseMoeExperts(cfg)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden)
        router_logits = cast(torch.Tensor, self.gate(flat))
        weights, indices = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.moe_topk_softmax(router_logits, self.top_k, self.norm_topk_prob),
        )
        return cast(torch.Tensor, self.experts(flat, indices, weights)).reshape(bsz, seq_len, hidden)


class Qwen3MoeDecoderLayer(nn.Module):
    """Single Qwen3-MoE transformer layer."""

    def __init__(self, cfg: Qwen3MoeConfig, layer_idx: int, tensors: dict[str, Any]) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype)
        self.self_attn = Qwen3MoeAttention(cfg, layer_idx, tensors)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype)
        sparse = layer_idx not in cfg.mlp_only_layers and cfg.num_experts > 0 and (layer_idx + 1) % cfg.decoder_sparse_step == 0
        self.mlp: nn.Module = Qwen3MoeSparseMoeBlock(cfg, layer_idx, tensors) if sparse else Qwen3MoeMLP(cfg, layer_idx, tensors)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache_position: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed = cast(torch.Tensor, self.input_layernorm(hidden_states))
        else:
            normed, residual = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.fused_add_rmsnorm(
                    hidden_states, residual, self.input_layernorm.weight, self.input_layernorm.variance_epsilon
                ),
            )
        attn_out = cast(
            torch.Tensor,
            self.self_attn(normed, cos, sin, cache_position, k_pool, v_pool, block_table),
        )
        normed, residual = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.fused_add_rmsnorm(
                attn_out, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon
            ),
        )
        return cast(torch.Tensor, self.mlp(normed)), residual


class Qwen3MoeModel(nn.Module):
    """Qwen3-MoE transformer backbone with shared RoPE frequencies and paged KV cache."""

    inv_freq: torch.Tensor

    def __init__(self, cfg: Qwen3MoeConfig, tensors: dict[str, Any]) -> None:
        super().__init__()
        self.max_position_embeddings = cfg.max_position_embeddings
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=cfg.dtype)
        self.layers = nn.ModuleList([Qwen3MoeDecoderLayer(cfg, i, tensors) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype)
        self.register_buffer("inv_freq", 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        freqs = torch.outer(cache_position.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(hidden_states.dtype).unsqueeze(0), emb.sin().to(hidden_states.dtype).unsqueeze(0)
        residual: torch.Tensor | None = None
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, residual = layer(
                hidden_states,
                residual,
                cos,
                sin,
                cache_position,
                k_pool.select(0, layer_idx),
                v_pool.select(0, layer_idx),
                block_table,
            )
        if residual is None:
            return cast(torch.Tensor, self.norm(hidden_states))
        normed, _ = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.fused_add_rmsnorm(hidden_states, residual, self.norm.weight, self.norm.variance_epsilon),
        )
        return normed


class Qwen3MoeForCausalLM(nn.Module):
    """Causal language model exposing the paged KV (input_ids, cache_position, k_pool, v_pool, block_table) interface."""

    def __init__(self, cfg: Qwen3MoeConfig, tensors: dict[str, Any]) -> None:
        super().__init__()
        self.config = cfg
        self.model = Qwen3MoeModel(cfg, tensors)
        self.lm_head = _make_linear("lm_head", cfg.hidden_size, cfg.vocab_size, False, cfg.dtype, tensors, cfg.quant)
        if cfg.tie_word_embeddings and "lm_head.weight" not in tensors and isinstance(self.lm_head, nn.Linear):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        return cast(torch.Tensor, self.lm_head(self.model(input_ids, cache_position, k_pool, v_pool, block_table)))


def paged_kv_geometry(
    cfg: Qwen3MoeConfig,
    page_size: int = paged_kv.DEFAULT_PAGE_SIZE,
) -> paged_kv.PagedKVGeometry:
    """Returns the model's paged KV geometry for export and binding.json."""
    return paged_kv.PagedKVGeometry.from_model(
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=cfg.dtype,
        max_position_embeddings=cfg.max_position_embeddings,
        page_size=page_size,
    )


def set_experts_grouped(model: Qwen3MoeForCausalLM, grouped: bool) -> None:
    """Switches every MoE expert bank between grouped_mm prefill and batched decode."""
    for module in model.modules():
        if isinstance(module, (DenseMoeExperts, Int4MoeExperts)):
            module.grouped = grouped


def build(manifest: dict[str, Any]) -> tuple[Qwen3MoeForCausalLM, dict[str, torch.Tensor], Qwen3MoeConfig]:
    """Constructs a weightless meta Qwen3MoeForCausalLM and harvests its constant buffers."""
    cfg = config_from_dict(cast(dict[str, Any], manifest["config"]))
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg, cast(dict[str, Any], manifest["tensors"])).eval()
    buffers: dict[str, torch.Tensor] = {
        "model.inv_freq": 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)),
    }
    return model, buffers, cfg


def _repack_kind(layout: str, checkpoint_format: str, tensor_kind: str) -> str | None:
    """Returns the load-time repack tag needed to convert a checkpoint tensor to vxpu::int4_linear layout."""
    if layout == "awq" and tensor_kind in ("qweight", "qzeros"):
        return f"awq_{tensor_kind}"
    if layout == "gptq" and checkpoint_format != "gptq_v2" and tensor_kind == "qzeros":
        return "gptq_v1_qzeros"
    return None


def _repack_map(model: Qwen3MoeForCausalLM) -> dict[str, str]:
    """Maps parameter names in model that need load-time INT4 repacking to their repack tag."""
    repacks: dict[str, str] = {}
    modules: list[tuple[str, nn.Module]] = list(cast(Any, model.named_modules()))
    for prefix, mod in modules:
        if isinstance(mod, Int4Linear):
            for kind in ("qweight", "qzeros"):
                rk = _repack_kind(mod.layout, mod.checkpoint_format, kind)
                if rk is not None:
                    repacks[f"{prefix}.{kind}" if prefix else kind] = rk
        elif isinstance(mod, Int4MoeExperts):
            for stem in ("gate", "up", "down"):
                for kind in ("qweight", "qzeros"):
                    rk = _repack_kind(mod.layout, mod.checkpoint_format, kind)
                    if rk is not None:
                        repacks[f"{prefix}.{stem}_{kind}" if prefix else f"{stem}_{kind}"] = rk
    return repacks


def annotate_binding_repacks(
    model: Qwen3MoeForCausalLM,
    bound: dict[str, Any],
    stacked: dict[str, Any],
) -> None:
    """Tags bound and stacked INT4 entries that require load-time repacking into canonical layout.

    Copies each modified bound entry before adding the repack field so the caller's
    manifest tensor metadata stays unchanged.
    """
    for fqn, rk in _repack_map(model).items():
        if fqn in stacked:
            stacked[fqn] = {**stacked[fqn], "repack": rk}
        elif fqn in bound:
            bound[fqn] = {**bound[fqn], "repack": rk}


def canonicalize_state_dict(model: Qwen3MoeForCausalLM, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Repacks AWQ or GPTQ v1 tensors in an eager state dict into canonical vxpu::int4_linear layout."""
    out = dict(state)
    for fqn, rk in _repack_map(model).items():
        if fqn in out:
            out[fqn] = repack_int4(out[fqn], rk)
    return out


def checkpoint_view(manifest_tensors: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Maps model parameter names to checkpoint safetensors names and stacked expert specs."""
    direct: dict[str, str] = {name: name for name in manifest_tensors}
    dense: dict[tuple[str, str], dict[int, str]] = {}
    int4: dict[tuple[str, str, str], dict[int, str]] = {}
    for name in manifest_tensors:
        m = _EXPERT_DENSE_RE.match(name)
        if m:
            dense.setdefault((m.group(1), m.group(3)), {})[int(m.group(2))] = name
        elif (m4 := _EXPERT_INT4_RE.match(name)) is not None:
            int4.setdefault((m4.group(1), m4.group(3), m4.group(4)), {})[int(m4.group(2))] = name
        elif (mp := _PRESTACKED_EXPERT_INT4_RE.match(name)) is not None:
            direct[f"{mp.group(1)}.{mp.group(2)}_{mp.group(3)}"] = name

    merged: dict[str, Any] = {}
    for p in sorted({p for p, _ in dense}):
        ex = sorted(dense[(p, "gate_proj")])
        merged[f"{p}.gate_up_proj"] = {"parts": [[dense[(p, "gate_proj")][e], dense[(p, "up_proj")][e]] for e in ex], "cat_dim": 0, "stack": True}
        merged[f"{p}.down_proj"] = {"parts": [[dense[(p, "down_proj")][e]] for e in ex], "cat_dim": 0, "stack": True}
    for p, kind in sorted({(p, k) for p, _, k in int4}):
        for proj, stem in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            ex = sorted(int4[(p, proj, kind)])
            merged[f"{p}.{stem}_{kind}"] = {"parts": [[int4[(p, proj, kind)][e]] for e in ex], "cat_dim": 0, "stack": True}
    return direct, merged


def _checkpoint_shards(model_dir: str) -> tuple[list[str], dict[str, str] | None]:
    """Resolves ordered safetensors shard filenames from model.safetensors.index.json or single-shard files."""
    root = os.path.abspath(model_dir)
    index_path = os.path.join(root, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            index = cast(dict[str, Any], json.load(f))
        wm_raw = index.get("weight_map")
        if not isinstance(wm_raw, dict) or not wm_raw:
            raise ValueError(f"qwen3_moe: {index_path} weight_map must be a non-empty object")
        weight_map: dict[str, str] = {}
        for tname, shard in cast(dict[Any, Any], wm_raw).items():
            if not isinstance(tname, str) or not isinstance(shard, str) or not shard:
                raise ValueError(f"qwen3_moe: invalid weight_map entry ({tname!r}: {shard!r}) in {index_path}")
            shard_path = os.path.abspath(os.path.join(root, shard))
            if os.path.commonpath([root, shard_path]) != root:
                raise ValueError(f"qwen3_moe: shard path escapes checkpoint directory: {shard!r}")
            if not os.path.isfile(shard_path):
                raise FileNotFoundError(f"qwen3_moe: shard {shard!r} referenced by {index_path} does not exist")
            weight_map[tname] = shard
        return sorted(set(weight_map.values())), weight_map

    single = os.path.join(root, "model.safetensors")
    if os.path.isfile(single):
        return ["model.safetensors"], None
    shards = sorted(n for n in os.listdir(root) if n.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(f"qwen3_moe: no .safetensors files found in {root}")
    return shards, None


def _read_shard_headers(model_dir: str, shards: list[str], weight_map: dict[str, str] | None) -> dict[str, Any]:
    """Reads safetensors JSON headers across shards without loading any tensor payload bytes."""
    tensors: dict[str, Any] = {}
    tensor_shard: dict[str, str] = {}
    for shard in shards:
        with open(os.path.join(model_dir, shard), "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            header = cast(dict[str, Any], json.loads(f.read(header_len)))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            m = cast(dict[str, Any], meta)
            tensors[name] = {"shape": list(cast(list[int], m["shape"])), "dtype": str(m["dtype"])}
            tensor_shard[name] = shard
    if weight_map is not None:
        for tname, expected in weight_map.items():
            actual = tensor_shard.get(tname)
            if actual is None:
                raise ValueError(f"qwen3_moe: tensor {tname!r} listed in index is missing from {expected!r}")
            if actual != expected:
                raise ValueError(f"qwen3_moe: tensor {tname!r} maps to {expected!r} in index but lives in {actual!r}")
    return tensors


_LoadTarget = tuple[str, int | None, int, int, str | None]


def _build_load_plan(
    model_dir: str,
    cfg: Qwen3MoeConfig,
    model: Qwen3MoeForCausalLM,
    tensors: dict[str, Any],
    params: dict[str, nn.Parameter],
) -> tuple[dict[str, list[_LoadTarget]], dict[str, int]]:
    """Maps checkpoint tensor names to destination parameter slices and counts expected slices."""
    direct, merged = checkpoint_view(tensors)
    repacks = _repack_map(model)
    plan: dict[str, list[_LoadTarget]] = {}
    expected_slices: dict[str, int] = {}
    for fqn in params:
        rk = repacks.get(fqn)
        if fqn in merged:
            spec = cast(dict[str, Any], merged[fqn])
            cat_dim = int(spec["cat_dim"])
            parts = cast(list[list[str]], spec["parts"])
            expected_slices[fqn] = sum(len(row) for row in parts)
            for row_idx, row in enumerate(parts):
                offset = 0
                for ckpt_name in row:
                    plan.setdefault(ckpt_name, []).append((fqn, row_idx, cat_dim, offset, rk))
                    shape = list(cast(list[int], tensors[ckpt_name]["shape"]))
                    if rk == "awq_qweight":
                        shape[-2] = shape[-2] // 8
                        shape[-1] = shape[-1] * 8
                    offset += shape[cat_dim]
        elif fqn in direct:
            expected_slices[fqn] = 1
            plan.setdefault(direct[fqn], []).append((fqn, None, 0, 0, rk))
        elif not (cfg.tie_word_embeddings and fqn == "lm_head.weight"):
            raise ValueError(f"qwen3_moe: checkpoint {model_dir!r} is missing parameter {fqn!r}")
    return plan, expected_slices


def load_checkpoint(model_dir: str, device: str = "cpu") -> Qwen3MoeForCausalLM:
    """Loads a single- or multi-shard Qwen3-MoE checkpoint directly onto device shard by shard.

    Reads only safetensors headers first to allocate packed parameters directly on the target
    device, then streams one tensor at a time from each shard, repacking AWQ or GPTQ v1
    weights per slice so INT4 layers never materialize in BF16 or hold duplicate copies.
    """
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = config_from_dict(cast(dict[str, Any], json.load(f)))
    shards, weight_map = _checkpoint_shards(model_dir)
    tensors = _read_shard_headers(model_dir, shards, weight_map)

    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg, tensors).eval()
    model.to_empty(device=device)
    with torch.no_grad():
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device) / cfg.head_dim))
        model.model.inv_freq.copy_(inv_freq)
        if cfg.tie_word_embeddings and "lm_head.weight" not in tensors and isinstance(model.lm_head, nn.Linear):
            model.lm_head.weight = model.model.embed_tokens.weight

    params: dict[str, nn.Parameter] = dict(cast(Any, model.named_parameters()))
    plan, expected_slices = _build_load_plan(model_dir, cfg, model, tensors, params)
    loaded_slices: dict[str, int] = {fqn: 0 for fqn in expected_slices}
    safe_open_fn: Any = getattr(safetensors, "safe_open")
    with torch.no_grad():
        for shard in shards:
            with safe_open_fn(os.path.join(model_dir, shard), framework="pt", device="cpu") as sf:
                for ckpt_name in cast(list[str], sf.keys()):
                    targets = plan.get(ckpt_name)
                    if not targets:
                        continue
                    src = cast(torch.Tensor, sf.get_tensor(ckpt_name))
                    for fqn, row_idx, cat_dim, offset, rk in targets:
                        tensor = repack_int4(src, rk) if rk is not None else src
                        dst: torch.Tensor = params[fqn]
                        if row_idx is not None:
                            dst = dst[row_idx].narrow(cat_dim, offset, int(tensor.shape[cat_dim]))
                        dst.copy_(tensor, non_blocking=False)
                        del tensor
                        loaded_slices[fqn] += 1
                    del src

    missing = [fqn for fqn, want in expected_slices.items() if loaded_slices[fqn] != want]
    if missing:
        raise ValueError(f"qwen3_moe: incomplete checkpoint load, missing slices for {missing[:5]}")
    return model


def export_graphs(
    model: Qwen3MoeForCausalLM,
    min_prefill_len: int,
    step_tokens: int | None = None,
    page_size: int = paged_kv.DEFAULT_PAGE_SIZE,
) -> tuple[torch.export.ExportedProgram, torch.export.ExportedProgram, torch.export.ExportedProgram | None]:
    """Exports paged-KV prefill, 1-token decode, and optional multi-row verify programs.

    Exports up to model.config.max_position_embeddings with a dynamic physical page count so
    one exported artifact and one AOTInductor package run with any runtime KV pool size.
    """
    import torch.fx.experimental._config as fx_config

    cfg = model.config
    geom = paged_kv_geometry(cfg, page_size=page_size)
    max_pos = geom.max_position_embeddings
    if min_prefill_len < 1 or min_prefill_len > max_pos:
        raise ValueError(f"min_prefill_len ({min_prefill_len}) must be in [1, {max_pos}]")
    if step_tokens is not None and (step_tokens < 1 or step_tokens > max_pos):
        raise ValueError(f"step_tokens ({step_tokens}) must be in [1, {max_pos}]")

    fx_config.backed_size_oblivious = True
    seq = torch.export.Dim("seq", min=min_prefill_len, max=max_pos)
    num_pages = torch.export.Dim("num_pages", min=paged_kv.MIN_POOL_PAGES)
    ex_len = min(max(min_prefill_len, 4), max_pos)
    ex_pages = max(paged_kv.MIN_POOL_PAGES, 4)

    with torch.device("meta"):
        k_pool = torch.empty(
            (geom.num_layers, ex_pages, geom.num_kv_heads, geom.page_size, geom.head_dim),
            dtype=geom.dtype,
        )
        v_pool = torch.empty(
            (geom.num_layers, ex_pages, geom.num_kv_heads, geom.page_size, geom.head_dim),
            dtype=geom.dtype,
        )
        block_table = torch.zeros((1, geom.max_blocks), dtype=torch.int32)

        set_experts_grouped(model, True)
        prefill = torch.export.export(
            model,
            (),
            kwargs={
                "input_ids": torch.zeros(1, ex_len, dtype=torch.long),
                "cache_position": torch.arange(ex_len, dtype=torch.long),
                "k_pool": k_pool,
                "v_pool": v_pool,
                "block_table": block_table,
            },
            dynamic_shapes={
                "input_ids": {1: seq},
                "cache_position": {0: seq},
                "k_pool": {1: num_pages},
                "v_pool": {1: num_pages},
                "block_table": None,
            },
            strict=False,
        )
        set_experts_grouped(model, False)
        decode = torch.export.export(
            model,
            (),
            kwargs={
                "input_ids": torch.zeros(1, 1, dtype=torch.long),
                "cache_position": torch.zeros(1, dtype=torch.long),
                "k_pool": k_pool,
                "v_pool": v_pool,
                "block_table": block_table,
            },
            dynamic_shapes={
                "input_ids": None,
                "cache_position": None,
                "k_pool": {1: num_pages},
                "v_pool": {1: num_pages},
                "block_table": None,
            },
            strict=False,
        )
        verify: torch.export.ExportedProgram | None = None
        if step_tokens is not None and step_tokens > 1:
            verify = torch.export.export(
                model,
                (),
                kwargs={
                    "input_ids": torch.zeros(1, step_tokens, dtype=torch.long),
                    "cache_position": torch.arange(step_tokens, dtype=torch.long),
                    "k_pool": k_pool,
                    "v_pool": v_pool,
                    "block_table": block_table,
                },
                dynamic_shapes={
                    "input_ids": None,
                    "cache_position": None,
                    "k_pool": {1: num_pages},
                    "v_pool": {1: num_pages},
                    "block_table": None,
                },
                strict=False,
            )
    return prefill, decode, verify


class Qwen3MoeDrafterAdapter:
    """Separate-model drafter contract for Qwen3-MoE artifacts with multi-row verify.pt2."""

    def drafter_spec(
        self,
        artifact_dir: str,
        binding: Mapping[str, object],
        manifest: Mapping[str, object] | None = None,
        draft_artifact: str = "",
        has_verify_graph: bool = False,
        has_draft_graph: bool = False,
    ) -> DrafterSpec | None:
        """Validates target verify.pt2 and separate draft_artifact compatibility."""
        del has_draft_graph
        if not draft_artifact:
            raise ValueError(
                "qwen3_moe has no embedded drafter; specify a draft program with artifact in PlanFile.programs"
            )
        step_tokens_raw = binding.get("step_tokens")
        if (
            not isinstance(step_tokens_raw, int)
            or isinstance(step_tokens_raw, bool)
            or step_tokens_raw <= 1
        ):
            raise ValueError(
                f"artifact {artifact_dir!r} does not export multi-row verify "
                f"(step_tokens={step_tokens_raw!r})"
            )
        verify_path = os.path.join(artifact_dir, "verify.pt2")
        if not has_verify_graph and not os.path.isfile(verify_path):
            raise ValueError(f"artifact {artifact_dir!r} is missing verify.pt2")
        draft_max_cache_len = speculation.validate_separate_draft_artifact(
            draft_artifact, manifest, step_tokens_raw
        )
        return DrafterSpec(
            draft_program="",
            verify_program="verify.pt2",
            draft_block=0,
            verify_step_tokens=step_tokens_raw,
            draft_artifact=draft_artifact,
            draft_max_cache_len=draft_max_cache_len,
        )

    def load_draft_runtime(
        self,
        spec: DrafterSpec,
        device: str,
        *,
        cas_dir: str | None = None,
        draft_program: plan_pb2.Program | None = None,
    ) -> DraftRuntime | None:
        """Loads the separate draft-model runtime for spec.draft_artifact."""
        return SeparateModelDrafter(
            spec.draft_artifact,
            device=device,
            cas_dir=cas_dir,
            program=draft_program,
        )

    def draft_tokens(
        self,
        draft_module: ProgramCallable,
        token_id: int,
        position: int,
        depth: int,
        device: str,
    ) -> list[int]:
        """Unused because Qwen3-MoE drafts through SeparateModelDrafter."""
        raise RuntimeError(
            "Qwen3MoeDrafterAdapter uses a separate draft model runtime, not draft.pt2"
        )

    def verify_logits(
        self,
        verify_module: ProgramCallable,
        token_id: int,
        draft_ids: Sequence[int],
        position: int,
        step_tokens: int,
        device: str,
    ) -> torch.Tensor:
        """Runs multi-row verify.pt2 on [token_id, *draft_ids] padded to step_tokens rows."""
        row = [token_id, *draft_ids]
        if len(row) < step_tokens:
            row.extend([row[-1]] * (step_tokens - len(row)))
        return verify_module(
            input_ids=torch.tensor([row], dtype=torch.long, device=device),
            cache_position=torch.arange(
                position, position + step_tokens, dtype=torch.long, device=device
            ),
        )


def drafter_adapter() -> Qwen3MoeDrafterAdapter:
    """Returns the Qwen3-MoE separate-model drafter adapter."""
    return Qwen3MoeDrafterAdapter()


def binding_extras(
    cfg: Qwen3MoeConfig,
    model: Qwen3MoeForCausalLM,
    *,
    step_tokens: int | None = None,
    page_size: int = paged_kv.DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    """Builds model-specific metadata recorded in binding.json."""
    geom = paged_kv_geometry(cfg, page_size=page_size)
    extras: dict[str, Any] = {
        "model_type": cfg.model_type,
        "max_position_embeddings": geom.max_position_embeddings,
        "paged_kv": geom.to_binding(),
    }
    if step_tokens is not None and step_tokens > 1:
        extras["step_tokens"] = step_tokens
    int4_modules = sum(isinstance(m, (Int4Linear, Int4MoeExperts)) for m in model.modules())
    if cfg.quant is not None or int4_modules > 0:
        extras["quantization"] = {
            "quant_method": cfg.quant.quant_method if cfg.quant is not None else "int4",
            "bits": 4,
            "group_size": cfg.quant.group_size if cfg.quant is not None else 128,
            "zero_point": cfg.quant.zero_point if cfg.quant is not None else True,
            "sym": cfg.quant.sym if cfg.quant is not None else False,
            "checkpoint_format": cfg.quant.checkpoint_format if cfg.quant is not None else "",
            "int4_modules": int4_modules,
        }
    return extras

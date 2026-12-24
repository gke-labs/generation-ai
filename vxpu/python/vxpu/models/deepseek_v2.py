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

"""Pure-PyTorch DeepSeek-V2 (MLA + MoE) causal language model compatible with HF safetensors."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_loader import (
    DEFAULT_SCALE_ATTRS,
    HF_DTYPES,
    TensorSource,
    cast_weight,
    load_direct_tensors,
    open_tensor_source,
    set_module_tensor,
    verify_no_meta_tensors,
)
from .layers import Linear, RMSNorm, SwiGLUMLP, dequantize_fp8

__all__ = [
    "DeepSeekV2Attention",
    "DeepSeekV2Cache",
    "DeepSeekV2Config",
    "DeepSeekV2DecoderLayer",
    "DeepSeekV2Experts",
    "DeepSeekV2ForCausalLM",
    "DeepSeekV2MoE",
    "DeepSeekV2Model",
    "DeepSeekV2RotaryEmbedding",
    "load_deepseek_v2_from_hf",
]

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"deepseek_v2"})
_SUPPORTED_ROPE_TYPES: frozenset[str] = frozenset({"default", "yarn"})
_SUPPORTED_TOPK_METHODS: frozenset[str] = frozenset({"greedy", "group_limited_greedy"})
_EXPERT_WEIGHT_RE = re.compile(
    r"^(.+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)
_DEEPSEEK_V2_SCALE_ATTRS: frozenset[str] = DEFAULT_SCALE_ATTRS | frozenset({
    "gate_up_proj_scale_inv",
    "down_proj_scale_inv",
})
_GROUPED_MM = cast(Callable[..., torch.Tensor], getattr(F, "grouped_mm"))


def _yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _coalesce_int(default: int, *values: object) -> int:
    for v in values:
        if v is not None:
            return int(cast(Any, v))
    return default


def _coalesce_float(default: float, *values: object) -> float:
    for v in values:
        if v is not None:
            return float(cast(Any, v))
    return default


def _coalesce_bool(default: bool, *values: object) -> bool:
    for v in values:
        if v is not None:
            return bool(v)
    return default


def _coalesce_str(default: str, *values: object) -> str:
    for v in values:
        if v is not None:
            return str(v)
    return default


@dataclass(frozen=True)
class DeepSeekV2Config:
    """Architecture settings parsed from a Hugging Face DeepSeek-V2 config.json."""

    vocab_size: int = 102400
    hidden_size: int = 2048
    intermediate_size: int = 10944
    moe_intermediate_size: int = 1408
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    n_shared_experts: int | None = 2
    n_routed_experts: int | None = 64
    num_experts_per_tok: int = 6
    moe_layer_freq: int = 1
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 1.0
    scoring_func: str = "softmax"
    topk_method: str = "greedy"
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = False
    q_lora_rank: int | None = None
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    max_position_embeddings: int = 163840
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_type: str = "default"
    rope_scaling_factor: float = 1.0
    rope_original_max_position_embeddings: int = 4096
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_mscale: float = 0.0
    rope_mscale_all_dim: float = 0.0
    rope_truncate: bool = True
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    pad_token_id: int | None = None
    fp8_block_size: tuple[int, int] = (128, 128)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.num_attention_heads < 1:
            raise ValueError(f"num_attention_heads must be >= 1, got {self.num_attention_heads}")
        if self.qk_nope_head_dim < 1 or self.v_head_dim < 1 or self.kv_lora_rank < 1:
            raise ValueError("qk_nope_head_dim, v_head_dim, and kv_lora_rank must be >= 1")
        if self.qk_rope_head_dim < 2 or self.qk_rope_head_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be a positive even integer, got {self.qk_rope_head_dim}")
        if self.q_lora_rank is not None and self.q_lora_rank < 1:
            raise ValueError(f"q_lora_rank must be None or >= 1, got {self.q_lora_rank}")
        if self.moe_layer_freq < 1:
            raise ValueError(f"moe_layer_freq must be >= 1, got {self.moe_layer_freq}")
        if self.rope_type not in _SUPPORTED_ROPE_TYPES:
            raise ValueError(f"DeepSeekV2Model does not support rope_type {self.rope_type!r}")
        if self.scoring_func != "softmax":
            raise ValueError(f"DeepSeekV2Model does not support scoring_func {self.scoring_func!r}")
        if self.topk_method not in _SUPPORTED_TOPK_METHODS:
            raise ValueError(f"DeepSeekV2Model does not support topk_method {self.topk_method!r}")
        if self.n_routed_experts is not None and self.n_routed_experts > 0:
            if not (1 <= self.num_experts_per_tok <= self.n_routed_experts):
                raise ValueError(
                    f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.n_routed_experts}]"
                )
            if self.topk_method == "group_limited_greedy":
                if self.n_group < 1 or self.n_routed_experts % self.n_group != 0:
                    raise ValueError(
                        f"n_routed_experts ({self.n_routed_experts}) must be divisible by n_group ({self.n_group})"
                    )
                if not (1 <= self.topk_group <= self.n_group):
                    raise ValueError(f"topk_group ({self.topk_group}) must be in [1, {self.n_group}]")

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Returns whether decoder layer layer_idx uses DeepSeekMoE instead of a dense MLP."""
        return (
            self.n_routed_experts is not None
            and self.n_routed_experts > 0
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DeepSeekV2Config:
        """Parses a Hugging Face DeepSeek-V2 config dictionary."""
        mt = raw.get("model_type")
        if mt is not None and str(mt) not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"DeepSeekV2Model does not support model_type {mt!r}")
        if raw.get("mlp_bias"):
            raise ValueError("DeepSeekV2Model does not support mlp_bias=True")
        hidden_act = _coalesce_str("silu", raw.get("hidden_act"))
        if hidden_act != "silu":
            raise ValueError(f"DeepSeekV2Model does not support hidden_act {hidden_act!r}")

        rope_params_obj = raw.get("rope_parameters")
        rope_scaling_obj = raw.get("rope_scaling")
        rope: Mapping[str, Any] = (
            cast(Mapping[str, Any], rope_params_obj)
            if isinstance(rope_params_obj, Mapping)
            else cast(Mapping[str, Any], rope_scaling_obj)
            if isinstance(rope_scaling_obj, Mapping)
            else {}
        )
        rope_type = _coalesce_str(cls.rope_type, rope.get("rope_type"), rope.get("type"), raw.get("rope_type"))
        max_pos = _coalesce_int(cls.max_position_embeddings, raw.get("max_position_embeddings"))
        orig_max_pos = _coalesce_int(
            cls.rope_original_max_position_embeddings,
            rope.get("original_max_position_embeddings"),
            raw.get("rope_original_max_position_embeddings"),
        )
        raw_factor = rope.get("factor")
        if raw_factor is None:
            raw_factor = raw.get("rope_scaling_factor")
        if raw_factor is not None:
            rope_scaling_factor = float(raw_factor)
        elif rope_type == "yarn":
            rope_scaling_factor = float(max_pos) / float(orig_max_pos)
        else:
            rope_scaling_factor = cls.rope_scaling_factor

        fp8_block_size = cls.fp8_block_size
        qc_obj = raw.get("quantization_config")
        raw_bs: object = (
            cast(Mapping[str, Any], qc_obj).get("weight_block_size")
            if isinstance(qc_obj, Mapping)
            else None
        )
        if raw_bs is None:
            raw_bs = raw.get("fp8_block_size")
        if isinstance(raw_bs, (list, tuple)):
            seq = cast(list[Any] | tuple[Any, ...], raw_bs)
            if len(seq) == 2:
                fp8_block_size = (int(seq[0]), int(seq[1]))

        num_heads = _coalesce_int(cls.num_attention_heads, raw.get("num_attention_heads"))
        num_kv_heads = _coalesce_int(num_heads, raw.get("num_key_value_heads"))
        if "n_routed_experts" in raw:
            n_routed = int(raw["n_routed_experts"]) if raw["n_routed_experts"] is not None else None
        elif "num_experts" in raw:
            n_routed = int(raw["num_experts"]) if raw["num_experts"] is not None else None
        else:
            n_routed = cls.n_routed_experts
        if "n_shared_experts" in raw:
            n_shared = int(raw["n_shared_experts"]) if raw["n_shared_experts"] is not None else None
        else:
            n_shared = cls.n_shared_experts
        q_lora = int(raw["q_lora_rank"]) if raw.get("q_lora_rank") is not None else None
        dtype_name = _coalesce_str("bfloat16", raw.get("dtype"), raw.get("torch_dtype"))

        return cls(
            vocab_size=_coalesce_int(cls.vocab_size, raw.get("vocab_size")),
            hidden_size=_coalesce_int(cls.hidden_size, raw.get("hidden_size")),
            intermediate_size=_coalesce_int(cls.intermediate_size, raw.get("intermediate_size")),
            moe_intermediate_size=_coalesce_int(cls.moe_intermediate_size, raw.get("moe_intermediate_size")),
            num_hidden_layers=_coalesce_int(cls.num_hidden_layers, raw.get("num_hidden_layers")),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            n_shared_experts=n_shared,
            n_routed_experts=n_routed,
            num_experts_per_tok=_coalesce_int(cls.num_experts_per_tok, raw.get("num_experts_per_tok")),
            moe_layer_freq=_coalesce_int(cls.moe_layer_freq, raw.get("moe_layer_freq")),
            first_k_dense_replace=_coalesce_int(cls.first_k_dense_replace, raw.get("first_k_dense_replace")),
            routed_scaling_factor=_coalesce_float(cls.routed_scaling_factor, raw.get("routed_scaling_factor")),
            scoring_func=_coalesce_str(cls.scoring_func, raw.get("scoring_func")),
            topk_method=_coalesce_str(cls.topk_method, raw.get("topk_method")),
            n_group=_coalesce_int(cls.n_group, raw.get("n_group")),
            topk_group=_coalesce_int(cls.topk_group, raw.get("topk_group")),
            norm_topk_prob=_coalesce_bool(cls.norm_topk_prob, raw.get("norm_topk_prob")),
            q_lora_rank=q_lora,
            kv_lora_rank=_coalesce_int(cls.kv_lora_rank, raw.get("kv_lora_rank")),
            qk_nope_head_dim=_coalesce_int(cls.qk_nope_head_dim, raw.get("qk_nope_head_dim")),
            qk_rope_head_dim=_coalesce_int(cls.qk_rope_head_dim, raw.get("qk_rope_head_dim")),
            v_head_dim=_coalesce_int(cls.v_head_dim, raw.get("v_head_dim")),
            max_position_embeddings=max_pos,
            rms_norm_eps=_coalesce_float(cls.rms_norm_eps, raw.get("rms_norm_eps")),
            rope_theta=_coalesce_float(cls.rope_theta, rope.get("rope_theta"), raw.get("rope_theta")),
            rope_type=rope_type,
            rope_scaling_factor=rope_scaling_factor,
            rope_original_max_position_embeddings=orig_max_pos,
            rope_beta_fast=_coalesce_float(cls.rope_beta_fast, rope.get("beta_fast"), raw.get("rope_beta_fast")),
            rope_beta_slow=_coalesce_float(cls.rope_beta_slow, rope.get("beta_slow"), raw.get("rope_beta_slow")),
            rope_mscale=_coalesce_float(cls.rope_mscale, rope.get("mscale"), raw.get("rope_mscale")),
            rope_mscale_all_dim=_coalesce_float(
                cls.rope_mscale_all_dim, rope.get("mscale_all_dim"), raw.get("rope_mscale_all_dim")
            ),
            rope_truncate=_coalesce_bool(cls.rope_truncate, rope.get("truncate"), raw.get("rope_truncate")),
            attention_bias=_coalesce_bool(cls.attention_bias, raw.get("attention_bias")),
            tie_word_embeddings=_coalesce_bool(cls.tie_word_embeddings, raw.get("tie_word_embeddings")),
            pad_token_id=int(raw["pad_token_id"]) if raw.get("pad_token_id") is not None else None,
            fp8_block_size=fp8_block_size,
            dtype=HF_DTYPES.get(dtype_name, torch.bfloat16),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> DeepSeekV2Config:
        """Loads a DeepSeekV2Config from a config.json file or model directory."""
        cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else os.fspath(path)
        with open(cfg_path, encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


@dataclass
class DeepSeekV2Cache:
    """Static preallocated compressed MLA KV cache supporting in-place updates."""

    max_cache_len: int
    kv_cache: list[torch.Tensor]
    k_pe_cache: list[torch.Tensor]

    @classmethod
    def allocate(
        cls,
        config: DeepSeekV2Config,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> DeepSeekV2Cache:
        """Allocates zeroed static compressed KV latent and RoPE key buffers for all layers."""
        dev = torch.device(device)
        kv_shape = (batch_size, 1, max_cache_len, config.kv_lora_rank)
        pe_shape = (batch_size, 1, max_cache_len, config.qk_rope_head_dim)
        cache = cls(
            max_cache_len=max_cache_len,
            kv_cache=[torch.zeros(kv_shape, dtype=dtype, device=dev) for _ in range(config.num_hidden_layers)],
            k_pe_cache=[torch.zeros(pe_shape, dtype=dtype, device=dev) for _ in range(config.num_hidden_layers)],
        )
        if not torch.compiler.is_compiling():
            mark_static = cast(
                Callable[[torch.Tensor], None] | None,
                getattr(getattr(torch, "_dynamo", None), "mark_static_address", None),
            )
            if mark_static is not None:
                for t in (*cache.kv_cache, *cache.k_pe_cache):
                    mark_static(t)
        return cache

    def reset(self) -> None:
        """Clears all cached KV latents and RoPE keys in-place for a fresh sequence."""
        for t in (*self.kv_cache, *self.k_pe_cache):
            t.zero_()


class DeepSeekV2RotaryEmbedding(nn.Module):
    """Decoupled RoPE frequencies for MLA supporting default and YaRN scaling."""

    inv_freq: torch.Tensor

    def __init__(self, config: DeepSeekV2Config) -> None:
        super().__init__()
        dim = config.qk_rope_head_dim
        base = config.rope_theta
        pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        if config.rope_type == "yarn":
            factor = config.rope_scaling_factor
            orig_max_pos = config.rope_original_max_position_embeddings
            inv_freq_extra = 1.0 / pos_freqs
            inv_freq_inter = 1.0 / (factor * pos_freqs)
            low = (dim * math.log(orig_max_pos / (config.rope_beta_fast * 2.0 * math.pi))) / (2.0 * math.log(base))
            high = (dim * math.log(orig_max_pos / (config.rope_beta_slow * 2.0 * math.pi))) / (2.0 * math.log(base))
            if config.rope_truncate:
                low = float(math.floor(low))
                high = float(math.ceil(high))
            low = max(low, 0.0)
            high = min(high, float(dim - 1))
            if low == high:
                high += 0.001
            ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0.0, 1.0)
            inv_freq_mask = 1.0 - ramp
            inv_freq = inv_freq_inter * (1.0 - inv_freq_mask) + inv_freq_extra * inv_freq_mask
            if config.rope_mscale and config.rope_mscale_all_dim:
                self.attention_scaling = _yarn_get_mscale(factor, config.rope_mscale) / _yarn_get_mscale(
                    factor, config.rope_mscale_all_dim
                )
            else:
                self.attention_scaling = _yarn_get_mscale(factor)
        else:
            inv_freq = 1.0 / pos_freqs
            self.attention_scaling = 1.0
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        return freqs.cos() * self.attention_scaling, freqs.sin() * self.attention_scaling


def _apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xf.unbind(dim=-1)
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2).to(x.dtype)


class DeepSeekV2Attention(nn.Module):
    """Multi-Head Latent Attention (MLA) with compressed KV cache and decoupled RoPE."""

    def __init__(self, config: DeepSeekV2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.scaling = self.qk_head_dim**-0.5
        if config.rope_type == "yarn" and config.rope_mscale_all_dim:
            mscale = _yarn_get_mscale(config.rope_scaling_factor, config.rope_mscale_all_dim)
            self.scaling = self.scaling * mscale * mscale

        bs = config.fp8_block_size
        self.q_proj: Linear | None
        self.q_a_proj: Linear | None
        self.q_a_layernorm: RMSNorm | None
        self.q_b_proj: Linear | None
        if self.q_lora_rank is None:
            self.q_proj = Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False, block_size=bs)
            self.q_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
        else:
            self.q_proj = None
            self.q_a_proj = Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias, block_size=bs)
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=1e-6, zero_centered=False)
            self.q_b_proj = Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False, block_size=bs)

        self.kv_a_proj_with_mqa = Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias, block_size=bs
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=1e-6, zero_centered=False)
        self.kv_b_proj: nn.Module = Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False, block_size=bs
        )
        self.o_proj = Linear(
            self.num_heads * self.v_head_dim, config.hidden_size, bias=config.attention_bias, block_size=bs
        )

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        *,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        if attn_mask is None:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.scaling, enable_gqa=enable_gqa
            )
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=self.scaling, enable_gqa=enable_gqa
        )
        if has_valid is not None:
            out = torch.where(has_valid, out, torch.zeros_like(out))
        return out

    def _forward_absorbed(
        self,
        kv_b_proj: Linear,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe_c: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        # Absorb kv_b_proj into query and output so cached attention operates directly
        # over the compressed KV latent cache without expanding max_cache_len entries.
        w_kv_b = (
            dequantize_fp8(kv_b_proj.weight, kv_b_proj.weight_scale_inv, kv_b_proj.block_size, out_dtype)
            if kv_b_proj.weight_scale_inv is not None
            else kv_b_proj.weight.to(out_dtype)
        )
        w_heads = w_kv_b.view(self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)
        w_uk = w_heads[:, : self.qk_nope_head_dim, :]
        w_uv = w_heads[:, self.qk_nope_head_dim :, :]
        q_abs = torch.matmul(q_nope, w_uk)
        q_full = torch.cat((q_abs, q_pe), dim=-1).to(kv_c.dtype)
        k_full = torch.cat((kv_c, k_pe_c), dim=-1)
        attn_latent = self._sdpa(q_full, k_full, kv_c, attn_mask, has_valid, enable_gqa=self.num_heads > 1)
        return torch.matmul(attn_latent.to(out_dtype), w_uv.transpose(-2, -1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        cache: DeepSeekV2Cache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if self.q_proj is not None:
            q = self.q_proj(hidden_states)
        else:
            assert self.q_a_proj is not None and self.q_a_layernorm is not None and self.q_b_proj is not None
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)

        kv_compressed = self.kv_a_proj_with_mqa(hidden_states)
        kv_latent, k_pe = kv_compressed.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        kv_latent = self.kv_a_layernorm(kv_latent).unsqueeze(1)
        k_pe = k_pe.unsqueeze(1)

        q_pe = _apply_interleaved_rope(q_pe, cos, sin)
        k_pe = _apply_interleaved_rope(k_pe, cos, sin)

        if cache is not None:
            kv_c, k_pe_c = cache.kv_cache[self.layer_idx], cache.k_pe_cache[self.layer_idx]
            kv_c.index_copy_(2, cache_position, kv_latent.to(kv_c.dtype))
            k_pe_c.index_copy_(2, cache_position, k_pe.to(k_pe_c.dtype))
            if isinstance(self.kv_b_proj, Linear):
                out = self._forward_absorbed(
                    self.kv_b_proj, q_nope, q_pe, kv_c, k_pe_c, attn_mask, has_valid, hidden_states.dtype
                )
                return self.o_proj(out.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.v_head_dim))
            kv_src = kv_c.to(hidden_states.dtype)
            k_pe_src = k_pe_c.to(hidden_states.dtype)
            sdpa_dtype = kv_c.dtype
        else:
            kv_src = kv_latent
            k_pe_src = k_pe
            sdpa_dtype = hidden_states.dtype

        kv_len = kv_src.shape[2]
        kv_expanded = (
            self.kv_b_proj(kv_src.squeeze(1))
            .view(bsz, kv_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v = kv_expanded.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)
        k = torch.cat((k_nope, k_pe_src.expand(-1, self.num_heads, -1, -1)), dim=-1)
        q_full = torch.cat((q_nope, q_pe), dim=-1)

        out = self._sdpa(q_full.to(sdpa_dtype), k.to(sdpa_dtype), v.to(sdpa_dtype), attn_mask, has_valid)
        return self.o_proj(
            out.to(hidden_states.dtype).transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.v_head_dim)
        )


def _dequant_expert_weight(
    weight: torch.Tensor, scale: torch.Tensor, block_size: tuple[int, int], split_halves: bool, dtype: torch.dtype
) -> torch.Tensor:
    if split_halves:
        wg, wu = weight.chunk(2, dim=-2)
        sg, su = scale.chunk(2, dim=-2)
        return torch.cat((dequantize_fp8(wg, sg, block_size, dtype), dequantize_fp8(wu, su, block_size, dtype)), dim=-2)
    return dequantize_fp8(weight, scale, block_size, dtype)


class DeepSeekV2Experts(nn.Module):
    """Packed 3D routed MoE experts using bmm for decode and grouped_mm for prefill/training."""

    def __init__(self, config: DeepSeekV2Config) -> None:
        super().__init__()
        assert config.n_routed_experts is not None
        self.num_experts = config.n_routed_experts
        self.intermediate_size = config.moe_intermediate_size
        self.block_size = config.fp8_block_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_size, config.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, config.hidden_size, self.intermediate_size))
        self.gate_up_proj_scale_inv: nn.Parameter | None = None
        self.down_proj_scale_inv: nn.Parameter | None = None
        if self.gate_up_proj.device.type != "meta":
            nn.init.normal_(self.gate_up_proj, mean=0.0, std=0.02)
            nn.init.normal_(self.down_proj, mean=0.0, std=0.02)

    def _split_gu_halves(self, scale: torch.Tensor | None) -> bool:
        if scale is None:
            return False
        bn = self.block_size[0]
        return self.intermediate_size % bn != 0 and scale.shape[-2] == 2 * math.ceil(self.intermediate_size / bn)

    def _forward_decode(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        flat_x = x.repeat_interleave(top_k, dim=0)
        expert_ids = top_k_index.reshape(-1)

        w_gu = self.gate_up_proj[expert_ids]
        if self.gate_up_proj_scale_inv is not None:
            w_gu = _dequant_expert_weight(
                w_gu, self.gate_up_proj_scale_inv[expert_ids], self.block_size, self._split_gu_halves(self.gate_up_proj_scale_inv), x.dtype
            )
        gate, up = torch.bmm(w_gu, flat_x.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
        mid = F.silu(gate) * up

        w_down = self.down_proj[expert_ids]
        if self.down_proj_scale_inv is not None:
            w_down = dequantize_fp8(w_down, self.down_proj_scale_inv[expert_ids], self.block_size, x.dtype)
        out = torch.bmm(w_down, mid.unsqueeze(-1)).squeeze(-1)
        weighted = out * top_k_weights.reshape(-1, 1).to(x.dtype)
        return weighted.view(num_tokens, top_k, hidden_dim).sum(dim=1)

    def _forward_grouped(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        expert_ids_g, perm = torch.sort(top_k_index.reshape(-1))
        x_g = x.index_select(0, perm // top_k)
        counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, expert_ids_g, torch.ones_like(expert_ids_g))
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

        w_gu = (
            _dequant_expert_weight(
                self.gate_up_proj, self.gate_up_proj_scale_inv, self.block_size, self._split_gu_halves(self.gate_up_proj_scale_inv), x.dtype
            )
            if self.gate_up_proj_scale_inv is not None
            else self.gate_up_proj
        )
        gate, up = _GROUPED_MM(x_g, w_gu.transpose(1, 2), offs=offsets).chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()

        w_down = (
            dequantize_fp8(self.down_proj, self.down_proj_scale_inv, self.block_size, x.dtype)
            if self.down_proj_scale_inv is not None
            else self.down_proj
        )
        out_g = _GROUPED_MM(mid, w_down.transpose(1, 2), offs=offsets)
        inv_perm = torch.argsort(perm)
        out = out_g.index_select(0, inv_perm) * top_k_weights.reshape(-1, 1).to(x.dtype)
        return out.view(num_tokens, top_k, hidden_dim).sum(dim=1)

    def _eval_expert(self, inp: torch.Tensor, expert_idx: int, split_gu: bool) -> torch.Tensor:
        w_gu = (
            _dequant_expert_weight(
                self.gate_up_proj[expert_idx],
                self.gate_up_proj_scale_inv[expert_idx],
                self.block_size,
                split_gu,
                inp.dtype,
            )
            if self.gate_up_proj_scale_inv is not None
            else self.gate_up_proj[expert_idx]
        )
        gate, up = F.linear(inp, w_gu).chunk(2, dim=-1)
        w_down = (
            dequantize_fp8(self.down_proj[expert_idx], self.down_proj_scale_inv[expert_idx], self.block_size, inp.dtype)
            if self.down_proj_scale_inv is not None
            else self.down_proj[expert_idx]
        )
        return F.linear(F.silu(gate) * up, w_down)

    def _forward_per_expert(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        split_gu = self._split_gu_halves(self.gate_up_proj_scale_inv)
        out = torch.zeros_like(x)
        if torch.compiler.is_compiling():
            for e in range(self.num_experts):
                token_w = (top_k_weights * (top_k_index == e).to(top_k_weights.dtype)).sum(dim=-1, keepdim=True)
                out = out + self._eval_expert(x, e, split_gu) * token_w.to(x.dtype)
            return out
        for e in range(self.num_experts):
            tok_idx, slot_idx = torch.where(top_k_index == e)
            if tok_idx.numel() == 0:
                continue
            expert_out = self._eval_expert(x.index_select(0, tok_idx), e, split_gu)
            out = out.index_add(0, tok_idx, expert_out * top_k_weights[tok_idx, slot_idx].unsqueeze(-1).to(x.dtype))
        return out

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        use_grouped_train = (
            x.dtype in (torch.bfloat16, torch.float16)
            and torch.is_grad_enabled()
            and (self.gate_up_proj.requires_grad or self.down_proj.requires_grad)
        )
        if not use_grouped_train and x.shape[0] * top_k_index.shape[-1] <= self.num_experts:
            return self._forward_decode(x, top_k_index, top_k_weights)
        if x.dtype in (torch.bfloat16, torch.float16):
            return self._forward_grouped(x, top_k_index, top_k_weights)
        return self._forward_per_expert(x, top_k_index, top_k_weights)


class DeepSeekV2MoE(nn.Module):
    """DeepSeekMoE block with fine-grained routed experts and optional shared experts."""

    def __init__(self, config: DeepSeekV2Config) -> None:
        super().__init__()
        assert config.n_routed_experts is not None
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

        self.gate: nn.Module = Linear(config.hidden_size, self.num_experts, bias=False, block_size=config.fp8_block_size)
        self.experts = DeepSeekV2Experts(config)
        self.shared_experts: SwiGLUMLP | None = (
            SwiGLUMLP(config.hidden_size, config.moe_intermediate_size * config.n_shared_experts, config.fp8_block_size)
            if config.n_shared_experts is not None and config.n_shared_experts > 0
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        if isinstance(self.gate, Linear) and self.gate.weight_scale_inv is None:
            router_logits = F.linear(flat.float(), self.gate.weight.float())
        else:
            router_logits = self.gate(flat).float()
        scores = F.softmax(router_logits, dim=-1)

        if self.topk_method == "group_limited_greedy":
            group_scores = scores.view(-1, self.n_group, self.num_experts // self.n_group).max(dim=-1).values
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False).indices
            group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(-1, self.n_group, self.num_experts // self.n_group)
                .reshape(-1, self.num_experts)
            )
            weights, indices = torch.topk(scores.masked_fill(~score_mask.bool(), 0.0), k=self.top_k, dim=-1, sorted=False)
        else:
            weights, indices = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        if self.top_k > 1 and self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            weights = weights * self.routed_scaling_factor

        routed = self.experts(flat, indices, weights)
        if self.shared_experts is not None:
            routed = routed + self.shared_experts(flat)
        return routed.reshape(bsz, seq_len, hidden_dim)


class DeepSeekV2DecoderLayer(nn.Module):
    """Single DeepSeek-V2 pre-norm decoder layer with MLA attention and dense or MoE MLP."""

    def __init__(self, config: DeepSeekV2Config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = DeepSeekV2Attention(config, layer_idx)
        self.mlp: nn.Module = (
            DeepSeekV2MoE(config)
            if config.is_moe_layer(layer_idx)
            else SwiGLUMLP(config.hidden_size, config.intermediate_size, config.fp8_block_size)
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        cache: DeepSeekV2Cache | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attn_mask, has_valid, cache_position, cache
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DeepSeekV2Model(nn.Module):
    """DeepSeek-V2 transformer backbone returning final normalized hidden states."""

    def __init__(self, config: DeepSeekV2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([DeepSeekV2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.rotary_emb = DeepSeekV2RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: DeepSeekV2Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.long) if cache_position is None else cache_position.long()
        hidden_states = self.embed_tokens(input_ids)
        kv_len = cache.max_cache_len if cache is not None else seq_len

        attn_mask: torch.Tensor | None = (
            (torch.arange(kv_len, device=device)[None, :] <= pos[:, None])[None, None, :, :]
            if (cache is not None or attention_mask is not None)
            else None
        )
        has_valid: torch.Tensor | None = None
        if attention_mask is not None:
            assert attn_mask is not None
            mask_len = attention_mask.shape[1]
            full_mask = (
                F.pad(attention_mask.bool(), (0, kv_len - mask_len), value=False)
                if mask_len < kv_len
                else attention_mask[:, :kv_len].bool()
            )
            raw_mask = attn_mask & full_mask[:, None, None, :]
            has_valid = raw_mask.any(dim=-1, keepdim=True)
            attn_mask = raw_mask | ~has_valid
            cur_pos = (full_mask.long().cumsum(dim=-1) - 1).clamp(min=0)[:, pos]
        else:
            cur_pos = pos.unsqueeze(0)

        cos, sin = self.rotary_emb(cur_pos)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, attn_mask, has_valid, pos, cache)
        return self.norm(hidden_states)


class DeepSeekV2ForCausalLM(nn.Module):
    """DeepSeek-V2 causal language model with LM head."""

    def __init__(self, config: DeepSeekV2Config) -> None:
        super().__init__()
        self.config = config
        self.model = DeepSeekV2Model(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, block_size=config.fp8_block_size)
        if config.tie_word_embeddings:
            self.lm_head.weight = cast(nn.Parameter, self.model.embed_tokens.weight)

    def allocate_cache(
        self,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> DeepSeekV2Cache:
        """Allocates a static DeepSeekV2Cache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return DeepSeekV2Cache.allocate(self.config, batch_size, max_cache_len, device=dev, dtype=dt)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: DeepSeekV2Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(
            self.model(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask)
        )


def _normalize_hf_key(key: str) -> str:
    if key.startswith(("layers.", "embed_tokens.", "norm.")):
        key = "model." + key
    if key.endswith(".scale"):
        key = key[: -len(".scale")] + ".weight_scale_inv"
    return key


def _partition_checkpoint_keys(
    keys: Iterable[str],
) -> tuple[dict[tuple[str, str, str], dict[int, str]], list[str]]:
    expert_groups: dict[tuple[str, str, str], dict[int, str]] = {}
    direct_keys: list[str] = []
    for key in keys:
        if (m := _EXPERT_WEIGHT_RE.match(key)) is not None:
            expert_groups.setdefault((m.group(1), m.group(3), m.group(4)), {})[int(m.group(2))] = key
        else:
            direct_keys.append(key)
    return expert_groups, direct_keys


def _pack_expert_bank(
    source: TensorSource,
    prefix: str,
    kind: str,
    num_experts: int,
    primary_proj: str,
    primary_map: dict[int, str],
    secondary_proj: str | None,
    secondary_map: dict[int, str] | None,
    device: torch.device,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    expected = set(range(num_experts))
    for proj, idx_map in ((primary_proj, primary_map), (secondary_proj, secondary_map)):
        if idx_map is not None and set(idx_map.keys()) != expected:
            missing = sorted(expected - set(idx_map.keys()))[:5]
            extra = sorted(set(idx_map.keys()) - expected)[:5]
            raise ValueError(
                f"Incomplete expert {proj}.{kind} for {prefix!r}: missing={missing}, unexpected={extra}"
            )

    first_a = cast_weight(source.pop_tensor(primary_map[0]), device, dtype)
    rows_a, cols = first_a.shape
    if secondary_map is None:
        packed = torch.empty((num_experts, rows_a, cols), dtype=first_a.dtype, device=device)
        packed[0].copy_(first_a)
        del first_a
        for i in range(1, num_experts):
            raw = source.pop_tensor(primary_map[i])
            packed[i].copy_(cast_weight(raw, device, dtype))
            del raw
        return packed

    first_b = cast_weight(source.pop_tensor(secondary_map[0]), device, dtype)
    packed = torch.empty((num_experts, rows_a + first_b.shape[0], cols), dtype=first_a.dtype, device=device)
    packed[0, :rows_a].copy_(first_a)
    packed[0, rows_a:].copy_(first_b)
    del first_a, first_b
    for i in range(1, num_experts):
        raw_a = source.pop_tensor(primary_map[i])
        packed[i, :rows_a].copy_(cast_weight(raw_a, device, dtype))
        del raw_a
        raw_b = source.pop_tensor(secondary_map[i])
        packed[i, rows_a:].copy_(cast_weight(raw_b, device, dtype))
        del raw_b
    return packed


def _load_expert_groups(
    model: nn.Module,
    source: TensorSource,
    expert_groups: dict[tuple[str, str, str], dict[int, str]],
    num_experts: int,
    device: torch.device,
    dtype: torch.dtype | None,
) -> None:
    for prefix in sorted({p for p, _, _ in expert_groups}):
        for kind in ("weight", "weight_scale_inv"):
            suffix = "" if kind == "weight" else "_scale_inv"
            target_dtype = None if kind == "weight_scale_inv" else dtype
            gate_map = expert_groups.get((prefix, "gate_proj", kind))
            up_map = expert_groups.get((prefix, "up_proj", kind))
            if (gate_map is None) != (up_map is None):
                present = "gate_proj" if gate_map is not None else "up_proj"
                missing = "up_proj" if gate_map is not None else "gate_proj"
                raise ValueError(f"Asymmetric expert {kind} for {prefix!r}: found {present} without {missing}")
            if gate_map is not None and up_map is not None:
                set_module_tensor(
                    model,
                    f"{prefix}.gate_up_proj{suffix}",
                    _pack_expert_bank(
                        source, prefix, kind, num_experts, "gate_proj", gate_map, "up_proj", up_map, device, target_dtype
                    ),
                    optional_scale_attrs=_DEEPSEEK_V2_SCALE_ATTRS,
                )
            if (down_map := expert_groups.get((prefix, "down_proj", kind))) is not None:
                set_module_tensor(
                    model,
                    f"{prefix}.down_proj{suffix}",
                    _pack_expert_bank(
                        source, prefix, kind, num_experts, "down_proj", down_map, None, None, device, target_dtype
                    ),
                    optional_scale_attrs=_DEEPSEEK_V2_SCALE_ATTRS,
                )


def load_deepseek_v2_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: DeepSeekV2Config | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> DeepSeekV2ForCausalLM:
    """Loads a DeepSeekV2ForCausalLM from HF safetensors shards or an in-memory tensor mapping."""
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = DeepSeekV2Config.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = DeepSeekV2ForCausalLM(config)
    model.model.rotary_emb = DeepSeekV2RotaryEmbedding(config).to(dev)

    source = open_tensor_source(path_or_tensors, _normalize_hf_key)
    del path_or_tensors
    try:
        expert_groups, direct_keys = _partition_checkpoint_keys(source.keys())
        if expert_groups:
            if config.n_routed_experts is None or config.n_routed_experts < 1:
                raise ValueError("Checkpoint contains routed expert weights, but n_routed_experts is not set")
            _load_expert_groups(model, source, expert_groups, config.n_routed_experts, dev, dtype)
        loaded = load_direct_tensors(
            model, source, direct_keys, dev, dtype, optional_scale_attrs=_DEEPSEEK_V2_SCALE_ATTRS
        )
        if config.tie_word_embeddings and "lm_head.weight" not in loaded:
            model.lm_head.weight = cast(nn.Parameter, model.model.embed_tokens.weight)
        leftover = source.keys()
        if leftover:
            preview = ", ".join(sorted(leftover)[:5])
            raise ValueError(f"Unconsumed unexpected checkpoint keys: {preview}")
    finally:
        source.close()

    verify_no_meta_tensors(model)
    return model

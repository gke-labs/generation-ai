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

"""Pure-PyTorch Qwen3 and Qwen3-MoE causal LM compatible with HF safetensors.

Expresses both dense Qwen3 (GQA with per-head QK-RMSNorm before RoPE and
SwiGLU MLP) and sparse Qwen3-MoE (top-k softmax router with packed 3D
``[E, N, K]`` routed experts and optional block-scaled FP8 weights) in standard
ATen ops. Compiles with ``torch.compile(..., fullgraph=True)`` on prefill,
static-cache decode, and training across CPU, CUDA, and torch_vxpu.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import json
import os
import re
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_loader import (
    EXPERT_SCALE_ATTRS,
    HF_DTYPES,
    load_direct_tensors,
    load_expert_groups,
    open_tensor_source,
    verify_no_meta_tensors,
)
from .layers import (
    Linear,
    RMSNorm,
    RotaryEmbedding,
    RoutedExperts,
    SwiGLUMLP,
    apply_rotary_pos_emb,
)

__all__ = [
    "Qwen3Attention",
    "Qwen3Cache",
    "Qwen3Config",
    "Qwen3DecoderLayer",
    "Qwen3Experts",
    "Qwen3ForCausalLM",
    "Qwen3Model",
    "Qwen3SparseMoE",
    "load_qwen3_from_hf",
]

Qwen3Experts = RoutedExperts

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"qwen3", "qwen3_moe"})
_EXPERT_WEIGHT_RE = re.compile(
    r"^(.+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


def _validate_rope_config(raw: Mapping[str, Any], default_theta: float) -> float:
    """Validates RoPE settings and returns the configured rope_theta."""
    rope_obj = raw.get("rope_parameters")
    rope: Mapping[str, Any] = cast(Mapping[str, Any], rope_obj) if isinstance(rope_obj, Mapping) else {}
    rope_type = rope.get("rope_type")
    if rope_type is None:
        rope_type = rope.get("type")
    if rope_type is not None and str(rope_type) != "default":
        raise ValueError(f"Qwen3Model does not support rope_type {rope_type!r}")
    rope_scaling_obj = raw.get("rope_scaling")
    if isinstance(rope_scaling_obj, Mapping):
        rope_scaling = cast(Mapping[str, Any], rope_scaling_obj)
        if rope_scaling:
            scaling_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
            if scaling_type != "default":
                raise ValueError(f"Qwen3Model does not support rope_scaling {scaling_type!r}")
    partial_rotary = rope.get("partial_rotary_factor")
    if partial_rotary is None:
        partial_rotary = raw.get("partial_rotary_factor")
    if partial_rotary is not None and float(partial_rotary) != 1.0:
        raise ValueError(f"Qwen3Model does not support partial_rotary_factor {partial_rotary!r}")
    rope_theta_raw = rope.get("rope_theta")
    if rope_theta_raw is None:
        rope_theta_raw = raw.get("rope_theta")
    return default_theta if rope_theta_raw is None else float(rope_theta_raw)


@dataclass(frozen=True)
class Qwen3Config:
    """Architecture settings parsed from a Hugging Face Qwen3 or Qwen3-MoE config.json."""

    model_type: str = "qwen3"
    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 22016
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    pad_token_id: int | None = None
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    norm_topk_prob: bool = False
    fp8_block_size: tuple[int, int] = (128, 128)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.model_type not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"Qwen3Model does not support model_type {self.model_type!r}")
        if self.num_experts < 0:
            raise ValueError(f"num_experts must be >= 0, got {self.num_experts}")
        if self.num_experts > 0 and self.model_type == "qwen3":
            object.__setattr__(self, "model_type", "qwen3_moe")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) and num_key_value_heads "
                f"({self.num_key_value_heads}) must be positive"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads})"
                )
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if self.decoder_sparse_step < 1:
            raise ValueError(f"decoder_sparse_step must be >= 1, got {self.decoder_sparse_step}")
        if self.num_experts > 0:
            if self.num_experts_per_tok <= 0 or self.num_experts_per_tok > self.num_experts:
                raise ValueError(
                    f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}]"
                )
            if self.moe_intermediate_size <= 0:
                raise ValueError(
                    f"moe_intermediate_size must be positive for MoE configs, got {self.moe_intermediate_size}"
                )

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Returns whether decoder layer ``layer_idx`` uses sparse MoE rather than a dense MLP."""
        return (
            self.num_experts > 0
            and layer_idx not in self.mlp_only_layers
            and (layer_idx + 1) % self.decoder_sparse_step == 0
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Qwen3Config:
        """Parses a Hugging Face Qwen3 or Qwen3-MoE config dictionary."""
        mt_raw = raw.get("model_type")
        model_type = str(mt_raw) if mt_raw is not None else cls.model_type
        if model_type not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"Qwen3Model does not support model_type {model_type!r}")
        if (hidden_act := raw.get("hidden_act")) is not None and str(hidden_act) != "silu":
            raise ValueError(f"Qwen3Model does not support hidden_act {hidden_act!r}")
        if raw.get("use_sliding_window") and raw.get("sliding_window") is not None:
            raise ValueError("Qwen3Model does not support sliding-window attention")
        if (raw_layer_types := raw.get("layer_types")) is not None:
            for layer_type in cast(list[Any] | tuple[Any, ...], raw_layer_types):
                if str(layer_type) != "full_attention":
                    raise ValueError(f"Qwen3Model does not support layer_type {layer_type!r}")
        rope_theta = _validate_rope_config(raw, cls.rope_theta)

        num_heads = cls.num_attention_heads if raw.get("num_attention_heads") is None else int(raw["num_attention_heads"])
        raw_experts = raw.get("num_experts") if raw.get("num_experts") is not None else raw.get("num_local_experts")
        num_experts = int(raw_experts) if raw_experts is not None else (128 if model_type == "qwen3_moe" else 0)

        fp8_block_size = cls.fp8_block_size
        qc_obj = raw.get("quantization_config")
        wbs = cast(Mapping[str, Any], qc_obj).get("weight_block_size") if isinstance(qc_obj, Mapping) else None
        if wbs is None:
            wbs = raw.get("fp8_block_size")
        if isinstance(wbs, (list, tuple)) and len(seq := cast(list[Any] | tuple[Any, ...], wbs)) == 2:
            fp8_block_size = (int(seq[0]), int(seq[1]))

        raw_mlp_only = raw.get("mlp_only_layers")
        mlp_only_layers = (
            tuple(int(i) for i in cast(list[Any] | tuple[Any, ...], raw_mlp_only)) if raw_mlp_only else ()
        )
        dtype_name = str(raw.get("dtype") or raw.get("torch_dtype") or "bfloat16")
        return cls(
            model_type=model_type,
            vocab_size=cls.vocab_size if raw.get("vocab_size") is None else int(raw["vocab_size"]),
            hidden_size=cls.hidden_size if raw.get("hidden_size") is None else int(raw["hidden_size"]),
            intermediate_size=cls.intermediate_size if raw.get("intermediate_size") is None else int(raw["intermediate_size"]),
            num_hidden_layers=cls.num_hidden_layers if raw.get("num_hidden_layers") is None else int(raw["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads if raw.get("num_key_value_heads") is None else int(raw["num_key_value_heads"]),
            head_dim=0 if raw.get("head_dim") is None else int(raw["head_dim"]),
            rms_norm_eps=cls.rms_norm_eps if raw.get("rms_norm_eps") is None else float(raw["rms_norm_eps"]),
            rope_theta=rope_theta,
            attention_bias=cls.attention_bias if raw.get("attention_bias") is None else bool(raw["attention_bias"]),
            tie_word_embeddings=cls.tie_word_embeddings if raw.get("tie_word_embeddings") is None else bool(raw["tie_word_embeddings"]),
            pad_token_id=int(raw["pad_token_id"]) if raw.get("pad_token_id") is not None else None,
            num_experts=num_experts,
            num_experts_per_tok=(8 if num_experts > 0 else 0) if raw.get("num_experts_per_tok") is None else int(raw["num_experts_per_tok"]),
            moe_intermediate_size=(768 if num_experts > 0 else 0) if raw.get("moe_intermediate_size") is None else int(raw["moe_intermediate_size"]),
            decoder_sparse_step=cls.decoder_sparse_step if raw.get("decoder_sparse_step") is None else int(raw["decoder_sparse_step"]),
            mlp_only_layers=mlp_only_layers,
            norm_topk_prob=cls.norm_topk_prob if raw.get("norm_topk_prob") is None else bool(raw["norm_topk_prob"]),
            fp8_block_size=fp8_block_size,
            dtype=HF_DTYPES.get(dtype_name, torch.bfloat16),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> Qwen3Config:
        """Loads a Qwen3Config from a config.json file or model directory."""
        cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else os.fspath(path)
        with open(cfg_path, encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


@dataclass
class Qwen3Cache:
    """Static preallocated KV cache supporting CUDA-graph-friendly in-place updates."""

    max_cache_len: int
    k_cache: list[torch.Tensor]
    v_cache: list[torch.Tensor]

    @classmethod
    def allocate(
        cls,
        config: Qwen3Config,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Qwen3Cache:
        """Allocates zeroed static KV cache buffers for all layers."""
        dev = torch.device(device)
        shape = (batch_size, config.num_key_value_heads, max_cache_len, config.head_dim)
        cache = cls(
            max_cache_len=max_cache_len,
            k_cache=[torch.zeros(shape, dtype=dtype, device=dev) for _ in range(config.num_hidden_layers)],
            v_cache=[torch.zeros(shape, dtype=dtype, device=dev) for _ in range(config.num_hidden_layers)],
        )
        if not torch.compiler.is_compiling():
            mark_static = cast(
                Callable[[torch.Tensor], None] | None,
                getattr(getattr(torch, "_dynamo", None), "mark_static_address", None),
            )
            if mark_static is not None:
                for t in (*cache.k_cache, *cache.v_cache):
                    mark_static(t)
        return cache

    def reset(self) -> None:
        """Clears all cached keys and values in-place for a fresh sequence."""
        for t in (*self.k_cache, *self.v_cache):
            t.zero_()


class Qwen3Attention(nn.Module):
    """Grouped-query self-attention with per-head QK-RMSNorm before RoPE and static KV cache."""

    def __init__(self, config: Qwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.use_gqa = self.num_heads != self.num_kv_heads
        self.head_dim, self.scaling = config.head_dim, config.head_dim**-0.5

        bs = config.fp8_block_size
        self.q_proj = Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias, block_size=bs)
        self.k_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, block_size=bs)
        self.v_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, block_size=bs)
        self.o_proj = Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias, block_size=bs)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=False)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        cache: Qwen3Cache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim))
        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            kc, vc = cache.k_cache[self.layer_idx], cache.v_cache[self.layer_idx]
            kc.index_copy_(2, cache_position, k.to(kc.dtype))
            vc.index_copy_(2, cache_position, v.to(vc.dtype))
            k, v, q = kc, vc, q.to(kc.dtype)

        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=self.use_gqa)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, scale=self.scaling, enable_gqa=self.use_gqa
            )
            if has_valid is not None:
                out = torch.where(has_valid, out, torch.zeros_like(out))
        return self.o_proj(
            out.to(hidden_states.dtype).transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        )


class Qwen3SparseMoE(nn.Module):
    """Top-k softmax routed MoE block for Qwen3-MoE."""

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.gate = Linear(config.hidden_size, config.num_experts, bias=False, block_size=config.fp8_block_size)
        self.experts = RoutedExperts(
            config.num_experts, config.hidden_size, config.moe_intermediate_size, config.fp8_block_size
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        router_logits = self.gate(flat)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        routed = self.experts(flat, top_k_index, top_k_weights.to(router_logits.dtype))
        return routed.reshape(bsz, seq_len, hidden_dim)


class Qwen3DecoderLayer(nn.Module):
    """Single Qwen3 or Qwen3-MoE pre-norm decoder layer."""

    def __init__(self, config: Qwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp: nn.Module = (
            Qwen3SparseMoE(config)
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
        cache: Qwen3Cache | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attn_mask, has_valid, cache_position, cache
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Qwen3Model(nn.Module):
    """Qwen3 and Qwen3-MoE transformer backbone returning final normalized hidden states."""

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Qwen3Cache | None = None,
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

        cos, sin = self.rotary_emb(cur_pos, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, attn_mask, has_valid, pos, cache)
        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 and Qwen3-MoE causal language model with LM head."""

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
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
    ) -> Qwen3Cache:
        """Allocates a static Qwen3Cache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return Qwen3Cache.allocate(self.config, batch_size, max_cache_len, device=dev, dtype=dt)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Qwen3Cache | None = None,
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


def load_qwen3_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: Qwen3Config | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> Qwen3ForCausalLM:
    """Loads a Qwen3ForCausalLM from HF safetensors shards or an in-memory tensor mapping."""
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = Qwen3Config.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    model.model.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta).to(dev)

    source = open_tensor_source(path_or_tensors, _normalize_hf_key)
    del path_or_tensors
    try:
        expert_groups, direct_keys = _partition_checkpoint_keys(source.keys())
        if expert_groups:
            if config.num_experts < 1:
                raise ValueError("Checkpoint contains routed expert weights, but num_experts is 0")
            load_expert_groups(
                model, source, expert_groups, config.num_experts, dev, dtype, optional_scale_attrs=EXPERT_SCALE_ATTRS
            )
        loaded = load_direct_tensors(
            model, source, direct_keys, dev, dtype, optional_scale_attrs=EXPERT_SCALE_ATTRS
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

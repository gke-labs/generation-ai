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

"""Compact pure-PyTorch Muse Glimmer text backbone compatible with HF safetensors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_loader import HF_DTYPES, load_direct_tensors, open_tensor_source, verify_no_meta_tensors
from .layers import Linear, RMSNorm, RotaryEmbedding, SwiGLUMLP, apply_rotary_pos_emb

__all__ = [
    "MuseGlimmerAttention",
    "MuseGlimmerCache",
    "MuseGlimmerConfig",
    "MuseGlimmerDecoderLayer",
    "MuseGlimmerForCausalLM",
    "MuseGlimmerModel",
    "load_muse_glimmer_from_hf",
]

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"muse_glimmer", "muse_glimmer_text"})
_SUPPORTED_LAYER_TYPES: frozenset[str] = frozenset({"sliding_attention", "full_attention"})
_SKIP_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "vision_tower.",
    "model.vision_adapter.",
    "vision_adapter.",
    "model.vision_projection.",
    "vision_projection.",
    "model.perception_emb_norm.",
    "perception_emb_norm.",
)


def _rms_norm_no_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _first_non_null(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


@dataclass(frozen=True)
class MuseGlimmerConfig:
    """Architecture settings parsed from a Hugging Face Muse Glimmer config.json."""

    vocab_size: int = 202048
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float | None = 20.0
    rope_theta: float = 500000.0
    sliding_window: int | None = 2048
    layer_types: tuple[str, ...] = ()
    layer_rope_theta: tuple[float, ...] = ()
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    pad_token_id: int | None = None
    fp8_block_size: tuple[int, int] = (128, 128)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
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
        if not self.layer_types:
            default_types = tuple(
                "full_attention" if (self.num_hidden_layers - 1 - i) % 4 == 0 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            )
            object.__setattr__(self, "layer_types", default_types)
        else:
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(self.layer_types)}) must equal "
                    f"num_hidden_layers ({self.num_hidden_layers})"
                )
            for layer_type in self.layer_types:
                if layer_type not in _SUPPORTED_LAYER_TYPES:
                    raise ValueError(f"MuseGlimmerModel does not support layer_type {layer_type!r}")
        if not self.layer_rope_theta:
            default_thetas = tuple(
                0.0 if layer_type == "full_attention" else self.rope_theta
                for layer_type in self.layer_types
            )
            object.__setattr__(self, "layer_rope_theta", default_thetas)
        elif len(self.layer_rope_theta) != self.num_hidden_layers:
            raise ValueError(
                f"layer_rope_theta length ({len(self.layer_rope_theta)}) must equal "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive when set, got {self.sliding_window}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MuseGlimmerConfig:
        """Parses a Hugging Face Muse Glimmer config dictionary with optional nested text_config."""
        text_obj = raw.get("text_config")
        text: Mapping[str, Any] = cast(Mapping[str, Any], text_obj) if isinstance(text_obj, Mapping) else raw
        for src in (raw, text):
            mt = src.get("model_type")
            if mt is not None and str(mt) not in _SUPPORTED_MODEL_TYPES:
                raise ValueError(f"MuseGlimmerModel does not support model_type {mt!r}")

        act = _first_non_null(text.get("hidden_activation"), text.get("hidden_act"))
        if act is not None and str(act) != "silu":
            raise ValueError(f"MuseGlimmerModel does not support hidden_activation {act!r}")

        rope_obj = text.get("rope_parameters")
        rope: Mapping[str, Any] = cast(Mapping[str, Any], rope_obj) if isinstance(rope_obj, Mapping) else {}
        rope_type = rope.get("rope_type") or rope.get("type")
        if rope_type is not None and str(rope_type) != "default":
            raise ValueError(f"MuseGlimmerModel does not support rope_type {rope_type!r}")
        rope_scaling_obj = text.get("rope_scaling")
        if isinstance(rope_scaling_obj, Mapping):
            rope_scaling = cast(Mapping[str, Any], rope_scaling_obj)
            if rope_scaling:
                scaling_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
                if scaling_type != "default":
                    raise ValueError(f"MuseGlimmerModel does not support rope_scaling {scaling_type!r}")

        fp8_block_size = cls.fp8_block_size
        qc_obj = text.get("quantization_config") or raw.get("quantization_config")
        if isinstance(qc_obj, Mapping):
            wbs = cast(Mapping[str, Any], qc_obj).get("weight_block_size")
            if isinstance(wbs, (list, tuple)):
                seq = cast(list[Any] | tuple[Any, ...], wbs)
                if len(seq) == 2:
                    fp8_block_size = (int(seq[0]), int(seq[1]))
        elif isinstance((raw_bs := text.get("fp8_block_size")), (list, tuple)):
            seq = cast(list[Any] | tuple[Any, ...], raw_bs)
            if len(seq) == 2:
                fp8_block_size = (int(seq[0]), int(seq[1]))

        num_heads = int(_first_non_null(text.get("num_attention_heads"), cls.num_attention_heads))
        raw_layer_types = text.get("layer_types")
        layer_types = (
            tuple(str(t) for t in cast(list[Any] | tuple[Any, ...], raw_layer_types))
            if raw_layer_types is not None
            else ()
        )
        raw_layer_thetas = text.get("layer_rope_theta")
        layer_rope_theta = (
            tuple(float(t) for t in cast(list[Any] | tuple[Any, ...], raw_layer_thetas))
            if raw_layer_thetas is not None
            else ()
        )

        raw_softcap = text.get("final_logit_softcapping", cls.final_logit_softcapping)
        softcap = float(raw_softcap) if raw_softcap is not None else None
        raw_sw = text.get("sliding_window", cls.sliding_window)
        sliding_window = int(raw_sw) if raw_sw is not None else None
        raw_pad = _first_non_null(text.get("pad_token_id"), raw.get("pad_token_id"))
        pad_token_id = int(raw_pad) if raw_pad is not None else None
        dtype_name = str(
            text.get("dtype") or text.get("torch_dtype") or raw.get("dtype") or raw.get("torch_dtype") or "bfloat16"
        )

        return cls(
            vocab_size=int(_first_non_null(text.get("vocab_size"), cls.vocab_size)),
            hidden_size=int(_first_non_null(text.get("hidden_size"), cls.hidden_size)),
            intermediate_size=int(_first_non_null(text.get("intermediate_size"), cls.intermediate_size)),
            num_hidden_layers=int(_first_non_null(text.get("num_hidden_layers"), cls.num_hidden_layers)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(_first_non_null(text.get("num_key_value_heads"), cls.num_key_value_heads)),
            head_dim=int(_first_non_null(text.get("head_dim"), cls.head_dim)),
            rms_norm_eps=float(_first_non_null(text.get("rms_norm_eps"), cls.rms_norm_eps)),
            post_norm_eps=float(_first_non_null(text.get("post_norm_eps"), cls.post_norm_eps)),
            qk_scale_factor=float(_first_non_null(text.get("qk_scale_factor"), cls.qk_scale_factor)),
            output_multiplier=float(_first_non_null(text.get("output_multiplier"), cls.output_multiplier)),
            final_logit_softcapping=softcap,
            rope_theta=float(_first_non_null(rope.get("rope_theta"), text.get("rope_theta"), cls.rope_theta)),
            sliding_window=sliding_window,
            layer_types=layer_types,
            layer_rope_theta=layer_rope_theta,
            attention_bias=bool(_first_non_null(text.get("attention_bias"), cls.attention_bias)),
            tie_word_embeddings=bool(
                _first_non_null(text.get("tie_word_embeddings"), raw.get("tie_word_embeddings"), cls.tie_word_embeddings)
            ),
            pad_token_id=pad_token_id,
            fp8_block_size=fp8_block_size,
            dtype=HF_DTYPES.get(dtype_name, torch.bfloat16),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> MuseGlimmerConfig:
        """Loads a MuseGlimmerConfig from a config.json file or model directory."""
        cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else os.fspath(path)
        with open(cfg_path, encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


@dataclass
class MuseGlimmerCache:
    """Static preallocated KV cache supporting CUDA-graph-friendly in-place updates."""

    max_cache_len: int
    k_cache: list[torch.Tensor]
    v_cache: list[torch.Tensor]

    @classmethod
    def allocate(
        cls,
        config: MuseGlimmerConfig,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> MuseGlimmerCache:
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


class MuseGlimmerAttention(nn.Module):
    """Gated GQA self-attention with scaleless QK-norm, optional RoPE, and static KV cache."""

    def __init__(self, config: MuseGlimmerConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.use_gqa = self.num_heads != self.num_kv_heads
        self.head_dim, self.scaling = config.head_dim, config.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps
        self.qk_scale_factor = config.qk_scale_factor

        bs = config.fp8_block_size
        self.q_proj = Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias, block_size=bs
        )
        self.k_proj = Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, block_size=bs
        )
        self.v_proj = Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, block_size=bs
        )
        self.gate_proj = Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False, block_size=bs)
        self.o_proj = Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias, block_size=bs
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        cache: MuseGlimmerCache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _rms_norm_no_scale(q, self.rms_norm_eps) * self.qk_scale_factor
        k = _rms_norm_no_scale(k, self.rms_norm_eps)

        if cos is not None and sin is not None:
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)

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

        out = out.to(hidden_states.dtype).transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        out = out * torch.sigmoid(self.gate_proj(hidden_states))
        return self.o_proj(out)


class MuseGlimmerDecoderLayer(nn.Module):
    """Single Muse Glimmer decoder layer with sandwich centered RMSNorms, gated GQA, and SwiGLU MLP."""

    def __init__(self, config: MuseGlimmerConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = MuseGlimmerAttention(config, layer_idx)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size, config.fp8_block_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.post_norm_eps, zero_centered=True)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.post_norm_eps, zero_centered=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        cache: MuseGlimmerCache | None = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attn_mask, has_valid, cache_position, cache
        )
        hidden_states = hidden_states + self.post_attention_layernorm(attn_out)
        mlp_out = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        return hidden_states + self.post_feedforward_layernorm(mlp_out)


class MuseGlimmerModel(nn.Module):
    """Muse Glimmer text backbone returning final normalized hidden states."""

    def __init__(self, config: MuseGlimmerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([MuseGlimmerDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)

        unique_thetas: list[float] = []
        theta_to_idx: dict[float, int] = {}
        layer_rope_indices: list[int] = []
        for theta in config.layer_rope_theta:
            if theta <= 0.0:
                layer_rope_indices.append(-1)
            else:
                if theta not in theta_to_idx:
                    theta_to_idx[theta] = len(unique_thetas)
                    unique_thetas.append(theta)
                layer_rope_indices.append(theta_to_idx[theta])
        self._unique_thetas: tuple[float, ...] = tuple(unique_thetas)
        self._layer_rope_indices: tuple[int, ...] = tuple(layer_rope_indices)
        self._has_sliding_layers: bool = (
            config.sliding_window is not None and any(t == "sliding_attention" for t in config.layer_types)
        )
        self.rotary_embs = nn.ModuleList([RotaryEmbedding(config.head_dim, theta) for theta in unique_thetas])

    def init_rotary_embs(self, device: torch.device) -> None:
        """Materializes non-persistent rotary frequency buffers on device."""
        self.rotary_embs = nn.ModuleList(
            [RotaryEmbedding(self.config.head_dim, theta).to(device) for theta in self._unique_thetas]
        )

    def _build_masks(
        self,
        pos: torch.Tensor,
        kv_len: int,
        cache: MuseGlimmerCache | None,
        attention_mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        device = pos.device
        need_causal = cache is not None or attention_mask is not None or self._has_sliding_layers
        kv_idx = torch.arange(kv_len, device=device) if need_causal else None
        causal_2d = (kv_idx[None, :] <= pos[:, None]) if kv_idx is not None else None

        full_mask: torch.Tensor | None = None
        if attention_mask is not None:
            mask_len = attention_mask.shape[1]
            full_mask = (
                F.pad(attention_mask.bool(), (0, kv_len - mask_len), value=False)
                if mask_len < kv_len
                else attention_mask[:, :kv_len].bool()
            )
            cur_pos = (full_mask.long().cumsum(dim=-1) - 1).clamp(min=0)[:, pos]
        else:
            cur_pos = pos.unsqueeze(0)

        full_attn_mask: torch.Tensor | None = None
        full_has_valid: torch.Tensor | None = None
        if cache is not None or attention_mask is not None:
            assert causal_2d is not None
            base_full = causal_2d[None, None, :, :]
            if full_mask is not None:
                raw_full = base_full & full_mask[:, None, None, :]
                full_has_valid = raw_full.any(dim=-1, keepdim=True)
                full_attn_mask = raw_full | ~full_has_valid
            else:
                full_attn_mask = base_full

        sliding_attn_mask: torch.Tensor | None = full_attn_mask
        sliding_has_valid: torch.Tensor | None = full_has_valid
        if self._has_sliding_layers:
            assert causal_2d is not None and kv_idx is not None and self.config.sliding_window is not None
            sliding_2d = causal_2d & (kv_idx[None, :] > (pos[:, None] - self.config.sliding_window))
            base_sliding = sliding_2d[None, None, :, :]
            if full_mask is not None:
                raw_sliding = base_sliding & full_mask[:, None, None, :]
                sliding_has_valid = raw_sliding.any(dim=-1, keepdim=True)
                sliding_attn_mask = raw_sliding | ~sliding_has_valid
            else:
                sliding_attn_mask = base_sliding

        return full_attn_mask, full_has_valid, sliding_attn_mask, sliding_has_valid, cur_pos

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: MuseGlimmerCache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.long) if cache_position is None else cache_position.long()
        hidden_states = _rms_norm_no_scale(self.embed_tokens(input_ids), self.config.rms_norm_eps)
        kv_len = cache.max_cache_len if cache is not None else seq_len

        full_mask, full_valid, sliding_mask, sliding_valid, cur_pos = self._build_masks(
            pos, kv_len, cache, attention_mask
        )
        rope_cache = [
            cast(RotaryEmbedding, emb)(cur_pos, hidden_states.dtype) for emb in self.rotary_embs
        ]

        for i, layer in enumerate(self.layers):
            rope_idx = self._layer_rope_indices[i]
            cos, sin = rope_cache[rope_idx] if rope_idx >= 0 else (None, None)
            if self.config.layer_types[i] == "sliding_attention":
                attn_mask, has_valid = sliding_mask, sliding_valid
            else:
                attn_mask, has_valid = full_mask, full_valid
            hidden_states = layer(hidden_states, cos, sin, attn_mask, has_valid, pos, cache)
        return self.norm(hidden_states)


class MuseGlimmerForCausalLM(nn.Module):
    """Muse Glimmer causal language model with scaled and softcapped LM head."""

    def __init__(self, config: MuseGlimmerConfig) -> None:
        super().__init__()
        self.config = config
        self.model = MuseGlimmerModel(config)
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
    ) -> MuseGlimmerCache:
        """Allocates a static MuseGlimmerCache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return MuseGlimmerCache.allocate(self.config, batch_size, max_cache_len, device=dev, dtype=dt)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: MuseGlimmerCache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.lm_head(
            self.model(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask)
        )
        if self.config.output_multiplier != 1.0:
            logits = logits * self.config.output_multiplier
        if self.config.final_logit_softcapping is not None and self.config.final_logit_softcapping > 0.0:
            cap = self.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits


def _normalize_hf_key(key: str) -> str | None:
    if key.startswith(_SKIP_PREFIXES):
        return None
    if key.startswith("model.language_model."):
        key = "model." + key[len("model.language_model.") :]
    elif key.startswith("language_model."):
        key = "model." + key[len("language_model.") :]
    elif key.startswith(("layers.", "embed_tokens.", "norm.")):
        key = "model." + key
    if key.endswith(".scale"):
        key = key[: -len(".scale")] + ".weight_scale_inv"
    return key


def load_muse_glimmer_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: MuseGlimmerConfig | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> MuseGlimmerForCausalLM:
    """Loads a MuseGlimmerForCausalLM from HF safetensors shards or an in-memory tensor mapping."""
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = MuseGlimmerConfig.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = MuseGlimmerForCausalLM(config)
    model.model.init_rotary_embs(dev)

    source = open_tensor_source(path_or_tensors, _normalize_hf_key)
    del path_or_tensors
    try:
        loaded = load_direct_tensors(model, source, source.keys(), dev, dtype)
        if config.tie_word_embeddings and "lm_head.weight" not in loaded:
            model.lm_head.weight = cast(nn.Parameter, model.model.embed_tokens.weight)
    finally:
        source.close()

    verify_no_meta_tensors(model)
    return model

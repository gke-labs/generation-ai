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

"""Compact pure-PyTorch Llama 3 and Mistral causal LM compatible with HF safetensors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import math
import os
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_loader import HF_DTYPES, load_direct_tensors, open_tensor_source, verify_no_meta_tensors
from .layers import Linear, RMSNorm, SwiGLUMLP, apply_rotary_pos_emb

__all__ = [
    "LlamaAttention", "LlamaCache", "LlamaConfig", "LlamaDecoderLayer",
    "LlamaForCausalLM", "LlamaModel", "LlamaRotaryEmbedding", "load_llama_from_hf",
]

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"llama", "mistral"})
_SUPPORTED_ROPE_TYPES: frozenset[str] = frozenset({"default", "llama3"})


def _pick(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


@dataclass(frozen=True)
class LlamaConfig:
    """Architecture settings parsed from a Hugging Face Llama or Mistral config.json."""

    vocab_size: int = 128256
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_type: str = "default"
    rope_factor: float = 8.0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_original_max_position_embeddings: int = 8192
    sliding_window: int | None = None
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
        if self.rope_type not in _SUPPORTED_ROPE_TYPES:
            raise ValueError(f"LlamaModel does not support rope_type {self.rope_type!r}")
        if self.rope_type == "llama3":
            if self.rope_factor <= 0 or self.rope_low_freq_factor <= 0 or self.rope_high_freq_factor <= self.rope_low_freq_factor:
                raise ValueError("llama3 RoPE requires factor > 0 and high_freq_factor > low_freq_factor > 0")
            if self.rope_original_max_position_embeddings <= 0:
                raise ValueError("llama3 RoPE requires original_max_position_embeddings > 0")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive when set, got {self.sliding_window}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LlamaConfig:
        """Parses a Hugging Face Llama or Mistral config dictionary."""
        if (mt := raw.get("model_type")) is not None and str(mt) not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"LlamaModel does not support model_type {mt!r}")
        if (act := raw.get("hidden_act")) is not None and str(act) != "silu":
            raise ValueError(f"LlamaModel does not support hidden_act {act!r}")
        if raw.get("mlp_bias"):
            raise ValueError("LlamaModel does not support mlp_bias=True")

        rope: dict[str, Any] = {}
        for key in ("rope_scaling", "rope_parameters"):
            if isinstance((obj := raw.get(key)), Mapping):
                rope.update({k: v for k, v in cast(Mapping[str, Any], obj).items() if v is not None})
        rope_type = str(_pick(rope.get("rope_type"), rope.get("type"), raw.get("rope_type"), cls.rope_type))
        if rope_type not in _SUPPORTED_ROPE_TYPES:
            raise ValueError(f"LlamaModel does not support rope_type {rope_type!r}")
        if (partial := _pick(rope.get("partial_rotary_factor"), raw.get("partial_rotary_factor"))) is not None and float(partial) != 1.0:
            raise ValueError(f"LlamaModel does not support partial_rotary_factor {partial!r}")

        fp8_block_size = cls.fp8_block_size
        qc = raw.get("quantization_config")
        raw_bs = cast(Mapping[str, Any], qc).get("weight_block_size") if isinstance(qc, Mapping) else raw.get("fp8_block_size")
        if isinstance(raw_bs, (list, tuple)) and len(seq := cast(list[Any] | tuple[Any, ...], raw_bs)) == 2:
            fp8_block_size = (int(seq[0]), int(seq[1]))

        num_heads = int(_pick(raw.get("num_attention_heads"), cls.num_attention_heads))
        dtype_name = str(raw.get("dtype") or raw.get("torch_dtype") or "bfloat16")
        return cls(
            vocab_size=int(_pick(raw.get("vocab_size"), cls.vocab_size)),
            hidden_size=int(_pick(raw.get("hidden_size"), cls.hidden_size)),
            intermediate_size=int(_pick(raw.get("intermediate_size"), cls.intermediate_size)),
            num_hidden_layers=int(_pick(raw.get("num_hidden_layers"), cls.num_hidden_layers)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(_pick(raw.get("num_key_value_heads"), num_heads)),
            head_dim=int(raw["head_dim"]) if raw.get("head_dim") is not None else 0,
            rms_norm_eps=float(_pick(raw.get("rms_norm_eps"), cls.rms_norm_eps)),
            rope_theta=float(_pick(rope.get("rope_theta"), raw.get("rope_theta"), cls.rope_theta)),
            rope_type=rope_type,
            rope_factor=float(_pick(rope.get("factor"), raw.get("rope_factor"), cls.rope_factor)),
            rope_low_freq_factor=float(_pick(rope.get("low_freq_factor"), raw.get("rope_low_freq_factor"), cls.rope_low_freq_factor)),
            rope_high_freq_factor=float(_pick(rope.get("high_freq_factor"), raw.get("rope_high_freq_factor"), cls.rope_high_freq_factor)),
            rope_original_max_position_embeddings=int(_pick(
                rope.get("original_max_position_embeddings"),
                raw.get("rope_original_max_position_embeddings"),
                raw.get("max_position_embeddings"),
                cls.rope_original_max_position_embeddings,
            )),
            sliding_window=int(raw["sliding_window"]) if raw.get("sliding_window") is not None else None,
            attention_bias=bool(_pick(raw.get("attention_bias"), cls.attention_bias)),
            tie_word_embeddings=bool(_pick(raw.get("tie_word_embeddings"), cls.tie_word_embeddings)),
            pad_token_id=int(raw["pad_token_id"]) if raw.get("pad_token_id") is not None else None,
            fp8_block_size=fp8_block_size,
            dtype=HF_DTYPES.get(dtype_name, torch.bfloat16),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> LlamaConfig:
        """Loads a LlamaConfig from a config.json file or model directory."""
        cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else os.fspath(path)
        with open(cfg_path, encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


class LlamaRotaryEmbedding(nn.Module):
    """Rotary position embedding supporting default and Llama 3 frequency scaling."""

    inv_freq: torch.Tensor

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        if config.rope_type == "llama3":
            old_ctx = config.rope_original_max_position_embeddings
            low_wavelen, high_wavelen = old_ctx / config.rope_low_freq_factor, old_ctx / config.rope_high_freq_factor
            wavelen = 2.0 * math.pi / inv_freq
            scaled = torch.where(wavelen > low_wavelen, inv_freq / config.rope_factor, inv_freq)
            smooth = (old_ctx / wavelen - config.rope_low_freq_factor) / (
                config.rope_high_freq_factor - config.rope_low_freq_factor
            )
            smoothed = (1.0 - smooth) * scaled / config.rope_factor + smooth * scaled
            inv_freq = torch.where(~(wavelen < high_wavelen) & ~(wavelen > low_wavelen), smoothed, scaled)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


@dataclass
class LlamaCache:
    """Static preallocated KV cache supporting CUDA-graph-friendly in-place updates."""

    max_cache_len: int
    k_cache: list[torch.Tensor]
    v_cache: list[torch.Tensor]

    @classmethod
    def allocate(
        cls, config: LlamaConfig, batch_size: int, max_cache_len: int,
        *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16,
    ) -> LlamaCache:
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


class LlamaAttention(nn.Module):
    """Grouped-query self-attention with optional biases and static KV cache support."""

    def __init__(self, config: LlamaConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.use_gqa = self.num_heads != self.num_kv_heads
        self.head_dim, self.scaling = config.head_dim, config.head_dim**-0.5

        bs, bias = config.fp8_block_size, config.attention_bias
        self.q_proj = Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias, block_size=bs)
        self.k_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias, block_size=bs)
        self.v_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias, block_size=bs)
        self.o_proj = Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias, block_size=bs)

    def forward(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        attn_mask: torch.Tensor | None, has_valid: torch.Tensor | None,
        cache_position: torch.Tensor, cache: LlamaCache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = apply_rotary_pos_emb(
            self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin
        )
        k = apply_rotary_pos_emb(
            self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2), cos, sin
        )
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            kc, vc = cache.k_cache[self.layer_idx], cache.v_cache[self.layer_idx]
            kc.index_copy_(2, cache_position, k.to(kc.dtype))
            vc.index_copy_(2, cache_position, v.to(vc.dtype))
            k, v, q = kc, vc, q.to(kc.dtype)

        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=self.use_gqa)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scaling, enable_gqa=self.use_gqa)
            if has_valid is not None:
                out = torch.where(has_valid, out, torch.zeros_like(out))
        return self.o_proj(out.to(hidden_states.dtype).transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim))


class LlamaDecoderLayer(nn.Module):
    """Single Llama/Mistral pre-norm decoder layer with GQA attention and SwiGLU MLP."""

    def __init__(self, config: LlamaConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size, config.fp8_block_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)

    def forward(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        attn_mask: torch.Tensor | None, has_valid: torch.Tensor | None,
        cache_position: torch.Tensor, cache: LlamaCache | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attn_mask, has_valid, cache_position, cache
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class LlamaModel(nn.Module):
    """Llama/Mistral transformer backbone returning final normalized hidden states."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(
        self, input_ids: torch.Tensor, cache: LlamaCache | None = None,
        cache_position: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.long) if cache_position is None else cache_position.long()
        hidden_states = self.embed_tokens(input_ids)
        kv_len = cache.max_cache_len if cache is not None else seq_len

        attn_mask: torch.Tensor | None = None
        has_valid: torch.Tensor | None = None
        if cache is not None or attention_mask is not None or self.config.sliding_window is not None:
            kv_idx = torch.arange(kv_len, device=device)
            base_2d = kv_idx[None, :] <= pos[:, None]
            if self.config.sliding_window is not None:
                base_2d = base_2d & (kv_idx[None, :] > (pos[:, None] - self.config.sliding_window))
            attn_mask = base_2d[None, None, :, :]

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


class LlamaForCausalLM(nn.Module):
    """Llama/Mistral causal language model with LM head."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.model = LlamaModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, block_size=config.fp8_block_size)
        if config.tie_word_embeddings:
            self.lm_head.weight = cast(nn.Parameter, self.model.embed_tokens.weight)

    def allocate_cache(
        self, batch_size: int, max_cache_len: int,
        *, device: str | torch.device | None = None, dtype: torch.dtype | None = None,
    ) -> LlamaCache:
        """Allocates a static LlamaCache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return LlamaCache.allocate(self.config, batch_size, max_cache_len, device=dev, dtype=dt)

    def forward(
        self, input_ids: torch.Tensor, cache: LlamaCache | None = None,
        cache_position: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(
            self.model(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask)
        )


def _normalize_hf_key(key: str) -> str | None:
    if key.endswith(".rotary_emb.inv_freq"):
        return None
    if key.startswith(("layers.", "embed_tokens.", "norm.")):
        key = "model." + key
    if key.endswith(".scale"):
        key = key[: -len(".scale")] + ".weight_scale_inv"
    return key


def load_llama_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: LlamaConfig | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> LlamaForCausalLM:
    """Loads a LlamaForCausalLM from HF safetensors shards or an in-memory tensor mapping."""
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = LlamaConfig.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    model.model.rotary_emb = LlamaRotaryEmbedding(config).to(dev)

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

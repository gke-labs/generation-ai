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

"""Pure-PyTorch Gemma 4 causal language model compatible with HF safetensors."""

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
from .layers import Linear, RMSNorm, apply_rotary_pos_emb

__all__ = [
    "Gemma4Attention",
    "Gemma4Cache",
    "Gemma4Config",
    "Gemma4DecoderLayer",
    "Gemma4Experts",
    "Gemma4ForCausalLM",
    "Gemma4MLP",
    "Gemma4Model",
    "Gemma4RotaryEmbedding",
    "Gemma4Router",
    "load_gemma4_from_hf",
]

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"gemma4", "gemma4_text"})
_SUPPORTED_LAYER_TYPES: frozenset[str] = frozenset({"sliding_attention", "full_attention"})
_SUPPORTED_ROPE_TYPES: frozenset[str] = frozenset({"default", "linear", "proportional"})
_SUPPORTED_ACTIVATIONS: frozenset[str] = frozenset({"gelu_pytorch_tanh", "gelu", "silu"})
_MULTIMODAL_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
    "vision_tower.",
    "embed_vision.",
    "audio_tower.",
    "embed_audio.",
)
_TEXT_UNPREFIXED: tuple[str, ...] = (
    "layers.",
    "embed_tokens.",
    "norm.",
    "embed_tokens_per_layer.",
    "per_layer_model_projection.",
    "per_layer_projection_norm.",
)
_SHARED_KV_SKIP_ATTRS: tuple[str, ...] = (".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.k_norm.", ".self_attn.v_norm.")
_GROUPED_MM = cast(Callable[..., torch.Tensor] | None, getattr(F, "grouped_mm", None))


def _rms_norm_no_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _apply_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "gelu_pytorch_tanh":
        return F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu(x)
    if name == "silu":
        return F.silu(x)
    raise ValueError(f"Gemma4Model does not support hidden_activation {name!r}")


def _compute_inv_freq(
    head_dim: int,
    theta: float,
    rope_type: str,
    partial_rotary_factor: float = 1.0,
    factor: float = 1.0,
) -> torch.Tensor:
    if rope_type == "proportional":
        rope_angles = int(partial_rotary_factor * head_dim // 2)
        inv_freq_rot = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
        nope_angles = head_dim // 2 - rope_angles
        inv_freq = torch.cat((inv_freq_rot, torch.zeros(nope_angles, dtype=torch.float32)), dim=0) if nope_angles > 0 else inv_freq_rot
        return inv_freq / factor
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    return inv_freq / factor


@dataclass(frozen=True)
class Gemma4Config:
    """Architecture settings parsed from a Hugging Face Gemma 4 config.json."""

    vocab_size: int = 262144
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 30
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    num_global_key_value_heads: int | None = None
    head_dim: int = 256
    global_head_dim: int = 512
    hidden_activation: str = "gelu_pytorch_tanh"
    rms_norm_eps: float = 1e-6
    sliding_window: int = 512
    layer_types: tuple[str, ...] = ()
    sliding_rope_theta: float = 10000.0
    sliding_rope_type: str = "default"
    sliding_rope_factor: float = 1.0
    full_rope_theta: float = 1000000.0
    full_rope_type: str = "proportional"
    full_partial_rotary_factor: float = 0.25
    full_rope_factor: float = 1.0
    attention_bias: bool = False
    attention_k_eq_v: bool = False
    num_kv_shared_layers: int = 0
    use_double_wide_mlp: bool = False
    final_logit_softcapping: float | None = None
    vocab_size_per_layer_input: int = 262144
    hidden_size_per_layer_input: int = 0
    enable_moe_block: bool = False
    num_experts: int | None = None
    top_k_experts: int | None = None
    moe_intermediate_size: int | None = None
    tie_word_embeddings: bool = True
    pad_token_id: int | None = 0
    fp8_block_size: tuple[int, int] = (128, 128)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.num_hidden_layers < 1:
            raise ValueError(f"num_hidden_layers must be >= 1, got {self.num_hidden_layers}")
        if not self.layer_types:
            default_types = [
                "sliding_attention" if (i + 1) % 6 else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
            default_types[-1] = "full_attention"
            object.__setattr__(self, "layer_types", tuple(default_types))
        else:
            object.__setattr__(self, "layer_types", tuple(self.layer_types))
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) must match num_hidden_layers ({self.num_hidden_layers})"
            )
        for lt in self.layer_types:
            if lt not in _SUPPORTED_LAYER_TYPES:
                raise ValueError(f"Gemma4Model does not support layer_type {lt!r}")
        if self.global_head_dim <= 0:
            object.__setattr__(self, "global_head_dim", self.head_dim)
        if self.hidden_activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Gemma4Model does not support hidden_activation {self.hidden_activation!r}")
        if self.sliding_rope_type not in _SUPPORTED_ROPE_TYPES:
            raise ValueError(f"Gemma4Model does not support sliding rope_type {self.sliding_rope_type!r}")
        if self.full_rope_type not in _SUPPORTED_ROPE_TYPES:
            raise ValueError(f"Gemma4Model does not support full rope_type {self.full_rope_type!r}")
        if self.num_kv_shared_layers < 0 or self.num_kv_shared_layers >= self.num_hidden_layers:
            raise ValueError(
                f"num_kv_shared_layers ({self.num_kv_shared_layers}) must be in [0, {self.num_hidden_layers - 1}]"
            )
        first_shared = self.first_kv_shared_layer()
        if self.num_kv_shared_layers > 0:
            produced = set(self.layer_types[:first_shared])
            consumed = set(self.layer_types[first_shared:])
            if not consumed.issubset(produced):
                raise ValueError(f"KV-shared layer types {sorted(consumed)} lack non-shared producers in {sorted(produced)}")
        for i in range(self.num_hidden_layers):
            kv_heads = self.layer_num_kv_heads(i)
            if self.num_attention_heads % kv_heads != 0:
                raise ValueError(
                    f"num_attention_heads ({self.num_attention_heads}) must be divisible by layer {i} kv_heads ({kv_heads})"
                )
        if self.enable_moe_block:
            if not self.num_experts or not self.top_k_experts or not self.moe_intermediate_size:
                raise ValueError("MoE requires positive num_experts, top_k_experts, and moe_intermediate_size")
            if self.top_k_experts > self.num_experts:
                raise ValueError(f"top_k_experts ({self.top_k_experts}) must be <= num_experts ({self.num_experts})")

    def first_kv_shared_layer(self) -> int:
        """Returns the first decoder layer index that reuses KV states from an earlier layer."""
        return self.num_hidden_layers - self.num_kv_shared_layers

    def is_kv_shared_layer(self, layer_idx: int) -> bool:
        """Returns True if layer_idx reuses cached KV states instead of projecting its own."""
        return layer_idx >= self.first_kv_shared_layer()

    def kv_source_layer(self, layer_idx: int) -> int:
        """Returns the producer layer index whose KV states layer_idx attends over."""
        first_shared = self.first_kv_shared_layer()
        if layer_idx < first_shared:
            return layer_idx
        target_type = self.layer_types[layer_idx]
        for idx in range(first_shared - 1, -1, -1):
            if self.layer_types[idx] == target_type:
                return idx
        raise ValueError(f"No producer layer found for layer {layer_idx} ({target_type})")

    def layer_head_dim(self, layer_idx: int) -> int:
        """Returns the attention head dimension for layer_idx."""
        return self.global_head_dim if self.layer_types[layer_idx] == "full_attention" else self.head_dim

    def layer_num_kv_heads(self, layer_idx: int) -> int:
        """Returns the number of KV heads for layer_idx."""
        if self.layer_types[layer_idx] == "full_attention" and self.attention_k_eq_v and self.num_global_key_value_heads is not None:
            return self.num_global_key_value_heads
        return self.num_key_value_heads

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Gemma4Config:
        """Parses a Hugging Face Gemma 4 config dictionary, including nested text_config."""
        top_mt = raw.get("model_type")
        if top_mt is not None and str(top_mt) not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"Gemma4Model does not support model_type {top_mt!r}")

        text_obj = raw.get("text_config")
        tc: Mapping[str, Any] = cast(Mapping[str, Any], text_obj) if isinstance(text_obj, Mapping) else raw
        tc_mt = tc.get("model_type")
        if tc_mt is not None and str(tc_mt) not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"Gemma4Model does not support text model_type {tc_mt!r}")
        if tc.get("use_bidirectional_attention") == "all":
            raise ValueError("Gemma4Model does not support bidirectional attention ('all')")

        num_layers = int(tc.get("num_hidden_layers", cls.num_hidden_layers))
        raw_lt = tc.get("layer_types")
        if isinstance(raw_lt, (list, tuple)) and raw_lt:
            layer_types = tuple(str(x) for x in cast(list[Any] | tuple[Any, ...], raw_lt))
        else:
            default_lt = ["sliding_attention" if (i + 1) % 6 else "full_attention" for i in range(num_layers)]
            if default_lt:
                default_lt[-1] = "full_attention"
            layer_types = tuple(default_lt)

        # HF Gemma4TextConfig.to_dict() stores global overrides inside per_layer_config,
        # while Hub config.json files store global_head_dim and num_global_key_value_heads.
        global_head_dim_val = tc.get("global_head_dim")
        global_kv_heads_val = tc.get("num_global_key_value_heads")
        plc_obj = tc.get("per_layer_config")
        if isinstance(plc_obj, Mapping):
            plc: Mapping[Any, Any] = cast(Mapping[Any, Any], plc_obj)
            for idx, lt in enumerate(layer_types):
                if lt != "full_attention":
                    continue
                entry_obj = plc.get(str(idx)) or plc.get(idx)
                if isinstance(entry_obj, Mapping):
                    entry: Mapping[str, Any] = cast(Mapping[str, Any], entry_obj)
                    if global_head_dim_val is None and entry.get("head_dim") is not None:
                        global_head_dim_val = entry["head_dim"]
                    if global_kv_heads_val is None and entry.get("num_key_value_heads") is not None:
                        global_kv_heads_val = entry["num_key_value_heads"]
                    break

        rope_obj = tc.get("rope_parameters")
        rope: Mapping[str, Any] = cast(Mapping[str, Any], rope_obj) if isinstance(rope_obj, Mapping) else {}
        s_rope_obj = rope.get("sliding_attention")
        f_rope_obj = rope.get("full_attention")
        s_rope: Mapping[str, Any] = cast(Mapping[str, Any], s_rope_obj) if isinstance(s_rope_obj, Mapping) else {}
        f_rope: Mapping[str, Any] = cast(Mapping[str, Any], f_rope_obj) if isinstance(f_rope_obj, Mapping) else {}

        fp8_block_size = cls.fp8_block_size
        qc_obj = tc.get("quantization_config") or raw.get("quantization_config")
        if isinstance(qc_obj, Mapping):
            wbs = cast(Mapping[str, Any], qc_obj).get("weight_block_size")
            if isinstance(wbs, (list, tuple)) and len(cast(list[Any] | tuple[Any, ...], wbs)) == 2:
                seq = cast(list[Any] | tuple[Any, ...], wbs)
                fp8_block_size = (int(seq[0]), int(seq[1]))
        elif isinstance(tc.get("fp8_block_size"), (list, tuple)) and len(cast(list[Any] | tuple[Any, ...], tc["fp8_block_size"])) == 2:
            seq = cast(list[Any] | tuple[Any, ...], tc["fp8_block_size"])
            fp8_block_size = (int(seq[0]), int(seq[1]))

        dtype_name = str(tc.get("dtype") or tc.get("torch_dtype") or raw.get("dtype") or raw.get("torch_dtype") or "bfloat16")
        tie_val = tc["tie_word_embeddings"] if "tie_word_embeddings" in tc else raw.get("tie_word_embeddings", cls.tie_word_embeddings)
        softcap_val = tc.get("final_logit_softcapping")
        pad_val = tc["pad_token_id"] if "pad_token_id" in tc else raw.get("pad_token_id", cls.pad_token_id)

        full_rope_type = str(f_rope.get("rope_type", f_rope.get("type", tc.get("full_rope_type", cls.full_rope_type))))
        default_full_partial = cls.full_partial_rotary_factor if full_rope_type == "proportional" else 1.0
        full_partial_val = f_rope.get("partial_rotary_factor")
        if full_partial_val is None:
            full_partial_val = tc.get("full_partial_rotary_factor")
        full_partial_rotary_factor = float(full_partial_val) if full_partial_val is not None else default_full_partial

        return cls(
            vocab_size=int(tc.get("vocab_size", cls.vocab_size)),
            hidden_size=int(tc.get("hidden_size", cls.hidden_size)),
            intermediate_size=int(tc.get("intermediate_size", cls.intermediate_size)),
            num_hidden_layers=num_layers,
            num_attention_heads=int(tc.get("num_attention_heads", cls.num_attention_heads)),
            num_key_value_heads=int(tc.get("num_key_value_heads", cls.num_key_value_heads)),
            num_global_key_value_heads=int(global_kv_heads_val) if global_kv_heads_val is not None else None,
            head_dim=int(tc.get("head_dim", cls.head_dim)),
            global_head_dim=int(global_head_dim_val) if global_head_dim_val is not None else cls.global_head_dim,
            hidden_activation=str(tc.get("hidden_activation", tc.get("hidden_act", cls.hidden_activation))),
            rms_norm_eps=float(tc.get("rms_norm_eps", cls.rms_norm_eps)),
            sliding_window=int(tc.get("sliding_window", cls.sliding_window)),
            layer_types=layer_types,
            sliding_rope_theta=float(s_rope.get("rope_theta", tc.get("sliding_rope_theta", cls.sliding_rope_theta))),
            sliding_rope_type=str(s_rope.get("rope_type", s_rope.get("type", tc.get("sliding_rope_type", cls.sliding_rope_type)))),
            sliding_rope_factor=float(s_rope.get("factor", tc.get("sliding_rope_factor", cls.sliding_rope_factor))),
            full_rope_theta=float(f_rope.get("rope_theta", tc.get("full_rope_theta", cls.full_rope_theta))),
            full_rope_type=full_rope_type,
            full_partial_rotary_factor=full_partial_rotary_factor,
            full_rope_factor=float(f_rope.get("factor", tc.get("full_rope_factor", cls.full_rope_factor))),
            attention_bias=bool(tc.get("attention_bias", cls.attention_bias)),
            attention_k_eq_v=bool(tc.get("attention_k_eq_v", cls.attention_k_eq_v)),
            num_kv_shared_layers=int(tc.get("num_kv_shared_layers", cls.num_kv_shared_layers)),
            use_double_wide_mlp=bool(tc.get("use_double_wide_mlp", cls.use_double_wide_mlp)),
            final_logit_softcapping=float(softcap_val) if softcap_val is not None else None,
            vocab_size_per_layer_input=int(tc.get("vocab_size_per_layer_input", cls.vocab_size_per_layer_input)),
            hidden_size_per_layer_input=int(tc.get("hidden_size_per_layer_input", cls.hidden_size_per_layer_input)),
            enable_moe_block=bool(tc.get("enable_moe_block", cls.enable_moe_block)),
            num_experts=int(tc["num_experts"]) if tc.get("num_experts") is not None else None,
            top_k_experts=int(tc["top_k_experts"]) if tc.get("top_k_experts") is not None else None,
            moe_intermediate_size=int(tc["moe_intermediate_size"]) if tc.get("moe_intermediate_size") is not None else None,
            tie_word_embeddings=bool(tie_val),
            pad_token_id=int(pad_val) if pad_val is not None else None,
            fp8_block_size=fp8_block_size,
            dtype=HF_DTYPES.get(dtype_name, torch.bfloat16),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> Gemma4Config:
        """Loads a Gemma4Config from a config.json file or model directory."""
        cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else os.fspath(path)
        with open(cfg_path, encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


@dataclass
class Gemma4Cache:
    """Static preallocated KV cache with per-layer head shapes and KV-sharing support."""

    max_cache_len: int
    k_cache: list[torch.Tensor]
    v_cache: list[torch.Tensor]

    @classmethod
    def allocate(
        cls,
        config: Gemma4Config,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Gemma4Cache:
        """Allocates zeroed static KV cache buffers for all non-shared decoder layers."""
        dev = torch.device(device)
        k_cache: list[torch.Tensor] = []
        v_cache: list[torch.Tensor] = []
        for layer_idx in range(config.first_kv_shared_layer()):
            shape = (batch_size, config.layer_num_kv_heads(layer_idx), max_cache_len, config.layer_head_dim(layer_idx))
            k_cache.append(torch.zeros(shape, dtype=dtype, device=dev))
            v_cache.append(torch.zeros(shape, dtype=dtype, device=dev))
        cache = cls(max_cache_len=max_cache_len, k_cache=k_cache, v_cache=v_cache)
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


class Gemma4RotaryEmbedding(nn.Module):
    """Dual rotary position embedding supporting sliding and full attention layer types."""

    sliding_inv_freq: torch.Tensor
    full_inv_freq: torch.Tensor

    def __init__(self, config: Gemma4Config) -> None:
        super().__init__()
        self.register_buffer(
            "sliding_inv_freq",
            _compute_inv_freq(config.head_dim, config.sliding_rope_theta, config.sliding_rope_type, 1.0, config.sliding_rope_factor),
            persistent=False,
        )
        self.register_buffer(
            "full_inv_freq",
            _compute_inv_freq(
                config.global_head_dim,
                config.full_rope_theta,
                config.full_rope_type,
                config.full_partial_rotary_factor,
                config.full_rope_factor,
            ),
            persistent=False,
        )

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype, layer_type: str) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.full_inv_freq if layer_type == "full_attention" else self.sliding_inv_freq
        freqs = position_ids.float().unsqueeze(-1) * inv_freq.float()
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


class Gemma4Attention(nn.Module):
    """Gemma 4 self-attention with QKV RMSNorm, unit scaling, k=v sharing, and KV-layer sharing."""

    def __init__(self, config: Gemma4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.is_kv_shared = config.is_kv_shared_layer(layer_idx)
        self.kv_source_layer = config.kv_source_layer(layer_idx)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.layer_num_kv_heads(layer_idx)
        self.use_gqa = self.num_heads != self.num_kv_heads
        self.head_dim = config.layer_head_dim(layer_idx)
        self.rms_norm_eps = config.rms_norm_eps

        bs = config.fp8_block_size
        self.q_proj = Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias, block_size=bs)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=False)

        self.k_proj: Linear | None = None
        self.v_proj: Linear | None = None
        self.k_norm: RMSNorm | None = None
        if not self.is_kv_shared:
            self.k_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, block_size=bs)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=False)
            if not (config.attention_k_eq_v and not self.is_sliding):
                self.v_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, block_size=bs)

        self.o_proj = Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias, block_size=bs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]],
        cache: Gemma4Cache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        q = apply_rotary_pos_emb(q, cos, sin)

        if self.is_kv_shared:
            if cache is not None:
                k = cache.k_cache[self.kv_source_layer]
                v = cache.v_cache[self.kv_source_layer]
            else:
                k, v = shared_kv[self.layer_type]
            q = q.to(k.dtype)
        else:
            assert self.k_proj is not None and self.k_norm is not None
            raw_k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            raw_v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim) if self.v_proj is not None else raw_k
            k = apply_rotary_pos_emb(self.k_norm(raw_k).transpose(1, 2), cos, sin)
            v = _rms_norm_no_scale(raw_v, self.rms_norm_eps).transpose(1, 2)
            if cache is not None:
                kc, vc = cache.k_cache[self.layer_idx], cache.v_cache[self.layer_idx]
                kc.index_copy_(2, cache_position, k.to(kc.dtype))
                vc.index_copy_(2, cache_position, v.to(vc.dtype))
                k, v, q = kc, vc, q.to(kc.dtype)
            else:
                shared_kv[self.layer_type] = (k, v)

        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0, enable_gqa=self.use_gqa)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=1.0, enable_gqa=self.use_gqa)
            if has_valid is not None:
                out = torch.where(has_valid, out, torch.zeros_like(out))
        return self.o_proj(
            out.to(hidden_states.dtype).transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        )


class Gemma4MLP(nn.Module):
    """Gated MLP supporting GeGLU and double-wide intermediate sizes on KV-shared layers."""

    def __init__(self, config: Gemma4Config, layer_idx: int) -> None:
        super().__init__()
        double_wide = config.use_double_wide_mlp and config.is_kv_shared_layer(layer_idx)
        intermediate_size = config.intermediate_size * (2 if double_wide else 1)
        bs = config.fp8_block_size
        self.activation = config.hidden_activation
        self.gate_proj = Linear(config.hidden_size, intermediate_size, block_size=bs)
        self.up_proj = Linear(config.hidden_size, intermediate_size, block_size=bs)
        self.down_proj = Linear(intermediate_size, config.hidden_size, block_size=bs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(_apply_activation(self.gate_proj(x), self.activation) * self.up_proj(x))


class Gemma4Router(nn.Module):
    """Top-k softmax router with unscaled RMSNorm and per-expert output scaling."""

    def __init__(self, config: Gemma4Config) -> None:
        super().__init__()
        assert config.num_experts is not None and config.top_k_experts is not None
        self.hidden_size = config.hidden_size
        self.top_k = config.top_k_experts
        self.eps = config.rms_norm_eps
        self.proj = Linear(config.hidden_size, config.num_experts, block_size=config.fp8_block_size)
        self.scale = nn.Parameter(torch.ones(config.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = _rms_norm_no_scale(hidden_states, self.eps) * self.scale * (self.hidden_size**-0.5)
        probs = F.softmax(self.proj(h), dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(probs, k=self.top_k, dim=-1)
        top_k_weights = (top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)) * self.per_expert_scale[top_k_index]
        return top_k_weights, top_k_index


class Gemma4Experts(nn.Module):
    """Packed 3D routed MoE experts compatible with fullgraph torch.compile."""

    def __init__(self, config: Gemma4Config) -> None:
        super().__init__()
        assert config.num_experts is not None and config.moe_intermediate_size is not None
        self.num_experts = config.num_experts
        self.activation = config.hidden_activation
        self.gate_up_proj = nn.Parameter(torch.empty(config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(config.num_experts, config.hidden_size, config.moe_intermediate_size))
        if self.gate_up_proj.device.type != "meta":
            nn.init.normal_(self.gate_up_proj, mean=0.0, std=0.02)
            nn.init.normal_(self.down_proj, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        if num_tokens * top_k <= self.num_experts:
            flat_x = x.repeat_interleave(top_k, dim=0)
            expert_ids = top_k_index.reshape(-1)
            gate, up = torch.bmm(self.gate_up_proj[expert_ids], flat_x.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
            mid = _apply_activation(gate, self.activation) * up
            out = torch.bmm(self.down_proj[expert_ids], mid.unsqueeze(-1)).squeeze(-1)
            return (out * top_k_weights.reshape(-1, 1)).to(x.dtype).view(num_tokens, top_k, hidden_dim).sum(dim=1)

        if _GROUPED_MM is not None and x.dtype in (torch.bfloat16, torch.float16):
            expert_ids_g, perm = torch.sort(top_k_index.reshape(-1))
            x_g = x.index_select(0, perm // top_k)
            counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.int64)
            counts.scatter_add_(0, expert_ids_g, torch.ones_like(expert_ids_g))
            offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
            gate, up = _GROUPED_MM(x_g, self.gate_up_proj.transpose(1, 2), offs=offsets).chunk(2, dim=-1)
            mid = (_apply_activation(gate, self.activation) * up).contiguous()
            out_g = _GROUPED_MM(mid, self.down_proj.transpose(1, 2), offs=offsets)
            out = out_g.index_select(0, torch.argsort(perm))
            return (out * top_k_weights.reshape(-1, 1)).to(x.dtype).view(num_tokens, top_k, hidden_dim).sum(dim=1)

        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            token_w = (top_k_weights * (top_k_index == e).to(top_k_weights.dtype)).sum(dim=-1, keepdim=True)
            gate, up = F.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
            expert_out = F.linear(_apply_activation(gate, self.activation) * up, self.down_proj[e])
            out = out + (expert_out * token_w).to(x.dtype)
        return out


class Gemma4DecoderLayer(nn.Module):
    """Single Gemma 4 decoder layer with pre/post norms, optional MoE, PLE, and layer scalar."""

    layer_scalar: torch.Tensor

    def __init__(self, config: Gemma4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = Gemma4Attention(config, layer_idx)
        self.mlp = Gemma4MLP(config, layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.register_buffer("layer_scalar", torch.ones(1))

        self.activation = config.hidden_activation
        self.per_layer_input_gate: Linear | None = None
        self.per_layer_projection: Linear | None = None
        self.post_per_layer_input_norm: RMSNorm | None = None
        if config.hidden_size_per_layer_input > 0:
            bs = config.fp8_block_size
            self.per_layer_input_gate = Linear(config.hidden_size, config.hidden_size_per_layer_input, block_size=bs)
            self.per_layer_projection = Linear(config.hidden_size_per_layer_input, config.hidden_size, block_size=bs)
            self.post_per_layer_input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)

        self.router: Gemma4Router | None = None
        self.experts: Gemma4Experts | None = None
        self.post_feedforward_layernorm_1: RMSNorm | None = None
        self.post_feedforward_layernorm_2: RMSNorm | None = None
        self.pre_feedforward_layernorm_2: RMSNorm | None = None
        if config.enable_moe_block:
            self.router = Gemma4Router(config)
            self.experts = Gemma4Experts(config)
            self.post_feedforward_layernorm_1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
            self.post_feedforward_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
            self.pre_feedforward_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        has_valid: torch.Tensor | None,
        cache_position: torch.Tensor,
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]],
        cache: Gemma4Cache | None = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attn_mask, has_valid, cache_position, shared_kv, cache
        )
        hidden_states = hidden_states + self.post_attention_layernorm(attn_out)

        residual = hidden_states
        ffn_out = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        if self.router is not None:
            assert (
                self.experts is not None
                and self.post_feedforward_layernorm_1 is not None
                and self.post_feedforward_layernorm_2 is not None
                and self.pre_feedforward_layernorm_2 is not None
            )
            dense_out = self.post_feedforward_layernorm_1(ffn_out)
            flat_residual = residual.reshape(-1, residual.shape[-1])
            top_k_weights, top_k_index = self.router(flat_residual)
            moe_in = self.pre_feedforward_layernorm_2(flat_residual)
            moe_out = self.experts(moe_in, top_k_index, top_k_weights).reshape(residual.shape)
            ffn_out = dense_out + self.post_feedforward_layernorm_2(moe_out)
        hidden_states = residual + self.post_feedforward_layernorm(ffn_out)

        if self.per_layer_input_gate is not None:
            assert (
                per_layer_input is not None
                and self.per_layer_projection is not None
                and self.post_per_layer_input_norm is not None
            )
            ple_out = _apply_activation(self.per_layer_input_gate(hidden_states), self.activation) * per_layer_input
            hidden_states = hidden_states + self.post_per_layer_input_norm(self.per_layer_projection(ple_out))

        return hidden_states * self.layer_scalar.to(hidden_states.dtype)


class Gemma4Model(nn.Module):
    """Gemma 4 text transformer backbone returning final normalized hidden states."""

    embed_scale: torch.Tensor
    ple_embed_scale: torch.Tensor | None

    def __init__(self, config: Gemma4Config) -> None:
        super().__init__()
        self.config = config
        self.unique_layer_types: tuple[str, ...] = tuple(dict.fromkeys(config.layer_types))
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.register_buffer("embed_scale", torch.tensor(config.hidden_size**0.5, dtype=torch.float32), persistent=False)
        self.layers = nn.ModuleList([Gemma4DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.rotary_emb = Gemma4RotaryEmbedding(config)

        self.embed_tokens_per_layer: nn.Embedding | None = None
        self.per_layer_model_projection: Linear | None = None
        self.per_layer_projection_norm: RMSNorm | None = None
        if config.hidden_size_per_layer_input > 0:
            packed_dim = config.num_hidden_layers * config.hidden_size_per_layer_input
            self.embed_tokens_per_layer = nn.Embedding(
                config.vocab_size_per_layer_input, packed_dim, config.pad_token_id
            )
            self.register_buffer(
                "ple_embed_scale",
                torch.tensor(config.hidden_size_per_layer_input**0.5, dtype=torch.float32),
                persistent=False,
            )
            self.per_layer_model_projection = Linear(config.hidden_size, packed_dim, block_size=config.fp8_block_size)
            self.per_layer_projection_norm = RMSNorm(
                config.hidden_size_per_layer_input, eps=config.rms_norm_eps, zero_centered=False
            )
        else:
            self.register_buffer("ple_embed_scale", None, persistent=False)

    def _build_masks(
        self,
        pos: torch.Tensor,
        kv_len: int,
        attention_mask: torch.Tensor | None,
        has_cache: bool,
    ) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor | None], torch.Tensor]:
        kv_pos = torch.arange(kv_len, device=pos.device)
        causal_2d = kv_pos[None, :] <= pos[:, None]
        masks: dict[str, torch.Tensor | None] = {}
        valids: dict[str, torch.Tensor | None] = {}

        if attention_mask is not None:
            mask_len = attention_mask.shape[1]
            full_valid = (
                F.pad(attention_mask.bool(), (0, kv_len - mask_len), value=False)
                if mask_len < kv_len
                else attention_mask[:, :kv_len].bool()
            )
            cur_pos = (full_valid.long().cumsum(dim=-1) - 1).clamp(min=0)[:, pos]
            for lt in self.unique_layer_types:
                base_2d = causal_2d if lt == "full_attention" else causal_2d & (kv_pos[None, :] > (pos[:, None] - self.config.sliding_window))
                raw_mask = base_2d[None, None, :, :] & full_valid[:, None, None, :]
                has_valid = raw_mask.any(dim=-1, keepdim=True)
                masks[lt] = raw_mask | ~has_valid
                valids[lt] = has_valid
            return masks, valids, cur_pos

        cur_pos = pos.unsqueeze(0)
        for lt in self.unique_layer_types:
            valids[lt] = None
            if lt == "full_attention":
                masks[lt] = causal_2d[None, None, :, :] if has_cache else None
            else:
                window_2d = causal_2d & (kv_pos[None, :] > (pos[:, None] - self.config.sliding_window))
                masks[lt] = window_2d[None, None, :, :]
        return masks, valids, cur_pos

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Gemma4Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.long) if cache_position is None else cache_position.long()
        hidden_states = self.embed_tokens(input_ids) * self.embed_scale.to(self.embed_tokens.weight.dtype)

        per_layer_inputs: torch.Tensor | None = None
        if self.embed_tokens_per_layer is not None:
            assert (
                self.ple_embed_scale is not None
                and self.per_layer_model_projection is not None
                and self.per_layer_projection_norm is not None
            )
            ple_dim = self.config.hidden_size_per_layer_input
            ple_shape = (bsz, seq_len, self.config.num_hidden_layers, ple_dim)
            ple_tokens = (
                self.embed_tokens_per_layer(input_ids) * self.ple_embed_scale.to(self.embed_tokens_per_layer.weight.dtype)
            ).reshape(ple_shape)
            ple_proj = (self.per_layer_model_projection(hidden_states) * (self.config.hidden_size**-0.5)).reshape(ple_shape)
            per_layer_inputs = (self.per_layer_projection_norm(ple_proj) + ple_tokens) * (2.0**-0.5)

        kv_len = cache.max_cache_len if cache is not None else seq_len
        masks, valids, cur_pos = self._build_masks(pos, kv_len, attention_mask, cache is not None)
        rotary_by_type = {lt: self.rotary_emb(cur_pos, hidden_states.dtype, lt) for lt in self.unique_layer_types}
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for i, layer in enumerate(self.layers):
            dec = cast(Gemma4DecoderLayer, layer)
            lt = dec.layer_type
            cos, sin = rotary_by_type[lt]
            ple_i = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            hidden_states = dec(hidden_states, ple_i, cos, sin, masks[lt], valids[lt], pos, shared_kv, cache)
        return self.norm(hidden_states)


class Gemma4ForCausalLM(nn.Module):
    """Gemma 4 causal language model with LM head and optional final logit softcapping."""

    def __init__(self, config: Gemma4Config) -> None:
        super().__init__()
        self.config = config
        self.model = Gemma4Model(config)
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
    ) -> Gemma4Cache:
        """Allocates a static Gemma4Cache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return Gemma4Cache.allocate(self.config, batch_size, max_cache_len, device=dev, dtype=dt)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Gemma4Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.lm_head(
            self.model(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask)
        )
        if self.config.final_logit_softcapping is not None:
            cap = self.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits


def _make_key_normalizer(first_kv_shared_layer: int) -> Callable[[str], str | None]:
    def _normalize_hf_key(key: str) -> str | None:
        if key.startswith(_MULTIMODAL_PREFIXES):
            return None
        if key.startswith("model.language_model."):
            key = "model." + key[len("model.language_model.") :]
        elif key.startswith("language_model."):
            key = "model." + key[len("language_model.") :]
        elif key.startswith(_TEXT_UNPREFIXED):
            key = "model." + key
        if key.endswith(".scale") and not key.endswith(".router.scale"):
            key = key[: -len(".scale")] + ".weight_scale_inv"
        if key.startswith("model.layers."):
            parts = key.split(".", 3)
            if len(parts) >= 4 and parts[2].isdigit() and int(parts[2]) >= first_kv_shared_layer:
                if any(s in key for s in _SHARED_KV_SKIP_ATTRS):
                    return None
        return key

    return _normalize_hf_key


def load_gemma4_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: Gemma4Config | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> Gemma4ForCausalLM:
    """Loads a Gemma4ForCausalLM from HF safetensors shards or an in-memory tensor mapping."""
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = Gemma4Config.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(config)
    model.model.rotary_emb = Gemma4RotaryEmbedding(config).to(dev)
    model.model.register_buffer(
        "embed_scale", torch.tensor(config.hidden_size**0.5, dtype=torch.float32, device=dev), persistent=False
    )
    if model.model.embed_tokens_per_layer is not None:
        model.model.register_buffer(
            "ple_embed_scale",
            torch.tensor(config.hidden_size_per_layer_input**0.5, dtype=torch.float32, device=dev),
            persistent=False,
        )

    source = open_tensor_source(path_or_tensors, _make_key_normalizer(config.first_kv_shared_layer()))
    del path_or_tensors
    try:
        loaded = load_direct_tensors(model, source, source.keys(), dev, dtype)
        if config.tie_word_embeddings and "lm_head.weight" not in loaded:
            model.lm_head.weight = cast(nn.Parameter, model.model.embed_tokens.weight)
    finally:
        source.close()

    verify_no_meta_tensors(model)
    return model

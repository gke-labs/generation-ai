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

"""Compact pure-PyTorch DeepSeek-V4.1-Flash text causal LM compatible with HF safetensors."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_loader import (
    EXPERT_SCALE_ATTRS,
    HF_DTYPES,
    TensorSource,
    cast_weight,
    open_tensor_source,
    set_module_tensor,
    verify_no_meta_tensors,
)
from .layers import Linear, RMSNorm, RoutedExperts, dequantize_fp8

__all__ = [
    "DeepSeekV41Attention",
    "DeepSeekV41Cache",
    "DeepSeekV41Compressor",
    "DeepSeekV41Config",
    "DeepSeekV41DecoderLayer",
    "DeepSeekV41Engram",
    "DeepSeekV41ForCausalLM",
    "DeepSeekV41Gate",
    "DeepSeekV41Indexer",
    "DeepSeekV41MLP",
    "DeepSeekV41MoE",
    "DeepSeekV41Model",
    "DeepSeekV41NgramHasher",
    "DeepSeekV41RotaryEmbedding",
    "load_deepseek_v41_from_hf",
]

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"deepseek_v41", "deepseek_v41_text"})
_SUPPORTED_SCORING_FUNCS: frozenset[str] = frozenset({"sqrtsoftplus", "sigmoid", "softmax"})
_SUPPORTED_ROPE_TYPES: frozenset[str] = frozenset({"default", "yarn"})
_SCALE_ATTRS: frozenset[str] = EXPERT_SCALE_ATTRS | frozenset({"embed_scale_inv"})
_FP32_PRESERVE_SUFFIXES: tuple[str, ...] = (
    "_scale_inv",
    "weight_scale",
    ".attn_sink",
    ".e_score_correction_bias",
    ".hc_attn_fn",
    ".hc_ffn_fn",
    ".hc_attn_base",
    ".hc_ffn_base",
    ".hc_attn_scale",
    ".hc_ffn_scale",
)
_EXPERT_KEY_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(weight|weight_scale_inv)$"
)
_STACKED_EXPERT_KEY_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.(w[123])(|_scale)$"
)


def _pick(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _int_tuple(raw: Any, default: tuple[int, ...] = ()) -> tuple[int, ...]:
    if raw is None:
        return default
    return tuple(int(v) for v in cast(Sequence[Any], raw))


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    limit = math.isqrt(n)
    while d <= limit:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _build_engram_primes(
    num_layers: int,
    max_ngram_size: int,
    n_heads: int,
    vocab_size: int,
) -> list[list[list[int]]]:
    """Allocates distinct prime table sizes > vocab_size - 1 for each (layer, ngram_order, head)."""
    n_orders = max_ngram_size - 1
    seen: set[int] = set()
    all_layers: list[list[list[int]]] = []
    for _ in range(num_layers):
        layer_primes: list[list[int]] = []
        for _ in range(n_orders):
            order_primes: list[int] = []
            candidate = vocab_size
            for _ in range(n_heads):
                while candidate in seen or not _is_prime(candidate):
                    candidate += 1
                seen.add(candidate)
                order_primes.append(candidate)
                candidate += 1
            layer_primes.append(order_primes)
        all_layers.append(layer_primes)
    return all_layers


def _parse_dtype(raw: Any, default: torch.dtype = torch.bfloat16) -> torch.dtype:
    if raw is None:
        return default
    name = str(raw).lower()
    if name in ("bf16", "fp8"):
        return torch.bfloat16
    return HF_DTYPES.get(name, default)


@dataclass(frozen=True)
class DeepSeekV41Config:
    """Architecture settings parsed from a DeepSeek-V4.1-Flash HF or fixture config."""

    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_type: str = "yarn"
    rope_scaling_factor: float = 16.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_original_max_position_embeddings: int = 65536
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    sliding_window: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_source_layer_ids: tuple[int, ...] = ()
    index_source_layer_ids: tuple[int, ...] = ()
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int | None = None
    pad_token_id: int | None = 2
    fp8_block_size: tuple[int, int] = (32, 32)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {self.num_hidden_layers}")
        if self.num_attention_heads <= 0 or self.o_groups <= 0 or self.num_attention_heads % self.o_groups != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by o_groups ({self.o_groups})"
            )
        if self.qk_rope_head_dim <= 0 or self.qk_rope_head_dim % 2 != 0 or self.qk_rope_head_dim > self.head_dim:
            raise ValueError(
                f"qk_rope_head_dim ({self.qk_rope_head_dim}) must be positive, even, and <= head_dim ({self.head_dim})"
            )
        if self.scoring_func not in _SUPPORTED_SCORING_FUNCS:
            raise ValueError(f"DeepSeekV41Model does not support scoring_func {self.scoring_func!r}")
        if self.rope_type not in _SUPPORTED_ROPE_TYPES:
            raise ValueError(f"DeepSeekV41Model does not support rope_type {self.rope_type!r}")
        if self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")
        if self.hc_mult <= 0 or self.hc_sinkhorn_iters <= 0:
            raise ValueError("hc_mult and hc_sinkhorn_iters must be positive")
        if self.n_routed_experts <= 0 or not (1 <= self.num_experts_per_tok <= self.n_routed_experts):
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.n_routed_experts}]"
            )
        if self.n_shared_experts < 0:
            raise ValueError(f"n_shared_experts must be non-negative, got {self.n_shared_experts}")

        ratios = self.compress_ratios
        if len(ratios) == 0:
            ratios = (0,) * self.num_hidden_layers
        elif len(ratios) > self.num_hidden_layers:
            ratios = ratios[: self.num_hidden_layers]
        elif len(ratios) < self.num_hidden_layers:
            raise ValueError(
                f"compress_ratios length ({len(ratios)}) is smaller than num_hidden_layers ({self.num_hidden_layers})"
            )
        object.__setattr__(self, "compress_ratios", ratios)

        kv_sources = tuple(sorted(set(self.kv_source_layer_ids)))
        idx_sources = tuple(sorted(set(self.index_source_layer_ids)))
        object.__setattr__(self, "kv_source_layer_ids", kv_sources)
        object.__setattr__(self, "index_source_layer_ids", idx_sources)

        for layer_id in kv_sources:
            if not (0 <= layer_id < self.num_hidden_layers) or ratios[layer_id] <= 0:
                raise ValueError(f"kv_source_layer_id {layer_id} must be a valid compressed layer")
        for layer_id in idx_sources:
            if not (0 <= layer_id < self.num_hidden_layers) or ratios[layer_id] <= 0:
                raise ValueError(f"index_source_layer_id {layer_id} must be a valid compressed layer")

        kv_set = set(kv_sources)
        idx_set = set(idx_sources)
        active_kv_ratio: int | None = None
        active_idx_ratio: int | None = None
        for i, ratio in enumerate(ratios):
            if ratio < 0:
                raise ValueError(f"compress_ratios[{i}] must be non-negative, got {ratio}")
            if i in kv_set:
                active_kv_ratio = ratio
            if i in idx_set:
                active_idx_ratio = ratio
            if ratio > 0:
                if active_kv_ratio != ratio:
                    raise ValueError(
                        f"Compressed layer {i} (ratio={ratio}) has no preceding kv_source layer with matching ratio"
                    )
                if active_idx_ratio != ratio:
                    raise ValueError(
                        f"Compressed layer {i} (ratio={ratio}) has no preceding index_source layer with matching ratio"
                    )

        if self.candidate_source_layer_id >= 0 and self.candidate_source_layer_id not in idx_set:
            raise ValueError(
                f"candidate_source_layer_id ({self.candidate_source_layer_id}) must be in index_source_layer_ids"
            )

        if self.engram_layer_ids:
            if self.engram_max_ngram_size < 2 or self.engram_n_heads <= 0 or self.engram_head_dim <= 0:
                raise ValueError("Engram requires max_ngram_size >= 2, n_heads > 0, and head_dim > 0")
            for layer_id in self.engram_layer_ids:
                if not (0 <= layer_id < self.num_hidden_layers):
                    raise ValueError(f"engram_layer_id {layer_id} out of range [0, {self.num_hidden_layers})")
            primes = _build_engram_primes(
                len(self.engram_layer_ids),
                self.engram_max_ngram_size,
                self.engram_n_heads,
                self.engram_vocab_size,
            )
            min_sizes = tuple(sum(p for order in layer_p for p in order) for layer_p in primes)
            if len(self.engram_num_embeddings) == 0:
                object.__setattr__(self, "engram_num_embeddings", min_sizes)
            elif len(self.engram_num_embeddings) != len(self.engram_layer_ids):
                raise ValueError(
                    f"engram_num_embeddings length ({len(self.engram_num_embeddings)}) must match "
                    f"engram_layer_ids length ({len(self.engram_layer_ids)})"
                )
            else:
                for i, (actual, required) in enumerate(zip(self.engram_num_embeddings, min_sizes)):
                    if actual < required:
                        raise ValueError(
                            f"engram_num_embeddings[{i}] ({actual}) is smaller than required prime table size ({required})"
                        )

    def layer_mode(self, layer_idx: int) -> str:
        """Returns the Causal Encoder-Decoder (CED) attention mode for layer_idx."""
        ratio = self.compress_ratios[layer_idx]
        if ratio == 0:
            return "sliding_window"
        return "encoder" if ratio > 1 else "decoder"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DeepSeekV41Config:
        """Parses a DeepSeek-V4.1 HF config.json, text_config, or tiny_deepseek_v41 ModelArgs dict."""
        mt = raw.get("model_type")
        if mt is not None and str(mt) not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"DeepSeekV41Model does not support model_type {mt!r}")

        top = raw
        text_obj = raw.get("text_config")
        cfg: Mapping[str, Any] = cast(Mapping[str, Any], text_obj) if isinstance(text_obj, Mapping) else raw
        sub_mt = cfg.get("model_type")
        if sub_mt is not None and str(sub_mt) not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"DeepSeekV41Model does not support text_config model_type {sub_mt!r}")

        act = cfg.get("hidden_act")
        if act is not None and str(act) != "silu":
            raise ValueError(f"DeepSeekV41Model does not support hidden_act {act!r}")

        rope: dict[str, Any] = {}
        for key in ("rope_scaling", "rope_parameters"):
            obj = cfg.get(key)
            if isinstance(obj, Mapping):
                rope.update({k: v for k, v in cast(Mapping[str, Any], obj).items() if v is not None})

        orig_seq = int(
            _pick(
                rope.get("original_max_position_embeddings"),
                cfg.get("rope_original_max_position_embeddings"),
                cfg.get("original_seq_len"),
                cls.rope_original_max_position_embeddings,
            )
        )
        default_rope_type = "yarn" if orig_seq > 0 else "default"
        rope_type = str(_pick(rope.get("rope_type"), rope.get("type"), cfg.get("rope_type"), default_rope_type))

        fp8_block_size = cls.fp8_block_size
        qc = _pick(cfg.get("quantization_config"), top.get("quantization_config"))
        raw_bs = cast(Mapping[str, Any], qc).get("weight_block_size") if isinstance(qc, Mapping) else cfg.get("fp8_block_size")
        if isinstance(raw_bs, (list, tuple)):
            seq = cast(Sequence[Any], raw_bs)
            if len(seq) == 2:
                fp8_block_size = (int(seq[0]), int(seq[1]))

        engram_comp = cfg.get("engram_compressed_vocab_size")
        pad_id = _pick(cfg.get("pad_token_id"), top.get("pad_token_id"))
        dtype_raw = _pick(cfg.get("dtype"), cfg.get("torch_dtype"), top.get("dtype"), top.get("torch_dtype"))

        return cls(
            vocab_size=int(_pick(cfg.get("vocab_size"), top.get("vocab_size"), cls.vocab_size)),
            hidden_size=int(_pick(cfg.get("hidden_size"), cfg.get("dim"), cls.hidden_size)),
            moe_intermediate_size=int(_pick(cfg.get("moe_intermediate_size"), cfg.get("moe_inter_dim"), cls.moe_intermediate_size)),
            num_hidden_layers=int(_pick(cfg.get("num_hidden_layers"), cfg.get("n_layers"), cls.num_hidden_layers)),
            num_attention_heads=int(_pick(cfg.get("num_attention_heads"), cfg.get("n_heads"), cls.num_attention_heads)),
            num_key_value_heads=int(_pick(cfg.get("num_key_value_heads"), cls.num_key_value_heads)),
            head_dim=int(_pick(cfg.get("head_dim"), cls.head_dim)),
            qk_rope_head_dim=int(_pick(cfg.get("qk_rope_head_dim"), cfg.get("rope_head_dim"), cls.qk_rope_head_dim)),
            q_lora_rank=int(_pick(cfg.get("q_lora_rank"), cls.q_lora_rank)),
            o_lora_rank=int(_pick(cfg.get("o_lora_rank"), cls.o_lora_rank)),
            o_groups=int(_pick(cfg.get("o_groups"), cls.o_groups)),
            swiglu_limit=float(_pick(cfg.get("swiglu_limit"), cls.swiglu_limit)),
            rms_norm_eps=float(_pick(cfg.get("rms_norm_eps"), cfg.get("norm_eps"), cls.rms_norm_eps)),
            tie_word_embeddings=bool(_pick(cfg.get("tie_word_embeddings"), top.get("tie_word_embeddings"), cls.tie_word_embeddings)),
            max_position_embeddings=int(_pick(cfg.get("max_position_embeddings"), cfg.get("max_seq_len"), cls.max_position_embeddings)),
            rope_theta=float(_pick(cfg.get("rope_theta"), cls.rope_theta)),
            compress_rope_theta=float(_pick(cfg.get("compress_rope_theta"), cls.compress_rope_theta)),
            rope_type=rope_type,
            rope_scaling_factor=float(_pick(rope.get("factor"), cfg.get("rope_scaling_factor"), cfg.get("rope_factor"), cls.rope_scaling_factor)),
            rope_beta_fast=float(_pick(rope.get("beta_fast"), cfg.get("rope_beta_fast"), cfg.get("beta_fast"), cls.rope_beta_fast)),
            rope_beta_slow=float(_pick(rope.get("beta_slow"), cfg.get("rope_beta_slow"), cfg.get("beta_slow"), cls.rope_beta_slow)),
            rope_original_max_position_embeddings=orig_seq,
            n_routed_experts=int(_pick(cfg.get("n_routed_experts"), cls.n_routed_experts)),
            n_shared_experts=int(_pick(cfg.get("n_shared_experts"), cls.n_shared_experts)),
            num_experts_per_tok=int(_pick(cfg.get("num_experts_per_tok"), cfg.get("n_activated_experts"), cls.num_experts_per_tok)),
            scoring_func=str(_pick(cfg.get("scoring_func"), cfg.get("score_func"), cls.scoring_func)),
            gate_temp=float(_pick(cfg.get("gate_temp"), cls.gate_temp)),
            norm_topk_prob=bool(_pick(cfg.get("norm_topk_prob"), cls.norm_topk_prob)),
            routed_scaling_factor=float(_pick(cfg.get("routed_scaling_factor"), cfg.get("route_scale"), cls.routed_scaling_factor)),
            sliding_window=int(_pick(cfg.get("sliding_window"), cfg.get("window_size"), cls.sliding_window)),
            compress_ratios=_int_tuple(cfg.get("compress_ratios")),
            kv_source_layer_ids=_int_tuple(_pick(cfg.get("kv_source_layer_ids"), cfg.get("kv_source_layers"))),
            index_source_layer_ids=_int_tuple(_pick(cfg.get("index_source_layer_ids"), cfg.get("index_source_layers"))),
            index_n_heads=int(_pick(cfg.get("index_n_heads"), cls.index_n_heads)),
            index_head_dim=int(_pick(cfg.get("index_head_dim"), cls.index_head_dim)),
            index_topk=int(_pick(cfg.get("index_topk"), cls.index_topk)),
            candidate_source_layer_id=int(_pick(cfg.get("candidate_source_layer_id"), cfg.get("candidate_source_layer"), cls.candidate_source_layer_id)),
            candidate_topk_blocks=int(_pick(cfg.get("candidate_topk_blocks"), cls.candidate_topk_blocks)),
            candidate_block_size=int(_pick(cfg.get("candidate_block_size"), cls.candidate_block_size)),
            hc_mult=int(_pick(cfg.get("hc_mult"), cls.hc_mult)),
            hc_sinkhorn_iters=int(_pick(cfg.get("hc_sinkhorn_iters"), cls.hc_sinkhorn_iters)),
            hc_eps=float(_pick(cfg.get("hc_eps"), cls.hc_eps)),
            engram_layer_ids=_int_tuple(cfg.get("engram_layer_ids")),
            engram_num_embeddings=_int_tuple(cfg.get("engram_num_embeddings")),
            engram_max_ngram_size=int(_pick(cfg.get("engram_max_ngram_size"), cls.engram_max_ngram_size)),
            engram_vocab_size=int(_pick(cfg.get("engram_vocab_size"), cls.engram_vocab_size)),
            engram_n_heads=int(_pick(cfg.get("engram_n_heads"), cls.engram_n_heads)),
            engram_head_dim=int(_pick(cfg.get("engram_head_dim"), cls.engram_head_dim)),
            engram_pad_token_id=int(_pick(cfg.get("engram_pad_token_id"), cfg.get("engram_pad_id"), cls.engram_pad_token_id)),
            engram_compressed_vocab_size=int(engram_comp) if engram_comp is not None else None,
            pad_token_id=int(pad_id) if pad_id is not None else None,
            fp8_block_size=fp8_block_size,
            dtype=_parse_dtype(dtype_raw, cls.dtype),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> DeepSeekV41Config:
        """Loads a DeepSeekV41Config from a config.json file or model directory."""
        if os.path.isdir(path):
            cfg_path = os.path.join(path, "config.json")
            with open(cfg_path, encoding="utf-8") as f:
                raw: dict[str, Any] = dict(cast(Mapping[str, Any], json.load(f)))
            args_path = os.path.join(path, "model_args.json")
            if os.path.isfile(args_path) and "text_config" not in raw and "hidden_size" not in raw and "dim" not in raw:
                with open(args_path, encoding="utf-8") as f:
                    merged: dict[str, Any] = dict(cast(Mapping[str, Any], json.load(f)))
                merged.update(raw)
                raw = merged
            return cls.from_dict(raw)
        with open(os.fspath(path), encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


@dataclass
class DeepSeekV41Cache:
    """Static preallocated CSA2 KV, compressor, indexer, Engram, and RoPE cache."""

    max_cache_len: int
    window_kv_cache: list[torch.Tensor]
    compress_kv_cache: list[torch.Tensor | None]
    compressor_kv_buf: list[torch.Tensor | None]
    compressor_score_buf: list[torch.Tensor | None]
    index_k_cache: list[torch.Tensor | None]
    engram_token_cache: torch.Tensor | None
    window_cos: torch.Tensor
    window_sin: torch.Tensor
    compress_cos: torch.Tensor | None = None
    compress_sin: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        config: DeepSeekV41Config,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        window_rotary_emb: DeepSeekV41RotaryEmbedding | None = None,
        compress_rotary_emb: DeepSeekV41RotaryEmbedding | None = None,
    ) -> DeepSeekV41Cache:
        """Allocates static cache buffers for all CSA2 attention, Engram, and RoPE tables."""
        dev = torch.device(device)
        kv_sources = set(config.kv_source_layer_ids)
        idx_sources = set(config.index_source_layer_ids)

        window_kv_cache = [
            torch.zeros((batch_size, max_cache_len, config.head_dim), dtype=dtype, device=dev)
            for _ in range(config.num_hidden_layers)
        ]
        compress_kv_cache: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        compressor_kv_buf: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        compressor_score_buf: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        index_k_cache: list[torch.Tensor | None] = [None] * config.num_hidden_layers

        for layer_idx in kv_sources:
            ratio = config.compress_ratios[layer_idx]
            max_groups = max(1, max_cache_len // ratio)
            compress_kv_cache[layer_idx] = torch.zeros((batch_size, max_groups, config.head_dim), dtype=dtype, device=dev)
            if ratio > 1:
                compressor_kv_buf[layer_idx] = torch.zeros(
                    (batch_size, max_cache_len, config.head_dim), dtype=torch.float32, device=dev
                )
                compressor_score_buf[layer_idx] = torch.zeros(
                    (batch_size, max_cache_len, config.head_dim), dtype=torch.float32, device=dev
                )
            if layer_idx in idx_sources:
                index_k_cache[layer_idx] = torch.zeros(
                    (batch_size, max_groups, config.index_head_dim), dtype=dtype, device=dev
                )

        engram_token_cache = (
            torch.full((batch_size, max_cache_len), -1, dtype=torch.long, device=dev)
            if config.engram_layer_ids
            else None
        )
        with torch.no_grad():
            positions = torch.arange(max_cache_len, dtype=torch.long)
            if window_rotary_emb is not None and window_rotary_emb.inv_freq.device.type != "meta":
                win_angles = positions.float().unsqueeze(-1) * window_rotary_emb.inv_freq.detach().to(device="cpu", dtype=torch.float32)
                win_cos, win_sin = win_angles.cos(), win_angles.sin()
            else:
                win_cos, win_sin = DeepSeekV41RotaryEmbedding(config.qk_rope_head_dim, config.rope_theta)(positions)
            window_cos = win_cos.to(dev)
            window_sin = win_sin.to(dev)
            compress_cos: torch.Tensor | None = None
            compress_sin: torch.Tensor | None = None
            if any(r > 0 for r in config.compress_ratios):
                if compress_rotary_emb is not None and compress_rotary_emb.inv_freq.device.type != "meta":
                    comp_angles = positions.float().unsqueeze(-1) * compress_rotary_emb.inv_freq.detach().to(device="cpu", dtype=torch.float32)
                    comp_cos, comp_sin = comp_angles.cos(), comp_angles.sin()
                else:
                    comp_cos, comp_sin = DeepSeekV41RotaryEmbedding(
                        config.qk_rope_head_dim,
                        config.compress_rope_theta,
                        rope_type=config.rope_type,
                        factor=config.rope_scaling_factor,
                        beta_fast=config.rope_beta_fast,
                        beta_slow=config.rope_beta_slow,
                        original_max_position_embeddings=config.rope_original_max_position_embeddings,
                    )(positions)
                compress_cos = comp_cos.to(dev)
                compress_sin = comp_sin.to(dev)
        cache = cls(
            max_cache_len=max_cache_len,
            window_kv_cache=window_kv_cache,
            compress_kv_cache=compress_kv_cache,
            compressor_kv_buf=compressor_kv_buf,
            compressor_score_buf=compressor_score_buf,
            index_k_cache=index_k_cache,
            engram_token_cache=engram_token_cache,
            window_cos=window_cos,
            window_sin=window_sin,
            compress_cos=compress_cos,
            compress_sin=compress_sin,
        )
        if not torch.compiler.is_compiling():
            mark_static = cast(
                Callable[[torch.Tensor], None] | None,
                getattr(getattr(torch, "_dynamo", None), "mark_static_address", None),
            )
            if mark_static is not None:
                for t in cache._all_tensors():
                    mark_static(t)
        return cache

    def _all_tensors(self) -> list[torch.Tensor]:
        tensors: list[torch.Tensor] = list(self.window_kv_cache)
        for group in (self.compress_kv_cache, self.compressor_kv_buf, self.compressor_score_buf, self.index_k_cache):
            for t in group:
                if t is not None:
                    tensors.append(t)
        if self.engram_token_cache is not None:
            tensors.append(self.engram_token_cache)
        tensors.extend((self.window_cos, self.window_sin))
        if self.compress_cos is not None and self.compress_sin is not None:
            tensors.extend((self.compress_cos, self.compress_sin))
        return tensors

    def reset(self) -> None:
        """Clears all cached KV, compressor, indexer, and Engram state in-place."""
        for t in self.window_kv_cache:
            t.zero_()
        for group in (self.compress_kv_cache, self.compressor_kv_buf, self.compressor_score_buf, self.index_k_cache):
            for t in group:
                if t is not None:
                    t.zero_()
        if self.engram_token_cache is not None:
            self.engram_token_cache.fill_(-1)


@dataclass
class _SharedAttentionState:
    """Transient per-forward state passed from kv/index source layers to consumer layers."""

    compress_kv: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    topk_valid: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


class DeepSeekV41RotaryEmbedding(nn.Module):
    """Interleaved tail-channel RoPE frequencies with optional YaRN scaling."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        dim: int,
        base: float,
        *,
        rope_type: str = "default",
        factor: float = 1.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        original_max_position_embeddings: int = 0,
    ) -> None:
        super().__init__()
        freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        if rope_type == "yarn" and original_max_position_embeddings > 0:
            low = max(
                math.floor(dim * math.log(original_max_position_embeddings / (beta_fast * 2.0 * math.pi)) / (2.0 * math.log(base))),
                0,
            )
            high = min(
                math.ceil(dim * math.log(original_max_position_embeddings / (beta_slow * 2.0 * math.pi)) / (2.0 * math.log(base))),
                dim - 1,
            )
            ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(float(high - low), 1e-3)).clamp(0.0, 1.0)
            smooth = 1.0 - ramp
            freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
        self.register_buffer("inv_freq", freqs, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq
        return angles.cos(), angles.sin()


def _apply_tail_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, inverse: bool = False
) -> torch.Tensor:
    """Applies interleaved RoPE (or its inverse) to the trailing qk_rope_head_dim channels."""
    rd = cos.shape[-1] * 2
    tail = x[..., -rd:].float().reshape(*x.shape[:-1], rd // 2, 2)
    x0, x1 = tail.unbind(dim=-1)
    c = cos.unsqueeze(-2) if x.ndim == 4 else cos
    s = (-sin if inverse else sin).unsqueeze(-2) if x.ndim == 4 else (-sin if inverse else sin)
    rotated = torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2).to(x.dtype)
    if rd == x.shape[-1]:
        return rotated
    return torch.cat((x[..., :-rd], rotated), dim=-1)


def _gather_mask(attention_mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Gathers boolean validity at positions from [B, M] attention_mask, masking out-of-range slots."""
    mask_bool = attention_mask.to(torch.bool)
    mask_len = mask_bool.shape[1]
    clamped = positions.clamp(0, mask_len - 1)
    gathered = mask_bool.index_select(1, clamped.reshape(-1)).view(mask_bool.shape[0], *positions.shape)
    return gathered & (positions >= 0) & (positions < mask_len)


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits Hyper-Connection mixes and projects the residual mixing matrix via Sinkhorn-Knopp."""
    hc = hc_mult
    m = mixes.float()
    sc = hc_scale.float()
    base = hc_base.float()
    pre = torch.sigmoid(m[..., :hc] * sc[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc : 2 * hc] * sc[1] + base[hc : 2 * hc])
    comb = (m[..., 2 * hc :] * sc[2] + base[2 * hc :]).reshape(*m.shape[:-1], hc, hc)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


class DeepSeekV41NgramHasher(nn.Module):
    """Deterministic rolling-XOR n-gram hasher producing Engram table indices."""

    token_map: torch.Tensor
    multipliers: torch.Tensor
    primes: torch.Tensor
    offsets: torch.Tensor

    def __init__(self, config: DeepSeekV41Config) -> None:
        super().__init__()
        self.layer_ids = config.engram_layer_ids
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_heads = config.engram_n_heads
        self.vocab_size = config.vocab_size
        self.pad_token_id = config.engram_pad_token_id
        self.engram_vocab_size = config.engram_vocab_size
        self.default_compressed_vocab_size = config.engram_compressed_vocab_size or config.vocab_size
        self.pad_id = self.pad_token_id
        self.init_buffers(torch.device("cpu"))

    def init_buffers(
        self,
        device: torch.device,
        *,
        token_map: Sequence[int] | None = None,
        compressed_vocab_size: int | None = None,
    ) -> None:
        """Initializes token map, hash multipliers, prime head sizes, and per-head offsets."""
        if token_map is not None:
            tmap = torch.tensor(list(token_map), dtype=torch.long, device=device)
            comp_vocab = compressed_vocab_size or (int(tmap.max().item()) + 1)
            self.pad_id = int(tmap[self.pad_token_id].item()) if 0 <= self.pad_token_id < tmap.numel() else self.pad_token_id
        else:
            tmap = torch.arange(self.vocab_size, dtype=torch.long, device=device)
            comp_vocab = compressed_vocab_size or self.default_compressed_vocab_size
            self.pad_id = self.pad_token_id

        max_long = (1 << 63) - 1
        multiplier_bound = max(1, (max_long // max(comp_vocab, 1)) // 2)
        mult_rows: list[torch.Tensor] = []
        for layer_id in self.layer_ids:
            rng = np.random.default_rng(10007 * layer_id)
            vals = rng.integers(low=0, high=multiplier_bound, size=(self.max_ngram_size,), dtype=np.int64)
            mult_rows.append(torch.tensor((vals * 2 + 1).tolist(), dtype=torch.long, device=device))
        multipliers = torch.stack(mult_rows, dim=0)

        primes_nested = _build_engram_primes(
            len(self.layer_ids), self.max_ngram_size, self.n_heads, self.engram_vocab_size
        )
        primes = torch.tensor(primes_nested, dtype=torch.long, device=device)
        flat_primes = primes.flatten(1)
        offsets = torch.cat(
            (torch.zeros((len(self.layer_ids), 1), dtype=torch.long, device=device), flat_primes.cumsum(dim=-1)[:, :-1]),
            dim=-1,
        )

        self.register_buffer("token_map", tmap, persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("primes", primes, persistent=False)
        self.register_buffer("offsets", offsets, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        cache: DeepSeekV41Cache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes Engram table indices of shape [B, S, num_engram_layers, n_hash_cols]."""
        compressed = self.token_map[input_ids.long()]
        if attention_mask is not None:
            cur_valid = _gather_mask(attention_mask, cache_position)
            compressed = torch.where(cur_valid, compressed, -1)

        if cache is not None:
            assert cache.engram_token_cache is not None
            cache.engram_token_cache.index_copy_(1, cache_position, compressed)
            history = cache.engram_token_cache
        else:
            history = compressed

        tokens: list[torch.Tensor] = []
        blocked = torch.zeros_like(compressed, dtype=torch.bool)
        for shift in range(self.max_ngram_size):
            src_pos = cache_position - shift
            src = history.index_select(1, src_pos.clamp_min(0))
            blocked = blocked | (src_pos.unsqueeze(0) < 0) | (src == -1)
            tokens.append(torch.where(blocked, self.pad_id, src))

        ngram_tokens = torch.stack(tokens, dim=-1)  # [B, S, max_ngram_size]
        products = ngram_tokens.unsqueeze(2) * self.multipliers
        rolling = products[..., 0]
        hashes: list[torch.Tensor] = []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(torch.remainder(rolling.unsqueeze(-1), self.primes[:, i - 1]))
        return torch.cat(hashes, dim=-1) + self.offsets


class DeepSeekV41Engram(nn.Module):
    """Engram conditional memory table injecting n-gram embeddings into Hyper-Connections."""

    embed_scale_inv: nn.Parameter | None

    def __init__(self, config: DeepSeekV41Config, layer_idx: int, engram_idx: int, num_embeddings: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.engram_idx = engram_idx
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        self.embed_block_size = config.fp8_block_size[1]
        self.embed = nn.Embedding(num_embeddings, config.engram_head_dim)
        self.embed_scale_inv = None
        n_hash_cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        self.wkv = Linear(
            n_hash_cols * config.engram_head_dim,
            config.hidden_size * (config.hc_mult + 1),
            block_size=config.fp8_block_size,
        )
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))

    def _lookup(self, hash_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        values = self.embed(hash_ids)
        if self.embed_scale_inv is not None:
            scales = F.embedding(hash_ids, self.embed_scale_inv).float()
            vf = values.float()
            dim = vf.shape[-1]
            if dim % self.embed_block_size == 0 and scales.shape[-1] == dim // self.embed_block_size:
                values = (vf.reshape(*vf.shape[:-1], -1, self.embed_block_size) * scales.unsqueeze(-1)).flatten(-2)
            else:
                values = vf * scales.repeat_interleave(self.embed_block_size, dim=-1)[..., :dim]
        return values.to(target_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv = self.wkv(self._lookup(hash_ids, hidden_states.dtype).flatten(-2))
        key, value = kv.split((self.hc_mult * self.hidden_size, self.hidden_size), dim=-1)
        key_f = key.float().reshape(*key.shape[:-1], self.hc_mult, self.hidden_size)
        weight = self.q_weight.float() * self.k_weight.float()
        h = hidden_states.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key_f.square().mean(-1) + self.eps)
        dot = (h * weight * key_f).sum(-1) * rstd * (self.hidden_size ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden_states.dtype)


class DeepSeekV41Compressor(nn.Module):
    """CSA2 KV compressor producing 1-to-1 or learned softmax-pooled ratio-to-1 KV latents."""

    def __init__(self, config: DeepSeekV41Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ratio = config.compress_ratios[layer_idx]
        self.head_dim = config.head_dim
        self.norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps, zero_centered=False)
        if self.ratio > 1:
            self.wkv = Linear(config.hidden_size, config.head_dim, block_size=config.fp8_block_size)
            self.wgate: Linear | None = Linear(config.hidden_size, config.head_dim, block_size=config.fp8_block_size)
        else:
            self.wkv = Linear(config.hidden_size, config.head_dim, block_size=config.fp8_block_size)
            self.wgate = None

    def _pool_groups(
        self,
        kv_buf: torch.Tensor,
        score_buf: torch.Tensor,
        group_ids: torch.Tensor,
        max_pos: int,
        target_dtype: torch.dtype,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz = kv_buf.shape[0]
        n_groups = group_ids.shape[0]
        offsets = torch.arange(self.ratio, device=kv_buf.device, dtype=torch.long)
        member_pos = (group_ids.unsqueeze(-1) * self.ratio + offsets).clamp(0, max_pos - 1)
        flat_pos = member_pos.reshape(-1)
        kv_m = kv_buf.index_select(1, flat_pos).view(bsz, n_groups, self.ratio, self.head_dim)
        sc_m = score_buf.index_select(1, flat_pos).view(bsz, n_groups, self.ratio, self.head_dim)
        if attention_mask is not None:
            member_valid = _gather_mask(attention_mask, member_pos)
            has_valid = member_valid.any(dim=-1, keepdim=True)
            sc_m = sc_m.masked_fill((~member_valid & has_valid).unsqueeze(-1), float("-inf"))
        pooled = (kv_m * sc_m.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(target_dtype))

    def forward_uncached(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compresses a full sequence starting at position 0, returning (latent, group_positions)."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        if self.ratio == 1:
            latent = self.norm(self.wkv(hidden_states))
            return latent, torch.arange(seq_len, device=device, dtype=torch.long)

        assert self.wgate is not None
        n_groups = seq_len // self.ratio
        if n_groups == 0:
            empty = hidden_states.new_empty((bsz, 0, self.head_dim))
            return empty, torch.empty((0,), device=device, dtype=torch.long)
        kv_tok = self.wkv(hidden_states).float()
        sc_tok = self.wgate(hidden_states).float()
        group_ids = torch.arange(n_groups, device=device, dtype=torch.long)
        latent = self._pool_groups(kv_tok, sc_tok, group_ids, seq_len, hidden_states.dtype, attention_mask)
        return latent, group_ids * self.ratio

    def update_cache(
        self,
        hidden_states: torch.Tensor,
        cache_position: torch.Tensor,
        cache: DeepSeekV41Cache,
        rotary_emb: DeepSeekV41RotaryEmbedding,
        indexer: DeepSeekV41Indexer | None,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Updates static compress_kv_cache (and optional index_k_cache) in-place without duplicates."""
        comp_cache = cache.compress_kv_cache[self.layer_idx]
        assert comp_cache is not None
        idx_cache = cache.index_k_cache[self.layer_idx]

        if self.ratio == 1:
            latent = self.norm(self.wkv(hidden_states))
            if cache.compress_cos is not None and cache.compress_sin is not None:
                cos = cache.compress_cos.index_select(0, cache_position)
                sin = cache.compress_sin.index_select(0, cache_position)
            else:
                cos, sin = rotary_emb(cache_position)
            comp_kv = _apply_tail_rope(latent, cos.unsqueeze(0), sin.unsqueeze(0))
            comp_cache.index_copy_(1, cache_position, comp_kv.to(comp_cache.dtype))
            if indexer is not None and idx_cache is not None:
                idx_k = indexer.project_k(latent, cos.unsqueeze(0), sin.unsqueeze(0))
                idx_cache.index_copy_(1, cache_position, idx_k.to(idx_cache.dtype))
            return comp_cache, idx_cache

        assert self.wgate is not None
        kv_buf = cache.compressor_kv_buf[self.layer_idx]
        score_buf = cache.compressor_score_buf[self.layer_idx]
        assert kv_buf is not None and score_buf is not None
        kv_buf.index_copy_(1, cache_position, self.wkv(hidden_states).float())
        score_buf.index_copy_(1, cache_position, self.wgate(hidden_states).float())

        seq_len = hidden_states.shape[1]
        num_valid_groups = cache.max_cache_len // self.ratio
        max_group_slot = comp_cache.shape[1] - 1
        # Stride by ratio so group indices in each slice are guaranteed strictly unique.
        for rem in range(min(self.ratio, seq_len)):
            p_slice = cache_position[rem:: self.ratio]
            raw_g = p_slice // self.ratio
            g_slice = raw_g.clamp(0, max_group_slot)
            ready = (((p_slice + 1) % self.ratio) == 0) & (raw_g < num_valid_groups)
            latent = self._pool_groups(kv_buf, score_buf, g_slice, cache.max_cache_len, hidden_states.dtype, attention_mask)
            g_pos = g_slice * self.ratio
            if cache.compress_cos is not None and cache.compress_sin is not None:
                cos = cache.compress_cos.index_select(0, g_pos)
                sin = cache.compress_sin.index_select(0, g_pos)
            else:
                cos, sin = rotary_emb(g_pos)
            new_kv = _apply_tail_rope(latent, cos.unsqueeze(0), sin.unsqueeze(0)).to(comp_cache.dtype)
            old_kv = comp_cache.index_select(1, g_slice)
            comp_cache.index_copy_(1, g_slice, torch.where(ready.view(1, -1, 1), new_kv, old_kv))
            if indexer is not None and idx_cache is not None:
                new_k = indexer.project_k(latent, cos.unsqueeze(0), sin.unsqueeze(0)).to(idx_cache.dtype)
                old_k = idx_cache.index_select(1, g_slice)
                idx_cache.index_copy_(1, g_slice, torch.where(ready.view(1, -1, 1), new_k, old_k))
        return comp_cache, idx_cache


class DeepSeekV41Indexer(nn.Module):
    """CSA2 sparse attention indexer with optional two-level candidate block pre-filtering."""

    def __init__(self, config: DeepSeekV41Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ratio = config.compress_ratios[layer_idx]
        self.n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.index_head_dim ** -0.5
        self.owns_k = layer_idx in config.kv_source_layer_ids
        self.is_candidate_source = layer_idx == config.candidate_source_layer_id
        self.uses_candidates = (
            0 <= config.candidate_source_layer_id < layer_idx
            and config.compress_ratios[layer_idx] == config.compress_ratios[config.candidate_source_layer_id]
        )
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size

        bs = config.fp8_block_size
        self.wq_b = Linear(config.q_lora_rank, self.n_heads * self.index_head_dim, block_size=bs)
        self.weights_proj = Linear(config.hidden_size, self.n_heads, block_size=bs)
        if self.owns_k:
            self.wk: Linear | None = Linear(config.head_dim, self.index_head_dim, block_size=bs)
            self.k_norm: RMSNorm | None = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps, zero_centered=False)
        else:
            self.wk = None
            self.k_norm = None

    def project_k(self, latent: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        assert self.wk is not None and self.k_norm is not None
        return _apply_tail_rope(self.k_norm(self.wk(latent)), cos, sin)

    def _select_candidate_blocks(self, index_score: torch.Tensor, compress_lens: torch.Tensor) -> torch.Tensor:
        width = index_score.shape[-1]
        bs = self.candidate_block_size
        pad = (-width) % bs
        scores = F.pad(index_score, (0, pad), value=float("-inf")) if pad else index_score
        num_blocks = scores.shape[-1] // bs
        scores = scores.reshape(*scores.shape[:-1], num_blocks, bs).amax(dim=-1)
        last = (compress_lens - 1) // bs
        block_ids = torch.arange(num_blocks, device=index_score.device, dtype=torch.long)
        scores = scores.masked_fill((block_ids == last) & (compress_lens > 0), float("inf"))
        k_blocks = min(self.candidate_topk_blocks, num_blocks)
        top = scores.topk(k_blocks, dim=-1)
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
        return keep.repeat_interleave(bs, dim=-1)[..., :width]

    def forward(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        index_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache_position: torch.Tensor,
        shared: _SharedAttentionState,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (topk_idxs [B, S, K], topk_valid [B, S, K]) over compressed KV slots."""
        bsz, seq_len, _ = hidden_states.shape
        t_comp = index_k.shape[1]
        device = hidden_states.device
        if t_comp == 0:
            return (
                torch.empty((bsz, seq_len, 0), dtype=torch.long, device=device),
                torch.empty((bsz, seq_len, 0), dtype=torch.bool, device=device),
            )

        q = self.wq_b(qr).reshape(bsz, seq_len, self.n_heads, self.index_head_dim)
        q = _apply_tail_rope(q, cos, sin)
        weights = self.weights_proj(hidden_states).float() * (self.softmax_scale * (self.n_heads ** -0.5))
        index_score = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
        index_score = (F.relu(index_score) * weights.unsqueeze(-1)).sum(dim=2)

        compress_lens = ((cache_position + 1) // self.ratio).view(1, seq_len, 1)
        slots = torch.arange(t_comp, device=device, dtype=torch.long)
        reachable = slots.view(1, 1, t_comp) < compress_lens
        if attention_mask is not None:
            group_end = slots * self.ratio + (self.ratio - 1)
            reachable = reachable & _gather_mask(attention_mask, group_end).unsqueeze(1)
        index_score = index_score.masked_fill(~reachable, float("-inf"))

        if self.is_candidate_source and self.candidate_topk_blocks > 0 and self.candidate_block_size > 0:
            shared.candidates = self._select_candidate_blocks(index_score, compress_lens)
        if self.uses_candidates and shared.candidates is not None:
            cand = shared.candidates
            index_score = index_score.masked_fill(~cand, float("-inf"))
            reachable = reachable & cand

        k = min(self.index_topk, t_comp)
        idxs = index_score.topk(k, dim=-1, sorted=False).indices
        valid = reachable.expand(bsz, seq_len, t_comp).gather(-1, idxs)
        return idxs, valid


class DeepSeekV41Attention(nn.Module):
    """CSA2 attention combining sliding window, shared compressed KV, sparse indexer, and sink."""

    def __init__(self, config: DeepSeekV41Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.o_groups = config.o_groups
        self.window_size = config.sliding_window
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.softmax_scale = self.head_dim ** -0.5

        bs = config.fp8_block_size
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.wq_a = Linear(config.hidden_size, self.q_lora_rank, block_size=bs)
        self.q_norm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps, zero_centered=False)
        self.wq_b = Linear(self.q_lora_rank, self.num_heads * self.head_dim, block_size=bs)
        self.wkv = Linear(config.hidden_size, self.head_dim, block_size=bs)
        self.kv_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=False)
        self.wo_a = Linear(self.num_heads * self.head_dim // self.o_groups, self.o_groups * self.o_lora_rank, block_size=bs)
        self.wo_b = Linear(self.o_groups * self.o_lora_rank, config.hidden_size, block_size=bs)

        self.compressor: DeepSeekV41Compressor | None = (
            DeepSeekV41Compressor(config, layer_idx) if layer_idx in config.kv_source_layer_ids else None
        )
        self.indexer: DeepSeekV41Indexer | None = (
            DeepSeekV41Indexer(config, layer_idx) if layer_idx in config.index_source_layer_ids else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        compress_rotary_emb: DeepSeekV41RotaryEmbedding,
        cache_position: torch.Tensor,
        shared: _SharedAttentionState,
        cache: DeepSeekV41Cache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        qr = self.q_norm(self.wq_a(hidden_states))
        q = self.wq_b(qr).reshape(bsz, seq_len, self.num_heads, self.head_dim)
        q = _apply_tail_rope(q, cos, sin)

        kv_cur = _apply_tail_rope(self.kv_norm(self.wkv(hidden_states)), cos, sin)
        if cache is not None:
            win_cache = cache.window_kv_cache[self.layer_idx]
            win_cache.index_copy_(1, cache_position, kv_cur.to(win_cache.dtype))
            win_src = win_cache
            win_slots = self.window_size
        else:
            win_src = kv_cur
            win_slots = min(seq_len, self.window_size)

        win_offsets = torch.arange(win_slots, device=device, dtype=torch.long)
        win_pos = cache_position.unsqueeze(-1) - (win_slots - 1) + win_offsets  # [S, win_slots]
        win_valid = ((win_pos >= 0) & (win_pos <= cache_position.unsqueeze(-1))).unsqueeze(0).expand(bsz, -1, -1)
        if attention_mask is not None:
            win_valid = win_valid & _gather_mask(attention_mask, win_pos)
        win_rows = win_src.index_select(1, win_pos.clamp(0, win_src.shape[1] - 1).reshape(-1)).view(
            bsz, seq_len, win_slots, self.head_dim
        )

        if self.compress_ratio > 0:
            if self.compressor is not None:
                if cache is not None:
                    comp_kv, idx_k = self.compressor.update_cache(
                        hidden_states, cache_position, cache, compress_rotary_emb, self.indexer, attention_mask
                    )
                    shared.compress_kv = comp_kv
                    if idx_k is not None:
                        shared.index_k = idx_k
                else:
                    latent, group_pos = self.compressor.forward_uncached(hidden_states, attention_mask)
                    if group_pos.numel() > 0:
                        g_cos, g_sin = compress_rotary_emb(group_pos)
                        g_cos, g_sin = g_cos.unsqueeze(0), g_sin.unsqueeze(0)
                        shared.compress_kv = _apply_tail_rope(latent, g_cos, g_sin)
                        if self.indexer is not None and self.indexer.owns_k:
                            shared.index_k = self.indexer.project_k(latent, g_cos, g_sin)
                    else:
                        shared.compress_kv = latent
                        if self.indexer is not None and self.indexer.owns_k:
                            shared.index_k = latent.new_empty((bsz, 0, self.indexer.index_head_dim))

            if self.indexer is not None:
                assert shared.index_k is not None
                shared.topk_idxs, shared.topk_valid = self.indexer(
                    hidden_states, qr, shared.index_k, cos, sin, cache_position, shared, attention_mask
                )

            assert shared.compress_kv is not None and shared.topk_idxs is not None and shared.topk_valid is not None
            if shared.topk_idxs.shape[-1] > 0:
                comp_rows = torch.gather(
                    shared.compress_kv,
                    1,
                    shared.topk_idxs.clamp_min(0).reshape(bsz, -1, 1).expand(-1, -1, self.head_dim),
                ).view(bsz, seq_len, -1, self.head_dim)
                rows = torch.cat((win_rows, comp_rows), dim=2)
                valid = torch.cat((win_valid, shared.topk_valid), dim=2)
            else:
                rows, valid = win_rows, win_valid
        else:
            rows, valid = win_rows, win_valid

        rows_f = rows.float()
        scores = torch.einsum("bmhd,bmtd->bmht", q.float(), rows_f) * self.softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
        sink = self.attn_sink.float().view(1, 1, self.num_heads, 1)
        smax = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        p = torch.exp(scores - smax)
        denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink - smax)
        o = (torch.einsum("bmht,bmtd->bmhd", p, rows_f) / denom).to(q.dtype)
        o = _apply_tail_rope(o, cos, sin, inverse=True)

        o = o.reshape(bsz, seq_len, self.o_groups, -1)
        w_oa = (
            dequantize_fp8(self.wo_a.weight, self.wo_a.weight_scale_inv, self.wo_a.block_size, o.dtype)
            if self.wo_a.weight_scale_inv is not None
            else self.wo_a.weight.to(o.dtype)
        )
        o = (
            torch.bmm(
                o.permute(2, 0, 1, 3).contiguous().reshape(self.o_groups, bsz * seq_len, -1),
                w_oa.view(self.o_groups, self.o_lora_rank, -1).transpose(1, 2),
            )
            .view(self.o_groups, bsz, seq_len, self.o_lora_rank)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
        return self.wo_b(o.flatten(2))


class DeepSeekV41MLP(nn.Module):
    """Shared expert SwiGLU MLP with optional DeepSeek-V4.1 activation clamping."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        swiglu_limit: float = 0.0,
        block_size: tuple[int, int] = (32, 32),
    ) -> None:
        super().__init__()
        self.w1 = Linear(hidden_size, intermediate_size, block_size=block_size)
        self.w2 = Linear(intermediate_size, hidden_size, block_size=block_size)
        self.w3 = Linear(hidden_size, intermediate_size, block_size=block_size)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0.0:
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = gate.clamp(max=self.swiglu_limit)
        return self.w2((F.silu(gate) * up).to(x.dtype))


class DeepSeekV41Gate(nn.Module):
    """DeepSeek-V4.1 MoE router supporting sqrtsoftplus, sigmoid, and softmax scoring."""

    def __init__(self, config: DeepSeekV41Config) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.scoring_func = config.scoring_func
        self.gate_temp = config.gate_temp
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        if self.weight.device.type != "meta":
            nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(hidden_states.float(), self.weight.float()) / self.gate_temp
        if self.scoring_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.scoring_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        top_k_index = (scores + self.e_score_correction_bias.float()).topk(self.top_k, dim=-1).indices
        top_k_weights = scores.gather(1, top_k_index)
        if self.norm_topk_prob and self.top_k > 1:
            top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return top_k_index, top_k_weights * self.routed_scaling_factor


class DeepSeekV41MoE(nn.Module):
    """DeepSeek-V4.1 routed + shared MoE layer reusing shared RoutedExperts."""

    def __init__(self, config: DeepSeekV41Config) -> None:
        super().__init__()
        self.gate = DeepSeekV41Gate(config)
        self.experts = RoutedExperts(
            config.n_routed_experts,
            config.hidden_size,
            config.moe_intermediate_size,
            block_size=config.fp8_block_size,
            swiglu_limit=config.swiglu_limit,
            weight_before_down=True,
        )
        self.shared_experts: DeepSeekV41MLP | None = (
            DeepSeekV41MLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                swiglu_limit=config.swiglu_limit,
                block_size=config.fp8_block_size,
            )
            if config.n_shared_experts > 0
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden)
        top_k_index, top_k_weights = self.gate(flat)
        out = self.experts(flat, top_k_index, top_k_weights)
        if self.shared_experts is not None:
            out = out + self.shared_experts(flat)
        return out.to(hidden_states.dtype).view(bsz, seq_len, hidden)


class DeepSeekV41DecoderLayer(nn.Module):
    """DeepSeek-V4.1 transformer block with Hyper-Connections, CSA2 attention, Engram, and MoE."""

    def __init__(self, config: DeepSeekV41Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm_eps = config.rms_norm_eps
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.compress_ratio = config.compress_ratios[layer_idx]

        self.self_attn = DeepSeekV41Attention(config, layer_idx)
        self.mlp = DeepSeekV41MoE(config)
        self.engram: DeepSeekV41Engram | None = None
        if layer_idx in config.engram_layer_ids:
            engram_idx = config.engram_layer_ids.index(layer_idx)
            self.engram = DeepSeekV41Engram(config, layer_idx, engram_idx, config.engram_num_embeddings[engram_idx])

        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def _hc_mixes(
        self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, hc_fn.float()) * rsqrt
        return _hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def _hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2
        )
        return y.to(x.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        compress_rotary_emb: DeepSeekV41RotaryEmbedding,
        cache_position: torch.Tensor,
        shared: _SharedAttentionState,
        cache: DeepSeekV41Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        engram_hash_ids: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = hidden_states
        if self.engram is not None:
            assert engram_hash_ids is not None
            x = self.engram(x, engram_hash_ids, engram_mask)

        residual = x
        attn_pre, attn_post, attn_comb = self._hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.attn_norm(self.hc_pre(x, pre_mix))
        x = self.self_attn(x, cos, sin, compress_rotary_emb, cache_position, shared, cache=cache, attention_mask=attention_mask)
        x = self._hc_post(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(self.hc_pre(x, attn_pre))
        x = self.mlp(x)
        x = self._hc_post(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


class DeepSeekV41Model(nn.Module):
    """DeepSeek-V4.1-Flash text transformer backbone without LM head."""

    def __init__(self, config: DeepSeekV41Config) -> None:
        super().__init__()
        self.config = config
        self.hc_mult = config.hc_mult
        self.has_compress_layers = any(r > 0 for r in config.compress_ratios)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([DeepSeekV41DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=False)
        self.window_rotary_emb = DeepSeekV41RotaryEmbedding(config.qk_rope_head_dim, config.rope_theta)
        self.compress_rotary_emb = DeepSeekV41RotaryEmbedding(
            config.qk_rope_head_dim,
            config.compress_rope_theta,
            rope_type=config.rope_type,
            factor=config.rope_scaling_factor,
            beta_fast=config.rope_beta_fast,
            beta_slow=config.rope_beta_slow,
            original_max_position_embeddings=config.rope_original_max_position_embeddings,
        )
        self.engram_hasher: DeepSeekV41NgramHasher | None = (
            DeepSeekV41NgramHasher(config) if config.engram_layer_ids else None
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: DeepSeekV41Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if cache_position is None:
            cache_position = torch.arange(seq_len, device=device, dtype=torch.long)

        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if self.engram_hasher is not None:
            engram_hashes = self.engram_hasher(input_ids, cache_position, cache=cache, attention_mask=attention_mask)
            if attention_mask is not None:
                engram_mask = _gather_mask(attention_mask, cache_position)

        if cache is not None:
            win_cos = cache.window_cos.index_select(0, cache_position).unsqueeze(0)
            win_sin = cache.window_sin.index_select(0, cache_position).unsqueeze(0)
        else:
            win_cos, win_sin = self.window_rotary_emb(cache_position)
            win_cos, win_sin = win_cos.unsqueeze(0), win_sin.unsqueeze(0)
        comp_cos, comp_sin = win_cos, win_sin
        if self.has_compress_layers:
            if cache is not None and cache.compress_cos is not None and cache.compress_sin is not None:
                comp_cos = cache.compress_cos.index_select(0, cache_position).unsqueeze(0)
                comp_sin = cache.compress_sin.index_select(0, cache_position).unsqueeze(0)
            else:
                comp_cos, comp_sin = self.compress_rotary_emb(cache_position)
                comp_cos, comp_sin = comp_cos.unsqueeze(0), comp_sin.unsqueeze(0)

        h = self.embed_tokens(input_ids).unsqueeze(2).expand(bsz, seq_len, self.hc_mult, -1).contiguous()
        pre_mix = input_ids.unsqueeze(-1).to(torch.float32) * 0.0 + (
            torch.arange(self.hc_mult, device=h.device) == 0
        ).to(torch.float32)
        shared = _SharedAttentionState()

        for layer_mod in self.layers:
            layer = cast(DeepSeekV41DecoderLayer, layer_mod)
            cos, sin = (comp_cos, comp_sin) if layer.compress_ratio > 0 else (win_cos, win_sin)
            layer_hashes = (
                engram_hashes[:, :, layer.engram.engram_idx, :]
                if layer.engram is not None and engram_hashes is not None
                else None
            )
            h, pre_mix = layer(
                h,
                pre_mix,
                cos,
                sin,
                self.compress_rotary_emb,
                cache_position,
                shared,
                cache=cache,
                attention_mask=attention_mask,
                engram_hash_ids=layer_hashes,
                engram_mask=engram_mask,
            )

        return self.norm(DeepSeekV41DecoderLayer.hc_pre(h, pre_mix))


class DeepSeekV41ForCausalLM(nn.Module):
    """DeepSeek-V4.1-Flash text causal language model with LM head."""

    def __init__(self, config: DeepSeekV41Config) -> None:
        super().__init__()
        self.config = config
        self.model = DeepSeekV41Model(config)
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
    ) -> DeepSeekV41Cache:
        """Allocates a static DeepSeekV41Cache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return DeepSeekV41Cache.allocate(
            self.config,
            batch_size,
            max_cache_len,
            device=dev,
            dtype=dt,
            window_rotary_emb=self.model.window_rotary_emb,
            compress_rotary_emb=self.model.compress_rotary_emb,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: DeepSeekV41Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(
            self.model(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask)
        )


def _normalize_hf_key(key: str) -> str | None:
    if key.startswith(("vision.", "model.vision.", "aligner.", "model.aligner.", "mtp.", "model.mtp.")):
        return None
    if key in ("image_start", "image_end", "image_newline", "model.image_start", "model.image_end", "model.image_newline"):
        return None
    if key.endswith((".rotary_emb.inv_freq", ".freqs_cis", ".gate.bias_vl")):
        return None

    if key in ("head.weight", "model.head.weight"):
        return "lm_head.weight"
    if key in ("head.scale", "head.weight_scale_inv", "model.head.scale", "model.head.weight_scale_inv"):
        return "lm_head.weight_scale_inv"
    if key in ("embed.weight", "model.embed.weight", "embed_tokens.weight"):
        return "model.embed_tokens.weight"
    if key == "norm.weight":
        return "model.norm.weight"
    if key.startswith("layers."):
        key = "model." + key

    key = key.replace(".attn.", ".self_attn.")
    key = key.replace(".ffn.", ".mlp.")
    key = key.replace(".gate.bias", ".gate.e_score_correction_bias")
    key = key.replace(".engram.embed.scale", ".engram.embed_scale_inv")
    key = key.replace(".engram.embed.weight_scale_inv", ".engram.embed_scale_inv")
    if key.endswith(".scale"):
        key = key[: -len(".scale")] + ".weight_scale_inv"
    return key


def _is_packed_fp4(tensor: torch.Tensor) -> bool:
    return tensor.dtype in (torch.int8, torch.uint8)


def _load_packed_experts(
    model: DeepSeekV41ForCausalLM,
    config: DeepSeekV41Config,
    source: TensorSource,
    expert_keys_by_layer: Mapping[int, set[str]],
    device: torch.device,
    dtype: torch.dtype | None,
) -> None:
    num_experts = config.n_routed_experts
    for layer_idx, keys in sorted(expert_keys_by_layer.items()):
        prefix = f"model.layers.{layer_idx}.mlp.experts"
        gu_bank: torch.Tensor | None = None
        down_bank: torch.Tensor | None = None
        gu_scale_bank: torch.Tensor | None = None
        down_scale_bank: torch.Tensor | None = None
        w1_rows = 0
        s1_rows = 0

        for e in range(num_experts):
            w1 = source.pop_tensor(f"{prefix}.{e}.w1.weight")
            w3 = source.pop_tensor(f"{prefix}.{e}.w3.weight")
            w2 = source.pop_tensor(f"{prefix}.{e}.w2.weight")
            s1_key = f"{prefix}.{e}.w1.weight_scale_inv"
            s3_key = f"{prefix}.{e}.w3.weight_scale_inv"
            s2_key = f"{prefix}.{e}.w2.weight_scale_inv"
            s1 = source.pop_tensor(s1_key) if s1_key in keys else None
            s3 = source.pop_tensor(s3_key) if s3_key in keys else None
            s2 = source.pop_tensor(s2_key) if s2_key in keys else None

            if _is_packed_fp4(w1) or _is_packed_fp4(w3) or _is_packed_fp4(w2):
                if s1 is None or s3 is None or s2 is None:
                    raise ValueError(f"Packed FP4 expert {prefix}.{e} is missing required scale tensor(s)")
            w1_t = cast_weight(w1, device, dtype)
            w3_t = cast_weight(w3, device, dtype)
            w2_t = cast_weight(w2, device, dtype)
            del w1, w3, w2

            if gu_bank is None:
                w1_rows = w1_t.shape[0]
                gu_bank = torch.empty((num_experts, w1_rows + w3_t.shape[0], w1_t.shape[1]), dtype=w1_t.dtype, device=device)
                down_bank = torch.empty((num_experts, w2_t.shape[0], w2_t.shape[1]), dtype=w2_t.dtype, device=device)
            assert down_bank is not None
            gu_bank[e, :w1_rows].copy_(w1_t)
            gu_bank[e, w1_rows:].copy_(w3_t)
            down_bank[e].copy_(w2_t)
            del w1_t, w3_t, w2_t

            if (s1 is None) != (s3 is None):
                raise ValueError(f"Asymmetric expert gate/up scale for {prefix}.{e}")
            if s1 is not None and s3 is not None:
                if gu_scale_bank is None:
                    if e > 0:
                        raise ValueError(f"Missing gate/up scale for expert {prefix}.0")
                    s1_rows = s1.shape[0]
                    gu_scale_bank = torch.empty(
                        (num_experts, s1_rows + s3.shape[0], s1.shape[1]), dtype=s1.dtype, device=device
                    )
                gu_scale_bank[e, :s1_rows].copy_(s1.to(device))
                gu_scale_bank[e, s1_rows:].copy_(s3.to(device))
            elif gu_scale_bank is not None:
                raise ValueError(f"Missing gate/up scale for expert {prefix}.{e}")

            if s2 is not None:
                if down_scale_bank is None:
                    if e > 0:
                        raise ValueError(f"Missing down scale for expert {prefix}.0")
                    down_scale_bank = torch.empty((num_experts, s2.shape[0], s2.shape[1]), dtype=s2.dtype, device=device)
                down_scale_bank[e].copy_(s2.to(device))
            elif down_scale_bank is not None:
                raise ValueError(f"Missing down scale for expert {prefix}.{e}")
            del s1, s3, s2

        assert gu_bank is not None and down_bank is not None
        set_module_tensor(model, f"{prefix}.gate_up_proj", gu_bank, optional_scale_attrs=_SCALE_ATTRS)
        set_module_tensor(model, f"{prefix}.down_proj", down_bank, optional_scale_attrs=_SCALE_ATTRS)
        if gu_scale_bank is not None:
            set_module_tensor(model, f"{prefix}.gate_up_proj_scale_inv", gu_scale_bank, optional_scale_attrs=_SCALE_ATTRS)
        if down_scale_bank is not None:
            set_module_tensor(model, f"{prefix}.down_proj_scale_inv", down_scale_bank, optional_scale_attrs=_SCALE_ATTRS)


def _load_stacked_experts(
    model: DeepSeekV41ForCausalLM,
    source: TensorSource,
    stacked_keys_by_layer: Mapping[int, set[str]],
    device: torch.device,
    dtype: torch.dtype | None,
) -> None:
    for layer_idx, keys in sorted(stacked_keys_by_layer.items()):
        mlp_prefix = f"model.layers.{layer_idx}.mlp"
        exp_prefix = f"{mlp_prefix}.experts"
        w1 = source.pop_tensor(f"{mlp_prefix}.w1")
        w3 = source.pop_tensor(f"{mlp_prefix}.w3")
        w2 = source.pop_tensor(f"{mlp_prefix}.w2")
        s1 = source.pop_tensor(f"{mlp_prefix}.w1_scale") if f"{mlp_prefix}.w1_scale" in keys else None
        s3 = source.pop_tensor(f"{mlp_prefix}.w3_scale") if f"{mlp_prefix}.w3_scale" in keys else None
        s2 = source.pop_tensor(f"{mlp_prefix}.w2_scale") if f"{mlp_prefix}.w2_scale" in keys else None

        if _is_packed_fp4(w1) or _is_packed_fp4(w3) or _is_packed_fp4(w2):
            if s1 is None or s3 is None or s2 is None:
                raise ValueError(f"Packed FP4 stacked experts for {mlp_prefix} are missing required scale tensor(s)")
        gu_bank = torch.cat((w1, w3), dim=1)
        del w1, w3
        set_module_tensor(model, f"{exp_prefix}.gate_up_proj", cast_weight(gu_bank, device, dtype), optional_scale_attrs=_SCALE_ATTRS)
        del gu_bank
        set_module_tensor(model, f"{exp_prefix}.down_proj", cast_weight(w2, device, dtype), optional_scale_attrs=_SCALE_ATTRS)
        del w2
        if (s1 is None) != (s3 is None):
            raise ValueError(f"Asymmetric stacked expert gate/up scale for {mlp_prefix}")
        if s1 is not None and s3 is not None:
            set_module_tensor(
                model,
                f"{exp_prefix}.gate_up_proj_scale_inv",
                torch.cat((s1, s3), dim=1).to(device),
                optional_scale_attrs=_SCALE_ATTRS,
            )
        if s2 is not None:
            set_module_tensor(model, f"{exp_prefix}.down_proj_scale_inv", s2.to(device), optional_scale_attrs=_SCALE_ATTRS)


def load_deepseek_v41_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: DeepSeekV41Config | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
    engram_token_map: Sequence[int] | None = None,
) -> DeepSeekV41ForCausalLM:
    """Loads a DeepSeekV41ForCausalLM from HF/fixture safetensors shards or an in-memory mapping."""
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = DeepSeekV41Config.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = DeepSeekV41ForCausalLM(config)

    model.model.window_rotary_emb = DeepSeekV41RotaryEmbedding(config.qk_rope_head_dim, config.rope_theta).to(dev)
    model.model.compress_rotary_emb = DeepSeekV41RotaryEmbedding(
        config.qk_rope_head_dim,
        config.compress_rope_theta,
        rope_type=config.rope_type,
        factor=config.rope_scaling_factor,
        beta_fast=config.rope_beta_fast,
        beta_slow=config.rope_beta_slow,
        original_max_position_embeddings=config.rope_original_max_position_embeddings,
    ).to(dev)
    if model.model.engram_hasher is not None:
        model.model.engram_hasher.init_buffers(dev, token_map=engram_token_map)

    source = open_tensor_source(path_or_tensors, _normalize_hf_key)
    del path_or_tensors
    try:
        all_keys = source.keys()
        direct_keys: list[str] = []
        expert_keys_by_layer: dict[int, set[str]] = {}
        stacked_keys_by_layer: dict[int, set[str]] = {}
        for key in all_keys:
            m = _EXPERT_KEY_RE.match(key)
            if m is not None:
                expert_keys_by_layer.setdefault(int(m.group(1)), set()).add(key)
                continue
            sm = _STACKED_EXPERT_KEY_RE.match(key)
            if sm is not None:
                stacked_keys_by_layer.setdefault(int(sm.group(1)), set()).add(key)
                continue
            direct_keys.append(key)

        loaded: set[str] = set()
        for key in direct_keys:
            target_dtype = None if key.endswith(_FP32_PRESERVE_SUFFIXES) else dtype
            raw = source.pop_tensor(key)
            set_module_tensor(model, key, cast_weight(raw, dev, target_dtype), optional_scale_attrs=_SCALE_ATTRS)
            del raw
            loaded.add(key)

        if expert_keys_by_layer:
            _load_packed_experts(model, config, source, expert_keys_by_layer, dev, dtype)
        if stacked_keys_by_layer:
            _load_stacked_experts(model, source, stacked_keys_by_layer, dev, dtype)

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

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

"""Pure-PyTorch Qwen4 MoE text model compatible with Hugging Face safetensors.

Expresses the full Qwen4 text architecture (GatedDeltaNet linear attention,
QSA-indexed GQA full attention, Per-Layer N-gram Embeddings, hyper-connections,
and Sparse MoE with optional block-scaled FP8 weights) in standard ATen ops.
Compiles with ``torch.compile(..., fullgraph=True)`` on prefill, single-token
decode, and training forward+backward across CPU, CUDA, and torch_vxpu.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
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
from .layers import (
    Linear as Linear,
    RMSNorm as RMSNorm,
    RotaryEmbedding as RotaryEmbedding,
    SwiGLUMLP as SwiGLUMLP,
    apply_rotary_pos_emb as apply_rotary_pos_emb,
    dequantize_fp8 as dequantize_fp8,
    fp8_linear,
)

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
})
_SKIP_PREFIXES: tuple[str, ...] = ("model.visual.", "visual.", "mtp.", "model.mtp.")
_NGRAM_SHARD_RE = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
_EXPERT_WEIGHT_RE = re.compile(
    r"^(.+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)
_QWEN4_SCALE_ATTRS: frozenset[str] = DEFAULT_SCALE_ATTRS | frozenset({
    "gate_up_proj_scale_inv",
    "down_proj_scale_inv",
})
_SOLVE_TRIANGULAR = cast(Callable[..., torch.Tensor], getattr(torch.linalg, "solve_triangular"))
_GROUPED_MM = cast(Callable[..., torch.Tensor], getattr(F, "grouped_mm"))


@dataclass(frozen=True)
class Qwen4Config:
    """Architecture settings parsed from a Hugging Face Qwen4 config.json."""

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0
    layer_types: tuple[str, ...] = ()
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str = "silu"
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_experts: int = 512
    num_experts_per_tok: int = 10
    norm_topk_prob: bool = True
    hc_count: int = 4
    hc_lowrank: int = 320
    ple_layer_ids: tuple[int, ...] = ()
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    seed: int = 1234
    indexer_n_heads: int | None = None
    indexer_kv_heads: int | None = None
    indexer_head_dim: int | None = None
    indexer_budget: int | None = None
    indexer_compress_ratio: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    fp8_block_size: tuple[int, int] = (128, 128)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not self.layer_types:
            default_types = tuple(
                "linear_attention" if (i + 1) % 4 else "full_attention" for i in range(self.num_hidden_layers)
            )
            object.__setattr__(self, "layer_types", default_types)
        elif len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) must equal num_hidden_layers ({self.num_hidden_layers})"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Qwen4Config:
        """Parses a Hugging Face config dictionary (with or without nested text_config)."""
        text_obj = raw.get("text_config")
        text: Mapping[str, Any] = cast(Mapping[str, Any], text_obj) if isinstance(text_obj, Mapping) else raw
        for key, src in (("model_type", raw), ("model_type", text)):
            mt = src.get(key)
            if mt is not None and str(mt) not in _SUPPORTED_MODEL_TYPES:
                raise ValueError(f"Unsupported Qwen4 model_type: {mt!r}")

        derived = {"head_dim", "rope_theta", "partial_rotary_factor", "layer_types", "output_gate_type",
                   "ple_layer_ids", "ple_embed_dim", "eos_token_id", "pad_token_id", "tie_word_embeddings",
                   "fp8_block_size", "dtype"}
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name in derived or f.name not in text or text[f.name] is None:
                continue
            val = text[f.name]
            if isinstance(f.default, bool):
                kwargs[f.name] = bool(val)
            elif isinstance(f.default, int):
                kwargs[f.name] = int(val)
            elif isinstance(f.default, float):
                kwargs[f.name] = float(val)
            elif isinstance(f.default, str):
                kwargs[f.name] = str(val)
            else:
                kwargs[f.name] = int(val)

        hidden_size = int(kwargs.get("hidden_size", cls.hidden_size))
        num_heads = int(kwargs.get("num_attention_heads", cls.num_attention_heads))
        num_layers = int(kwargs.get("num_hidden_layers", cls.num_hidden_layers))
        kwargs["head_dim"] = int(text.get("head_dim") or (hidden_size // num_heads))
        kwargs["ple_embed_dim"] = int(text.get("ple_embed_dim") or hidden_size)
        kwargs["output_gate_type"] = str(text.get("output_gate_type") or kwargs.get("hidden_act", cls.hidden_act))
        kwargs["tie_word_embeddings"] = bool(text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)))

        rope_obj = text.get("rope_parameters")
        rope: Mapping[str, Any] = cast(Mapping[str, Any], rope_obj) if isinstance(rope_obj, Mapping) else {}
        kwargs["rope_theta"] = float(rope.get("rope_theta", text.get("rope_theta", cls.rope_theta)))
        kwargs["partial_rotary_factor"] = float(
            rope.get("partial_rotary_factor", text.get("partial_rotary_factor", cls.partial_rotary_factor))
        )

        raw_types = text.get("layer_types")
        if raw_types is None:
            interval = int(text.get("full_attention_interval", 4))
            kwargs["layer_types"] = tuple(
                "linear_attention" if (i + 1) % interval else "full_attention" for i in range(num_layers)
            )
        else:
            kwargs["layer_types"] = tuple(
                "full_attention" if str(t) in ("full_attention", "indexed_attention", "qwen_sparse_attention")
                else str(t)
                for t in cast(list[Any], raw_types)
            )

        raw_ple = text.get("ple_layer_ids")
        kwargs["ple_layer_ids"] = tuple(sorted({int(i) for i in cast(list[Any], raw_ple)})) if raw_ple else ()

        eos_raw = text.get("eos_token_id", raw.get("eos_token_id"))
        if isinstance(eos_raw, list):
            eos_list = cast(list[Any], eos_raw)
            kwargs["eos_token_id"] = int(eos_list[0]) if eos_list else None
        else:
            kwargs["eos_token_id"] = int(eos_raw) if eos_raw is not None else None
        pad_raw = text.get("pad_token_id", raw.get("pad_token_id"))
        kwargs["pad_token_id"] = int(pad_raw) if pad_raw is not None else None

        qc_obj = text.get("quantization_config") or raw.get("quantization_config")
        if isinstance(qc_obj, Mapping):
            wbs = cast(Mapping[str, Any], qc_obj).get("weight_block_size")
            if isinstance(wbs, (list, tuple)):
                wbs_seq = cast(list[Any] | tuple[Any, ...], wbs)
                if len(wbs_seq) == 2:
                    kwargs["fp8_block_size"] = (int(wbs_seq[0]), int(wbs_seq[1]))

        dtype_name = str(text.get("dtype") or text.get("torch_dtype") or raw.get("dtype") or raw.get("torch_dtype") or "bfloat16")
        kwargs["dtype"] = HF_DTYPES.get(dtype_name, torch.bfloat16)
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> Qwen4Config:
        """Loads a Qwen4Config from a config.json file or model directory."""
        cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else os.fspath(path)
        with open(cfg_path, encoding="utf-8") as f:
            return cls.from_dict(cast(Mapping[str, Any], json.load(f)))


def _dequant_expert_weight(
    weight: torch.Tensor, scale_inv: torch.Tensor, bn: int, bk: int, split_halves: bool, dtype: torch.dtype
) -> torch.Tensor:
    if split_halves:
        wg, wu = weight.chunk(2, dim=-2)
        sg, su = scale_inv.chunk(2, dim=-2)
        return torch.cat((dequantize_fp8(wg, sg, (bn, bk), dtype), dequantize_fp8(wu, su, (bn, bk), dtype)), dim=-2)
    return dequantize_fp8(weight, scale_inv, (bn, bk), dtype)


class _FP8BatchedMMFunction(torch.autograd.Function):
    """Batched matmul with frozen FP8 experts that saves only compact FP8 tensors and indices."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_inv: torch.Tensor,
        expert_ids: torch.Tensor,
        bn: int,
        bk: int,
        split_halves: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight, scale_inv, expert_ids)
        ctx.bn = bn
        ctx.bk = bk
        ctx.split_halves = split_halves
        w = _dequant_expert_weight(weight[expert_ids], scale_inv[expert_ids], bn, bk, split_halves, x.dtype)
        return torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None]:
        grad_out = grad_outputs[0]
        weight, scale_inv, expert_ids = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ctx.saved_tensors)
        w = _dequant_expert_weight(
            weight[expert_ids], scale_inv[expert_ids], int(ctx.bn), int(ctx.bk), bool(ctx.split_halves), grad_out.dtype
        )
        grad_x = torch.bmm(grad_out.unsqueeze(1), w).squeeze(1)
        return grad_x, None, None, None, None, None, None


class _FP8GroupedMMFunction(torch.autograd.Function):
    """Grouped matmul with frozen FP8 experts that recomputes dequantization during backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_inv: torch.Tensor,
        offsets: torch.Tensor,
        bn: int,
        bk: int,
        split_halves: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight, scale_inv, offsets)
        ctx.bn = bn
        ctx.bk = bk
        ctx.split_halves = split_halves
        w = _dequant_expert_weight(weight, scale_inv, bn, bk, split_halves, x.dtype)
        return _GROUPED_MM(x, w.transpose(1, 2), offs=offsets)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None]:
        grad_out = grad_outputs[0]
        weight, scale_inv, offsets = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ctx.saved_tensors)
        w = _dequant_expert_weight(weight, scale_inv, int(ctx.bn), int(ctx.bk), bool(ctx.split_halves), grad_out.dtype)
        grad_x = _GROUPED_MM(grad_out.contiguous(), w, offs=offsets)
        return grad_x, None, None, None, None, None, None


_FP8_BMM_APPLY = cast(Callable[..., torch.Tensor], getattr(_FP8BatchedMMFunction, "apply"))
_FP8_GROUPED_MM_APPLY = cast(Callable[..., torch.Tensor], getattr(_FP8GroupedMMFunction, "apply"))


class RMSNormGated(nn.Module):
    """RMSNorm followed by SiLU or sigmoid gating used in GatedDeltaNet."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "silu") -> None:
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = hidden_states.float()
        h = self.weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)).to(hidden_states.dtype)
        act = F.silu(gate.float()) if self.activation == "silu" else torch.sigmoid(gate.float())
        return (h * act).to(hidden_states.dtype)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-ATen chunked gated delta rule for prefill and training."""
    dtype = query.dtype
    bsz, seq_len, _, k_dim = key.shape
    num_v, v_dim = value.shape[-2:]

    q = _l2norm(query.transpose(1, 2).float()) * (k_dim ** -0.5)
    k = _l2norm(key.transpose(1, 2).float())
    v, b, decay = value.transpose(1, 2).float(), beta.transpose(1, 2).float(), g.transpose(1, 2).float()

    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    pad = num_chunks * chunk_size - seq_len
    if pad > 0:
        q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        b, decay = F.pad(b, (0, pad)), F.pad(decay, (0, pad))

    v_beta = (v * b.unsqueeze(-1)).reshape(bsz, num_v, num_chunks, chunk_size, v_dim)
    k_beta = (k * b.unsqueeze(-1)).reshape(bsz, num_v, num_chunks, chunk_size, k_dim)
    q = q.reshape(bsz, num_v, num_chunks, chunk_size, k_dim)
    k = k.reshape(bsz, num_v, num_chunks, chunk_size, k_dim)
    decay = decay.reshape(bsz, num_v, num_chunks, chunk_size)

    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = decay.cumsum(dim=3)
    pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra_attn = (q @ k.transpose(-1, -2)) * pairwise
    new_v = _SOLVE_TRIANGULAR(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = _SOLVE_TRIANGULAR(ut_system, k_beta * cum.exp().unsqueeze(-1), upper=False, unitriangular=True)

    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()

    state = (
        torch.zeros((bsz, num_v, k_dim, v_dim), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float()
    )
    chunks: list[torch.Tensor] = []
    for i in range(num_chunks):
        v_new = new_v[:, :, i] - k_cumdecay[:, :, i] @ state
        chunks.append(q[:, :, i] @ state + intra_attn[:, :, i] @ v_new)
        decay_i = chunk_decay.select(2, i).reshape(bsz, num_v, 1, 1)
        state = state * decay_i + k[:, :, i].transpose(-1, -2) @ v_new

    out = torch.stack(chunks, dim=2).reshape(bsz, num_v, num_chunks * chunk_size, v_dim)
    return out[:, :, :seq_len].transpose(1, 2).to(dtype), state


def _recurrent_gated_delta_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token recurrent gated delta update for cached decode."""
    bsz, _, num_v, k_dim = key.shape
    v_dim = value.shape[-1]
    q_t = _l2norm(query[:, 0].float()) * (k_dim ** -0.5)
    k_t, v_t = _l2norm(key[:, 0].float()), value[:, 0].float()
    beta_t = beta[:, 0].float().unsqueeze(-1)
    decay_t = g[:, 0].float().exp()[..., None, None]

    state = (
        torch.zeros((bsz, num_v, k_dim, v_dim), dtype=torch.float32, device=q_t.device)
        if initial_state is None
        else initial_state.float()
    )
    state = state * decay_t
    delta = (v_t - (state * k_t.unsqueeze(-1)).sum(dim=-2)) * beta_t
    state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    return (state * q_t.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(query.dtype), state


@dataclass
class Qwen4Cache:
    """Static preallocated cache for KV, indexer keys, conv states, recurrent states, and PLE."""

    max_cache_len: int
    eos_token_id: int
    k_cache: list[torch.Tensor | None]
    v_cache: list[torch.Tensor | None]
    indexer_k_cache: list[torch.Tensor | None]
    conv_states: list[torch.Tensor | None]
    recurrent_states: list[torch.Tensor | None]
    ple_conv_states: list[torch.Tensor | None]
    ple_token_states: list[torch.Tensor | None]

    @classmethod
    def allocate(
        cls,
        config: Qwen4Config,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Qwen4Cache:
        """Allocates zeroed static cache buffers for all layers."""
        dev = torch.device(device)
        eos = config.eos_token_id if config.eos_token_id is not None else 0
        conv_dim = (
            config.linear_num_key_heads * config.linear_key_head_dim * 2
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        ple_conv_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        ple_set = set(config.ple_layer_ids)
        is_lin = [t == "linear_attention" for t in config.layer_types]
        n = len(is_lin)

        cache = cls(
            max_cache_len=max_cache_len,
            eos_token_id=eos,
            k_cache=[None if lin else torch.zeros((batch_size, config.num_key_value_heads, max_cache_len, config.head_dim), dtype=dtype, device=dev) for lin in is_lin],
            v_cache=[None if lin else torch.zeros((batch_size, config.num_key_value_heads, max_cache_len, config.head_dim), dtype=dtype, device=dev) for lin in is_lin],
            indexer_k_cache=[
                None if (lin or config.indexer_head_dim is None)
                else torch.zeros((batch_size, max_cache_len, config.indexer_head_dim), dtype=dtype, device=dev)
                for lin in is_lin
            ],
            conv_states=[torch.zeros((batch_size, conv_dim, config.linear_conv_kernel_dim), dtype=dtype, device=dev) if lin else None for lin in is_lin],
            recurrent_states=[
                torch.zeros(
                    (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim),
                    dtype=torch.float32,
                    device=dev,
                ) if lin else None
                for lin in is_lin
            ],
            ple_conv_states=[
                torch.zeros((batch_size, config.hc_count * config.hidden_size, ple_conv_len), dtype=dtype, device=dev)
                if (i + 1) in ple_set else None
                for i in range(n)
            ],
            ple_token_states=[
                torch.full((batch_size, config.ngram_size - 1), eos, dtype=torch.long, device=dev)
                if (i + 1) in ple_set else None
                for i in range(n)
            ],
        )
        if not torch.compiler.is_compiling():
            dynamo = getattr(torch, "_dynamo", None)
            mark_static = cast(Callable[[torch.Tensor], None] | None, getattr(dynamo, "mark_static_address", None))
            if mark_static is not None:
                for group in (
                    cache.k_cache,
                    cache.v_cache,
                    cache.indexer_k_cache,
                    cache.conv_states,
                    cache.recurrent_states,
                    cache.ple_conv_states,
                    cache.ple_token_states,
                ):
                    for t in group:
                        if t is not None:
                            mark_static(t)
        return cache

    def reset(self) -> None:
        """Clears all cached states in-place for a fresh sequence."""
        for group in (self.k_cache, self.v_cache, self.indexer_k_cache, self.conv_states, self.recurrent_states, self.ple_conv_states):
            for t in group:
                if t is not None:
                    t.zero_()
        for t in self.ple_token_states:
            if t is not None:
                t.fill_(self.eos_token_id)


class GatedDeltaNet(nn.Module):
    """Linear attention layer combining causal depthwise conv1d and gated delta recurrence."""

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_k_heads, self.num_v_heads = config.linear_num_key_heads, config.linear_num_value_heads
        self.head_k_dim, self.head_v_dim = config.linear_key_head_dim, config.linear_value_head_dim
        self.key_dim, self.value_dim = self.num_k_heads * self.head_k_dim, self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim

        bs = config.fp8_block_size
        self.in_proj_qkv = Linear(config.hidden_size, self.conv_dim, block_size=bs)
        self.in_proj_z = Linear(config.hidden_size, self.value_dim, block_size=bs)
        self.in_proj_b = Linear(config.hidden_size, self.num_v_heads, block_size=bs)
        self.in_proj_a = Linear(config.hidden_size, self.num_v_heads, block_size=bs)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel_size, groups=self.conv_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=config.output_gate_type)
        self.out_proj = Linear(self.value_dim, config.hidden_size, block_size=bs)

    def forward(
        self, hidden_states: torch.Tensor, cache: Qwen4Cache | None = None, token_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if token_mask is not None:
            hidden_states = hidden_states * token_mask[:, :, None].to(hidden_states.dtype)

        bsz, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        b, a = self.in_proj_b(hidden_states), self.in_proj_a(hidden_states)

        if cache is not None:
            conv_state = cache.conv_states[self.layer_idx]
            assert conv_state is not None
            full_conv = torch.cat((conv_state, mixed_qkv), dim=-1)
            conv_state.copy_(full_conv[:, :, -self.conv_kernel_size :])
            conv_out = F.conv1d(full_conv[:, :, 1:].to(self.conv1d.weight.dtype), self.conv1d.weight, None, padding=0, groups=self.conv_dim)
        else:
            conv_out = F.conv1d(
                mixed_qkv.to(self.conv1d.weight.dtype), self.conv1d.weight, None, padding=self.conv_kernel_size - 1, groups=self.conv_dim
            )[:, :, :seq_len]
        mixed_qkv = F.silu(conv_out).to(hidden_states.dtype).transpose(1, 2)

        q_flat, k_flat, v_flat = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = q_flat.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        key = k_flat.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        value = v_flat.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        repeat = self.num_v_heads // self.num_k_heads
        if repeat > 1:
            query, key = query.repeat_interleave(repeat, dim=2), key.repeat_interleave(repeat, dim=2)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        init_state = cache.recurrent_states[self.layer_idx] if cache is not None else None
        step_fn = _recurrent_gated_delta_step if seq_len == 1 else _chunk_gated_delta_rule
        attn_out, last_state = step_fn(query, key, value, g, beta, init_state)

        if cache is not None:
            rec_state = cache.recurrent_states[self.layer_idx]
            assert rec_state is not None
            rec_state.copy_(last_state)

        normed = self.norm(attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(normed.reshape(bsz, seq_len, self.value_dim))


class IndexerSelector(nn.Module):
    """Static-shape QSA block selector that builds a boolean token mask."""

    def __init__(self, index_head_dim: int, token_budget: int, compress_ratio: int) -> None:
        super().__init__()
        self.index_head_dim = index_head_dim
        self.compress_ratio = compress_ratio
        self.block_topk = token_budget // compress_ratio

    def forward(
        self,
        q: torch.Tensor,
        raw_keys: torch.Tensor,
        k_layernorm: RMSNorm,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = q.shape[:2]
        kv_len, ratio, device = raw_keys.shape[1], self.compress_ratio, q.device
        num_blocks = kv_len // ratio

        if num_blocks > 0:
            keys = raw_keys[:, : num_blocks * ratio].view(bsz, num_blocks, ratio, self.index_head_dim)
            pooled = k_layernorm(keys.float().mean(dim=2).to(raw_keys.dtype))
            block_keys = apply_rotary_pos_emb(
                pooled.unsqueeze(2), full_cos[:, : num_blocks * ratio : ratio], full_sin[:, : num_blocks * ratio : ratio], unsqueeze_dim=2
            ).squeeze(2)
            scores = torch.relu(torch.einsum("bshd,bnd->bsnh", q.float(), block_keys.float())).sum(dim=-1) / math.sqrt(self.index_head_dim)

            num_complete = (cache_position + 1) // ratio
            complete = torch.arange(num_blocks, device=device)[None, :] < num_complete[:, None]
            scores = torch.where(complete[None], scores, scores.new_full((), -1.0))
            top = scores.topk(min(self.block_topk, num_blocks), dim=-1)
            selected = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top.indices, top.values >= 0).repeat_interleave(ratio, dim=-1)
            if selected.shape[-1] < kv_len:
                selected = F.pad(selected, (0, kv_len - selected.shape[-1]), value=False)
        else:
            num_complete = torch.zeros_like(cache_position)
            selected = torch.zeros((bsz, seq_len, kv_len), dtype=torch.bool, device=device)

        slots = torch.arange(kv_len, device=device)
        tail = (slots[None, :] >= (num_complete * ratio)[:, None]) & (slots[None, :] <= cache_position[:, None])
        return (selected | tail[None]).unsqueeze(1)


class QSAIndexer(nn.Module):
    """Projects QSA indexer queries and keys and selects sparse attention blocks."""

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        assert config.indexer_n_heads is not None and config.indexer_kv_heads is not None
        assert config.indexer_head_dim is not None and config.indexer_budget is not None
        assert config.indexer_compress_ratio is not None
        self.layer_idx = layer_idx
        self.index_n_heads, self.index_kv_heads, self.index_head_dim = (
            config.indexer_n_heads, config.indexer_kv_heads, config.indexer_head_dim
        )
        self.index_qk_proj = Linear(
            config.hidden_size, (self.index_n_heads + self.index_kv_heads) * self.index_head_dim, block_size=config.fp8_block_size
        )
        self.q_layernorm = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.selector = IndexerSelector(self.index_head_dim, config.indexer_budget, config.indexer_compress_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        cache_position: torch.Tensor,
        cache: Qwen4Cache | None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qk = self.index_qk_proj(hidden_states).view(bsz, seq_len, self.index_n_heads + self.index_kv_heads, self.index_head_dim)
        q, token_k = torch.split(qk, [self.index_n_heads, self.index_kv_heads], dim=2)
        q = apply_rotary_pos_emb(self.q_layernorm(q), cur_cos, cur_sin, unsqueeze_dim=2)
        raw_keys = token_k.squeeze(2)

        if cache is not None:
            idx_cache = cache.indexer_k_cache[self.layer_idx]
            assert idx_cache is not None
            idx_cache.index_copy_(1, cache_position, raw_keys.to(idx_cache.dtype))
            raw_keys = idx_cache
        return self.selector(q, raw_keys, self.k_layernorm, full_cos, full_sin, cache_position)


class FullAttention(nn.Module):
    """Grouped-query full attention with output gating and optional QSA indexer."""

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim, self.scaling = config.head_dim, config.head_dim ** -0.5

        bs, bias = config.fp8_block_size, config.attention_bias
        self.q_proj = Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=bias, block_size=bs)
        self.k_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias, block_size=bs)
        self.v_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias, block_size=bs)
        self.o_proj = Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias, block_size=bs)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer: QSAIndexer | None = QSAIndexer(config, layer_idx) if config.indexer_n_heads is not None else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        causal_mask: torch.Tensor,
        cache_position: torch.Tensor,
        cache: Qwen4Cache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        attn_mask = (
            causal_mask & self.indexer(hidden_states, cur_cos, cur_sin, full_cos, full_sin, cache_position, cache)
            if self.indexer is not None
            else causal_mask
        )

        query, gate = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(bsz, seq_len, self.num_heads * self.head_dim)
        query = apply_rotary_pos_emb(self.q_norm(query).transpose(1, 2), cur_cos, cur_sin)
        key = apply_rotary_pos_emb(
            self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2),
            cur_cos,
            cur_sin,
        )
        value = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            k_cache, v_cache = cache.k_cache[self.layer_idx], cache.v_cache[self.layer_idx]
            assert k_cache is not None and v_cache is not None
            k_cache.index_copy_(2, cache_position, key.to(k_cache.dtype))
            v_cache.index_copy_(2, cache_position, value.to(v_cache.dtype))
            key, value, query = k_cache, v_cache, query.to(k_cache.dtype)

        if self.num_kv_groups > 1:
            kv_len = key.shape[2]
            key = key[:, :, None].expand(bsz, self.num_kv_heads, self.num_kv_groups, kv_len, self.head_dim).reshape(bsz, self.num_heads, kv_len, self.head_dim)
            value = value[:, :, None].expand(bsz, self.num_kv_heads, self.num_kv_groups, kv_len, self.head_dim).reshape(bsz, self.num_heads, kv_len, self.head_dim)

        has_valid = attn_mask.any(dim=-1, keepdim=True)
        safe_mask = attn_mask | ~has_valid
        attn_out = F.scaled_dot_product_attention(query, key, value, attn_mask=safe_mask, scale=self.scaling)
        attn_out = torch.where(has_valid, attn_out, torch.zeros_like(attn_out))
        return self.o_proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim) * torch.sigmoid(gate))


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(v: int) -> int:
    v = (v + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _next_primes(start: int, count: int) -> list[int]:
    primes: list[int] = []
    n = max(2, start)
    while len(primes) < count:
        if n == 2 or (n % 2 != 0 and all(n % d != 0 for d in range(3, math.isqrt(n) + 1, 2))):
            primes.append(n)
        n += 1
    return primes


class TableEmbedding(nn.Module):
    """Embedding table supporting both BF16/FP32 and FP8 with per-tensor weight_scale."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.weight_scale: nn.Parameter | None = None

    def forward(self, indices: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        if self.weight_scale is not None:
            # Index through uint8 so FP8 row gathers run on every backend without custom ops.
            rows = torch.index_select(self.weight.view(torch.uint8), 0, indices.reshape(-1))
            rows = rows.view(self.weight.dtype).to(target_dtype) * self.weight_scale.to(target_dtype)
            return rows.view(*indices.shape, self.embedding_dim)
        return F.embedding(indices, self.weight).to(target_dtype)


class NGramEmbedding(nn.Module):
    """Hashed multi-order token n-gram embedding table for Per-Layer Embeddings."""

    layer_multipliers: torch.Tensor
    ngram_heads_vocab_sizes: torch.Tensor
    ngram_heads_offsets: torch.Tensor

    def __init__(self, config: Qwen4Config, layer_idx: int, ple_layer_index: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ple_layer_index = ple_layer_index
        self.config = config
        self.ngram_size = config.ngram_size
        self.context_len = config.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.eos_token_id = config.eos_token_id if config.eos_token_id is not None else 0

        self.init_buffers(torch.device("cpu"))
        total = int(self.ngram_heads_vocab_sizes.sum().item())
        padded = math.ceil(total / config.make_ngram_vocab_size_divisible_by) * config.make_ngram_vocab_size_divisible_by
        self.ngram_embedding = TableEmbedding(padded, config.ple_embed_dim // self.ngram_heads)

    def init_buffers(self, device: torch.device) -> None:
        """Populates deterministic hash multipliers, prime head sizes, and row offsets."""
        cfg = self.config
        half_bound = max(1, (((1 << 63) - 1) // max(cfg.vocab_size, 1)) // 2)
        base_seed = cfg.seed + 10007 * self.ple_layer_index
        mults = [2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(self.ngram_size)]
        sizes = _next_primes(cfg.ngram_vocab_size_base, (self.ple_layer_index + 1) * self.ngram_heads)[self.ple_layer_index * self.ngram_heads :]
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        self.register_buffer("layer_multipliers", torch.tensor(mults, dtype=torch.long, device=device))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long, device=device))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long, device=device))

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        bsz, seq_len = token_ids.shape
        pos = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_pos = torch.where(token_ids == self.eos_token_id, pos, -1)
        prev_eos = torch.cat((eos_pos.new_full((bsz, 1), -1), torch.cummax(eos_pos, dim=1).values[:, :-1]), dim=1)
        src_pos = pos - shift
        shifted = token_ids.gather(dim=1, index=src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1))
        valid = ((pos.unsqueeze(0) - (prev_eos + 1)) >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(self, input_ids: torch.Tensor, cache: Qwen4Cache | None, target_dtype: torch.dtype) -> torch.Tensor:
        ids = input_ids.long()
        if cache is not None:
            tok_state = cache.ple_token_states[self.layer_idx]
            assert tok_state is not None
            history = torch.cat((tok_state, ids), dim=-1)
            tok_state.copy_(history[:, -self.context_len :])
        else:
            history = torch.cat((ids.new_full((ids.shape[0], self.context_len), self.eos_token_id), ids), dim=-1)

        shifted = [self._shift_right_ignore_eos(history, s) for s in range(self.ngram_size)]
        blocks: list[torch.Tensor] = []
        for ngram in range(2, self.ngram_size + 1):
            start, end = (ngram - 2) * self.heads_per_ngram, (ngram - 1) * self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for p in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[p] * self.layer_multipliers[p])
            sizes = self.ngram_heads_vocab_sizes[start:end].view(1, 1, -1)
            offsets = self.ngram_heads_offsets[start:end].view(1, 1, -1)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offsets)

        ngram_ids = torch.cat(blocks, dim=-1)[:, -ids.shape[1] :]
        return self.ngram_embedding(ngram_ids, target_dtype).flatten(-2)


class PLELayer(nn.Module):
    """Per-Layer Embedding injecting hashed n-gram features into hyper-connection streams."""

    def __init__(self, config: Qwen4Config, layer_idx: int, ple_layer_index: int) -> None:
        super().__init__()
        self.layer_idx, self.hidden_size, self.hc_count = layer_idx, config.hidden_size, config.hc_count
        hc_hidden = self.hidden_size * self.hc_count
        self.short_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size

        self.ple_embedding = NGramEmbedding(config, layer_idx, ple_layer_index)
        self.key_proj = Linear(config.ple_embed_dim, hc_hidden, block_size=config.fp8_block_size)
        self.value_proj = Linear(config.ple_embed_dim, self.hidden_size, block_size=config.fp8_block_size)
        self.norm_key = RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden, hc_hidden, kernel_size=config.ple_conv_kernel_size, groups=hc_hidden, dilation=config.ngram_size, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache: Qwen4Cache | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_mask is not None:
            input_ids = torch.where(token_mask.bool(), input_ids, self.ple_embedding.eos_token_id)

        emb = self.ple_embedding(input_ids, cache, hidden_states.dtype)
        hc_shape = (*hidden_states.shape[:-1], self.hc_count, self.hidden_size)
        key_n = self.norm_key(self.key_proj(emb)).reshape(hc_shape)
        query_n = self.norm_query(hidden_states).reshape(hc_shape)
        gate = (key_n * query_n).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()

        gated_val = (torch.sigmoid(gate) * self.value_proj(emb).unsqueeze(-2)).flatten(-2)
        gated_n = self.norm_conv(gated_val)
        if token_mask is not None:
            m = token_mask[:, :, None].to(hidden_states.dtype)
            gated_val, gated_n = gated_val * m, gated_n * m

        conv_in = gated_n.transpose(1, 2)
        if cache is not None:
            conv_state = cache.ple_conv_states[self.layer_idx]
            assert conv_state is not None
            conv_in = torch.cat((conv_state, conv_in), dim=-1)
            conv_state.copy_(conv_in[:, :, -self.short_conv_state_len :])
        else:
            conv_in = F.pad(conv_in, (self.short_conv_state_len, 0))
        return gated_val + F.silu(self.conv1d(conv_in.to(self.conv1d.weight.dtype))).to(hidden_states.dtype).transpose(1, 2)


class RoutedExperts(nn.Module):
    """Pure-ATen MoE experts using torch.bmm for small-batch decode and grouped dispatch for prefill/training."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.intermediate_size = config.moe_intermediate_size
        self.block_size = config.fp8_block_size
        self.gate_up_proj = nn.Parameter(torch.empty(config.num_experts, 2 * self.intermediate_size, config.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(config.num_experts, config.hidden_size, self.intermediate_size))
        self.gate_up_proj_scale_inv: nn.Parameter | None = None
        self.down_proj_scale_inv: nn.Parameter | None = None

    def _split_gu_halves(self, scale: torch.Tensor) -> bool:
        bn = self.block_size[0]
        return self.intermediate_size % bn != 0 and scale.shape[-2] == 2 * math.ceil(self.intermediate_size / bn)

    def _use_frozen_fp8(self, weight: nn.Parameter, scale: nn.Parameter | None) -> bool:
        return scale is not None and not weight.requires_grad and not scale.requires_grad

    def _forward_decode(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        bn, bk = self.block_size
        flat_x, expert_ids = x.repeat_interleave(top_k, dim=0), top_k_index.reshape(-1)

        if self._use_frozen_fp8(self.gate_up_proj, self.gate_up_proj_scale_inv):
            assert self.gate_up_proj_scale_inv is not None
            gu = _FP8_BMM_APPLY(
                flat_x,
                self.gate_up_proj,
                self.gate_up_proj_scale_inv,
                expert_ids,
                bn,
                bk,
                self._split_gu_halves(self.gate_up_proj_scale_inv),
            )
        else:
            w_gu = self.gate_up_proj[expert_ids]
            if self.gate_up_proj_scale_inv is not None:
                w_gu = _dequant_expert_weight(
                    w_gu, self.gate_up_proj_scale_inv[expert_ids], bn, bk, self._split_gu_halves(self.gate_up_proj_scale_inv), x.dtype
                )
            gu = torch.bmm(w_gu, flat_x.unsqueeze(-1)).squeeze(-1)

        gate, up = gu.chunk(2, dim=-1)
        mid = F.silu(gate) * up

        if self._use_frozen_fp8(self.down_proj, self.down_proj_scale_inv):
            assert self.down_proj_scale_inv is not None
            out = _FP8_BMM_APPLY(mid, self.down_proj, self.down_proj_scale_inv, expert_ids, bn, bk, False)
        else:
            w_down = self.down_proj[expert_ids]
            if self.down_proj_scale_inv is not None:
                w_down = dequantize_fp8(w_down, self.down_proj_scale_inv[expert_ids], self.block_size, x.dtype)
            out = torch.bmm(w_down, mid.unsqueeze(-1)).squeeze(-1)

        weighted = out * top_k_weights.reshape(-1, 1).to(x.dtype)
        return weighted.view(num_tokens, top_k, hidden_dim).sum(dim=1)

    def _forward_grouped(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        bn, bk = self.block_size
        expert_ids_g, perm = torch.sort(top_k_index.reshape(-1))
        x_g = x.index_select(0, perm // top_k)
        counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, expert_ids_g, torch.ones_like(expert_ids_g))
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

        if self._use_frozen_fp8(self.gate_up_proj, self.gate_up_proj_scale_inv):
            assert self.gate_up_proj_scale_inv is not None
            gu = _FP8_GROUPED_MM_APPLY(
                x_g,
                self.gate_up_proj,
                self.gate_up_proj_scale_inv,
                offsets,
                bn,
                bk,
                self._split_gu_halves(self.gate_up_proj_scale_inv),
            )
        else:
            w_gu = (
                _dequant_expert_weight(
                    self.gate_up_proj, self.gate_up_proj_scale_inv, bn, bk, self._split_gu_halves(self.gate_up_proj_scale_inv), x.dtype
                )
                if self.gate_up_proj_scale_inv is not None
                else self.gate_up_proj
            )
            gu = _GROUPED_MM(x_g, w_gu.transpose(1, 2), offs=offsets)

        gate, up = gu.chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()

        if self._use_frozen_fp8(self.down_proj, self.down_proj_scale_inv):
            assert self.down_proj_scale_inv is not None
            out_g = _FP8_GROUPED_MM_APPLY(mid, self.down_proj, self.down_proj_scale_inv, offsets, bn, bk, False)
        else:
            w_down = (
                dequantize_fp8(self.down_proj, self.down_proj_scale_inv, self.block_size, x.dtype)
                if self.down_proj_scale_inv is not None
                else self.down_proj
            )
            out_g = _GROUPED_MM(mid, w_down.transpose(1, 2), offs=offsets)

        inv_perm = torch.argsort(perm)
        out = out_g.index_select(0, inv_perm) * top_k_weights.reshape(-1, 1).to(x.dtype)
        return out.view(num_tokens, top_k, hidden_dim).sum(dim=1)

    def _eval_expert_linear(
        self,
        inp: torch.Tensor,
        expert_idx: int,
        weight: nn.Parameter,
        scale: nn.Parameter | None,
        split_halves: bool,
    ) -> torch.Tensor:
        bn, bk = self.block_size
        if self._use_frozen_fp8(weight, scale):
            assert scale is not None
            return fp8_linear(inp, weight[expert_idx], scale[expert_idx], None, self.block_size, split_halves=split_halves)
        w = _dequant_expert_weight(weight[expert_idx], scale[expert_idx], bn, bk, split_halves, inp.dtype) if scale is not None else weight[expert_idx]
        return F.linear(inp, w)

    def _forward_per_expert(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        # F.grouped_mm supports bfloat16/float16 only; evaluate float32 via zero-copy per-expert views.
        split_gu = self._split_gu_halves(self.gate_up_proj_scale_inv) if self.gate_up_proj_scale_inv is not None else False
        out = torch.zeros_like(x)
        if torch.compiler.is_compiling():
            for e in range(self.num_experts):
                token_w = (top_k_weights * (top_k_index == e).to(top_k_weights.dtype)).sum(dim=-1, keepdim=True)
                gate, up = self._eval_expert_linear(x, e, self.gate_up_proj, self.gate_up_proj_scale_inv, split_gu).chunk(2, dim=-1)
                expert_out = self._eval_expert_linear(F.silu(gate) * up, e, self.down_proj, self.down_proj_scale_inv, False)
                out = out + expert_out * token_w.to(x.dtype)
            return out
        for e in range(self.num_experts):
            tok_idx, slot_idx = torch.where(top_k_index == e)
            if tok_idx.numel() == 0:
                continue
            gate, up = self._eval_expert_linear(
                x.index_select(0, tok_idx), e, self.gate_up_proj, self.gate_up_proj_scale_inv, split_gu
            ).chunk(2, dim=-1)
            expert_out = self._eval_expert_linear(F.silu(gate) * up, e, self.down_proj, self.down_proj_scale_inv, False)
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


class SparseMoE(nn.Module):
    """Top-k softmax sparse MoE block with a sigmoid-gated shared expert."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.top_k, self.norm_topk_prob = config.num_experts_per_tok, config.norm_topk_prob
        self.gate = Linear(config.hidden_size, config.num_experts, block_size=config.fp8_block_size)
        self.experts = RoutedExperts(config)
        self.shared_expert = SwiGLUMLP(config.hidden_size, config.shared_expert_intermediate_size, config.fp8_block_size)
        self.shared_expert_gate = Linear(config.hidden_size, 1, block_size=config.fp8_block_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        logits = self.gate(flat)
        weights, indices = torch.topk(F.softmax(logits.float(), dim=-1), self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        routed = self.experts(flat, indices, weights.to(logits.dtype))
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return (routed + shared).reshape(bsz, seq_len, hidden_dim)


class GatedResidual(nn.Module):
    """Hyper-connection stream mixer and optional block-output injector."""

    def __init__(self, config: Qwen4Config, *, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count, self.hidden_size = config.hc_count, config.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = Linear(hc_hidden, config.hc_lowrank, block_size=config.fp8_block_size)
        self.input_mix_weight_up = Linear(config.hc_lowrank, hc_hidden, block_size=config.fp8_block_size)
        self.block_inject_weight: Linear | None = (
            Linear(hc_hidden, self.hc_count, block_size=config.fp8_block_size) if use_combine else None
        )

    def mix(self, hyper_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.hc_norm(hyper_input)
        hc_shape = (*normed.shape[:-1], self.hc_count, self.hidden_size)
        mix = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(normed) / self.hc_count))).reshape(hc_shape)
        mixed = (mix * normed.reshape(hc_shape)).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed, None
        return mixed, 2.0 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)

    def forward(self, hyper_input: torch.Tensor) -> torch.Tensor:
        return self.mix(hyper_input)[0]


class DecoderLayer(nn.Module):
    """Single Qwen4 decoder layer with optional PLE, linear or full attention, and MoE."""

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        is_linear = config.layer_types[layer_idx] == "linear_attention"
        self.linear_attn: GatedDeltaNet | None = GatedDeltaNet(config, layer_idx) if is_linear else None
        self.self_attn: FullAttention | None = None if is_linear else FullAttention(config, layer_idx)
        self.mlp = SparseMoE(config)
        ple_idx = config.ple_layer_ids.index(layer_idx + 1) if (layer_idx + 1) in config.ple_layer_ids else None
        self.ple: PLELayer | None = PLELayer(config, layer_idx, ple_idx) if ple_idx is not None else None
        self.attn_hyper_connection = GatedResidual(config, use_combine=True)
        self.mlp_hyper_connection = GatedResidual(config, use_combine=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        causal_mask: torch.Tensor,
        cache_position: torch.Tensor,
        cache: Qwen4Cache | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids, cache, token_mask)

        attn_in, attn_inject = self.attn_hyper_connection.mix(hidden_states)
        assert attn_inject is not None
        if self.linear_attn is not None:
            attn_out = self.linear_attn(attn_in, cache, token_mask)
        else:
            assert self.self_attn is not None
            attn_out = self.self_attn(attn_in, cur_cos, cur_sin, full_cos, full_sin, causal_mask, cache_position, cache)
        hidden_states = hidden_states + (attn_out.unsqueeze(-2) * attn_inject.unsqueeze(-1)).flatten(-2)

        mlp_in, mlp_inject = self.mlp_hyper_connection.mix(hidden_states)
        assert mlp_inject is not None
        return hidden_states + (self.mlp(mlp_in).unsqueeze(-2) * mlp_inject.unsqueeze(-1)).flatten(-2)


class Qwen4TextModel(nn.Module):
    """Qwen4 text backbone returning final hidden states."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta, config.partial_rotary_factor)
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Qwen4Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.long) if cache_position is None else cache_position.long()

        inputs_embeds = self.embed_tokens(input_ids)
        kv_len = cache.max_cache_len if cache is not None else seq_len

        causal_mask = (torch.arange(kv_len, device=device)[None, :] <= pos[:, None])[None, None, :, :]
        full_mask: torch.Tensor | None = None
        token_mask: torch.Tensor | None = None
        if attention_mask is not None:
            mask_len = attention_mask.shape[1]
            full_mask = (
                F.pad(attention_mask.bool(), (0, kv_len - mask_len), value=False)
                if mask_len < kv_len
                else attention_mask[:, :kv_len].bool()
            )
            causal_mask = causal_mask & full_mask[:, None, None, :]
            token_mask = full_mask[:, pos]

        if full_mask is not None:
            all_pos = (full_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        else:
            all_pos = torch.arange(kv_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        full_cos, full_sin = self.rotary_emb(all_pos, inputs_embeds.dtype)
        if pos.ndim == 2:
            batch_idx = torch.arange(bsz, device=device).unsqueeze(1)
            cur_cos, cur_sin = full_cos[batch_idx, pos], full_sin[batch_idx, pos]
        else:
            cur_cos, cur_sin = full_cos[:, pos], full_sin[:, pos]

        hidden_states = inputs_embeds.repeat(1, 1, self.config.hc_count)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, input_ids, cur_cos, cur_sin, full_cos, full_sin, causal_mask, pos, cache, token_mask
            )
        return self.hyper_connection_mixer(hidden_states)


class Qwen4ForCausalLM(nn.Module):
    """Qwen4 causal language model with LM head."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen4TextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, block_size=config.fp8_block_size)
        if config.tie_word_embeddings:
            self.lm_head.weight = cast(nn.Parameter, self.model.embed_tokens.weight)

    def allocate_cache(
        self, batch_size: int, max_cache_len: int, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> Qwen4Cache:
        """Allocates a static Qwen4Cache matching this model's device and dtype."""
        dev = self.model.embed_tokens.weight.device if device is None else torch.device(device)
        dt = self.model.embed_tokens.weight.dtype if dtype is None else dtype
        return Qwen4Cache.allocate(self.config, batch_size, max_cache_len, device=dev, dtype=dt)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Qwen4Cache | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(self.model(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask))


def _normalize_hf_key(key: str) -> str | None:
    if key.startswith(_SKIP_PREFIXES):
        return None
    if key.startswith("model.language_model."):
        key = "model." + key[len("model.language_model.") :]
    elif key.startswith(("layers.", "embed_tokens.", "hyper_connection_mixer.")):
        key = "model." + key
    if key.endswith(".scale"):
        key = key[: -len(".scale")] + ".weight_scale_inv"
    for proj in ("gate_up_proj", "down_proj"):
        if key.endswith(f".experts.{proj}.weight"):
            key = key[: -len(".weight")]
        elif key.endswith(f".experts.{proj}.weight_scale_inv"):
            key = key[: -len(".weight_scale_inv")] + "_scale_inv"
    return key


def _partition_checkpoint_keys(
    keys: Iterable[str],
) -> tuple[dict[str, list[tuple[int, str]]], dict[tuple[str, str, str], dict[int, str]], list[str]]:
    ngram_groups: dict[str, list[tuple[int, str]]] = {}
    expert_groups: dict[tuple[str, str, str], dict[int, str]] = {}
    direct_keys: list[str] = []
    for key in keys:
        if (m_ng := _NGRAM_SHARD_RE.match(key)) is not None:
            ngram_groups.setdefault(m_ng.group(1), []).append((int(m_ng.group(2)), key))
        elif (m_ex := _EXPERT_WEIGHT_RE.match(key)) is not None:
            prefix, idx_s, proj, kind = m_ex.groups()
            expert_groups.setdefault((prefix, proj, kind), {})[int(idx_s)] = key
        else:
            direct_keys.append(key)
    return ngram_groups, expert_groups, direct_keys


def _pack_ngram_shards(
    model: nn.Module,
    source: TensorSource,
    ngram_groups: dict[str, list[tuple[int, str]]],
    device: torch.device,
    dtype: torch.dtype | None,
) -> None:
    for prefix, shards in ngram_groups.items():
        shards.sort(key=lambda pair: pair[0])
        indices = [idx for idx, _ in shards]
        if indices != list(range(len(shards))):
            raise ValueError(f"Non-contiguous n-gram shards for {prefix!r}: got indices {indices}")
        total_rows = sum(source.shape(k)[0] for _, k in shards)
        first = cast_weight(source.pop_tensor(shards[0][1]), device, dtype)
        if len(shards) == 1:
            set_module_tensor(model, f"{prefix}.weight", first, optional_scale_attrs=_QWEN4_SCALE_ATTRS)
            continue
        packed = torch.empty((total_rows, first.shape[1]), dtype=first.dtype, device=device)
        row = first.shape[0]
        packed[:row].copy_(first)
        del first
        for _, shard_key in shards[1:]:
            part = cast_weight(source.pop_tensor(shard_key), device, dtype)
            packed[row : row + part.shape[0]].copy_(part)
            row += part.shape[0]
            del part
        set_module_tensor(model, f"{prefix}.weight", packed, optional_scale_attrs=_QWEN4_SCALE_ATTRS)


def _validate_expert_indices(
    expert_map: dict[int, str], num_experts: int, prefix: str, proj: str, kind: str
) -> None:
    expected = set(range(num_experts))
    actual = set(expert_map.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"Invalid expert indices for {prefix}.{proj}.{kind}: missing={missing}, extra={extra}"
        )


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
    _validate_expert_indices(primary_map, num_experts, prefix, primary_proj, kind)
    if secondary_map is not None:
        assert secondary_proj is not None
        _validate_expert_indices(secondary_map, num_experts, prefix, secondary_proj, kind)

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
                    optional_scale_attrs=_QWEN4_SCALE_ATTRS,
                )
            if (down_map := expert_groups.get((prefix, "down_proj", kind))) is not None:
                set_module_tensor(
                    model,
                    f"{prefix}.down_proj{suffix}",
                    _pack_expert_bank(
                        source, prefix, kind, num_experts, "down_proj", down_map, None, None, device, target_dtype
                    ),
                    optional_scale_attrs=_QWEN4_SCALE_ATTRS,
                )


def load_qwen4_from_hf(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    config: Qwen4Config | None = None,
    device: str | torch.device = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> Qwen4ForCausalLM:
    """Loads a Qwen4ForCausalLM from HF safetensors shards or an in-memory tensor mapping.

    Streams sharded n-gram tables and per-expert weights directly into preallocated target
    tensors, releasing each raw shard immediately to avoid doubling peak memory.
    """
    if config is None:
        if isinstance(path_or_tensors, Mapping):
            raise ValueError("config is required when loading from an in-memory tensor mapping")
        config = Qwen4Config.from_json_file(path_or_tensors)

    dev = torch.device(device)
    with torch.device("meta"):
        model = Qwen4ForCausalLM(config)

    model.model.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta, config.partial_rotary_factor).to(dev)
    for layer in model.model.layers:
        dec = cast(DecoderLayer, layer)
        if dec.ple is not None:
            dec.ple.ple_embedding.init_buffers(dev)

    source = open_tensor_source(path_or_tensors, _normalize_hf_key)
    del path_or_tensors
    try:
        ngram_groups, expert_groups, direct_keys = _partition_checkpoint_keys(source.keys())
        _pack_ngram_shards(model, source, ngram_groups, dev, dtype)
        _load_expert_groups(model, source, expert_groups, config.num_experts, dev, dtype)
        loaded = load_direct_tensors(
            model,
            source,
            direct_keys,
            dev,
            dtype,
            optional_scale_attrs=_QWEN4_SCALE_ATTRS,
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

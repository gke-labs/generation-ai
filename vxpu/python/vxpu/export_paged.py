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

"""Paged KV cache export for uniform full-attention GQA Hugging Face models."""

from collections.abc import Callable, Generator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import inspect
import threading
from typing import Any, cast

import torch
import torch.nn as nn

from . import ops
from .paged_kv import DEFAULT_PAGE_SIZE, MIN_POOL_PAGES, PagedKVSpec

ATTN_IMPL_NAME: str = "vxpu_paged"

SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "qwen3_moe",
})

_SUPPORTED_DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})
_ATTN_REG_LOCK: threading.Lock = threading.Lock()


@dataclass(frozen=True)
class PagedKVGeometry:
    """Uniform full-attention GQA KV geometry extracted from a model config."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_position_embeddings: int


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _check_paged_kv_config(config: Any) -> tuple[PagedKVGeometry | None, str | None]:
    """Validates config eligibility for paged KV export and returns (geometry, reason)."""
    if getattr(config, "is_encoder_decoder", False):
        return None, "encoder-decoder models are not supported"
    if (
        hasattr(config, "text_config")
        or hasattr(config, "vision_config")
        or hasattr(config, "audio_config")
    ):
        return None, "composite or multimodal configs are not supported"
    if getattr(config, "is_heterogeneous", False):
        return None, "heterogeneous per-layer configs are not supported"

    model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str) or model_type not in SUPPORTED_MODEL_TYPES:
        return None, f"model_type {model_type!r} is not supported for paged KV export"

    if getattr(config, "is_causal", True) is False:
        return None, "non-causal attention is not supported"
    if getattr(config, "use_sliding_window", False):
        return None, "sliding-window attention is not supported"
    if getattr(config, "sliding_window", None) is not None:
        return None, "sliding-window attention is not supported"

    raw_layer_types = getattr(config, "layer_types", None)
    layer_types: Sequence[Any] | None = None
    if raw_layer_types is not None:
        if isinstance(raw_layer_types, (str, bytes)) or not isinstance(raw_layer_types, Sequence):
            return None, f"unsupported layer_types {raw_layer_types!r}"
        layer_types = cast(Sequence[Any], raw_layer_types)
        if len(layer_types) == 0 or any(lt != "full_attention" for lt in layer_types):
            return None, "every layer must use full_attention"

    kv_shared = getattr(config, "num_kv_shared_layers", None)
    if kv_shared is not None and kv_shared != 0:
        return None, f"KV-sharing layers are not supported (num_kv_shared_layers={kv_shared!r})"
    if getattr(config, "attn_logit_softcapping", None) is not None:
        return None, "attention logit softcapping is not supported"
    if getattr(config, "attention_chunk_size", None) is not None:
        return None, "chunked attention is not supported"
    if getattr(config, "attention_k_eq_v", False):
        return None, "shared K/V projections are not supported"
    if getattr(config, "global_head_dim", None) is not None:
        return None, "heterogeneous global_head_dim is not supported"

    num_layers = _positive_int(getattr(config, "num_hidden_layers", None))
    if num_layers is None:
        return None, "num_hidden_layers must be a positive integer"
    if layer_types is not None and len(layer_types) != num_layers:
        return None, f"layer_types length ({len(layer_types)}) does not match num_hidden_layers ({num_layers})"

    num_heads = _positive_int(getattr(config, "num_attention_heads", None))
    if num_heads is None:
        return None, "num_attention_heads must be a positive integer"
    num_kv_heads = _positive_int(getattr(config, "num_key_value_heads", None))
    if num_kv_heads is None:
        return None, "num_key_value_heads must be a positive integer"
    if num_heads % num_kv_heads != 0:
        return None, f"num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads})"

    raw_head_dim = getattr(config, "head_dim", None)
    if raw_head_dim is not None:
        head_dim = _positive_int(raw_head_dim)
        if head_dim is None:
            return None, f"head_dim must be a positive integer, got {raw_head_dim!r}"
    else:
        hidden_size = _positive_int(getattr(config, "hidden_size", None))
        if hidden_size is None or hidden_size % num_heads != 0:
            return None, "hidden_size must be a positive multiple of num_attention_heads when head_dim is unset"
        head_dim = hidden_size // num_heads

    max_pos = _positive_int(getattr(config, "max_position_embeddings", None))
    if max_pos is None:
        return None, "max_position_embeddings must be a positive integer"

    return (
        PagedKVGeometry(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_pos,
        ),
        None,
    )


def supports_paged_kv(config: Any) -> bool:
    """Returns whether a Hugging Face config supports uniform paged KV export."""
    geom, _ = _check_paged_kv_config(config)
    return geom is not None


def require_paged_kv(config: Any) -> PagedKVGeometry:
    """Validates config for paged KV export or raises ValueError with the reason."""
    geom, reason = _check_paged_kv_config(config)
    if geom is None:
        raise ValueError(f"paged KV export is not supported for this model config: {reason}")
    return geom


class _PagedKVCache:
    """Minimal HF Cache-compatible adapter writing K/V into physical page pools."""

    def __init__(
        self,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> None:
        self.k_pool: torch.Tensor = k_pool
        self.v_pool: torch.Tensor = v_pool
        self.block_table: torch.Tensor = block_table
        self.cache_position: torch.Tensor = cache_position

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs, kwargs
        layer_k = self.k_pool[layer_idx]
        layer_v = self.v_pool[layer_idx]
        ops.paged_kv_write(
            key_states,
            value_states,
            layer_k,
            layer_v,
            self.block_table,
            self.cache_position,
        )
        return layer_k, layer_v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return 0


def _vxpu_paged_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Hugging Face AttentionInterface backend delegating to vxpu::paged_gqa_attention."""
    del module, attention_mask, dropout
    block_table = cast(torch.Tensor | None, kwargs.get("block_table"))
    cache_position = cast(
        torch.Tensor | None,
        kwargs.get("vxpu_cache_position", kwargs.get("cache_position")),
    )
    if block_table is None or cache_position is None:
        raise ValueError("vxpu_paged attention requires block_table and cache_position kwargs")
    attn_output = cast(
        torch.Tensor,
        ops.paged_gqa_attention(query, key, value, block_table, cache_position, float(scaling)),
    )
    return attn_output.transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def _paged_attention_scope(model: nn.Module) -> Generator[None, None, None]:
    """Registers the vxpu_paged attention backend and activates it on model for export."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    attn_registry = cast(Any, ALL_ATTENTION_FUNCTIONS)
    config: Any = getattr(model, "config")
    prev_impl = getattr(config, "_attn_implementation", None)
    set_impl = cast(Callable[[str], None] | None, getattr(model, "set_attn_implementation", None))

    with _ATTN_REG_LOCK:
        existed = ATTN_IMPL_NAME in attn_registry
        prev_fn = attn_registry[ATTN_IMPL_NAME] if existed else None
        attn_registry[ATTN_IMPL_NAME] = _vxpu_paged_attention
        if set_impl is not None:
            set_impl(ATTN_IMPL_NAME)
        else:
            config._attn_implementation = ATTN_IMPL_NAME
        try:
            yield
        finally:
            if set_impl is not None and isinstance(prev_impl, str):
                set_impl(prev_impl)
            else:
                config._attn_implementation = prev_impl
            if existed:
                attn_registry[ATTN_IMPL_NAME] = prev_fn
            elif ATTN_IMPL_NAME in attn_registry:
                del attn_registry[ATTN_IMPL_NAME]


class _PagedKVExportWrapper(nn.Module):
    """Wraps a Hugging Face CausalLM with the paged KV (input_ids, cache_position, k_pool, v_pool, block_table) contract."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model: nn.Module = model
        params = inspect.signature(model.forward).parameters
        self._cache_kwarg: str = "cache" if "cache" in params else "past_key_values"

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        cache = _PagedKVCache(k_pool, v_pool, block_table, cache_position)
        position_ids = cache_position.unsqueeze(0)
        call_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": None,
            "position_ids": position_ids,
            "use_cache": True,
            "cache_position": cache_position,
            "vxpu_cache_position": cache_position,
            "block_table": block_table,
            self._cache_kwarg: cache,
        }
        out: Any = self.model(**call_kwargs)
        return cast(torch.Tensor, out.logits)


def _dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype).removeprefix("torch.")
    if name not in _SUPPORTED_DTYPES:
        raise ValueError(f"paged KV export supports dtypes {sorted(_SUPPORTED_DTYPES)}, got {name!r}")
    return name


def export_graphs(
    model: nn.Module,
    config: Any,
    dtype: torch.dtype,
    min_prefill_len: int,
    *,
    set_experts_impl: Callable[[nn.Module, str], None] | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> tuple[nn.Module, torch.export.ExportedProgram, torch.export.ExportedProgram, PagedKVGeometry]:
    """Exports dynamic-length prefill and 1-token decode programs with paged KV pool inputs."""
    geom = require_paged_kv(config)
    _dtype_name(dtype)
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if min_prefill_len < 1 or geom.max_position_embeddings <= min_prefill_len:
        raise ValueError(
            f"max_position_embeddings ({geom.max_position_embeddings}) must exceed min_prefill_len ({min_prefill_len})"
        )

    wrapper = _PagedKVExportWrapper(model)
    max_pos = geom.max_position_embeddings
    seq = torch.export.Dim("seq", min=min_prefill_len, max=max_pos)
    num_pages = torch.export.Dim("num_pages", min=MIN_POOL_PAGES)
    ex_len = min(max(min_prefill_len, 4), max_pos)
    ex_pages = max(MIN_POOL_PAGES, 4)
    max_blocks = (max_pos + page_size - 1) // page_size
    pool_dyn: dict[str, Any] = {"k_pool": {1: num_pages}, "v_pool": {1: num_pages}, "block_table": None}

    with _paged_attention_scope(model):
        k_pool = torch.zeros(
            geom.num_layers, ex_pages, geom.num_kv_heads, page_size, geom.head_dim, dtype=dtype
        )
        v_pool = torch.zeros_like(k_pool)
        block_table = torch.zeros(1, max_blocks, dtype=torch.int32)
        if set_experts_impl is not None:
            set_experts_impl(model, "grouped_mm")
        prefill = torch.export.export(
            wrapper,
            (),
            kwargs={
                "input_ids": torch.zeros(1, ex_len, dtype=torch.long),
                "cache_position": torch.arange(ex_len, dtype=torch.long),
                "k_pool": k_pool,
                "v_pool": v_pool,
                "block_table": block_table,
            },
            dynamic_shapes={"input_ids": {1: seq}, "cache_position": {0: seq}, **pool_dyn},
            strict=False,
        )
        if set_experts_impl is not None:
            set_experts_impl(model, "batched_mm")
        decode = torch.export.export(
            wrapper,
            (),
            kwargs={
                "input_ids": torch.zeros(1, 1, dtype=torch.long),
                "cache_position": torch.zeros(1, dtype=torch.long),
                "k_pool": k_pool,
                "v_pool": v_pool,
                "block_table": block_table,
            },
            dynamic_shapes={"input_ids": None, "cache_position": None, **pool_dyn},
            strict=False,
        )
    return wrapper, prefill, decode, geom


def binding_extras(
    geom: PagedKVGeometry,
    dtype: torch.dtype,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    """Builds paged_kv and max_position_embeddings metadata recorded in binding.json."""
    paged_spec: PagedKVSpec = {
        "page_size": page_size,
        "num_layers": geom.num_layers,
        "num_kv_heads": geom.num_kv_heads,
        "head_dim": geom.head_dim,
        "dtype": _dtype_name(dtype),
        "max_blocks": (geom.max_position_embeddings + page_size - 1) // page_size,
    }
    return {
        "max_position_embeddings": geom.max_position_embeddings,
        "paged_kv": paged_spec,
    }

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

"""Compiled autoregressive decode loop with speculative K-step EOS pipelining."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
from typing import Any, cast
import weakref

import torch
from transformers import PreTrainedModel, StaticCache, masking_utils

import torch_vxpu

_StepOut = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
_StepFn = Callable[
    [PreTrainedModel, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, StaticCache, torch.Tensor, torch.Tensor],
    _StepOut,
]
_MAX_CACHE_ENTRIES = 8


@dataclass(frozen=True)
class _StepKey:
    do_sample: bool
    temperature: float
    top_p: float
    eos_token_ids: tuple[int, ...]
    pad_token_id: int
    device_str: str
    session_id: str | None
    cache_kwarg: str
    pass_cache_position: bool
    use_logits_to_keep: bool


_Registry = weakref.WeakKeyDictionary[PreTrainedModel, OrderedDict[_StepKey, _StepFn]]
_DECODE_CACHE: _Registry = weakref.WeakKeyDictionary()
_PREFILL_CACHE: _Registry = weakref.WeakKeyDictionary()
_CREATE_CAUSAL_MASK = cast(Callable[..., object], getattr(masking_utils, "create_causal_mask"))


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _normalize_eos_ids(raw: object) -> tuple[int, ...]:
    if raw is None:
        return ()
    if _is_int(raw):
        return (cast(int, raw),)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        seq = cast(Sequence[object], raw)
        out = [cast(int, x) for x in seq if _is_int(x)]
        if len(out) != len(seq):
            raise TypeError("eos_token_id entries must be ints")
        return tuple(dict.fromkeys(out))
    raise TypeError(f"eos_token_id must be int, sequence of ints, or None, got {type(raw).__name__}")


def _resolve_special_tokens(
    model: PreTrainedModel, eos_token_id: int | Sequence[int] | None, pad_token_id: int | None
) -> tuple[tuple[int, ...], int, bool]:
    sources = (getattr(model, "generation_config", None), model.config)
    eos_ids = (
        _normalize_eos_ids(eos_token_id)
        if eos_token_id is not None
        else next((ids for s in sources if s is not None and (ids := _normalize_eos_ids(getattr(s, "eos_token_id", None)))), ())
    )
    if pad_token_id is not None:
        return eos_ids, pad_token_id, True
    for src in sources:
        raw = getattr(src, "pad_token_id", None) if src is not None else None
        if _is_int(raw):
            return eos_ids, cast(int, raw), True
    return (eos_ids, eos_ids[0], False) if eos_ids else (eos_ids, 0, False)


def _finish_step(
    outputs: Any, next_pos: torch.Tensor, next_cache_pos: torch.Tensor,
    unfinished: torch.Tensor, valid_len: torch.Tensor, key: _StepKey,
) -> _StepOut:
    logits = cast(torch.Tensor, outputs.logits)[:, -1, :].to(torch.float32)
    if not key.do_sample:
        next_tokens = torch.argmax(logits, dim=-1)
    else:
        scores = logits / key.temperature if key.temperature != 1.0 else logits
        if key.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scores, descending=False)
            cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            keep_last = torch.arange(scores.shape[-1], device=scores.device) < (scores.shape[-1] - 1)
            remove = (cumprobs <= (1.0 - key.top_p)) & keep_last
            scores = scores.masked_fill(remove.scatter(1, sorted_indices, remove), float("-inf"))
        next_tokens = torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1).squeeze(-1)
    if not key.eos_token_ids:
        return next_tokens.unsqueeze(1), next_pos, next_cache_pos, unfinished, valid_len, valid_len.expand(2)
    next_valid_len = valid_len + unfinished.any().to(torch.long)
    unfin_l = unfinished.to(torch.long)
    masked = next_tokens * unfin_l + key.pad_token_id * (1 - unfin_l)
    hit_eos = masked == key.eos_token_ids[0]
    for eid in key.eos_token_ids[1:]:
        hit_eos = hit_eos | (masked == eid)
    next_unfinished = unfinished & ~hit_eos
    status = torch.stack([next_unfinished.any().to(torch.long), next_valid_len])
    return masked.unsqueeze(1), next_pos, next_cache_pos, next_unfinished, next_valid_len, status


def _forward_kwargs(
    input_ids: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor,
    cache_pos: torch.Tensor, cache: StaticCache, key: _StepKey,
) -> dict[str, Any]:
    kw: dict[str, Any] = dict(input_ids=input_ids, attention_mask=mask, position_ids=pos, use_cache=True)
    kw[key.cache_kwarg] = cache
    if key.pass_cache_position:
        kw["cache_position"] = cache_pos
    if key.use_logits_to_keep:
        kw["logits_to_keep"] = 1
    return kw


def _build_decode_step(key: _StepKey) -> _StepFn:
    def _decode_step(
        model: PreTrainedModel, input_ids: torch.Tensor, pos: torch.Tensor, cache_pos: torch.Tensor,
        mask: torch.Tensor, cache: StaticCache, unfin: torch.Tensor, vlen: torch.Tensor,
    ) -> _StepOut:
        out: Any = model(**_forward_kwargs(input_ids, mask, pos, cache_pos, cache, key))
        return _finish_step(out, pos + 1, cache_pos + 1, unfin, vlen, key)
    return _decode_step


def _build_prefill_step(key: _StepKey) -> _StepFn:
    def _prefill_step(
        model: PreTrainedModel, input_ids: torch.Tensor, pos: torch.Tensor, cache_pos: torch.Tensor,
        mask: torch.Tensor, cache: StaticCache, unfin: torch.Tensor, vlen: torch.Tensor,
    ) -> _StepOut:
        out: Any = model(**_forward_kwargs(input_ids, mask, pos, cache_pos, cache, key))
        return _finish_step(out, pos[:, -1:] + 1, cache_pos[-1:] + 1, unfin, vlen, key)
    return _prefill_step


def _get_compiled_step(
    registry: _Registry, builder: Callable[[_StepKey], _StepFn], model: PreTrainedModel, key: _StepKey
) -> _StepFn:
    model_cache = registry.get(model)
    if model_cache is None:
        model_cache = OrderedDict[_StepKey, _StepFn]()
        registry[model] = model_cache
    for stale_key in [k for k in model_cache if k.session_id != key.session_id]:
        del model_cache[stale_key]
    compiled = model_cache.get(key)
    if compiled is not None:
        model_cache.move_to_end(key)
        return compiled
    # dynamic=False keeps shapes and scalar sampling hyperparameters concrete so remote_compile lowers into one DefineFunction.
    compiled = torch.compile(builder(key), mode="reduce-overhead", dynamic=False)
    model_cache[key] = compiled
    while len(model_cache) > _MAX_CACHE_ENTRIES:
        model_cache.popitem(last=False)
    return compiled


def _maybe_early_init_cache(model: PreTrainedModel, cache: StaticCache, batch_size: int) -> None:
    if getattr(cache, "is_initialized", True) or not hasattr(cache, "early_initialization"):
        return
    getter = cast(Callable[..., object] | None, getattr(model.config, "get_text_config", None))
    cfg = model.config if getter is None else getter(decoder=True)
    n_heads, hidden = getattr(cfg, "num_attention_heads", None), getattr(cfg, "hidden_size", None)
    if not isinstance(n_heads, int) or not isinstance(hidden, int) or n_heads <= 0:
        return
    raw_kv, raw_dim = getattr(cfg, "num_key_value_heads", None), getattr(cfg, "head_dim", None)
    cache.early_initialization(
        batch_size=batch_size, num_heads=raw_kv if isinstance(raw_kv, int) else n_heads,
        head_dim=raw_dim if isinstance(raw_dim, int) else hidden // n_heads, dtype=model.dtype, device=model.device,
    )


def _prepare_eager_prefill_mask(
    model: PreTrainedModel, prompt_mask: torch.Tensor, cache: StaticCache,
    position_ids: torch.Tensor, cache_position: torch.Tensor,
) -> torch.Tensor:
    getter = cast(Callable[..., object] | None, getattr(model.config, "get_text_config", None))
    cfg = model.config if getter is None else getter()
    layer_types = getattr(cfg, "layer_types", None)
    has_non_full = isinstance(layer_types, Sequence) and any(lt != "full_attention" for lt in cast(Sequence[object], layer_types))
    if has_non_full or getattr(cfg, "sliding_window", None) is not None or getattr(cfg, "attention_chunk_size", None) is not None:
        return prompt_mask
    try:
        mask_params = inspect.signature(_CREATE_CAUSAL_MASK).parameters
    except (TypeError, ValueError):
        return prompt_mask
    embeds_kw = "inputs_embeds" if "inputs_embeds" in mask_params else ("input_embeds" if "input_embeds" in mask_params else None)
    if embeds_kw is None:
        return prompt_mask
    dummy = torch.empty((prompt_mask.shape[0], prompt_mask.shape[1], 0), dtype=model.dtype, device=model.device)
    kw: dict[str, Any] = {
        "config": model.config, embeds_kw: dummy, "attention_mask": prompt_mask, "position_ids": position_ids,
    }
    if "cache" in mask_params:
        kw["cache"] = cache
    elif "past_key_values" in mask_params:
        kw["past_key_values"] = cache
    if "cache_position" in mask_params:
        kw["cache_position"] = cache_position
    if "allow_is_causal_skip" in mask_params:
        kw["allow_is_causal_skip"] = False
    mask = _CREATE_CAUSAL_MASK(**kw)
    return mask if isinstance(mask, torch.Tensor) else prompt_mask


def _cache_max_length(cache: StaticCache) -> int:
    for name in ("get_max_length", "get_max_cache_shape"):
        fn = cast(Callable[[], int | None] | None, getattr(cache, name, None))
        if fn is not None and isinstance(val := fn(), int):
            return val
    raw = getattr(cache, "max_cache_len", None)
    if isinstance(raw, int):
        return raw
    raise ValueError("cannot determine StaticCache max_cache_len")


def _prepare_cache(
    model: PreTrainedModel, cache: StaticCache | None, max_cache_len: int | None,
    batch_size: int, prompt_len: int, max_new_tokens: int,
) -> tuple[StaticCache, int]:
    required_len = prompt_len + max(max_new_tokens - 1, 0)
    if cache is not None:
        resolved = _cache_max_length(cache)
        if max_cache_len is not None and resolved != max_cache_len:
            raise ValueError(f"max_cache_len ({max_cache_len}) != cache.get_max_length() ({resolved})")
        if resolved < required_len:
            raise ValueError(f"StaticCache max_cache_len ({resolved}) < required length ({required_len})")
        cache_bs = getattr(cache, "batch_size", None)
        if getattr(cache, "is_initialized", False) and isinstance(cache_bs, int) and cache_bs != batch_size:
            raise ValueError(f"StaticCache batch_size ({cache_bs}) != input_ids batch_size ({batch_size})")
        cache.reset()
        return cache, resolved
    resolved = prompt_len + max_new_tokens if max_cache_len is None else max_cache_len
    if resolved < required_len:
        raise ValueError(f"max_cache_len ({resolved}) < required length ({required_len})")
    return StaticCache(config=model.config, max_cache_len=resolved), resolved


def _run_decode_chunks(
    model: PreTrainedModel, decode_step: _StepFn, state: _StepOut, static_mask: torch.Tensor,
    cache: StaticCache, remaining: int, eos_check_interval: int, has_eos: bool,
) -> tuple[list[torch.Tensor], int]:
    cur_token, cur_pos, cur_cache_pos, unfinished, valid_len, eos_status = state
    generated: list[torch.Tensor] = [cur_token]
    valid_tokens, first_chunk = 1, True
    while remaining > 0:
        limit = remaining if not has_eos else (eos_check_interval - 1 if first_chunk else eos_check_interval)
        first_chunk = False
        chunk_steps = min(limit, remaining)
        for _ in range(chunk_steps):
            cur_token, cur_pos, cur_cache_pos, unfinished, valid_len, eos_status = decode_step(
                model, cur_token, cur_pos, cur_cache_pos, static_mask, cache, unfinished, valid_len
            )
            generated.append(cur_token)
        remaining -= chunk_steps
        if has_eos:
            status_cpu = eos_status.cpu()
            valid_tokens = int(status_cpu[1].item())
            if not bool(int(status_cpu[0].item())):
                break
        else:
            valid_tokens = len(generated)
    return generated, valid_tokens


def _make_step_keys(
    model: PreTrainedModel, do_sample: bool, temperature: float, top_p: float, eos_ids: tuple[int, ...], pad_id: int
) -> tuple[_StepKey, _StepKey]:
    session = torch_vxpu.active_session()
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        params = {}
    cache_kwarg = "past_key_values" if "past_key_values" in params else "cache"
    pass_cache_pos = "cache_position" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    decode_key = _StepKey(
        do_sample=do_sample, temperature=float(temperature) if do_sample else 1.0,
        top_p=float(top_p) if do_sample else 1.0, eos_token_ids=eos_ids, pad_token_id=pad_id,
        device_str=str(model.device), session_id=None if session is None or session.closed else session.session_id,
        cache_kwarg=cache_kwarg, pass_cache_position=pass_cache_pos, use_logits_to_keep=False,
    )
    return decode_key, replace(decode_key, use_logits_to_keep="logits_to_keep" in params)


def generate(
    model: PreTrainedModel, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, *,
    max_new_tokens: int = 16, do_sample: bool = False, temperature: float = 1.0, top_p: float = 1.0,
    eos_token_id: int | Sequence[int] | None = None, pad_token_id: int | None = None,
    cache: StaticCache | None = None, max_cache_len: int | None = None,
    eos_check_interval: int = 16, compile_prefill: bool = False,
) -> torch.Tensor:
    """Generates token sequences using a compiled 1-token decode step and K-step EOS pipelining."""
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError(f"input_ids must have shape (batch_size, prompt_len > 0), got {tuple(input_ids.shape)}")
    if max_new_tokens < 0 or eos_check_interval < 1:
        raise ValueError(f"expected max_new_tokens >= 0 and eos_check_interval >= 1, got ({max_new_tokens}, {eos_check_interval})")
    if do_sample and (not (0.0 < temperature < float("inf")) or not (0.0 < top_p <= 1.0)):
        raise ValueError(f"sampling requires finite temperature > 0 and 0 < top_p <= 1, got ({temperature}, {top_p})")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} != input_ids shape {tuple(input_ids.shape)}")

    device = model.device
    input_ids = input_ids.to(device) if input_ids.device != device else input_ids
    if max_new_tokens == 0:
        return input_ids.clone()
    batch_size, prompt_len = input_ids.shape
    eos_ids, pad_id, has_pad = _resolve_special_tokens(model, eos_token_id, pad_token_id)
    active_cache, cache_len = _prepare_cache(model, cache, max_cache_len, batch_size, prompt_len, max_new_tokens)
    prompt_mask = (
        attention_mask.to(device=device, dtype=torch.long) if attention_mask is not None
        else ((input_ids != pad_id).to(torch.long) if has_pad and pad_id not in eos_ids
              else torch.ones((batch_size, prompt_len), dtype=torch.long, device=device))
    )
    decode_key, prefill_key = _make_step_keys(model, do_sample, temperature, top_p, eos_ids, pad_id)
    with torch.no_grad():
        prefill_pos = (prompt_mask.cumsum(-1) - 1).masked_fill(prompt_mask == 0, 0)
        prefill_cache_pos = torch.arange(prompt_len, dtype=torch.long, device=device)
        unfin = torch.ones((batch_size,), dtype=torch.bool, device=device)
        vlen = torch.zeros((), dtype=torch.long, device=device)
        if compile_prefill:
            _maybe_early_init_cache(model, active_cache, batch_size)
            prefill_fn, prefill_mask = _get_compiled_step(_PREFILL_CACHE, _build_prefill_step, model, prefill_key), prompt_mask
        else:
            prefill_fn = _build_prefill_step(prefill_key)
            prefill_mask = _prepare_eager_prefill_mask(model, prompt_mask, active_cache, prefill_pos, prefill_cache_pos)
        state = prefill_fn(model, input_ids, prefill_pos, prefill_cache_pos, prefill_mask, active_cache, unfin, vlen)
        if max_new_tokens == 1:
            return torch.cat([input_ids, state[0]], dim=1)
        if compile_prefill and decode_key.session_id is not None and decode_key not in (_DECODE_CACHE.get(model) or ()):
            # Drain a cold compiled prefill before tracing decode so in-process workers
            # compiling prefill cannot deadlock with Dynamo's lock during decode DefineFunction.
            torch_vxpu.synchronize()
        static_mask = torch.ones((batch_size, cache_len), dtype=torch.bool, device=device)
        static_mask[:, :prompt_len] = prompt_mask.to(torch.bool)
        decode_step = _get_compiled_step(_DECODE_CACHE, _build_decode_step, model, decode_key)
        generated, valid_tokens = _run_decode_chunks(
            model, decode_step, state, static_mask, active_cache, max_new_tokens - 1, eos_check_interval, bool(eos_ids)
        )
        return torch.cat([input_ids, *generated[:valid_tokens]], dim=1)

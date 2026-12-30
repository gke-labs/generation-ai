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

"""Shared WhileLoop autoregressive generation helper for pure-PyTorch causal LMs."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
import itertools
import math
import sys
import types
from typing import Any, Protocol, cast
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CausalLM", "StaticCache", "WhileLoopDecoder", "WhileLoopGenerator", "resolve_compile_mode", "trim_eos"]

_while_loop: Callable[..., tuple[torch.Tensor, ...]] = getattr(getattr(torch, "_higher_order_ops"), "while_loop")
_compiled_decoder_seq = itertools.count()


class _DynamoCodeContext(Protocol):
    def has_context(self, code: types.CodeType) -> bool: ...
    def pop_context(self, code: types.CodeType) -> object: ...


def _release_compiled_code(code: types.CodeType) -> None:
    """Clears TorchDynamo cache state for a compiled WhileLoopDecoder code object."""
    dynamo_c: object = getattr(getattr(torch, "_C", None), "_dynamo", None)
    eval_frame: object = getattr(dynamo_c, "eval_frame", None)
    reset_code = cast(Callable[[types.CodeType], None] | None, getattr(eval_frame, "reset_code", None))
    if reset_code is not None:
        reset_code(code)
    code_ctx_mod = sys.modules.get("torch._dynamo.code_context")
    code_ctx = cast(_DynamoCodeContext | None, getattr(code_ctx_mod, "code_context", None))
    if code_ctx is not None and code_ctx.has_context(code):
        code_ctx.pop_context(code)


class _CompiledDecoder(nn.Module):
    """Wraps a WhileLoopDecoder with a unique forward code object per instance.

    Giving each compiled WhileLoopGenerator its own forward CodeType prevents
    distinct models or generator instances from sharing TorchDynamo's
    per-code-object recompile_limit.
    """

    def __init__(self, decoder: WhileLoopDecoder) -> None:
        super().__init__()
        self.decoder = decoder

        def _forward(
            prompt_ids: torch.Tensor,
            do_sample: torch.Tensor | None = None,
            temperature: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return decoder(prompt_ids, do_sample, temperature, attention_mask)

        code = _forward.__code__.replace(co_name=f"_while_loop_decoder_forward_{next(_compiled_decoder_seq)}")
        self.forward_code: types.CodeType = code
        self.forward = types.FunctionType(
            code,
            _forward.__globals__,
            code.co_name,
            _forward.__defaults__,
            _forward.__closure__,
        )


class StaticCache(Protocol):
    """Static KV and recurrent state cache supported by pure-PyTorch models."""

    max_cache_len: int

    def reset(self) -> None: ...


class CausalLM(Protocol):
    """Pure-PyTorch causal language model interface for WhileLoop generation."""

    def allocate_cache(
        self, batch_size: int, max_cache_len: int, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> StaticCache: ...
    def __call__(
        self, input_ids: torch.Tensor, cache: Any = None, cache_position: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor: ...


def resolve_compile_mode(device: torch.device) -> str:
    """Selects 'reduce-overhead' for CUDA or open remote CUDA devices and 'default' otherwise."""
    if device.type == "cuda":
        return "reduce-overhead"
    if device.type == "vxpu":
        active = getattr(sys.modules.get("torch_vxpu"), "active_session", None)
        session = active() if callable(active) else None
        if session is not None and not getattr(session, "closed", False):
            if str(getattr(session, "remote_device", "")).startswith("cuda"):
                return "reduce-overhead"
    return "default"


def trim_eos(token_rows: Sequence[Sequence[int]], eos_token_ids: Sequence[int], *, include_eos: bool = True) -> list[list[int]]:
    """Trims trailing padding tokens after the first EOS token in each row."""
    eos_set = frozenset(eos_token_ids)
    if not eos_set:
        return [list(row) for row in token_rows]
    trimmed: list[list[int]] = []
    for row in token_rows:
        eos_pos = next((idx for idx, tok in enumerate(row) if tok in eos_set), None)
        trimmed.append(list(row) if eos_pos is None else list(row[: eos_pos + 1 if include_eos else eos_pos]))
    return trimmed


def _infer_device(model: CausalLM) -> torch.device:
    if isinstance(model, nn.Module):
        for tensor in (*model.parameters(), *model.buffers()):
            return tensor.device
    return torch.device("cpu")


def _pick_token(
    step_logits: torch.Tensor,
    do_sample: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
) -> torch.Tensor:
    greedy = torch.argmax(step_logits, dim=-1)
    if do_sample is None and temperature is None:
        return greedy
    if do_sample is None or temperature is None:
        raise ValueError("do_sample and temperature must either both be provided or both be None")
    safe_temp = temperature.to(step_logits.dtype).clamp(min=1e-6)
    u = torch.rand_like(step_logits).clamp(min=1e-6, max=1.0 - 1e-6)
    sampled = torch.argmax(step_logits / safe_temp - torch.log(-torch.log(u)), dim=-1)
    return torch.where(do_sample & (temperature > 0.0), sampled, greedy)


class WhileLoopDecoder(nn.Module):
    """Runs prefill and autoregressive decode inside a single torch WhileLoop."""

    eos_tensor: torch.Tensor

    def __init__(
        self, model: CausalLM, cache: StaticCache, max_new_tokens: int, eos_token_ids: Sequence[int] = (),
        *, pad_token_id: int | None = None, reset_cache: bool = True, device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        stop_ids = tuple(dict.fromkeys(int(tok) for tok in eos_token_ids))
        resolved_device = device if device is not None else _infer_device(model)
        self.model: CausalLM = model
        self.cache, self.max_new_tokens, self.eos_token_ids, self.reset_cache = cache, max_new_tokens, stop_ids, reset_cache
        self._has_eos = len(stop_ids) > 0
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else (stop_ids[0] if stop_ids else 0)
        buf_ids = stop_ids if stop_ids else (self.pad_token_id,)
        self.register_buffer("eos_tensor", torch.tensor(buf_ids, dtype=torch.long, device=resolved_device), persistent=False)

    def _is_eos(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens.unsqueeze(-1) == self.eos_tensor).any(dim=-1)

    def _validate_inputs(
        self,
        prompt_ids: torch.Tensor,
        do_sample: torch.Tensor | None,
        temperature: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ) -> tuple[int, int]:
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] < 1 or prompt_ids.shape[1] < 1:
            raise ValueError(f"prompt_ids must have shape [B, P] with B >= 1 and P >= 1, got {tuple(prompt_ids.shape)}")
        if (do_sample is None) != (temperature is None):
            raise ValueError("do_sample and temperature must either both be provided or both be None")
        bsz, prompt_len = prompt_ids.shape
        needed = prompt_len + self.max_new_tokens - 1
        if needed > self.cache.max_cache_len:
            raise ValueError(f"cache max_cache_len ({self.cache.max_cache_len}) is smaller than prompt_len + max_new_tokens - 1 ({needed})")
        if attention_mask is not None and tuple(attention_mask.shape) != (bsz, prompt_len):
            raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} must match prompt_ids {(bsz, prompt_len)}")
        return bsz, prompt_len

    def forward(
        self,
        prompt_ids: torch.Tensor,
        do_sample: torch.Tensor | None = None,
        temperature: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Prefills prompt_ids and generates max_new_tokens tokens in one graph.

        Pass do_sample=None and temperature=None for direct greedy argmax without
        tracing the stochastic sampling branch. Pass attention_mask=None for
        unpadded prompts so decode skips per-batch 4D masks and preserves the
        pure causal mask expected by vxpu::gqa_attention.
        """
        bsz, prompt_len = self._validate_inputs(prompt_ids, do_sample, temperature, attention_mask)
        if self.reset_cache:
            self.cache.reset()

        device = prompt_ids.device
        logits = self.model(prompt_ids, cache=self.cache, cache_position=torch.arange(prompt_len, device=device, dtype=torch.long), attention_mask=attention_mask)
        first_tok = _pick_token(logits[:, -1, :].float(), do_sample, temperature)
        if self.max_new_tokens == 1:
            return first_tok.unsqueeze(1)

        out_tokens = torch.full((bsz, self.max_new_tokens), self.pad_token_id, dtype=torch.long, device=device)
        out_tokens = out_tokens.index_copy(1, torch.zeros((1,), dtype=torch.long, device=device), first_tok.unsqueeze(1))
        done0 = self._is_eos(first_tok) if self._has_eos else torch.zeros((bsz,), dtype=torch.bool, device=device)
        decode_mask: torch.Tensor | None = (
            torch.cat((attention_mask.bool(), torch.ones((bsz, self.max_new_tokens - 1), dtype=torch.bool, device=device)), dim=1)
            if attention_mask is not None
            else None
        )

        def cond_fn(step: torch.Tensor, cur_tok: torch.Tensor, tokens: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
            del cur_tok, tokens
            return (step < self.max_new_tokens) & (~done.all()) if self._has_eos else step < self.max_new_tokens

        def body_fn(
            step: torch.Tensor, cur_tok: torch.Tensor, tokens: torch.Tensor, done: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            pos = (prompt_len - 1) + step
            step_logits = self.model(
                cur_tok.unsqueeze(1), cache=self.cache, cache_position=pos.unsqueeze(0), attention_mask=decode_mask
            )[:, -1, :].float()
            next_tok = _pick_token(step_logits, do_sample, temperature)
            if self._has_eos:
                next_tok = torch.where(done, torch.full_like(cur_tok, self.pad_token_id), next_tok)
                next_done = done | self._is_eos(next_tok)
            else:
                next_done = done.clone()
            return step + 1, next_tok, tokens.index_copy(1, step.unsqueeze(0), next_tok.unsqueeze(1)), next_done

        _, _, final_tokens, _ = _while_loop(cond_fn, body_fn, (torch.ones((), dtype=torch.long, device=device), first_tok, out_tokens, done0))
        return final_tokens


def _normalize_prompt_buckets(prompt_buckets: Sequence[int], max_prompt_len: int) -> tuple[int, ...]:
    raw = tuple(int(bucket) for bucket in prompt_buckets)
    if not raw:
        raise ValueError("prompt_buckets must not be empty")
    if any(bucket < 1 for bucket in raw):
        raise ValueError(f"prompt_buckets values must be >= 1, got {raw}")
    valid = tuple(bucket for bucket in sorted(set(raw)) if bucket <= max_prompt_len)
    if not valid:
        raise ValueError(f"no prompt_buckets fit max_prompt_len ({max_prompt_len}); got {raw}")
    return valid


class WhileLoopGenerator:
    """Compiles a WhileLoopDecoder and caches sampling tensors to avoid recompilations."""

    def __init__(
        self, model: CausalLM, max_new_tokens: int, eos_token_ids: Sequence[int] = (), *, cache: StaticCache | None = None,
        batch_size: int | None = None, max_cache_len: int | None = None, pad_token_id: int | None = None,
        reset_cache: bool = True, compile: bool = True, compile_mode: str | None = None, device: torch.device | None = None,
        prompt_buckets: Sequence[int] | None = None,
    ) -> None:
        if cache is None:
            if batch_size is None or max_cache_len is None:
                raise ValueError("provide either cache or both batch_size and max_cache_len")
            resolved_cache = model.allocate_cache(batch_size, max_cache_len, device=device)
        else:
            if batch_size is not None or max_cache_len is not None:
                raise ValueError("pass either cache or batch_size/max_cache_len, not both")
            resolved_cache = cache

        self.device, self.cache = (device if device is not None else _infer_device(model)), resolved_cache
        self.decoder = WhileLoopDecoder(
            model, resolved_cache, max_new_tokens, eos_token_ids, pad_token_id=pad_token_id, reset_cache=reset_cache, device=self.device
        )
        self.prompt_buckets: tuple[int, ...] | None = (
            _normalize_prompt_buckets(prompt_buckets, max(0, resolved_cache.max_cache_len - max_new_tokens + 1))
            if prompt_buckets is not None
            else None
        )
        self.compile_mode = compile_mode if compile_mode is not None else resolve_compile_mode(self.device)
        self._mark_cudagraph_step = compile and self.device.type == "cuda"
        self._clone_cudagraph_out = self._mark_cudagraph_step and self.compile_mode == "reduce-overhead"
        if compile:
            wrapper = _CompiledDecoder(self.decoder)
            compiled = torch.compile(wrapper, mode=self.compile_mode, fullgraph=True, dynamic=False)
            finalizer = weakref.finalize(compiled, _release_compiled_code, wrapper.forward_code)
            finalizer.atexit = False
            self._runner: Callable[..., torch.Tensor] = cast(Callable[..., torch.Tensor], compiled)
        else:
            self._runner = self.decoder
        self._sample_true: torch.Tensor | None = None
        self._temp_tensors: dict[float, torch.Tensor] = {}

    def _bucket_prompt(
        self, prompt_ids: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.prompt_buckets is not None
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] < 1 or prompt_ids.shape[1] < 1:
            raise ValueError(f"prompt_ids must have shape [B, P] with B >= 1 and P >= 1, got {tuple(prompt_ids.shape)}")
        bsz, prompt_len = prompt_ids.shape
        if attention_mask is not None and tuple(attention_mask.shape) != (bsz, prompt_len):
            raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} must match prompt_ids {(bsz, prompt_len)}")
        idx = bisect_left(self.prompt_buckets, prompt_len)
        if idx >= len(self.prompt_buckets):
            raise ValueError(
                f"prompt length {prompt_len} exceeds largest valid prompt bucket {self.prompt_buckets[-1]} "
                f"(valid buckets: {self.prompt_buckets})"
            )
        pad_len = self.prompt_buckets[idx] - prompt_len
        mask_bool = (
            torch.ones((bsz, prompt_len), dtype=torch.bool, device=prompt_ids.device)
            if attention_mask is None
            else attention_mask.bool()
        )
        if pad_len > 0:
            return (
                F.pad(prompt_ids, (pad_len, 0), value=self.decoder.pad_token_id),
                F.pad(mask_bool, (pad_len, 0), value=False),
            )
        return prompt_ids.contiguous(), mask_bool.contiguous()

    def _validate_temperature(self, temperature: float) -> float:
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {temperature}")
        return float(temperature)

    def _temperature_tensor(self, temp_val: float) -> torch.Tensor:
        if (cached := self._temp_tensors.get(temp_val)) is not None:
            return cached
        tensor = torch.tensor(temp_val, dtype=torch.float32, device=self.device)
        if len(self._temp_tensors) < 16:
            self._temp_tensors[temp_val] = tensor
        return tensor

    def generate(
        self, prompt_ids: torch.Tensor, *, attention_mask: torch.Tensor | None = None, do_sample: bool = False, temperature: float = 1.0
    ) -> torch.Tensor:
        """Generates max_new_tokens token IDs for each row in prompt_ids."""
        temp_val = self._validate_temperature(temperature)
        if do_sample and temp_val > 0.0:
            if self._sample_true is None:
                self._sample_true = torch.tensor(True, dtype=torch.bool, device=self.device)
            sample_tensor: torch.Tensor | None = self._sample_true
            temp_tensor: torch.Tensor | None = self._temperature_tensor(temp_val)
        else:
            sample_tensor, temp_tensor = None, None
        with torch.no_grad():
            if self.prompt_buckets is not None:
                prompt_ids, attention_mask = self._bucket_prompt(prompt_ids, attention_mask)
            if self._mark_cudagraph_step:
                torch.compiler.cudagraph_mark_step_begin()
            out = (
                self._runner(prompt_ids, sample_tensor, temp_tensor)
                if attention_mask is None
                else self._runner(prompt_ids, sample_tensor, temp_tensor, attention_mask)
            )
            return out.clone() if self._clone_cudagraph_out else out

    def trim(self, token_rows: Sequence[Sequence[int]], *, include_eos: bool = True) -> list[list[int]]:
        """Trims trailing padding tokens using this generator's EOS token IDs."""
        return trim_eos(token_rows, self.decoder.eos_token_ids, include_eos=include_eos)

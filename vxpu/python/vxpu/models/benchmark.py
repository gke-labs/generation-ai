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

"""Teacher-forced golden correctness and roofline benchmark runner for pure-PyTorch models."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import importlib
import json
import math
import re
import sys
import time
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

import torch
import torch.nn as nn

from .hf_loader import HF_DTYPES, PretrainedSession, load_pretrained

if TYPE_CHECKING:
    from vxpu.remote import SessionStats

SCHEMA_VERSION: int = 1
DEFAULT_VXPU_TIMEOUT_S: float = 600.0
DEFAULT_BADPLAN_MIN_ROOFLINE_PCT: float = 40.0
_BADPLAN_MAX_NAME_CHARS: int = 64
_BADPLAN_MAX_ERROR_CHARS: int = 200
_BADPLAN_PRIVATE_RE: re.Pattern[str] = re.compile(
    r"\b(?:(?:projects|clusters)/[A-Za-z0-9_.-]+|gke_[A-Za-z0-9_-]+"
    r"|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:cluster\.local|internal|localdomain)"
    r"|(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?)\b"
)
_GAP_EDGES: tuple[tuple[float, str], ...] = (
    (0.01, "<0.01"), (0.05, "0.01-0.05"), (0.1, "0.05-0.1"),
    (0.25, "0.1-0.25"), (0.5, "0.25-0.5"), (1.0, "0.5-1.0"), (2.0, "1.0-2.0"),
)
_GAP_OVERFLOW: str = ">=2.0"
_GAP_NON_FINITE: str = "non_finite"


class StaticCache(Protocol):
    """Static KV and recurrent state cache supported by pure-PyTorch models."""

    def reset(self) -> None: ...


class CausalLM(Protocol):
    """Pure-PyTorch causal language model interface for golden benchmarking."""

    def allocate_cache(
        self, batch_size: int, max_cache_len: int, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> StaticCache: ...
    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterable[tuple[str, nn.Parameter]]: ...
    def __call__(
        self, input_ids: torch.Tensor, cache: Any = None, cache_position: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor: ...


class GoldenTrace(TypedDict):
    """Schema-versioned golden greedy-decoding trace serialized as gzipped JSON."""

    schema_version: int
    model_id: str
    device: str
    dtype: str
    top_k: int
    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    golden_tokens: list[list[int]]
    topk_ids: list[list[list[int]]]
    topk_vals: list[list[list[float]]]


class BucketStats(TypedDict):
    """Per-position-bucket match accuracy for detecting long-horizon cache drift."""

    start_step: int
    end_step: int
    total: int
    exact_match_pct: float
    top5_match_pct: float


class MismatchDetail(TypedDict):
    """Diagnostic record for one mismatched teacher-forced prediction."""

    batch_index: int
    step: int
    golden_token: int
    predicted_token: int
    golden_rank: int | None
    logit_gap: float | None
    golden_margin: float


class WorkerFunctionSummary(TypedDict):
    """Compiled function timing summary captured from torch_vxpu.worker_stats()."""

    name: str
    call_count: int
    compile_ms: float
    warm_call_count: int
    warm_mean_ms: float
    compile_status: str


class BadPlanReport(TypedDict):
    """Privacy-safe BADPLAN diagnostic attached when compile or roofline health degrades."""

    reasons: list[str]
    eager_fallback_functions: list[str]
    roofline_utilization_pct: float | None
    min_roofline_pct: float
    markdown: str


class AccuracyMetrics(TypedDict):
    """Aggregate correctness and drift diagnostics from teacher-forced replay."""

    total_tokens: int
    mismatches: int
    exact_match_pct: float
    top2_match_pct: float
    top5_match_pct: float
    max_bucket_drop_pct: float
    buckets: list[BucketStats]
    logit_gap_histogram: dict[str, int]
    worst_mismatches: list[MismatchDetail]


class PerfMetrics(TypedDict):
    """Latency, throughput, and HBM memory-bandwidth roofline measurements."""

    device: str
    compiled: bool
    batch_size: int
    prompt_len: int
    decode_steps: int
    warmup_steps: int
    cold_prefill_ms: float
    warm_prefill_ms: float
    cold_decode_ms: float
    warm_decode_ms_per_step: float
    decode_tok_per_s: float
    active_weight_bytes: int
    measured_hbm_gbps: float | None
    achieved_gbps: float | None
    roofline_utilization_pct: float | None
    worker_functions: list[WorkerFunctionSummary]


class ReplayReport(TypedDict):
    """Schema-versioned JSON summary emitted by teacher-forced replay."""

    schema_version: int
    passed: bool
    failures: list[str]
    perf: PerfMetrics
    accuracy: AccuracyMetrics
    badplan: BadPlanReport | None


@dataclass(frozen=True)
class Thresholds:
    """Optional accuracy gating thresholds for regression checks."""

    min_exact_pct: float | None = None
    min_top2_pct: float | None = None
    min_top5_pct: float | None = None
    max_bucket_drop_pct: float | None = None


@dataclass(frozen=True)
class _ReplayLoopResult:
    pred_ids_tb: list[list[int]]
    pred_vals_tb: list[list[float]]
    gold_vals_tb: list[list[float]]
    warmup_steps: int
    cold_prefill_ms: float
    warm_prefill_ms: float
    cold_decode_ms: float
    warm_decode_ms_per_step: float
    decode_tok_per_s: float


def _tolist(t: torch.Tensor) -> Any:
    return cast(Callable[[], Any], getattr(t, "tolist"))()


def save_trace(trace: GoldenTrace, path: str) -> None:
    """Writes a GoldenTrace as compact gzip-compressed JSON."""
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(trace, f, separators=(",", ":"), allow_nan=False)


def load_trace(path: str) -> GoldenTrace:
    """Loads and validates a gzip-compressed GoldenTrace JSON file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = cast(Mapping[str, Any], json.load(f))
    version = int(raw["schema_version"])
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported trace schema_version {version}; expected {SCHEMA_VERSION}")
    trace: GoldenTrace = {
        "schema_version": version,
        "model_id": str(raw.get("model_id", "")),
        "device": str(raw.get("device", "")),
        "dtype": str(raw.get("dtype", "")),
        "top_k": int(raw["top_k"]),
        "input_ids": [[int(x) for x in r] for r in cast(list[list[Any]], raw["input_ids"])],
        "attention_mask": [[int(x) for x in r] for r in cast(list[list[Any]], raw["attention_mask"])],
        "golden_tokens": [[int(x) for x in r] for r in cast(list[list[Any]], raw["golden_tokens"])],
        "topk_ids": [[[int(x) for x in s] for s in seq] for seq in cast(list[list[list[Any]]], raw["topk_ids"])],
        "topk_vals": [[[float(x) for x in s] for s in seq] for seq in cast(list[list[list[Any]]], raw["topk_vals"])],
    }
    if not trace["input_ids"] or not trace["input_ids"][0] or not trace["golden_tokens"] or not trace["golden_tokens"][0]:
        raise ValueError("GoldenTrace must contain non-empty input_ids and golden_tokens")
    bsz, prompt_len, steps = len(trace["input_ids"]), len(trace["input_ids"][0]), len(trace["golden_tokens"][0])
    prompt_fields = (trace["input_ids"], trace["attention_mask"])
    step_fields = (trace["golden_tokens"], trace["topk_ids"], trace["topk_vals"])
    if any(len(seq) != bsz or any(len(r) != prompt_len for r in seq) for seq in prompt_fields) or any(
        len(seq) != bsz or any(len(r) != steps for r in seq) for seq in step_fields
    ):
        raise ValueError("GoldenTrace batch and step dimensions are inconsistent")
    return trace


def sync_device(device: torch.device) -> None:
    """Synchronizes pending device work before or after wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "vxpu":
        import torch_vxpu

        torch_vxpu.synchronize()


def _sanitize_badplan_text(raw: str, max_chars: int) -> str:
    collapsed = " ".join(_BADPLAN_PRIVATE_RE.sub("<redacted>", raw).split()).replace("`", "'")
    return collapsed if len(collapsed) <= max_chars else collapsed[: max_chars - 3] + "..."


def active_session_stats(device: torch.device) -> SessionStats | None:
    """Returns live torch_vxpu worker statistics when running on an active vxpu session."""
    if device.type != "vxpu":
        return None
    import torch_vxpu

    return None if torch_vxpu.active_session() is None else torch_vxpu.worker_stats()


def _summarize_worker_functions(session_stats: SessionStats | None) -> list[WorkerFunctionSummary]:
    if session_stats is None:
        return []
    return [
        {"name": fn.name, "call_count": fn.call_count, "compile_ms": fn.compile_ms, "warm_call_count": fn.warm_call_count, "warm_mean_ms": fn.warm_mean_ms, "compile_status": fn.compile_status}
        for fn in session_stats.functions
    ]


def build_badplan_report(
    perf: PerfMetrics, session_stats: SessionStats | None, *, min_roofline_pct: float = DEFAULT_BADPLAN_MIN_ROOFLINE_PCT,
) -> BadPlanReport | None:
    """Builds a privacy-safe BADPLAN report on eager fallback or low roofline utilization."""
    fallbacks = [fn for fn in session_stats.functions if fn.compile_status == "eager_fallback"] if session_stats is not None else []
    roofline_pct = perf["roofline_utilization_pct"]
    reasons = (["eager_fallback"] if fallbacks else []) + (["low_roofline_utilization"] if (roofline_pct is not None and roofline_pct < min_roofline_pct) else [])
    if not reasons:
        return None

    fallback_names = [_sanitize_badplan_text(fn.name, _BADPLAN_MAX_NAME_CHARS) or "unnamed_function" for fn in fallbacks]
    dev_label = _sanitize_badplan_text((session_stats.device if session_stats is not None and session_stats.device else perf["device"]), _BADPLAN_MAX_NAME_CHARS) or "unknown"
    lines = [
        "## BADPLAN Diagnostic",
        "",
        f"- **Reasons:** {', '.join(f'`{r}`' for r in reasons)}",
        f"- **Device:** `{dev_label}` (compiled=`{perf['compiled']}`)",
        f"- **Shape:** batch=`{perf['batch_size']}`, prompt_len=`{perf['prompt_len']}`, decode_steps=`{perf['decode_steps']}`",
    ]
    if perf["warm_decode_ms_per_step"] > 0.0:
        lines.append(f"- **Decode latency:** {perf['warm_decode_ms_per_step']:.3f} ms/step ({perf['decode_tok_per_s']:.1f} tok/s)")
    if roofline_pct is not None and perf["achieved_gbps"] is not None and perf["measured_hbm_gbps"] is not None:
        lines.append(f"- **Roofline:** {roofline_pct:.1f}% utilization ({perf['achieved_gbps']:.1f} / {perf['measured_hbm_gbps']:.1f} GB/s, threshold {min_roofline_pct:.1f}%)")
    if fallbacks:
        lines.append("- **Eager fallback functions:**")
        for name, fn in zip(fallback_names, fallbacks):
            backend = _sanitize_badplan_text(fn.compile_backend, _BADPLAN_MAX_NAME_CHARS)
            err = _sanitize_badplan_text(fn.compile_error, _BADPLAN_MAX_ERROR_CHARS)
            lines.append(f"  - `{name}`" + (f" (`{backend}`)" if backend else "") + (f": `{err}`" if err else ""))
    return {
        "reasons": reasons, "eager_fallback_functions": fallback_names,
        "roofline_utilization_pct": roofline_pct, "min_roofline_pct": min_roofline_pct, "markdown": "\n".join(lines) + "\n",
    }


def measure_hbm_bandwidth_gbps(
    device: torch.device, *, copy_bytes: int = 256 * 1024 * 1024, warmup: int = 5, iters: int = 20
) -> float | None:
    """Measures sustained CUDA device-to-device HBM copy bandwidth in GB/s."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    src = torch.empty(max(1, copy_bytes // 4), dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    stream = torch.cuda.current_stream(device)
    start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_ev.record(stream)
    for _ in range(iters):
        dst.copy_(src)
    end_ev.record(stream)
    torch.cuda.synchronize(device)
    elapsed_s = float(start_ev.elapsed_time(end_ev)) * 1e-3
    return (2.0 * float(src.numel() * src.element_size()) * iters) / (elapsed_s * 1e9) if elapsed_s > 0.0 else None


def estimate_active_weight_bytes(model: CausalLM, batch_size: int) -> int:
    """Estimates model weight bytes read per decode step for roofline utilization."""
    cfg: object = getattr(model, "config", None)
    n_exp = int(getattr(cfg, "num_experts", 0) or getattr(cfg, "n_routed_experts", 0) or 0)
    top_k = int(getattr(cfg, "num_experts_per_tok", 0) or getattr(cfg, "top_k_experts", 0) or 0)
    exp_ratio = min(1.0, (batch_size * top_k) / n_exp) if (n_exp > 0 and top_k > 0) else 1.0
    seen: set[int] = set()
    total = 0.0
    for name, param in model.named_parameters(remove_duplicate=False):
        if "embed_tokens" in name or "ngram_embedding" in name or id(param) in seen:
            continue
        seen.add(id(param))
        nbytes = float(param.numel() * param.element_size())
        total += nbytes * exp_ratio if ".experts." in name else nbytes
    return int(round(total))


def _decode_mask(mask_cpu: torch.Tensor, max_cache_len: int) -> torch.Tensor | None:
    if bool(mask_cpu.all().item()):
        return None
    pad = max_cache_len - int(mask_cpu.shape[1])
    return mask_cpu[:, :max_cache_len] if pad <= 0 else torch.cat((mask_cpu, torch.ones((int(mask_cpu.shape[0]), pad), dtype=mask_cpu.dtype)), dim=1)


def record_golden(
    model: CausalLM, input_ids: torch.Tensor, *, num_steps: int, device: torch.device,
    attention_mask: torch.Tensor | None = None, top_k: int = 5, model_id: str = "", dtype_name: str = "",
) -> GoldenTrace:
    """Runs greedy generation on a reference model and captures a GoldenTrace."""
    if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
        raise ValueError(f"input_ids must have shape [B, P] with B, P >= 1, got {tuple(input_ids.shape)}")
    if attention_mask is not None and tuple(attention_mask.shape) != tuple(input_ids.shape):
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} must match input_ids {tuple(input_ids.shape)}")
    if num_steps < 1 or top_k < 1:
        raise ValueError(f"num_steps ({num_steps}) and top_k ({top_k}) must be >= 1")
    bsz, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
    mask_cpu = torch.ones((bsz, prompt_len), dtype=torch.long) if attention_mask is None else attention_mask.detach().to(device="cpu", dtype=torch.long)
    max_len = prompt_len + num_steps
    full_mask = _decode_mask(mask_cpu, max_len)
    mask_dev = full_mask.to(device) if full_mask is not None else None
    positions = torch.arange(max_len, device=device, dtype=torch.long)
    cache = model.allocate_cache(bsz, max_len, device=device)

    ids_steps: list[torch.Tensor] = []
    vals_steps: list[torch.Tensor] = []
    k = top_k
    with torch.no_grad():
        cur_in, cur_pos = ids_cpu.to(device), positions[:prompt_len]
        for step in range(num_steps):
            logits = model(cur_in, cache=cache, cache_position=cur_pos, attention_mask=mask_dev)
            if step == 0:
                k = min(top_k, int(logits.shape[-1]))
            vals, ids = torch.topk(logits[:, -1, :].float(), k=k, dim=-1)
            vals_steps.append(vals)
            ids_steps.append(ids)
            cur_in, cur_pos = ids[:, :1], positions[prompt_len + step : prompt_len + step + 1]
    sync_device(device)
    topk_ids_btk = torch.stack(ids_steps, dim=1).cpu()
    topk_vals_btk = torch.stack(vals_steps, dim=1).cpu()
    if not dtype_name:
        first_param = next(iter(model.named_parameters()), None)
        if first_param is not None:
            dtype_name = str(first_param[1].dtype).removeprefix("torch.")
    return {
        "schema_version": SCHEMA_VERSION, "model_id": model_id, "device": str(device), "dtype": dtype_name, "top_k": k,
        "input_ids": cast(list[list[int]], _tolist(ids_cpu)),
        "attention_mask": cast(list[list[int]], _tolist(mask_cpu)),
        "golden_tokens": cast(list[list[int]], _tolist(topk_ids_btk[:, :, 0])),
        "topk_ids": cast(list[list[list[int]]], _tolist(topk_ids_btk)),
        "topk_vals": cast(list[list[list[float]]], _tolist(topk_vals_btk)),
    }


def _evaluate_accuracy(
    trace: GoldenTrace, pred_ids_tb: list[list[int]], pred_vals_tb: list[list[float]], gold_vals_tb: list[list[float]],
    *, num_buckets: int, max_worst_mismatches: int,
) -> AccuracyMetrics:
    steps, bsz = len(pred_ids_tb), len(trace["input_ids"])
    total = steps * bsz
    exact_step, top5_step = [0] * steps, [0] * steps
    exact_n = top2_n = top5_n = 0
    hist: dict[str, int] = {label: 0 for _, label in _GAP_EDGES}
    hist[_GAP_OVERFLOW] = 0
    hist[_GAP_NON_FINITE] = 0
    mismatches: list[MismatchDetail] = []
    for step in range(steps):
        for b in range(bsz):
            pred_id, gold_id = pred_ids_tb[step][b], trace["golden_tokens"][b][step]
            pred_val, gold_val = pred_vals_tb[step][b], gold_vals_tb[step][b]
            topk_ids, topk_vals = trace["topk_ids"][b][step], trace["topk_vals"][b][step]
            is_finite = math.isfinite(pred_val) and math.isfinite(gold_val)
            is_exact = is_finite and pred_id == gold_id
            rank: int | None = None if not is_finite else (0 if is_exact else (topk_ids.index(pred_id) if pred_id in topk_ids else None))
            if is_exact:
                exact_n += 1
                exact_step[step] += 1
            if rank is not None and rank < 2:
                top2_n += 1
            if rank is not None and rank < 5:
                top5_n += 1
                top5_step[step] += 1
            if not is_exact:
                gap: float | None = max(0.0, pred_val - gold_val) if is_finite else None
                margin = (topk_vals[0] - topk_vals[1]) if len(topk_vals) >= 2 else 0.0
                label = _GAP_NON_FINITE if gap is None else next((lbl for edge, lbl in _GAP_EDGES if gap < edge), _GAP_OVERFLOW)
                hist[label] += 1
                mismatches.append({
                    "batch_index": b, "step": step, "golden_token": gold_id, "predicted_token": pred_id,
                    "golden_rank": rank, "logit_gap": gap, "golden_margin": margin,
                })
    n_b = min(max(num_buckets, 1), steps)
    buckets: list[BucketStats] = []
    for i in range(n_b):
        s, e = (i * steps) // n_b, ((i + 1) * steps) // n_b
        bt = (e - s) * bsz
        buckets.append({"start_step": s, "end_step": e, "total": bt, "exact_match_pct": 100.0 * sum(exact_step[s:e]) / bt, "top5_match_pct": 100.0 * sum(top5_step[s:e]) / bt})
    max_drop, peak = 0.0, buckets[0]["exact_match_pct"]
    for bucket in buckets[1:]:
        max_drop = max(max_drop, peak - bucket["exact_match_pct"])
        peak = max(peak, bucket["exact_match_pct"])
    mismatches.sort(key=lambda m: (0 if m["logit_gap"] is None else 1, -(m["logit_gap"] or 0.0), m["step"], m["batch_index"]))
    return {
        "total_tokens": total, "mismatches": len(mismatches),
        "exact_match_pct": 100.0 * exact_n / total, "top2_match_pct": 100.0 * top2_n / total, "top5_match_pct": 100.0 * top5_n / total,
        "max_bucket_drop_pct": max_drop, "buckets": buckets, "logit_gap_histogram": hist,
        "worst_mismatches": mismatches[: max(max_worst_mismatches, 0)],
    }


def check_thresholds(accuracy: AccuracyMetrics, thresholds: Thresholds) -> list[str]:
    """Evaluates accuracy metrics against configured regression thresholds."""
    failures: list[str] = []
    for name, actual, limit, is_min in (
        ("exact_match_pct", accuracy["exact_match_pct"], thresholds.min_exact_pct, True),
        ("top2_match_pct", accuracy["top2_match_pct"], thresholds.min_top2_pct, True),
        ("top5_match_pct", accuracy["top5_match_pct"], thresholds.min_top5_pct, True),
        ("max_bucket_drop_pct", accuracy["max_bucket_drop_pct"], thresholds.max_bucket_drop_pct, False),
    ):
        if limit is not None and ((actual < limit) if is_min else (actual > limit)):
            failures.append(f"{name} {actual:.2f}% {'<' if is_min else '>'} {limit:.2f}%")
    return failures


def _run_replay_loop(
    runner: Callable[..., torch.Tensor], cache: StaticCache, ids_dev: torch.Tensor, mask_dev: torch.Tensor | None,
    golden_dev: torch.Tensor, positions: torch.Tensor, *, device: torch.device, compile_model: bool, warmup_steps: int,
) -> _ReplayLoopResult:
    bsz, prompt_len, steps = int(ids_dev.shape[0]), int(ids_dev.shape[1]), int(golden_dev.shape[1])
    decode_steps = steps - 1
    eff_warmup = min(max(warmup_steps, 0), max(decode_steps - 1, 0))
    pred_ids: list[torch.Tensor] = []
    pred_vals: list[torch.Tensor] = []
    gold_vals: list[torch.Tensor] = []
    cold_decode_ms = warm_decode_ms = decode_tok_s = 0.0

    def run_step(tokens: torch.Tensor, pos: torch.Tensor, step: int | None) -> None:
        if compile_model:
            torch.compiler.cudagraph_mark_step_begin()
        logits = runner(tokens, cache=cache, cache_position=pos, attention_mask=mask_dev)
        if step is not None:
            last = logits[:, -1, :].float()
            p_val, p_id = last.max(dim=-1)
            pred_ids.append(p_id)
            pred_vals.append(p_val)
            gold_vals.append(last.gather(-1, golden_dev[:, step : step + 1]).squeeze(-1))

    def timed(fn: Callable[[], None]) -> float:
        sync_device(device)
        t0 = time.perf_counter()
        fn()
        sync_device(device)
        return time.perf_counter() - t0

    def decode_range(start: int, stop: int) -> None:
        for step in range(start, stop):
            tok_buf.copy_(golden_dev[:, step - 1 : step])
            pos_buf.copy_(positions[prompt_len + step - 1 : prompt_len + step])
            run_step(tok_buf, pos_buf, step)

    tok_buf = torch.empty((bsz, 1), dtype=torch.long, device=device)
    pos_buf = torch.empty((1,), dtype=torch.long, device=device)
    with torch.no_grad():
        cache.reset()
        cold_prefill_ms = timed(lambda: run_step(ids_dev, positions[:prompt_len], None)) * 1e3
        cache.reset()
        warm_prefill_ms = timed(lambda: run_step(ids_dev, positions[:prompt_len], 0)) * 1e3
        if decode_steps >= 1:
            cold_decode_s = timed(lambda: decode_range(1, 2))
            cold_decode_ms = cold_decode_s * 1e3
            decode_range(2, eff_warmup + 1)
            steady_s = cold_decode_s if eff_warmup == 0 else 0.0
            steady_start = max(2, eff_warmup + 1)
            if steady_start < steps:
                steady_s += timed(lambda: decode_range(steady_start, steps))
            steady_steps = decode_steps - eff_warmup
            if steady_steps > 0 and steady_s > 0.0:
                warm_decode_ms = (steady_s * 1e3) / steady_steps
                decode_tok_s = (steady_steps * bsz) / steady_s

    return _ReplayLoopResult(
        cast(list[list[int]], _tolist(torch.stack(pred_ids, dim=0).cpu())),
        cast(list[list[float]], _tolist(torch.stack(pred_vals, dim=0).cpu())),
        cast(list[list[float]], _tolist(torch.stack(gold_vals, dim=0).cpu())),
        eff_warmup, cold_prefill_ms, warm_prefill_ms, cold_decode_ms, warm_decode_ms, decode_tok_s,
    )


def compile_causal_lm(
    model: CausalLM, *, device: torch.device, compile_model: bool, compile_mode: str = "",
) -> Callable[..., torch.Tensor]:
    """Optionally wraps model with torch.compile using the vxpu backend on vxpu devices."""
    if not compile_model:
        return cast(Callable[..., torch.Tensor], model)
    compile_kwargs: dict[str, Any] = {"fullgraph": True}
    if compile_mode:
        compile_kwargs["mode"] = compile_mode
    if device.type == "vxpu":
        from vxpu import remote

        compile_kwargs["backend"] = remote.compiled_backend
    return cast(Callable[..., torch.Tensor], torch.compile(model, **compile_kwargs))


def build_perf_and_badplan(
    model: CausalLM, *, device: torch.device, compiled: bool, batch_size: int, prompt_len: int,
    decode_steps: int, warmup_steps: int, cold_prefill_ms: float, warm_prefill_ms: float,
    cold_decode_ms: float, warm_decode_ms_per_step: float, decode_tok_per_s: float,
    hbm_gbps: float | None = None, session_stats: SessionStats | None = None,
    badplan_min_roofline_pct: float = DEFAULT_BADPLAN_MIN_ROOFLINE_PCT,
) -> tuple[PerfMetrics, BadPlanReport | None]:
    """Computes roofline PerfMetrics and an optional privacy-safe BadPlanReport."""
    if not math.isfinite(badplan_min_roofline_pct) or badplan_min_roofline_pct < 0.0:
        raise ValueError(f"badplan_min_roofline_pct must be a finite non-negative number, got {badplan_min_roofline_pct}")
    if hbm_gbps is not None and (not math.isfinite(hbm_gbps) or hbm_gbps <= 0.0):
        raise ValueError(f"hbm_gbps must be a finite positive number, got {hbm_gbps}")
    active_bytes = estimate_active_weight_bytes(model, batch_size)
    measured_bw = hbm_gbps if hbm_gbps is not None else measure_hbm_bandwidth_gbps(device)
    achieved_gbps = (active_bytes / (warm_decode_ms_per_step * 1e-3)) / 1e9 if warm_decode_ms_per_step > 0.0 else None
    roofline_pct = (achieved_gbps / measured_bw) * 100.0 if (achieved_gbps is not None and measured_bw is not None and measured_bw > 0.0) else None
    stats = session_stats if session_stats is not None else active_session_stats(device)
    perf: PerfMetrics = {
        "device": str(device), "compiled": compiled, "batch_size": batch_size, "prompt_len": prompt_len,
        "decode_steps": decode_steps, "warmup_steps": warmup_steps, "cold_prefill_ms": cold_prefill_ms,
        "warm_prefill_ms": warm_prefill_ms, "cold_decode_ms": cold_decode_ms,
        "warm_decode_ms_per_step": warm_decode_ms_per_step, "decode_tok_per_s": decode_tok_per_s,
        "active_weight_bytes": active_bytes, "measured_hbm_gbps": measured_bw,
        "achieved_gbps": achieved_gbps, "roofline_utilization_pct": roofline_pct,
        "worker_functions": _summarize_worker_functions(stats),
    }
    return perf, build_badplan_report(perf, stats, min_roofline_pct=badplan_min_roofline_pct)


def replay_benchmark(
    model: CausalLM, trace: GoldenTrace, *, device: torch.device, compile_model: bool = False,
    compile_mode: str = "", max_steps: int = 0, warmup_steps: int = 3, num_buckets: int = 4,
    max_worst_mismatches: int = 10, hbm_gbps: float | None = None, thresholds: Thresholds | None = None,
    session_stats: SessionStats | None = None, badplan_min_roofline_pct: float = DEFAULT_BADPLAN_MIN_ROOFLINE_PCT,
) -> ReplayReport:
    """Replays a GoldenTrace with teacher forcing and returns correctness and roofline metrics."""
    if max_steps < 0:
        raise ValueError(f"max_steps must be >= 0, got {max_steps}")
    if not math.isfinite(badplan_min_roofline_pct) or badplan_min_roofline_pct < 0.0:
        raise ValueError(f"badplan_min_roofline_pct must be a finite non-negative number, got {badplan_min_roofline_pct}")
    if hbm_gbps is not None and (not math.isfinite(hbm_gbps) or hbm_gbps <= 0.0):
        raise ValueError(f"hbm_gbps must be a finite positive number, got {hbm_gbps}")
    bsz, prompt_len = len(trace["input_ids"]), len(trace["input_ids"][0])
    steps = min(max_steps, len(trace["golden_tokens"][0])) if max_steps > 0 else len(trace["golden_tokens"][0])
    max_len = prompt_len + steps
    ids_dev = torch.tensor(trace["input_ids"], dtype=torch.long, device=device)
    full_mask = _decode_mask(torch.tensor(trace["attention_mask"], dtype=torch.long), max_len)
    mask_dev = full_mask.to(device) if full_mask is not None else None
    golden_dev = torch.tensor([r[:steps] for r in trace["golden_tokens"]], dtype=torch.long, device=device)
    positions = torch.arange(max_len, device=device, dtype=torch.long)
    cache = model.allocate_cache(bsz, max_len, device=device)
    runner = compile_causal_lm(model, device=device, compile_model=compile_model, compile_mode=compile_mode)

    res = _run_replay_loop(
        runner, cache, ids_dev, mask_dev, golden_dev, positions,
        device=device, compile_model=compile_model, warmup_steps=warmup_steps,
    )
    accuracy = _evaluate_accuracy(
        trace, res.pred_ids_tb, res.pred_vals_tb, res.gold_vals_tb,
        num_buckets=num_buckets, max_worst_mismatches=max_worst_mismatches,
    )
    perf, badplan = build_perf_and_badplan(
        model, device=device, compiled=compile_model, batch_size=bsz, prompt_len=prompt_len,
        decode_steps=steps - 1, warmup_steps=res.warmup_steps, cold_prefill_ms=res.cold_prefill_ms,
        warm_prefill_ms=res.warm_prefill_ms, cold_decode_ms=res.cold_decode_ms,
        warm_decode_ms_per_step=res.warm_decode_ms_per_step, decode_tok_per_s=res.decode_tok_per_s,
        hbm_gbps=hbm_gbps, session_stats=session_stats, badplan_min_roofline_pct=badplan_min_roofline_pct,
    )
    failures = check_thresholds(accuracy, thresholds) if thresholds is not None else []
    return {"schema_version": SCHEMA_VERSION, "passed": not failures, "failures": failures, "perf": perf, "accuracy": accuracy, "badplan": badplan}


def _parse_prompt_ids(spec: str) -> torch.Tensor:
    rows = [[int(t.strip()) for t in row.split(",") if t.strip()] for row in spec.split(";") if row.strip()]
    if not rows or any(len(r) != len(rows[0]) or not r for r in rows):
        raise ValueError(f"Invalid --prompt-ids specification: {spec!r}")
    return torch.tensor(rows, dtype=torch.long)


def _tokenize_prompt(model_dir: str, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = cast(Any, importlib.import_module("transformers")).AutoTokenizer.from_pretrained(model_dir)(prompt, return_tensors="pt")
    return cast(torch.Tensor, encoded["input_ids"]), cast(torch.Tensor, encoded["attention_mask"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Teacher-forced golden correctness and roofline benchmark runner.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("record", "Record a compressed golden trace."), ("replay", "Replay a golden trace and report roofline metrics.")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--model-dir", required=True, help="Local checkpoint directory or Hugging Face repo ID.")
        p.add_argument("--device", default="cpu", help="Target device (cpu, cuda, cuda:N, or vxpu).")
        p.add_argument("--dtype", default="bfloat16", choices=sorted(HF_DTYPES), help="Model compute dtype.")
        p.add_argument("--vxpu-router", default="", help="Optional router address when --device is vxpu.")
        p.add_argument("--vxpu-remote-device", default="cuda", help="Remote worker device when --device is vxpu.")
        p.add_argument(
            "--vxpu-timeout",
            type=float,
            default=DEFAULT_VXPU_TIMEOUT_S,
            help="RPC timeout in seconds when --device is vxpu.",
        )
        if name == "record":
            p.add_argument("--output", required=True, help="Output path for the gzip-compressed JSON golden trace.")
            p.add_argument("--prompt-ids", default="", help="Comma-separated token IDs (semicolon-separated for batches).")
            p.add_argument("--prompt", default="", help="Prompt text tokenized with AutoTokenizer from --model-dir.")
            p.add_argument("--steps", type=int, default=64, help="Number of greedy tokens to generate.")
            p.add_argument("--top-k", type=int, default=5, help="Number of top logits saved per step.")
        else:
            p.add_argument("--trace", required=True, help="Input path to a gzip-compressed JSON golden trace.")
            p.add_argument("--compile", action="store_true", help="Compile the model with torch.compile(fullgraph=True).")
            p.add_argument("--compile-mode", default="", help="Optional torch.compile mode (for example reduce-overhead).")
            p.add_argument("--max-steps", type=int, default=0, help="Maximum trace steps to replay (0 replays all steps).")
            p.add_argument("--warmup-steps", type=int, default=3, help="Decode warmup steps excluded from steady-state timing.")
            p.add_argument("--buckets", type=int, default=4, help="Number of position buckets for drift diagnostics.")
            p.add_argument("--hbm-gbps", type=float, default=None, help="Manual HBM bandwidth override in GB/s.")
            p.add_argument("--badplan-min-roofline-pct", type=float, default=DEFAULT_BADPLAN_MIN_ROOFLINE_PCT, help="Emit a BADPLAN report below this roofline %%.")
            p.add_argument("--min-exact-pct", type=float, default=None, help="Fail if exact-match %% falls below this value.")
            p.add_argument("--min-top2-pct", type=float, default=None, help="Fail if top-2 match %% falls below this value.")
            p.add_argument("--min-top5-pct", type=float, default=None, help="Fail if top-5 match %% falls below this value.")
            p.add_argument("--max-bucket-drop-pct", type=float, default=None, help="Fail if bucket exact-match drop exceeds this value.")
            p.add_argument("--output-json", default="", help="Optional file path for writing the JSON summary report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs the golden trace recorder or teacher-forced replay CLI and returns an exit code."""
    args = _build_parser().parse_args(argv)
    dev_str = str(args.device)
    is_vxpu = dev_str == "vxpu" or dev_str.startswith("vxpu:")
    if is_vxpu:
        if dev_str.startswith("vxpu:") and not dev_str[5:].isdigit():
            raise ValueError(f"Invalid vxpu device index: {dev_str!r}")
    else:
        torch.device(dev_str)
    vxpu_timeout = float(args.vxpu_timeout)
    if not math.isfinite(vxpu_timeout) or vxpu_timeout <= 0.0:
        raise ValueError(f"--vxpu-timeout must be a finite positive number, got {args.vxpu_timeout}")

    input_ids: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    loaded_trace: GoldenTrace | None = None
    if args.command == "record":
        if bool(args.prompt_ids) == bool(args.prompt):
            raise SystemExit("record requires exactly one of --prompt-ids or --prompt")
        if int(args.steps) < 1 or int(args.top_k) < 1:
            raise ValueError(f"--steps ({args.steps}) and --top-k ({args.top_k}) must be >= 1")
        input_ids, mask = (_parse_prompt_ids(str(args.prompt_ids)), None) if args.prompt_ids else _tokenize_prompt(str(args.model_dir), str(args.prompt))
    else:
        if int(args.max_steps) < 0:
            raise ValueError(f"--max-steps must be >= 0, got {args.max_steps}")
        loaded_trace = load_trace(str(args.trace))

    with ExitStack() as stack:
        session: PretrainedSession | None = None
        if is_vxpu:
            import torch_vxpu

            session = stack.enter_context(
                torch_vxpu.connect(
                    args.vxpu_router or None,
                    device=str(args.vxpu_remote_device),
                    timeout=vxpu_timeout,
                )
            )
        device = torch.device(dev_str)
        loaded = load_pretrained(
            str(args.model_dir),
            device=device,
            dtype=HF_DTYPES[str(args.dtype)],
            session=session,
        )
        loaded.model.eval()
        model = cast(CausalLM, loaded.model)
        if args.command == "record":
            assert input_ids is not None
            trace = record_golden(
                model, input_ids, num_steps=int(args.steps), device=device, attention_mask=mask,
                top_k=int(args.top_k), model_id=str(args.model_dir), dtype_name=str(args.dtype),
            )
            save_trace(trace, str(args.output))
            print(json.dumps({"saved": str(args.output), "steps": len(trace["golden_tokens"][0]), "top_k": trace["top_k"]}, allow_nan=False))
            return 0
        assert loaded_trace is not None
        report = replay_benchmark(
            model, loaded_trace, device=device, compile_model=bool(args.compile),
            compile_mode=str(args.compile_mode), max_steps=int(args.max_steps), warmup_steps=int(args.warmup_steps),
            num_buckets=int(args.buckets), hbm_gbps=cast(float | None, args.hbm_gbps),
            badplan_min_roofline_pct=float(args.badplan_min_roofline_pct),
            thresholds=Thresholds(
                cast(float | None, args.min_exact_pct), cast(float | None, args.min_top2_pct),
                cast(float | None, args.min_top5_pct), cast(float | None, args.max_bucket_drop_pct),
            ),
        )
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.output_json:
            with open(str(args.output_json), "w", encoding="utf-8") as f:
                print(payload, file=f)
        print(payload)
        return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

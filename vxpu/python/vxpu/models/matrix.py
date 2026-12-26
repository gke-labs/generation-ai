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

"""Multi-model roofline and BADPLAN matrix runner for pure-PyTorch models."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
import sys
import time
from typing import TYPE_CHECKING, TypedDict, cast

import torch
import torch.nn as nn

from . import benchmark, deepseek_v2, deepseek_v41, gemma4, hf_loader, llama, muse_glimmer, qwen2_5, qwen3, qwen4

if TYPE_CHECKING:
    from vxpu.remote import SessionStats

SCHEMA_VERSION: int = 1
SYNTHETIC_MODEL_NAMES: tuple[str, ...] = (
    "qwen2_5", "qwen3", "qwen3_moe", "qwen4", "gemma4", "deepseek_v2", "deepseek_v41", "muse_glimmer", "llama",
)


class MatrixModelReport(TypedDict):
    """Per-model roofline measurements and optional BADPLAN summary."""

    name: str
    source: str
    model_type: str
    dtype: str
    perf: benchmark.PerfMetrics
    badplan: benchmark.BadPlanReport | None


class MatrixReport(TypedDict):
    """Schema-versioned JSON report emitted by the multi-model roofline matrix runner."""

    schema_version: int
    device: str
    compiled: bool
    badplan_min_roofline_pct: float
    passed: bool
    badplan_models: list[str]
    results: list[MatrixModelReport]


def build_synthetic_model(name: str, *, device: torch.device, dtype: torch.dtype) -> tuple[str, benchmark.CausalLM]:
    """Constructs and deterministically initializes a tiny pure-PyTorch model on device."""
    builders: dict[str, tuple[str, Callable[[], nn.Module]]] = {
        "qwen2_5": ("qwen2", lambda: qwen2_5.Qwen2_5ForCausalLM(qwen2_5.Qwen2_5Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True, dtype=dtype))),
        "qwen3": ("qwen3", lambda: qwen3.Qwen3ForCausalLM(qwen3.Qwen3Config(
            model_type="qwen3", vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, tie_word_embeddings=True, dtype=dtype))),
        "qwen3_moe": ("qwen3_moe", lambda: qwen3.Qwen3ForCausalLM(qwen3.Qwen3Config(
            model_type="qwen3_moe", vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, norm_topk_prob=True, tie_word_embeddings=False, dtype=dtype))),
        "qwen4": ("qwen4_moe_text", lambda: qwen4.Qwen4ForCausalLM(qwen4.Qwen4Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=2, layer_types=("linear_attention", "full_attention"), num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, moe_intermediate_size=32,
            shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4,
            indexer_compress_ratio=2, ple_layer_ids=(1,), ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=4, ngram_vocab_size_base=256,
            make_ngram_vocab_size_divisible_by=16, hc_count=2, hc_lowrank=8, max_position_embeddings=128, tie_word_embeddings=False, dtype=dtype))),
        "gemma4": ("gemma4_text", lambda: gemma4.Gemma4ForCausalLM(gemma4.Gemma4Config(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
            global_head_dim=32, sliding_window=4, layer_types=("sliding_attention", "full_attention"), attention_k_eq_v=True, final_logit_softcapping=30.0,
            enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=24, tie_word_embeddings=True, dtype=dtype))),
        "deepseek_v2": ("deepseek_v2", lambda: deepseek_v2.DeepSeekV2ForCausalLM(deepseek_v2.DeepSeekV2Config(
            vocab_size=64, hidden_size=32, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1,
            n_routed_experts=4, num_experts_per_tok=2, moe_layer_freq=1, first_k_dense_replace=1, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=12,
            max_position_embeddings=128, dtype=dtype))),
        "deepseek_v41": ("deepseek_v41_text", lambda: deepseek_v41.DeepSeekV41ForCausalLM(deepseek_v41.DeepSeekV41Config(
            vocab_size=64, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=1, head_dim=16,
            qk_rope_head_dim=8, q_lora_rank=16, o_lora_rank=16, o_groups=2, swiglu_limit=6.0, rms_norm_eps=1e-6, max_position_embeddings=128,
            rope_scaling_factor=4.0, rope_original_max_position_embeddings=64, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
            sliding_window=4, compress_ratios=(0, 2, 2, 1), kv_source_layer_ids=(1, 3), index_source_layer_ids=(1, 2, 3), index_n_heads=4,
            index_head_dim=16, index_topk=4, candidate_source_layer_id=1, candidate_topk_blocks=2, candidate_block_size=2, hc_mult=2,
            hc_sinkhorn_iters=4, engram_layer_ids=(1,), engram_max_ngram_size=3, engram_vocab_size=29, engram_n_heads=2, engram_head_dim=8,
            dtype=dtype))),
        "muse_glimmer": ("muse_glimmer_text", lambda: muse_glimmer.MuseGlimmerForCausalLM(muse_glimmer.MuseGlimmerConfig(
            vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=16, num_key_value_heads=1, head_dim=4, sliding_window=4, dtype=dtype))),
        "llama": ("llama", lambda: llama.LlamaForCausalLM(llama.LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, rope_theta=500000.0, rope_type="llama3",
            tie_word_embeddings=True, dtype=dtype))),
    }
    if name not in builders:
        raise ValueError(f"Unknown synthetic model {name!r}. Supported: {', '.join(SYNTHETIC_MODEL_NAMES)}")
    model_type, factory = builders[name]
    gen, model = torch.Generator(device="cpu").manual_seed(0), factory()
    with torch.no_grad():
        for pname, param in model.named_parameters():
            if "A_log" in pname:
                param.fill_(-1.0)
            elif param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)
            elif any(tok in pname for tok in ("norm", "scale", "scalar")):
                param.fill_(1.0)
            else:
                param.zero_()
    model.to(dtype=dtype).to(device=device).eval()
    return model_type, cast(benchmark.CausalLM, model)


def delta_session_stats(before: SessionStats | None, after: SessionStats | None) -> SessionStats | None:
    """Returns functions newly registered or newly called between two SessionStats snapshots."""
    if after is None or before is None:
        return after
    prev = {fn.handle: fn.call_count for fn in before.functions}
    return replace(after, functions=tuple(fn for fn in after.functions if fn.handle not in prev or fn.call_count > prev[fn.handle]))


def benchmark_model(
    model: benchmark.CausalLM, *, name: str, source: str, model_type: str, dtype_name: str, device: torch.device,
    batch_size: int = 1, prompt_len: int = 8, warmup_steps: int = 2, decode_steps: int = 8, compile_model: bool = False,
    compile_mode: str = "", hbm_gbps: float | None = None, session_stats: SessionStats | None = None,
    badplan_min_roofline_pct: float = benchmark.DEFAULT_BADPLAN_MIN_ROOFLINE_PCT,
) -> MatrixModelReport:
    """Runs prefill and steady-state decode timing for one model and attaches roofline and BADPLAN stats."""
    if batch_size < 1 or prompt_len < 1 or decode_steps < 1 or warmup_steps < 0:
        raise ValueError("batch_size, prompt_len, and decode_steps must be >= 1; warmup_steps must be >= 0")
    total_decode, max_len = warmup_steps + decode_steps, prompt_len + warmup_steps + decode_steps + 1
    vocab = max(1, int(getattr(getattr(model, "config", None), "vocab_size", 64) or 64))
    prompt_ids = torch.arange(prompt_len, device=device, dtype=torch.long).remainder(vocab).unsqueeze(0).expand(batch_size, -1).contiguous()
    positions = torch.arange(max_len, device=device, dtype=torch.long)
    cache = model.allocate_cache(batch_size, max_len, device=device)
    runner = benchmark.compile_causal_lm(model, device=device, compile_model=compile_model, compile_mode=compile_mode)
    before = None if session_stats is not None else benchmark.active_session_stats(device)
    tok_buf, pos_buf = torch.empty((batch_size, 1), dtype=torch.long, device=device), torch.empty((1,), dtype=torch.long, device=device)

    def timed(fn: Callable[[], None]) -> float:
        benchmark.sync_device(device)
        t0 = time.perf_counter()
        fn()
        benchmark.sync_device(device)
        return time.perf_counter() - t0

    def step_fn(inp: torch.Tensor, pos: torch.Tensor) -> None:
        if compile_model:
            torch.compiler.cudagraph_mark_step_begin()
        tok_buf.copy_(runner(inp, cache=cache, cache_position=pos)[:, -1, :].argmax(dim=-1, keepdim=True))

    def run_prefill() -> None:
        step_fn(prompt_ids, positions[:prompt_len])

    def decode_range(start: int, stop: int) -> None:
        for step in range(start, stop):
            pos_buf.copy_(positions[prompt_len + step : prompt_len + step + 1])
            step_fn(tok_buf, pos_buf)

    with torch.no_grad():
        cache.reset()
        cold_prefill_ms = timed(run_prefill) * 1e3
        cache.reset()
        warm_prefill_ms = timed(run_prefill) * 1e3
        cold_decode_s = timed(lambda: decode_range(0, 1))
        if warmup_steps > 1:
            decode_range(1, warmup_steps)
        steady_s = (
            cold_decode_s + (timed(lambda: decode_range(1, decode_steps)) if decode_steps > 1 else 0.0)
            if warmup_steps == 0
            else timed(lambda: decode_range(warmup_steps, total_decode))
        )
    stats = session_stats if session_stats is not None else delta_session_stats(before, benchmark.active_session_stats(device))
    perf, badplan = benchmark.build_perf_and_badplan(
        model, device=device, compiled=compile_model, batch_size=batch_size, prompt_len=prompt_len, decode_steps=decode_steps,
        warmup_steps=warmup_steps, cold_prefill_ms=cold_prefill_ms, warm_prefill_ms=warm_prefill_ms, cold_decode_ms=cold_decode_s * 1e3,
        warm_decode_ms_per_step=(steady_s * 1e3) / decode_steps if steady_s > 0.0 else 0.0,
        decode_tok_per_s=(decode_steps * batch_size) / steady_s if steady_s > 0.0 else 0.0,
        hbm_gbps=hbm_gbps, session_stats=stats, badplan_min_roofline_pct=badplan_min_roofline_pct,
    )
    return {"name": name, "source": source, "model_type": model_type, "dtype": dtype_name, "perf": perf, "badplan": badplan}


def _assign_model_dir_names(models: Sequence[str], model_dirs: Sequence[str]) -> list[str]:
    counts: dict[str, int] = {m: 1 for m in models}
    bases = [os.path.basename(d.rstrip(os.sep)) or d for d in model_dirs]
    for base in bases:
        counts[base] = counts.get(base, 0) + 1
    used: set[str] = set(models)
    names: list[str] = []
    for model_dir, base in zip(model_dirs, bases):
        candidate = base if counts[base] == 1 else model_dir
        name, idx = candidate, 2
        while name in used:
            name, idx = f"{candidate}#{idx}", idx + 1
        used.add(name)
        names.append(name)
    return names


def run_matrix(
    *, models: Sequence[str] = (), model_dirs: Sequence[str] = (), device: torch.device, dtype_name: str = "bfloat16",
    batch_size: int = 1, prompt_len: int = 8, warmup_steps: int = 2, decode_steps: int = 8, compile_model: bool = False,
    compile_mode: str = "", hbm_gbps: float | None = None, badplan_min_roofline_pct: float = benchmark.DEFAULT_BADPLAN_MIN_ROOFLINE_PCT,
    session: hf_loader.PretrainedSession | None = None, session_stats_by_model: Mapping[str, SessionStats] | None = None,
) -> MatrixReport:
    """Benchmarks a matrix of synthetic and/or Hugging Face models and returns a MatrixReport."""
    if not models and not model_dirs:
        raise ValueError("At least one model (--models or --model-dir) must be specified")
    if not math.isfinite(badplan_min_roofline_pct) or badplan_min_roofline_pct < 0.0:
        raise ValueError(f"badplan_min_roofline_pct must be a finite non-negative number, got {badplan_min_roofline_pct}")
    if hbm_gbps is not None and (not math.isfinite(hbm_gbps) or hbm_gbps <= 0.0):
        raise ValueError(f"hbm_gbps must be a finite positive number, got {hbm_gbps}")
    dtype = hf_loader.HF_DTYPES[dtype_name]
    resolved_bw = hbm_gbps if hbm_gbps is not None else benchmark.measure_hbm_bandwidth_gbps(device)
    results: list[MatrixModelReport] = []

    def run_one(name: str, source: str, mtype: str, model: benchmark.CausalLM) -> None:
        results.append(benchmark_model(
            model, name=name, source=source, model_type=mtype, dtype_name=dtype_name, device=device, batch_size=batch_size,
            prompt_len=prompt_len, warmup_steps=warmup_steps, decode_steps=decode_steps, compile_model=compile_model,
            compile_mode=compile_mode, hbm_gbps=resolved_bw, badplan_min_roofline_pct=badplan_min_roofline_pct,
            session_stats=session_stats_by_model.get(name) if session_stats_by_model else None,
        ))

    for name in models:
        mtype, model = build_synthetic_model(name, device=device, dtype=dtype)
        run_one(name, "synthetic", mtype, model)
        del model
    for model_dir, label in zip(model_dirs, _assign_model_dir_names(models, model_dirs)):
        loaded = hf_loader.load_pretrained(model_dir, device=device, dtype=dtype, session=session)
        loaded.model.eval()
        run_one(label, model_dir, loaded.model_type, cast(benchmark.CausalLM, loaded.model))
        del loaded
    badplan_models = [r["name"] for r in results if r["badplan"] is not None]
    return {
        "schema_version": SCHEMA_VERSION, "device": str(device), "compiled": compile_model,
        "badplan_min_roofline_pct": badplan_min_roofline_pct, "passed": not badplan_models,
        "badplan_models": badplan_models, "results": results,
    }


def format_markdown_table(report: MatrixReport) -> str:
    """Formats a MatrixReport as a concise Markdown summary table plus any BADPLAN notes."""
    lines = ["| Model | Type | Device | Warm ms/tok | tok/s | Active MiB | Roofline % | Status |", "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    notes: list[str] = []
    for item in report["results"]:
        perf, bp = item["perf"], item["badplan"]
        ms_tok = (1e3 / perf["decode_tok_per_s"]) if perf["decode_tok_per_s"] > 0.0 else 0.0
        roof = f"{perf['roofline_utilization_pct']:.1f}%" if perf["roofline_utilization_pct"] is not None else "n/a"
        status = "OK" if bp is None else f"BADPLAN ({', '.join(bp['reasons'])})"
        lines.append(
            f"| {item['name']} | {item['model_type']} | {perf['device']} | {ms_tok:.3f} | "
            f"{perf['decode_tok_per_s']:.1f} | {perf['active_weight_bytes'] / (1024 * 1024):.2f} | {roof} | {status} |"
        )
        if bp is not None:
            notes.append(bp["markdown"].replace("## BADPLAN Diagnostic", f"### {item['name']} BADPLAN", 1).rstrip())
    return "\n".join(lines) + ("\n\n" + "\n\n".join(notes) if notes else "") + "\n"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-model roofline and BADPLAN matrix runner.")
    p.add_argument("--models", default="", help=f"Comma-separated synthetic models or 'all' ({', '.join(SYNTHETIC_MODEL_NAMES)}).")
    p.add_argument("--model-dir", action="append", default=[], help="Local HF checkpoint directory or repo ID (repeatable).")
    p.add_argument("--device", default="cpu", help="Target device (cpu, cuda:0, or vxpu:0).")
    p.add_argument("--dtype", default="bfloat16", choices=sorted(hf_loader.HF_DTYPES), help="Model compute dtype.")
    p.add_argument("--batch-size", type=int, default=1, help="Decode batch size.")
    p.add_argument("--prompt-len", type=int, default=8, help="Synthetic prompt token length.")
    p.add_argument("--warmup-steps", type=int, default=2, help="Warmup decode steps excluded from timing.")
    p.add_argument("--decode-steps", type=int, default=8, help="Timed steady-state decode steps.")
    p.add_argument("--compile", action="store_true", help="Compile each model with torch.compile(fullgraph=True).")
    p.add_argument("--compile-mode", default="", help="Optional torch.compile mode (for example reduce-overhead).")
    p.add_argument("--hbm-gbps", type=float, default=None, help="Manual HBM bandwidth override in GB/s.")
    p.add_argument("--badplan-min-roofline-pct", type=float, default=benchmark.DEFAULT_BADPLAN_MIN_ROOFLINE_PCT, help="Flag BADPLAN below this roofline %%.")
    p.add_argument("--fail-on-badplan", action="store_true", help="Exit non-zero if any model triggers BADPLAN.")
    p.add_argument("--output-json", default="", help="Optional path to write full MatrixReport JSON.")
    p.add_argument("--vxpu-router", default="", help="Optional router address when --device is vxpu.")
    p.add_argument("--vxpu-remote-device", default="cuda", help="Remote worker device when --device is vxpu.")
    p.add_argument("--vxpu-timeout", type=float, default=benchmark.DEFAULT_VXPU_TIMEOUT_S, help="RPC timeout in seconds for vxpu.")
    return p


def main(argv: list[str] | None = None) -> int:
    """Runs the multi-model roofline matrix CLI and returns a process exit code."""
    args = _build_parser().parse_args(argv)
    dev_str = str(args.device)
    is_vxpu = dev_str == "vxpu" or dev_str.startswith("vxpu:")
    if is_vxpu:
        if dev_str.startswith("vxpu:") and not dev_str[5:].isdigit():
            raise ValueError(f"Invalid vxpu device index: {dev_str!r}")
    else:
        torch.device(dev_str)
    timeout = float(args.vxpu_timeout)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"--vxpu-timeout must be a finite positive number, got {args.vxpu_timeout}")
    hbm_gbps = cast(float | None, args.hbm_gbps)
    if hbm_gbps is not None and (not math.isfinite(hbm_gbps) or hbm_gbps <= 0.0):
        raise ValueError(f"--hbm-gbps must be a finite positive number, got {hbm_gbps}")
    min_roofline_pct = float(args.badplan_min_roofline_pct)
    if not math.isfinite(min_roofline_pct) or min_roofline_pct < 0.0:
        raise ValueError(f"--badplan-min-roofline-pct must be a finite non-negative number, got {min_roofline_pct}")
    model_dirs = [str(d) for d in args.model_dir]
    raw_models = str(args.models).strip()
    if not raw_models:
        models = [] if model_dirs else list(SYNTHETIC_MODEL_NAMES)
    elif raw_models == "all":
        models = list(SYNTHETIC_MODEL_NAMES)
    else:
        models = [m.strip() for m in raw_models.split(",") if m.strip()]
        if not models:
            raise ValueError(f"--models must specify at least one model name, got {args.models!r}")
    unknown = [m for m in models if m not in SYNTHETIC_MODEL_NAMES]
    if unknown:
        raise ValueError(f"Unknown synthetic model(s) {', '.join(unknown)}. Supported: {', '.join(SYNTHETIC_MODEL_NAMES)}")
    with ExitStack() as stack:
        session: hf_loader.PretrainedSession | None = None
        if is_vxpu:
            import torch_vxpu

            session = stack.enter_context(torch_vxpu.connect(args.vxpu_router or None, device=str(args.vxpu_remote_device), timeout=timeout))
        report = run_matrix(
            models=models, model_dirs=model_dirs, device=torch.device(dev_str), dtype_name=str(args.dtype),
            batch_size=int(args.batch_size), prompt_len=int(args.prompt_len), warmup_steps=int(args.warmup_steps),
            decode_steps=int(args.decode_steps), compile_model=bool(args.compile), compile_mode=str(args.compile_mode),
            hbm_gbps=hbm_gbps, badplan_min_roofline_pct=min_roofline_pct, session=session,
        )
    if args.output_json:
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with open(str(args.output_json), "w", encoding="utf-8") as f:
            f.write(payload)
    sys.stdout.write(format_markdown_table(report))
    return 1 if (args.fail_on_badplan and not report["passed"]) else 0


if __name__ == "__main__":
    sys.exit(main())

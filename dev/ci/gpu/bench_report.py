#!/usr/bin/env python3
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

"""Verifies greedy token identity and emits JSON and Markdown benchmark reports."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, NotRequired, TypedDict, cast

DTYPE_BYTES: dict[str, int] = {
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I32": 4,
    "I64": 8,
    "F64": 8,
}


class TensorDesc(TypedDict, total=False):
    length: int
    shape: list[int]
    dtype: str


class AskRun(TypedDict, total=False):
    plan_hash: str
    text: str
    token_ids: list[int]
    generated: int
    prefill_ms: float
    ms_per_token: float
    tok_per_sec: float
    peak_gpu_bytes: int
    percent_of_floor: float
    peak_gpu_mib: float


class ExplainSummary(TypedDict):
    total_segments: int
    segment_run: str
    total_call_sites: int
    planned_call_sites: int


class BenchReport(TypedDict):
    model: str
    machine_kind: str
    bandwidth_gbs: float
    active_bytes_per_token: int
    floor_ms_per_token: float
    floor_tok_per_sec: float
    baseline: AskRun
    optimized: AskRun
    speedup: float
    tokens_match: bool
    explain: ExplainSummary
    torch_compile: NotRequired[AskRun]
    torch_compile_speedup: NotRequired[float]
    torch_compile_tokens_match: NotRequired[bool]
    draft_model: NotRequired[str]
    speculative: NotRequired[AskRun]
    speculative_speedup: NotRequired[float]
    speculative_tokens_match: NotRequired[bool]


def _load_json_dict(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data: Any = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return cast(dict[str, Any], data)


def _desc_bytes(desc: TensorDesc) -> int:
    length = int(desc.get("length", 0))
    if length > 0:
        return length
    shape = desc.get("shape", [])
    dtype = desc.get("dtype", "BF16")
    return math.prod(shape) * DTYPE_BYTES.get(dtype, 2)


def _tokens_prefix_match(base_toks: list[int], cand_toks: list[int]) -> bool:
    """Checks that cand_toks is at least as long as base_toks and matches it exactly."""
    return (
        len(base_toks) > 0
        and len(cand_toks) >= len(base_toks)
        and cand_toks[: len(base_toks)] == base_toks
    )


def _populate_run_metrics(run: AskRun, floor_ms: float) -> None:
    ms = float(run.get("ms_per_token", 0.0))
    run["percent_of_floor"] = (floor_ms / ms * 100.0) if ms > 0 and floor_ms > 0 else 0.0
    run["peak_gpu_mib"] = int(run.get("peak_gpu_bytes", 0)) / (1024 * 1024)


def estimate_active_decode_bytes(
    manifest: dict[str, Any], binding: dict[str, Any]
) -> int:
    """Estimates active weight bytes read per single-token decode step."""
    cfg = cast(dict[str, Any], manifest.get("config", {}))
    num_experts = max(
        int(cfg.get("num_experts") or 0),
        int(cfg.get("num_local_experts") or 0),
        1,
    )
    top_k = max(int(cfg.get("num_experts_per_tok") or 1), 1)

    active = 0
    bound = cast(dict[str, TensorDesc], binding.get("bound", {}))
    for fqn, ref in bound.items():
        n_bytes = _desc_bytes(ref)
        shape = ref.get("shape", [])
        if (fqn.endswith("embed_tokens.weight") or ".embed." in fqn) and shape and shape[0] > 0:
            active += n_bytes // shape[0]
        elif ".experts." in fqn and num_experts > 1 and shape and shape[0] == num_experts:
            active += (n_bytes // num_experts) * min(top_k, num_experts)
        else:
            active += n_bytes

    tensors = cast(dict[str, TensorDesc], manifest.get("tensors", {}))
    stacked = cast(dict[str, dict[str, Any]], binding.get("stacked", {}))
    for spec in stacked.values():
        parts = cast(list[list[str]], spec.get("parts", []))
        if not parts:
            continue
        per_expert = sum(_desc_bytes(tensors[t]) for t in parts[0] if t in tensors)
        rows = min(top_k, len(parts)) if len(parts) == num_experts else len(parts)
        active += rows * per_expert
    return active


def build_report(
    artifact_dir: str,
    baseline_path: str,
    optimized_path: str,
    explain_path: str,
    model: str,
    machine_kind: str,
    bandwidth_gbs: float,
    torch_compile_path: str = "",
    speculative_path: str = "",
    draft_model: str = "",
) -> BenchReport:
    """Builds the structured benchmark report from vxpu ask and vxpu plan tree outputs."""
    base = cast(AskRun, _load_json_dict(baseline_path))
    opt = cast(AskRun, _load_json_dict(optimized_path))
    explain = _load_json_dict(explain_path)
    manifest = _load_json_dict(os.path.join(artifact_dir, "manifest.json"))
    binding = _load_json_dict(os.path.join(artifact_dir, "binding.json"))

    active = estimate_active_decode_bytes(manifest, binding)
    floor_ms = active / (bandwidth_gbs * 1e9) * 1e3
    floor_tok_s = (1000.0 / floor_ms) if floor_ms > 0 else 0.0

    base_toks = list(base.get("token_ids", []))
    opt_toks = list(opt.get("token_ids", []))
    opt_match = _tokens_prefix_match(base_toks, opt_toks)
    base_ms = float(base.get("ms_per_token", 0.0))
    opt_ms = float(opt.get("ms_per_token", 0.0))
    speedup = (base_ms / opt_ms) if base_ms > 0 and opt_ms > 0 else 0.0

    _populate_run_metrics(base, floor_ms)
    _populate_run_metrics(opt, floor_ms)

    segs = cast(list[dict[str, Any]], explain.get("segments", []))
    seg_run = str(segs[0].get("run", "SEGMENT_RUN_UNSPECIFIED")) if segs else "SEGMENT_RUN_UNSPECIFIED"
    total_sites = int(explain.get("total_call_sites", explain.get("totalCallSites", 0)))
    planned_sites = int(explain.get("planned_call_sites", explain.get("plannedCallSites", 0)))

    report: BenchReport = {
        "model": model,
        "machine_kind": machine_kind,
        "bandwidth_gbs": bandwidth_gbs,
        "active_bytes_per_token": active,
        "floor_ms_per_token": floor_ms,
        "floor_tok_per_sec": floor_tok_s,
        "baseline": base,
        "optimized": opt,
        "speedup": speedup,
        "tokens_match": opt_match,
        "explain": ExplainSummary(
            total_segments=len(segs),
            segment_run=seg_run,
            total_call_sites=total_sites,
            planned_call_sites=planned_sites,
        ),
    }

    if torch_compile_path:
        tc = cast(AskRun, _load_json_dict(torch_compile_path))
        _populate_run_metrics(tc, floor_ms)
        tc_toks = list(tc.get("token_ids", []))
        tc_match = _tokens_prefix_match(base_toks, tc_toks)
        tc_ms = float(tc.get("ms_per_token", 0.0))
        tc_speedup = (base_ms / tc_ms) if base_ms > 0 and tc_ms > 0 else 0.0
        report["torch_compile"] = tc
        report["torch_compile_speedup"] = tc_speedup
        report["torch_compile_tokens_match"] = tc_match
        report["tokens_match"] = report["tokens_match"] and tc_match

    if speculative_path:
        spec = cast(AskRun, _load_json_dict(speculative_path))
        _populate_run_metrics(spec, floor_ms)
        spec_toks = list(spec.get("token_ids", []))
        spec_match = _tokens_prefix_match(base_toks, spec_toks)
        spec_ms = float(spec.get("ms_per_token", 0.0))
        spec_speedup = (base_ms / spec_ms) if base_ms > 0 and spec_ms > 0 else 0.0
        if draft_model:
            report["draft_model"] = draft_model
        report["speculative"] = spec
        report["speculative_speedup"] = spec_speedup
        report["speculative_tokens_match"] = spec_match
        report["tokens_match"] = report["tokens_match"] and spec_match

    return report


def format_markdown(report: BenchReport) -> str:
    """Formats the benchmark report as a Markdown summary table."""
    base = report["baseline"]
    opt = report["optimized"]
    ex = report["explain"]

    def fmt_vram(run: AskRun) -> str:
        mib = float(run.get("peak_gpu_mib", 0.0))
        return f"{mib:.1f}" if mib > 0 else "n/a"

    lines = [
        f"## vXPU L4 Benchmark: `{report['model']}`",
        "",
        (
            f"- **Machine**: `{report['machine_kind']}` (HBM floor: "
            f"`{report['bandwidth_gbs']:.0f} GB/s` -> `{report['floor_ms_per_token']:.3f} ms/tok`, "
            f"`{report['floor_tok_per_sec']:.1f} tok/s` for "
            f"`{report['active_bytes_per_token'] / (1024 * 1024):.2f} MiB` active/tok)"
        ),
        f"- **Greedy Token Identity**: {'PASS' if report['tokens_match'] else 'FAIL'}",
        "",
        "| Mode | tok/s | ms/tok | Speedup | % of HBM Floor | Peak GPU VRAM (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Baseline (`--plain-torch`) | {float(base.get('tok_per_sec', 0.0)):.2f} | "
            f"{float(base.get('ms_per_token', 0.0)):.3f} | 1.00x | "
            f"{float(base.get('percent_of_floor', 0.0)):.1f}% | {fmt_vram(base)} |"
        ),
    ]

    if "torch_compile" in report:
        tc = report["torch_compile"]
        tc_speedup = float(report.get("torch_compile_speedup", 0.0))
        lines.append(
            f"| PyTorch compiled (CUDA) | {float(tc.get('tok_per_sec', 0.0)):.2f} | "
            f"{float(tc.get('ms_per_token', 0.0)):.3f} | {tc_speedup:.2f}x | "
            f"{float(tc.get('percent_of_floor', 0.0)):.1f}% | {fmt_vram(tc)} |"
        )

    lines.append(
        f"| Optimized (`--goal=speed`) | {float(opt.get('tok_per_sec', 0.0)):.2f} | "
        f"{float(opt.get('ms_per_token', 0.0)):.3f} | {report['speedup']:.2f}x | "
        f"{float(opt.get('percent_of_floor', 0.0)):.1f}% | {fmt_vram(opt)} |"
    )

    if "speculative" in report:
        spec = report["speculative"]
        draft_name = report.get("draft_model", "")
        spec_label = (
            f"Speculative (`--goal=speed` + `{draft_name}`)"
            if draft_name
            else "Speculative (`--goal=speed`)"
        )
        spec_speedup = float(report.get("speculative_speedup", 0.0))
        lines.append(
            f"| {spec_label} | {float(spec.get('tok_per_sec', 0.0)):.2f} | "
            f"{float(spec.get('ms_per_token', 0.0)):.3f} | {spec_speedup:.2f}x | "
            f"{float(spec.get('percent_of_floor', 0.0)):.1f}% | {fmt_vram(spec)} |"
        )

    lines.extend(
        [
            "",
            "### EXPLAIN Breakdown",
            "",
            (
                f"- **Segments**: {ex['total_segments']} (`{ex['segment_run']}`), "
                f"**Call sites**: {ex['total_call_sites']} (planned: {ex['planned_call_sites']})"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and format vXPU benchmark outputs.")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--torch-compile", default="")
    parser.add_argument("--optimized", required=True)
    parser.add_argument("--speculative", default="")
    parser.add_argument("--draft-model", default="")
    parser.add_argument("--explain", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--machine-kind", required=True)
    parser.add_argument("--bandwidth-gbs", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--step-summary", default="")
    args = parser.parse_args(argv)

    report = build_report(
        artifact_dir=args.artifact,
        baseline_path=args.baseline,
        optimized_path=args.optimized,
        explain_path=args.explain,
        model=args.model,
        machine_kind=args.machine_kind,
        bandwidth_gbs=args.bandwidth_gbs,
        torch_compile_path=args.torch_compile,
        speculative_path=args.speculative,
        draft_model=args.draft_model,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "bench-report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = format_markdown(report)
    with open(os.path.join(args.output_dir, "bench-summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    if args.step_summary:
        with open(args.step_summary, "a", encoding="utf-8") as f:
            f.write(md + "\n")
    print(md, end="")

    if not report["tokens_match"]:
        base_toks = list(report["baseline"].get("token_ids", []))
        opt_toks = list(report["optimized"].get("token_ids", []))
        if not _tokens_prefix_match(base_toks, opt_toks):
            print(
                f"ERROR: greedy token mismatch (optimized): base={base_toks} opt={opt_toks[: len(base_toks)]}",
                file=sys.stderr,
            )
        if "torch_compile" in report and not report.get("torch_compile_tokens_match", False):
            tc_toks = list(report["torch_compile"].get("token_ids", []))
            print(
                f"ERROR: greedy token mismatch (torch-compile): base={base_toks} tc={tc_toks[: len(base_toks)]}",
                file=sys.stderr,
            )
        if "speculative" in report and not report.get("speculative_tokens_match", False):
            spec_toks = list(report["speculative"].get("token_ids", []))
            print(
                f"ERROR: greedy token mismatch (speculative): base={base_toks} spec={spec_toks[: len(base_toks)]}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

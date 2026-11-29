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

"""Runs the 4-step INT4 MoE Hero Journey on CUDA (NVIDIA L4).

Drives one 4-bit MoE checkpoint (either the tiny CI fixture via ``--tiny`` or a
real checkpoint such as ``Qwen/Qwen3-30B-A3B-GPTQ-Int4`` via ``--model``)
through the four Hero Journey steps:

1. Upload / Export: exports a weightless artifact (``manifest.json``,
   ``binding.json``, ``prefill.pt2``, ``decode.pt2``) without fetching weights.
2. Pass-through: executes eager ``reference`` INT4 kernels in plain PyTorch and
   records greedy tokens and median ms/token.
3. Optimized (``--goal=speed``): emits a speed plan with the Go planner, verifies
   ``gpu_triton`` on every ``vxpu::int4_linear`` and ``vxpu::int4_moe`` site,
   compiles the AOTInductor package, and executes with CUDA graph capture.
4. Comparison & EXPLAIN ANALYZE: asserts identical greedy tokens, validates the
   plan and run record through ``vxpu plan tree``, and reports ms/token speedup
   against the GPU memory-bandwidth floor.
"""

import argparse
from dataclasses import dataclass, replace as dc_replace
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence, cast

import torch

from . import compile_package, lower, physplan, plan as plan_mod, plan_pb2
from .engine import Engine, SamplingParams
from .export import export_artifact

DEFAULT_MACHINE_KIND: str = "gpu:nvidia l4"
DEFAULT_BANDWIDTH_GBS: float = 300.0
DEFAULT_TREE_COMMIT: str = "0123456789abcdef0123456789abcdef01234567"

_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I32": 4,
    "I64": 8,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
}


@dataclass(frozen=True)
class HeroReport:
    """Structured measurements from one 4-step INT4 MoE Hero Journey run."""

    model: str
    card: str
    bandwidth_gbs: float
    export_s: float
    num_int4_linear: int
    num_int4_moe: int
    passthrough_tokens: list[int]
    passthrough_ms_per_tok: float
    optimized_tokens: list[int]
    optimized_ms_per_tok: float
    compile_s: float
    tokens_match: bool
    speedup: float
    active_bytes_per_tok: int
    floor_ms_per_tok: float
    floor_fraction: float
    explain_planned_sites: int
    explain_differing_sites: int
    explain_unmatched_sites: int
    segment_run: str


def resolve_vxpu_binary(explicit: str | None, work_dir: str) -> str:
    """Locates the Go vxpu CLI binary, building it from source when in-repo."""
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"vxpu binary not found: {explicit}")
        return explicit
    on_path = shutil.which("vxpu")
    if on_path:
        return on_path
    vxpu_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    go_mod = os.path.join(vxpu_root, "go.mod")
    if not os.path.isfile(go_mod):
        raise FileNotFoundError("vxpu binary not found on PATH and vxpu/go.mod is unavailable")
    built = os.path.join(work_dir, "vxpu")
    res = subprocess.run(
        ["go", "build", "-o", built, "./cmd/vxpu"],
        cwd=vxpu_root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"go build ./cmd/vxpu failed: {res.stderr.strip()}")
    return built


def _tensor_bytes(shape: Sequence[int], dtype_name: str) -> int:
    elems = 1
    for dim in shape:
        elems *= int(dim)
    return elems * _DTYPE_BYTES.get(dtype_name, 2)


def active_decode_bytes(artifact_dir: str) -> int:
    """Estimates active weight and activation bytes read per 1-token decode step.

    Counts every non-expert bound weight once, and scales each stacked expert
    bank by active ``top_k / num_experts`` (matching sparse top-k routing).
    """
    with open(os.path.join(artifact_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = cast(dict[str, Any], json.load(f))
    with open(os.path.join(artifact_dir, "binding.json"), encoding="utf-8") as f:
        binding = cast(dict[str, Any], json.load(f))

    cfg = cast(dict[str, Any], manifest.get("config", {}))
    num_experts = int(cfg.get("num_experts") or cfg.get("num_local_experts") or 1)
    top_k = int(cfg.get("num_experts_per_tok", 1) or 1)
    tensors = cast(dict[str, dict[str, Any]], manifest.get("tensors", {}))

    total = 0
    for fqn, ref in cast(dict[str, dict[str, Any]], binding.get("bound", {})).items():
        if fqn.endswith("embed_tokens.weight"):
            # One token embedding row is read per decode step.
            shape = cast(list[int], ref["shape"])
            total += _tensor_bytes(shape[1:], str(ref["dtype"]))
        else:
            total += _tensor_bytes(cast(list[int], ref["shape"]), str(ref["dtype"]))

    for spec in cast(dict[str, dict[str, Any]], binding.get("stacked", {})).values():
        parts = cast(list[list[str]], spec["parts"])
        if not parts:
            continue
        per_expert = sum(
            _tensor_bytes(cast(list[int], tensors[name]["shape"]), str(tensors[name]["dtype"]))
            for name in parts[0]
            if name in tensors
        )
        n_rows = len(parts)
        active = min(top_k, n_rows) if n_rows == num_experts else n_rows
        total += active * per_expert

    return total


def _greedy_generate(engine: Engine, prompt: list[int], max_new_tokens: int) -> list[int]:
    """Runs one greedy generation session and returns generated token ids."""
    sid = engine.new_session()
    tokens: list[int] = []
    gen: Any = getattr(engine, "generate")(
        sid, prompt, max_new_tokens, SamplingParams(do_sample=False), ignore_eos=True
    )
    for chunk in cast(list[dict[str, Any]], list(gen)):
        tokens.extend(cast(list[int], chunk.get("token_ids", [])))
    return tokens


def _release_device_memory(device: str) -> None:
    """Reclaims Python objects and cached CUDA memory between steps."""
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def _export_step(
    model_path: str, artifact_dir: str, max_cache_len: int
) -> tuple[float, list[str], list[str], list[str]]:
    """Step 1: exports a weightless artifact and returns (export_s, int4_linear_nodes, int4_moe_nodes, fused_nodes)."""
    t0 = time.perf_counter()
    export_artifact(model_path, artifact_dir, max_cache_len=max_cache_len)
    export_s = time.perf_counter() - t0

    decode_prog = torch.export.load(os.path.join(artifact_dir, "decode.pt2"))
    sites = lower.call_sites(decode_prog.module())
    int4_linear_nodes = [rec.node for _, rec, _, _ in sites if rec.op == "vxpu::int4_linear"]
    int4_moe_nodes = [rec.node for _, rec, _, _ in sites if rec.op == "vxpu::int4_moe"]
    router_nodes = [rec.node for _, rec, _, _ in sites if rec.op == "vxpu::moe_topk_softmax"]
    fused_norm_rope_nodes = [
        rec.node
        for _, rec, _, _ in sites
        if rec.op in ("vxpu::fused_add_rmsnorm", "vxpu::fused_qk_norm_rope", "vxpu::gqa_attention")
    ]
    if not int4_linear_nodes or not int4_moe_nodes or not router_nodes:
        raise RuntimeError(
            f"expected vxpu::int4_linear, vxpu::int4_moe, and vxpu::moe_topk_softmax call sites in decode.pt2, "
            f"got int4_linear={len(int4_linear_nodes)}, int4_moe={len(int4_moe_nodes)}, router={len(router_nodes)}"
        )
    del decode_prog
    return export_s, int4_linear_nodes, int4_moe_nodes, fused_norm_rope_nodes + router_nodes


def _passthrough_step(
    artifact_dir: str,
    work_root: str,
    prompt: list[int],
    max_new_tokens: int,
    device: str,
) -> tuple[list[int], float]:
    """Step 2: executes eager reference kernels and returns (tokens, median_ms_per_tok)."""
    ref_table_json = json.dumps(
        {
            "sites": [
                {"op": "vxpu::int4_linear", "impl": "reference"},
                {"op": "vxpu::int4_moe", "impl": "reference"},
                {"op": "vxpu::fused_add_rmsnorm", "impl": "reference"},
                {"op": "vxpu::fused_qk_norm_rope", "impl": "reference"},
                {"op": "vxpu::moe_topk_softmax", "impl": "reference"},
                {"op": "vxpu::gqa_attention", "impl": "reference"},
            ]
        }
    )
    record_path = os.path.join(work_root, "record_passthrough.pb")
    engine = Engine(
        artifact_dir,
        device=device,
        plan_given={"VXPU_PLAN_TABLE": ref_table_json},
        run_record_file=record_path,
    )
    _ = _greedy_generate(engine, prompt, min(2, max_new_tokens))
    tokens = _greedy_generate(engine, prompt, max_new_tokens)
    record = physplan.read_plan_file(record_path)
    ms_per_tok = float(record.stats.median_step_ms)
    del engine
    _release_device_memory(device)
    return tokens, ms_per_tok


def _emit_and_validate_speed_plan(
    vxpu_cli: str,
    artifact_dir: str,
    opt_plan_path: str,
    expected_triton_nodes: Sequence[str],
    machine_kind: str,
    tree_commit: str,
) -> tuple[plan_pb2.PlanFile, list[plan_pb2.Package], str]:
    """Emits a --goal=speed plan via the Go CLI and verifies gpu_triton selection."""
    emit_res = subprocess.run(
        [
            vxpu_cli,
            "plan",
            "emit",
            "--artifact",
            artifact_dir,
            "--goal=speed",
            f"--machine-kind={machine_kind}",
            f"--tree-commit={tree_commit}",
            "--out",
            opt_plan_path,
        ],
        capture_output=True,
        text=True,
    )
    if emit_res.returncode != 0:
        raise RuntimeError(f"vxpu plan emit failed: {emit_res.stderr.strip()}")
    opt_plan = physplan.read_plan_file(opt_plan_path)
    if opt_plan.goal != plan_pb2.PLAN_GOAL_SPEED:
        raise RuntimeError(f"expected PLAN_GOAL_SPEED, got {opt_plan.goal}")

    body_by_id = {s.id: s.body for s in opt_plan.sites}
    for node_id in expected_triton_nodes:
        if body_by_id.get(node_id) != "gpu_triton":
            raise RuntimeError(f"speed plan chose {body_by_id.get(node_id)!r} for {node_id}, want 'gpu_triton'")

    pkgs = [plan_pb2.Package(name=seg.name, key=seg.package_key) for seg in opt_plan.segments if seg.package_key]
    if not pkgs:
        raise RuntimeError("speed plan emitted no compiled packages")
    return opt_plan, pkgs, plan_pb2.SegmentRun.Name(opt_plan.segments[0].run)


def _optimized_step(
    artifact_dir: str,
    work_root: str,
    vxpu_cli: str,
    expected_triton_nodes: Sequence[str],
    prompt: list[int],
    max_new_tokens: int,
    machine_kind: str,
    tree_commit: str,
    device: str,
) -> tuple[list[int], float, float, str, str, str]:
    """Step 3: emits a speed plan, builds AOTInductor packages, and runs CUDA-graph decode."""
    opt_plan_path = os.path.join(work_root, "plan_speed.pb")
    opt_plan, pkgs, seg_run = _emit_and_validate_speed_plan(
        vxpu_cli, artifact_dir, opt_plan_path, expected_triton_nodes, machine_kind, tree_commit
    )

    t_compile = time.perf_counter()
    opt_runtime_plan = plan_mod.Plan(device, plan_file=opt_plan)
    aoti_cache_dir = cast(str, opt_runtime_plan["aoti_cache_dir"])
    os.makedirs(aoti_cache_dir, exist_ok=True)
    _, failures = compile_package.compile_packages(
        artifact_dir=artifact_dir,
        out_dir=aoti_cache_dir,
        packages=pkgs,
        plan=opt_runtime_plan,
        machine_kind=machine_kind,
        software_version=tree_commit,
        device=device,
        parallel_builds=1,
    )
    compile_s = time.perf_counter() - t_compile
    if failures:
        reasons = "; ".join(f"{f.package.name}: {f.reason}" for f in failures)
        raise RuntimeError(f"AOTInductor compile failed: {reasons}")
    _release_device_memory(device)

    opt_record_path = os.path.join(work_root, "record_speed.pb")
    opt_engine = Engine(artifact_dir, device=device, plan=opt_plan, run_record_file=opt_record_path)
    _ = _greedy_generate(opt_engine, prompt, min(2, max_new_tokens))
    opt_tokens = _greedy_generate(opt_engine, prompt, max_new_tokens)
    opt_ms = float(physplan.read_plan_file(opt_record_path).stats.median_step_ms)
    del opt_engine
    _release_device_memory(device)
    return opt_tokens, opt_ms, compile_s, seg_run, opt_plan_path, opt_record_path


def _explain_and_report_step(
    *,
    vxpu_cli: str,
    model_path: str,
    artifact_dir: str,
    opt_plan_path: str,
    opt_record_path: str,
    card: str,
    bandwidth_gbs: float,
    export_s: float,
    num_int4_linear: int,
    num_int4_moe: int,
    pt_tokens: list[int],
    pt_ms: float,
    opt_tokens: list[int],
    opt_ms: float,
    compile_s: float,
    seg_run: str,
) -> HeroReport:
    """Step 4: runs vxpu plan tree (EXPLAIN ANALYZE) and assembles the bandwidth-floor HeroReport."""
    tree_res = subprocess.run(
        [
            vxpu_cli,
            "plan",
            "tree",
            "--artifact",
            artifact_dir,
            "--plan",
            opt_plan_path,
            "--record",
            opt_record_path,
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    if tree_res.returncode != 0:
        raise RuntimeError(f"vxpu plan tree failed: {tree_res.stderr.strip()}")
    tree_doc = cast(dict[str, Any], json.loads(tree_res.stdout))

    active_bytes = active_decode_bytes(artifact_dir)
    floor_ms = active_bytes / (bandwidth_gbs * 1e6) if bandwidth_gbs > 0 else 0.0
    floor_fraction = (floor_ms / opt_ms) if opt_ms > 0 else 0.0
    speedup = (pt_ms / opt_ms) if opt_ms > 0 else 0.0
    planned_sites = int(tree_doc.get("planned_call_sites", 0))
    total_sites = int(tree_doc.get("total_call_sites", 0))
    return HeroReport(
        model=model_path,
        card=card,
        bandwidth_gbs=bandwidth_gbs,
        export_s=export_s,
        num_int4_linear=num_int4_linear,
        num_int4_moe=num_int4_moe,
        passthrough_tokens=pt_tokens,
        passthrough_ms_per_tok=pt_ms,
        optimized_tokens=opt_tokens,
        optimized_ms_per_tok=opt_ms,
        compile_s=compile_s,
        tokens_match=(pt_tokens == opt_tokens),
        speedup=speedup,
        active_bytes_per_tok=active_bytes,
        floor_ms_per_tok=floor_ms,
        floor_fraction=floor_fraction,
        explain_planned_sites=planned_sites,
        explain_differing_sites=int(tree_doc.get("differing_call_sites", 0)),
        explain_unmatched_sites=max(0, total_sites - planned_sites),
        segment_run=seg_run,
    )


def run_hero_journey(
    model_path: str,
    *,
    prompt: list[int],
    max_new_tokens: int = 16,
    max_cache_len: int = 128,
    machine_kind: str = DEFAULT_MACHINE_KIND,
    bandwidth_gbs: float = DEFAULT_BANDWIDTH_GBS,
    vxpu_bin: str | None = None,
    tree_commit: str = DEFAULT_TREE_COMMIT,
    work_dir: str | None = None,
    device: str = "cuda",
) -> HeroReport:
    """Executes all 4 Hero Journey steps on a 4-bit MoE checkpoint and returns a HeroReport."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="vxpu-hero-int4-moe-")
        work_root = tmp_ctx.name
    else:
        work_root = work_dir
        os.makedirs(work_root, exist_ok=True)

    try:
        card = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
        vxpu_cli = resolve_vxpu_binary(vxpu_bin, work_root)
        artifact_dir = os.path.join(work_root, "artifact")

        export_s, int4_linear_nodes, int4_moe_nodes, fused_nodes = _export_step(
            model_path, artifact_dir, max_cache_len
        )
        pt_tokens, pt_ms = _passthrough_step(artifact_dir, work_root, prompt, max_new_tokens, device)
        opt_tokens, opt_ms, compile_s, seg_run, opt_plan_path, opt_record_path = _optimized_step(
            artifact_dir,
            work_root,
            vxpu_cli,
            int4_linear_nodes + int4_moe_nodes + fused_nodes,
            prompt,
            max_new_tokens,
            machine_kind,
            tree_commit,
            device,
        )
        return _explain_and_report_step(
            vxpu_cli=vxpu_cli,
            model_path=model_path,
            artifact_dir=artifact_dir,
            opt_plan_path=opt_plan_path,
            opt_record_path=opt_record_path,
            card=card,
            bandwidth_gbs=bandwidth_gbs,
            export_s=export_s,
            num_int4_linear=len(int4_linear_nodes),
            num_int4_moe=len(int4_moe_nodes),
            pt_tokens=pt_tokens,
            pt_ms=pt_ms,
            opt_tokens=opt_tokens,
            opt_ms=opt_ms,
            compile_s=compile_s,
            seg_run=seg_run,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def format_report(r: HeroReport) -> str:
    """Formats a 4-step Hero Journey report table for terminal output."""
    lines = [
        f"INT4 MoE Hero Journey — {r.model} on {r.card} (nominal floor {r.bandwidth_gbs:.0f} GB/s)",
        f"  1. Export / Upload : {r.export_s:.2f}s  "
        f"(vxpu::int4_linear={r.num_int4_linear}, vxpu::int4_moe={r.num_int4_moe})",
        f"  2. Pass-through    : {r.passthrough_ms_per_tok:.3f} ms/tok  "
        f"(reference eager, {len(r.passthrough_tokens)} tokens)",
        f"  3. Optimized speed : {r.optimized_ms_per_tok:.3f} ms/tok  "
        f"(gpu_triton + {r.segment_run}, compile {r.compile_s:.1f}s)",
        f"  4. Comparison      : speedup={r.speedup:.2f}x  "
        f"tokens_match={r.tokens_match}  "
        f"active={r.active_bytes_per_tok / 1e6:.2f} MB/tok  "
        f"floor={r.floor_ms_per_tok:.3f} ms/tok  "
        f"floor_fraction={r.floor_fraction:.3f}  "
        f"explain(planned={r.explain_planned_sites}, differing={r.explain_differing_sites}, "
        f"unmatched={r.explain_unmatched_sites})",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the 4-step INT4 MoE Hero Journey on CUDA."""
    p = argparse.ArgumentParser(description="Run the 4-step INT4 MoE Hero Journey on CUDA (NVIDIA L4).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tiny", action="store_true", help="Run on a freshly generated tiny 4-bit GPTQ v2 MoE fixture.")
    src.add_argument("--model", help="Local path or Hugging Face repo id of a 4-bit MoE checkpoint.")
    p.add_argument("--quant-method", choices=["gptq", "awq"], default="gptq", help="Quantization layout for --tiny.")
    p.add_argument("--checkpoint-format", choices=["gptq_v2", "gptq"], default="gptq_v2", help="GPTQ format for --tiny.")
    p.add_argument("--seed", type=int, default=1, help="Random seed for --tiny fixture generation.")
    p.add_argument("--max-new-tokens", type=int, default=16, help="Decode tokens to generate per step.")
    p.add_argument("--max-cache-len", type=int, default=128, help="Maximum KV cache length.")
    p.add_argument("--machine-kind", default=DEFAULT_MACHINE_KIND, help="Target machine kind for vxpu plan emit.")
    p.add_argument("--bandwidth-gb-s", type=float, default=DEFAULT_BANDWIDTH_GBS, help="GPU memory bandwidth in GB/s.")
    p.add_argument("--vxpu-bin", default=None, help="Path to the vxpu CLI binary (optional).")
    p.add_argument("--prompt", default="11,22,33,44,55", help="Comma-separated integer prompt token ids.")
    args = p.parse_args(argv)

    prompt = [int(tok.strip()) for tok in args.prompt.split(",") if tok.strip()]
    with tempfile.TemporaryDirectory(prefix="vxpu-hero-model-") as tmp:
        if args.tiny:
            from .fixtures import tiny_qwen3_moe

            model_path = tiny_qwen3_moe.write(
                os.path.join(tmp, "tiny_int4"),
                dtype=torch.bfloat16,
                quant_method=args.quant_method,
                checkpoint_format=args.checkpoint_format,
                seed=args.seed,
            )
            label = f"tiny-4bit-{args.quant_method}-{args.checkpoint_format}"
        else:
            model_path = str(args.model)
            label = model_path

        report = run_hero_journey(
            model_path,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            max_cache_len=args.max_cache_len,
            machine_kind=args.machine_kind,
            bandwidth_gbs=args.bandwidth_gb_s,
            vxpu_bin=args.vxpu_bin,
        )
        display = dc_replace(report, model=label)
        print(format_report(display), flush=True)
        if not report.tokens_match:
            print(
                f"ERROR: greedy token mismatch: passthrough={report.passthrough_tokens} "
                f"optimized={report.optimized_tokens}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

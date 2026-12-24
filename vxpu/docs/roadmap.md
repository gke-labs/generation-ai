# vXPU roadmap: unified PyTorch serving and RL stack

vXPU separates logical PyTorch execution from physical accelerator execution.
Users and frameworks write unmodified pure-PyTorch models, generation loops,
and training steps on `device="vxpu"` through `torch_vxpu`. Underneath that
logical boundary, `vxpu-router` and the Go planner apply shape-checked
physical rewrites over `DefineFunction` graphs, and `TensorWorker` compiles
the rewritten graphs with PyTorch Inductor and CUDA graphs on NVIDIA GPUs or
with `torch_tpu` and OpenXLA on Cloud TPUs.

This roadmap organizes the progression from a single-GPU proof of concept to
a unified serving and reinforcement learning (RL) stack across GPUs and Cloud
TPUs into three phases and eight tracking epics. See
[design.md](design.md) and [concepts/unification.md](concepts/unification.md)
for the underlying architecture.

## Verified baseline

Single-accelerator measurements on an RTX PRO 6000 Blackwell (`1,597 GB/s`
measured HBM bandwidth) establish the starting point for this roadmap.

| Workload | Configuration | Throughput / Latency | Roofline / Notes |
|---|---|---|---|
| Dense `Qwen2.5-7B` BF16 `WhileLoop` | `b=8`, 1 RPC per 64 tokens | `667–684 tok/s` | `~81–87%` HBM roofline |
| Dense `Qwen2.5-32B` BF16 | `b=1` / `b=8`, 8K context | `20.2` / `141.5 tok/s` | `88–89%` HBM roofline |
| `Qwen2.5-7B` LoRA RL-GRPO | `pure-qwen25-grpo-on-vxpu.ipynb` | `0.77 s/step` | `6/6` compiled, `0` fallbacks, zero weight-sync glue |
| `Qwen4-35B-A3B-FP8` | `b=8`, 512-step golden replay | `548 tok/s` (`main`); `618 tok/s` with worker constant folding and horizontal sibling `aten.mm` fusion | `54.4%` (`main`) / `61.4%` HBM roofline; `4.5–5.1×` faster than `transformers` |

## Roadmap overview

| Phase | Epic | Tracking Issue | Target Outcome |
|---|---|---|---|
| Phase 1 | Epic 1: Automatic TPU Parity | [#1586](https://github.com/gke-labs/generation-ai/issues/1586) | Identical pure-PyTorch decode and RL-GRPO on GPU and TPU v5e/v6e at `≥70%` HBM roofline |
| Phase 1 | Epic 2: Unified RL Post-Training Parity & Ergonomics | [#1584](https://github.com/gke-labs/generation-ai/issues/1584) | Concise RL notebooks, MoE LoRA GRPO, TRL/TorchTitan parity, and planner rematerialization |
| Phase 1 | Epic 3: Invisible Cold Compilation & Persistent Shared Artifact Cache | [#1585](https://github.com/gke-labs/generation-ai/issues/1585) | Cluster-shared `.pt2` and OpenXLA caches with `<5s` cold-pod cache-hit startup |
| Phase 2 | Epic 4: Frontier Hybrid/MoE Roofline Parity & Lossless Speculation | [#1583](https://github.com/gke-labs/generation-ai/issues/1583) | `Qwen4-35B-A3B-FP8` at `≥75%` HBM roofline (`≥750 tok/s` at `b=8`) plus lossless n-gram speculation |
| Phase 2 | Epic 5: Declarative Rewrite Engine & Closed-Loop `BADPLAN` Planner | [#1579](https://github.com/gke-labs/generation-ai/issues/1579) | `go:generate` fusion rules, roofline backoff, UI `BADPLAN` export, and benchmark-gated optimization PRs |
| Phase 3 | Epic 6: Transparent Multi-GPU / Multi-Chip Parallelism | [#1580](https://github.com/gke-labs/generation-ai/issues/1580) | Planner-driven TP/EP, OpenXLA GSPMD, and multi-GPU RL on `70B+` models at `≥70%` scaling efficiency |
| Phase 3 | Epic 7: High-Concurrency Continuous Batching & Paged KV Serving | [#1582](https://github.com/gke-labs/generation-ai/issues/1582) | Paged KV rewrite, continuous batching, and OpenAI gateway within `10–15%` of vLLM/SGLang at `b=32–64` |
| Phase 3 | Epic 8: Ecosystem Compatibility, Model Breadth & GKE Hardening | [#1581](https://github.com/gke-labs/generation-ai/issues/1581) | 4+ pure model families, serving and RL colocation, nightly GPU/TPU roofline CI, and GKE hardening |

## Why constrained shapes simplify compilation and planning

`DefineFunction` graphs in vXPU are far more constrained than general-purpose
JIT workloads. Roughly 99% of graph inputs are constant-shape bound model
weights with fixed dtypes and known byte sizes. The remaining dynamic inputs
vary along only two or three bounded integer axes: batch size `B`, token chunk
or sequence length `T`, and KV cache capacity `S_max`. During decode, `T` is
always `1`. Every intermediate tensor shape, FLOP count, and HBM byte transfer
therefore reduces to a closed-form constant or an affine or bilinear function
of `(B, T, S_max)`.

This property lets vXPU unify CUDA and Cloud TPU compilation, caching, and
planning without general-purpose dynamic-JIT machinery. Two architectural
consequences span the roadmap:

- **Finite bucket grids enable true pre-compilation across GPU and TPU.**
  Bucketing and padding `(B, T, S_max)` onto a small canonical grid collapses
  a model's working set to a handful of static shapes. Because those shapes
  are finite and enumerable, vXPU can compile them ahead of time, cache them
  across the cluster in `modelstore`, and pre-warm artifacts offline. That
  workflow covers `.pt2` packages with CUDA graphs on NVIDIA GPUs and
  TorchTPU or OpenXLA executables on Cloud TPUs. Static buckets also eliminate
  OpenXLA recompile cliffs as request lengths vary, supporting automatic GPU
  and TPU parity in Epic 1 and `<5s` cold-pod cache-hit startup in Epic 3.
- **`SlotMeta` enables closed-form analytical roofline and memory planning in
  `vxpu-router`.** `DefineFunction` attaches static shapes and dtypes to value
  slots through `SlotMeta`, so the Go planner traces intermediate tensor sizes
  across the graph without executing a kernel. From those known shapes, the
  planner computes exact HBM byte transfers, FLOPs, and peak memory footprint
  analytically before execution. That analytical model powers roofline
  verification and `BADPLAN` detection in Epic 5, multi-GPU and multi-chip
  sharding in Epic 6, and KV-cache and batch sizing for continuous batching in
  Epic 7.

## Phase 1: Prove the differentiated thesis

Phase 1 proves that one unmodified pure-PyTorch codebase runs both serving
and RL efficiently on GPUs and Cloud TPUs without cold-start compilation
delays.

### Epic 1: Automatic TPU Parity ([#1586](https://github.com/gke-labs/generation-ai/issues/1586))

This epic closes lowering gaps across `torch_tpu` and OpenXLA so identical
unmodified pure-PyTorch `WhileLoop` decode and RL-GRPO workloads run on both
Blackwell GPUs and Cloud TPU v5e and v6e slices. The target is `≥70%` HBM
roofline throughput with zero eager fallbacks.

### Epic 2: Unified RL Post-Training Parity & Ergonomics ([#1584](https://github.com/gke-labs/generation-ai/issues/1584))

This epic makes single-session RL post-training ergonomic and
memory-efficient across dense and mixture-of-experts (MoE) models. It adds
concise pure-PyTorch RL notebooks, lazy `AOTAutograd` bound-handle binding,
`Qwen4` MoE LoRA GRPO, consumer parity with `TRL` and `TorchTitan`, and a
planner-driven rematerialization policy.

### Epic 3: Invisible Cold Compilation & Persistent Shared Artifact Cache ([#1585](https://github.com/gke-labs/generation-ai/issues/1585))

This epic eliminates per-pod compile wait times so compiled graphs behave
like cached artifacts. The worker composes `AOTInductor` (`.pt2`) packages
with CUDA graphs on GPUs, shares compiled artifacts through a cluster-wide
GCS and `modelstore` cache, and persists OpenXLA compilation caches on TPUs
to reach `<5s` cold-pod cache-hit startup.

## Phase 2: Frontier efficiency and self-optimizing compiler loop

Phase 2 closes the remaining roofline gap on frontier hybrid and MoE
architectures while turning graph optimization into a declarative,
self-correcting loop.

### Epic 4: Frontier Hybrid/MoE Roofline Parity & Lossless Speculation ([#1583](https://github.com/gke-labs/generation-ai/issues/1583))

This epic pushes `Qwen4-35B-A3B-FP8` to `≥75%` HBM roofline (`≥750 tok/s` at
`b=8`) through planner rewrites instead of model forks. The Go planner adds
biased `aten.addmm` horizontal fusion, `WhileLoop` invariant propagation,
fused Gated DeltaNet and Lightning Indexer rewrites, and lossless n-gram
speculative decoding inside `WhileLoop`.

### Epic 5: Declarative Rewrite Engine & Closed-Loop `BADPLAN` Planner ([#1579](https://github.com/gke-labs/generation-ai/issues/1579))

This epic replaces hand-written graph pattern matchers with a declarative
compiler loop grounded in measured performance. The planner generates
fixed-arity fusion matchers from Go struct tags via `go:generate`, pairs
roofline cost predictions with automatic backoff on regressions or
fallbacks, exposes one-click `BADPLAN` exports in the management UI, and
gates automated optimization PRs with `benchmark.py`.

## Phase 3: Unified production serving stack

Phase 3 scales vXPU from single accelerators to multi-chip clusters,
high-concurrency serving traffic, and hardened GKE operations.

### Epic 6: Transparent Multi-GPU / Multi-Chip Parallelism ([#1580](https://github.com/gke-labs/generation-ai/issues/1580))

This epic scales workloads beyond one accelerator without adding distributed
collectives or sharding annotations to model code. The Go planner applies
tensor parallelism (TP) and expert parallelism (EP) rewrites on
`DefineFunction`, enables OpenXLA GSPMD sharding across Cloud TPU slices,
and supports multi-GPU RL on `70B+` models at `≥70%` scaling efficiency.

### Epic 7: High-Concurrency Continuous Batching & Paged KV Serving ([#1582](https://github.com/gke-labs/generation-ai/issues/1582))

This epic serves high-concurrency production traffic from the same logical
PyTorch models. The Go planner rewrites logical KV caches into paged KV
blocks, adds continuous batching, chunked prefill, and prefix caching, and
backs an OpenAI-compatible serving gateway that performs within `10–15%` of
vLLM and SGLang at `b=32–64`.

### Epic 8: Ecosystem Compatibility, Model Breadth & GKE Hardening ([#1581](https://github.com/gke-labs/generation-ai/issues/1581))

This epic broadens model coverage and hardens cluster operations for
production use. It validates four or more pure model families alongside
upstream `transformers`, `TRL`, and `TorchTitan`, colocates serving and RL
workloads over shared resident weights, runs nightly GPU and TPU roofline
CI, and hardens operational controls and dispatch paths on GKE.

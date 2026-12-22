# Unified remote accelerator VM

vXPU runs interactive PyTorch workloads and standalone LLM serving on
one remote accelerator virtual machine called `TensorWorker`. Each
accelerator pod runs `TensorWorker` and `Executor` inside one Python
process, so inference, evaluation, quantization, fine-tuning, and
reinforcement learning share one tensor-handle table, one read-only
weight pool, and one function-execution path across NVIDIA GPUs and
Google Cloud TPUs.

## The PyTorch-first logical and physical boundary

Unification centers on a clean split between logical PyTorch code and
physical accelerator execution.

- **Logical layer.** Frameworks such as `transformers`, `TRL`, and
  `vLLM`, along with standard user scripts, express models, generation
  loops, and training or reinforcement-learning steps as ordinary
  PyTorch operations on the `vxpu` `PrivateUse1` device. Callers wrap
  coarse-grained regions such as prefill, decode steps, and forward,
  backward, and optimizer steps with `torch.compile`. They coordinate
  host readbacks with `torch.Event` and `non_blocking=True` copies.
  Workloads run unmodified across inference, evaluation, and
  reinforcement learning without a custom export step or a
  trainer-to-serving weight-sync split.
- **Physical layer.** `vxpu-router`, the Go planner, `TensorWorker`,
  and `modelstore` receive logical operator graphs through
  `DefineFunction` and shared read-only weight references through
  `LoadModelWeights`. Underneath that boundary, vXPU owns physical
  execution transparently. It targets NVIDIA GPUs through Inductor and
  CUDA graphs or Cloud TPUs through `torch_tpu` and OpenXLA, including
  multi-chip PyTorch/XLA SPMD meshes. It selects single-accelerator or
  multi-accelerator placement, applies fusion rewrites and FP8 or
  custom-op kernels, caches compiled artifacts across sessions, and
  manages tensor residency across accelerator HBM, worker host RAM,
  local scratch disk, and staged `modelstore` blobs.

## One execution model across state, ops, and graphs

`TensorWorker` separates tensor state from computation so a session can
mix eager operations, compiled operator graphs, and precompiled serving
packages over the same live handles.

- **Tensor handles and shared weights.** Every session maps integer
  handle IDs to tensors managed by `TensorMemoryManager`. Clients upload
  small inputs with `PutTensor` or `StreamPutTensor` and bind large
  checkpoints directly on the worker with `LoadModelWeights`.
  `LoadModelWeights` stages `modelstore` safetensors shards through
  `vxpu-agent` so clients never transfer multi-gigabyte checkpoints over
  the network. `TensorMemoryManager` deduplicates read-only weights
  across co-located sessions and manages memory pressure across five
  mutually exclusive residency tiers. Those tiers are device memory,
  host RAM, local scratch disk, staged `modelstore` blobs, and dropped
  lineage. `SaveModelWeights` streams trained parameters and adapters
  directly from the worker back to `modelstore` without passing weight
  bytes through the client or router.
- **Native `PrivateUse1` client and bidirectional `TensorStream`.**
  `torch_vxpu` registers `vxpu` as a C++ PyTorch `PrivateUse1` backend
  so eager operator dispatch stays in C++ without Python dispatch-mode
  hooks on the hot path. Over a bidirectional `TensorStream` RPC,
  `torch_vxpu` pipelines operator-name interning, tensor uploads,
  batched operator execution, compiled function calls, and deferred
  handle frees without waiting for per-op replies. `StreamGetTensor`
  and `StreamSync` provide ordered synchronization points that back
  `non_blocking=True` device-to-host copies and `torch.Event`,
  including `record`, `query`, `wait`, and `synchronize`. Unary `RunOp`
  and `RunOps` remain available as a fallback when streaming is
  unavailable.
- **Compiled functions.** `DefineFunction` registers a straight-line
  directed acyclic graph of `aten.*` and `vxpu.*` operators together
  with optional static slot metadata in `slot_meta` and module
  provenance. `vxpu-router` runs a shape- and dtype-checked Go fusion
  pass on `DefineFunction` requests to rewrite eligible subgraphs into
  `vxpu.*` custom kernels before forwarding them. When `compile` is
  enabled, `TensorWorker` compiles the graph for its target device.
  CUDA and CPU workers compile with PyTorch Inductor and support
  `reduce-overhead` CUDA graphs on CUDA, TorchTPU workers compile with
  `torch_tpu`, and PyTorch/XLA TPU workers compile with OpenXLA. The
  worker caches compiled executables across sessions and restarts.
  `LoadCompiledFunction` loads precompiled `.pt2` AOTInductor packages
  built by the
  [compiler service](../design.md#standalone-package-compilation) on CPU
  and CUDA workers, or exported programs compiled with OpenXLA on TPU
  workers, into the same function table. Both op-graph functions and
  `.pt2` packages execute through `CallFunction` and
  `StreamCallFunction` over the same tensor handles, accept read-only
  `LoadModelWeights` handles zero-copy, and overlap compute with
  asynchronous prefetching of paged-out inputs.

## How standalone serving shares the runtime

`Executor` and `TensorWorker` share one `TensorWorkerServicer` inside
`python3 -m vxpu.server`. When `Executor` loads a standalone exported
model, `Engine` opens a managed `TensorWorker` model session that pins
shared read-only weights in the worker's shared weight pool and runs
compiled `.pt2` segment packages through `TensorWorker`'s local
compiled-function path. Each serving session opens a managed
`TensorWorker` session with pinned per-session KV-cache handles and
callable `prefill`, `decode`, and `verify` step functions.

Because serving and interactive PyTorch workloads share one process,
one weight pool, and one handle namespace, `vxpu-router` can co-locate
interactive `TensorWorker` sessions onto live serving pods when a
caller passes a `model` affinity hint. Callers inspect both serving and
interactive sessions through `GetSessionStats`, which surfaces
per-function call counts, latencies, and five-tier memory occupancy in
`RouterStatus` and `ExplainTree`. Standalone serving's multi-node
mailbox and layer-range transports remain separate from `TensorWorker`
sessions.

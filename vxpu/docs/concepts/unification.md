# Unified remote GPU VM

Today vXPU runs two separate execution runtimes. `Executor` loads compiled
model graphs (`prefill.pt2`, `decode.pt2`, and `verify.pt2`) from `modelstore`
and runs them at full HBM bandwidth through AOTInductor and CUDA graphs.
`TensorWorker` holds session-scoped tensors on a remote GPU and interprets
individual `aten.*` operators over gRPC for passthrough workloads such as
interactive notebooks and quantization. Rather than maintaining two diverging
runtimes, vXPU converges both into one remote GPU virtual machine.

## One execution model, two levels of granularity

The unified virtual machine separates tensor state from computation so callers
graduate from interpreted ops to compiled graphs over the same device tensors.

- **Tensor handles (state).** A session stores GPU tensors and identifies each
  one by a handle. Today, clients upload tensors with `PutTensor` or allocate
  new handles on the device through operator outputs. Next, `LoadModelWeights`
  lets a session bind shared, read-only weights directly from `modelstore`
  through `vxpu-agent` staging so clients never stream multi-gigabyte
  checkpoints over the network.
- **Primitive ops (interpreter).** Today, `RunOp` runs individual `aten.*`
  operators under `torch.no_grad()`. Extending `RunOp` to custom `vxpu.*`
  Triton kernels gives dynamic PyTorch workflows direct access to the same
  kernels that serving uses. This supports quantization, calibration,
  evaluation, and LoRA or reinforcement-learning fine-tuning.
- **Functions (graphs).** Planned function RPCs (`DefineFunction`,
  `LoadFunction`, `CompileFunction`, and `CallFunction`) expose multi-op graphs
  as callable handles over the same session tensors. Functions graduate across
  two tiers:
  1. *Op-graph batching.* `DefineFunction` registers a straight-line directed
     acyclic graph of `aten.*` and `vxpu.*` ops. `CallFunction` runs the entire
     graph in one RPC instead of one network round-trip per op.
  2. *Compiled graph functions.* `LoadFunction` and `CompileFunction` bind
     `.pt2` AOTInductor and CUDA-graph packages as callable functions. The
     [compiler service](../design.md#standalone-package-compilation)
     (`service Compiler`) builds these packages, `modelstore` caches them, and
     each call reports `EXPLAIN ANALYZE` measurements through the existing plan
     and run-record documents.

## How serving meets the middle

Under this model, LLM serving becomes a thin server-side token and
speculative-decoding loop that drives the same primitives. The loop loads
weights with `LoadModelWeights`, allocates per-session KV-cache handles, and
calls `LoadFunction` handles for `prefill`, `decode`, `draft`, and `verify`.
Because serving and dynamic workflows share one tensor-handle table on the GPU,
serving, quantization, evaluation, and fine-tuning operate on the same live GPU
tensors without reloading checkpoints.

## What exists today and planned convergence steps

Today, `Executor` implements compiled serving, and `TensorWorker` implements
`CreateSession`, `PutTensor`, `GetTensor`, `RunOp` over `aten.*`,
`FreeTensors`, and `CloseSession`. Serving and passthrough tracks continue in
parallel and converge in four incremental steps:

1. **Op-graph batching (`DefineFunction` and `CallFunction`).** The worker
   records a straight-line op graph and executes it in one RPC, removing per-op
   round-trip overhead from quantization and training loops.
2. **Modelstore-backed weight handles (`LoadModelWeights`).** The worker loads
   read-only checkpoint weights from `modelstore` through `vxpu-agent` staging
   so clients never stream checkpoints.
3. **Compiled graph functions (`LoadFunction` and `CompileFunction`).** The
   worker loads and calls `.pt2` AOTInductor and CUDA-graph packages over the
   same GPU tensor handles that eager `RunOp` calls use.
4. **Unified serving and `EXPLAIN ANALYZE`.** Compiled serving loops and
   `TensorWorker` functions share one tensor-handle, function-call, and
   `EXPLAIN ANALYZE` observability layer.

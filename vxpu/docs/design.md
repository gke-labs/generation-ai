# vXPU design: a database engine for LLMs

A database separates two levels of abstraction. The logical level is
what a query asks for: SQL says which rows and columns to return, not how
to find them. The physical level is how the database computes that:
which indexes to read, which join algorithm to use, in what order. The
optimizer chooses the physical plan, picking between candidates by
predicting their cost from statistics the database keeps about its
tables, and the executor runs it. When the data grows or the hardware
changes, the query stays the same. Only the physical plan changes.

vXPU applies this same split to PyTorch workloads and LLM serving. Two
logical graph inputs feed one shared physical engine.

- **PyTorch-first workloads through `torch_vxpu` and `torch.compile`.**
  Upper-layer frameworks such as `transformers`, `TRL`, and `vLLM`,
  along with ordinary PyTorch scripts, run unmodified PyTorch code on
  the `vxpu` `PrivateUse1` device. Callers wrap coarse-grained regions
  such as prefill, decode steps, and forward, backward, and optimizer
  steps with `torch.compile`. They coordinate host transfers with
  `torch.Event` and `non_blocking=True` copies. `torch_vxpu` sends each
  logical operator graph through `TensorWorker.DefineFunction` and binds
  shared read-only checkpoints through `LoadModelWeights`. Inference,
  evaluation, fine-tuning, and reinforcement learning run without a
  custom export step or a trainer-to-serving weight-sync split.
- **Standalone exported artifacts through `vxpu.export`.** For
  standalone serving, `vxpu.export` compiles a model once into a
  hardware-agnostic logical plan containing prefill and decode graphs
  and a content-addressed weight manifest. See
  [representation.md](representation.md) for the artifact format.

Both logical inputs share `modelstore`, `vxpu-router`, the Go planner,
and the unified worker runtime. Underneath the logical boundary, vXPU
owns physical execution transparently. It targets NVIDIA GPUs through
Inductor and CUDA graphs or Cloud TPUs through `torch_tpu` and OpenXLA.
It chooses single-accelerator or multi-accelerator placement and
parallelism, selects FP8 and custom-op kernels, caches compiled
artifacts across sessions, and decides where weights and tensors live
across accelerator HBM, worker host RAM, local disk, and staged
`modelstore` blobs. Like a database, vXPU measures what it runs and
feeds those statistics back into the next plan choice.

The abstraction that makes multi-device graph placement work is the
mailbox. vXPU breaks an LLM's execution graph into subgraphs. Each
subgraph receives its inputs in inboxes and writes its output to the
mailbox of the next subgraph. A subgraph might run on a GPU, the CPU, or
another machine, and the mailbox abstraction lets them intercommunicate
and makes them interchangeable. In databases, the Volcano model gave
every operator the same interface, and its exchange operator turned
parallelism into a plan choice instead of operator code. Mailboxes do
the same for placement, so the planner can put each subgraph wherever it
costs least (§6).

This note describes the choices vXPU makes today and, section by section,
where the design is heading. A PR that changes the design updates this
note. The backlog of ideas lives in GitHub issues, linked from here.

## 1. The physical plan

An engine builds a physical plan when it loads an artifact
(`python/vxpu/plan.py`):

- **Hardware:** the device, the GPU and its memory, the CPU, SIMD level, RAM.
- **Choices:** compile and split the decode graph, where the experts live,
  whether to use the CPU kernels, and so on. Each records its value and
  where the value came from: a default, the environment, an argument, or
  the coordinator.
- **Implementations:** every op the graphs call (`vxpu::moe_experts`,
  `vxpu::fp8_linear`, ...) has registered implementations in preference
  order, each with the devices it runs on, when it applies, and its
  numerics class: *bit-identical* to the model's own computation, or
  equal up to *rounding*. Ops dispatch through the plan, and the plan
  records what each input shape got.

**The kernel library.** Physical kernel variants live under
`kernels/<op>/<variant>.py`. Each variant self-registers by its module path,
binding its callable to metadata declared in the shared per-op kernel catalog
files under `vxpu/pkg/kernelplan/catalog/`. The catalog is the single
source of truth for each body's device targets, numerics class, execution kind,
lowerability, applicability conditions, and preference order across Go and
Python. The kernel table names a variant by its file stem. Every variant
declares its numerics class: *bit-identical* (shape, dtype, and bits match the
reference via `torch.equal`) or *rounding* (relative deviation at most 0.05 for
floating outputs, and integer outputs equal). A kernel package can also
self-register its op contract (`@ops.register_op`), fake implementation
(`@ops.register_fake`), optional selection context extractor
(`@ops.register_context`), and reference `@implementation` in
`kernels/<op>/reference.py`. Module discovery (`kernels.discover()`) imports
those packages automatically and exposes self-registered ops on `vxpu.ops`
without editing `ops.py`.

**Kernel tooling.** Developer tools for building and measuring kernels live
apart from the serving path in `kernel_tools/` (`check.py` and `score.py`).
The serving engine imports `kernels/` (the C++ kernel loader, `@variant`, and
variants) and never imports `kernel_tools/`. A reader can tell from the directory
alone whether Python code serves requests or supports kernel development.
The per-op input builders and score shapes stay in `kernels/<op>/__init__.py`
and are imported by discovery when the engine starts, keeping an op's definitions
and measurement inputs together where an agent adds a variant.
The check `python -m vxpu.kernel_tools.check` runs the variant against the reference on
specified shapes, computes tensor bytes using the ledger's formula via
`lower.site_bytes` on a one-node graph (or an op module's optional `active_bytes`
hook for sparse ops such as routed MoE blocks that read only active experts),
and measures warm-cache latency (`timing=warm`).
The caller supplies the card's memory bandwidth from the machine database;
Python holds no card table. The check computes the floor latency and floor
fraction from this supplied bandwidth, printing a summary line for each shape.

Variants come from people, codebot issues, and auto-optimizer goals under
`.goals/create-cpu-kernels.md` and `.goals/create-gpu-kernels.md`. The scoring
tool `python -m vxpu.kernel_tools.score` measures the library on CPU or GPU.
On CPU (`./vxpu/dev/goals/cpu-kernel-score`), it measures ops by summing the base-2
logarithm of each op's best speedup over its reference. A variant that is no faster
than the reference contributes zero. Summing the logarithm makes a percentage gain,
such as 10%, worth the same across every op regardless of its baseline speedup.
This formula prevents an agent from climbing the metric by adding trivial variants
to new ops without making anything faster, and pairs with an absolute improvement
threshold of 0.1 in `.goals/create-cpu-kernels.md`. A real 10% speedup on any op
adds log2(1.10) ≈ 0.1375 bits, clearing the threshold.

To make the improvement threshold hold against noise on unchanged code, the timing
helper calibrates repeats to target 100 ms per measurement (up to 50 repetitions)
on CPU and evaluates each implementation's 20th percentile latency across 20 rounds.
The 20th percentile discards transient positive latency outliers within a run while
avoiding the single-sample noise of a minimum. Under steady conditions, run-to-run
noise stays safely below the 0.1 threshold, while competing work on the machine can
shift the score by several times the threshold because compute-bound parallel kernels
and memory-bound references scale differently under load. Therefore, a score compares
only with another measured on the same machine under the same load; the runner must
evaluate baseline and candidate back to back in one invocation (or re-measured with
`./vxpu/dev/goals/cpu-kernel-score`).

On GPU (`./vxpu/dev/goals/gpu-kernel-score`), variants run on a card and are
measured against the card's memory-bandwidth floor. The machine database records
each card's nominal memory bandwidth and, where we have measured it, the rate a
plain read achieves. Kernel checks compute the minimum time to read an op's
bytes from the measured rate when there is one and say which they used. The read
op's shape is large enough that the card's cache does not matter. A fraction
above 1 means the op's bytes fit in the card's cache when timed warm, or the
recorded rate is out of date. The planner's cost model uses the nominal figure
today, scaling it by an op efficiency factor in `pkg/planner/cost.go`. For each
op, active variants that run faster than the reference contribute the fraction
of the card's memory-bandwidth floor gained over the reference
(`max(0.0, best_frac - reference_frac)`), while variants matching or slower
than the reference contribute zero. This formula is continuous at the reference
speedup and prevents timing noise from jumping an op's score. The op's score is
its best variant's gain over the reference, and the goal metric sums these gains
across ops, paired with an improvement threshold of 0.05 in
`.goals/create-gpu-kernels.md`. A consequence of measuring against the physical
floor is that a 10% speedup on a kernel already near the floor (for example, at
0.82 adds 0.082) clears the threshold, whereas a 10% speedup on one far from the
floor (for example, at 0.09 adds 0.009) does not, favouring closing the gap on
kernels already near hardware limits. For ops whose tensors span only a few
kilobytes (such as `vxpu::hc_sinkhorn` and `vxpu::rotary`), kernel launch
overhead rather than memory traffic sets latency, making the memory-bandwidth
floor fraction negligible. Conversely, warm measurement of a tensor that fits
within the card's on-chip cache (such as `vxpu::fp8_grouped_linear`) is not a
memory-bandwidth floor measurement because repeated warm iterations read from
on-chip cache rather than DRAM. On CPU,
the `cpu_kernel` variant of `vxpu::fp8_grouped_linear` reads the packed fp8
weights and block scales directly without dequantizing them into memory,
eliminating tens of megabytes of intermediate tensor allocations and cache
churn on each decode call. On a machine
with no card, the GPU score fails with
a clear message and never falls back to CPU. A variant that cannot run on the
machine is reported as skipped on its own line and excluded from the op's score.
The planner, not the score, decides what runs in an engine. The score guides kernel
authoring, while the planner selects variants from measurements on the target machine.

**Cross-card sum (`vxpu::allreduce`).** `vxpu::allreduce` sums the partial
results of several ranks into a single result. Each rank produces a partial
tensor, and the op computes their elementwise sum.

The reference sums the partials in rank order using 32-bit floating-point
addition. It converts the sum back to the input data type at the end. Summing in
rank order guarantees that every rank produces identical bits, regardless of
when partials arrive from peers.

Variants may differ in how they transfer and accumulate partials across cards.
Today, variants run on buffers that sit on one card for measurement. The forms
that transfer bytes between cards arrive in subsequent moves. Variants differ in:

- **Communication pattern:** A variant can exchange full buffers directly
  between cards. Alternatively, it can split the reduction into reduce-scatter
  and all-gather phases to transfer fewer bytes across the interconnect.
- **Order of summation:** A variant that uses a parallel GPU reduction kernel
  reassociates floating-point additions across threads. It declares the
  `rounding` numerics class because reassociated additions round differently
  from strict rank order.
- **Precision:** A variant can narrow data to a smaller format on the wire
  (such as bfloat16) to save interconnect bandwidth. Because narrowing drops
  precision, the variant declares the `rounding` numerics class and requires an
  explicit plan choice so that the planner never selects it by default.

**Packed INT4 linear (`vxpu::int4_linear`).** `vxpu::int4_linear` multiplies an
activation tensor by a group-quantized 4-bit weight matrix without storing a
dequantized copy in memory. The op takes activations of shape `[..., K]`, packed
weights `qweight` of shape `[K // 8, N]`, per-group `scales` of shape
`[K // group_size, N]`, and packed zero points `qzeros` of shape
`[K // group_size, N // 8]`. Both `qweight` and `qzeros` store 8 unsigned 4-bit
integers per `int32` word in little-endian nibble order, matching standard
Hugging Face 4-bit safetensors checkpoints with group size 128.

The reference implementation runs on both CPU and CUDA. It unpacks the 4-bit
weights and zero points, dequantizes each group as `(q - z) * scale` in 32-bit
floating point, multiplies the result by the activations in float32, and casts
the output back to the input data type.

The `gpu_triton` variant targets single-token and small-batch decode on CUDA
(`M <= 8`). It streams packed `int32` weights along the output dimension into
registers, unpacks and dequantizes each 4-bit nibble in place, and accumulates
in float32 before writing the output. Because it never materializes the full
unpacked weight matrix in HBM, memory traffic stays proportional to the packed
4-bit weights. It declares the `rounding` numerics class because parallel
accumulation reassociates additions relative to the reference matrix multiply,
and lowers through `vxpu_triton::int4_linear` so AOTInductor and CUDA graph
capture compile and replay it directly.

**Packed INT4 MoE (`vxpu::int4_moe`).** `vxpu::int4_moe` executes a top-k
grouped SwiGLU sparse MoE block over `E` experts whose gate, up, and down
projections use the same packed 4-bit layout as `vxpu::int4_linear`
(`qweight`, per-group `scales`, and `qzeros`, defaulting to group size 128).
The op takes activations `[..., K]`, routing indices `topk_ids` `[..., top_k]`,
routing weights `topk_weights` `[..., top_k]`, and stacked `[E, ...]` packed
expert tensors, returning `[..., K]` in the input data type.

The reference implementation runs on both CPU and CUDA. It iterates over the
active experts present in `topk_ids`, unpacks each active expert's gate, up,
and down weights into float32, evaluates `silu(gate) * up`, multiplies by the
down projection, and accumulates the weighted sum per token in float32.

The `gpu_triton` variant targets single-token and small-batch decode on CUDA
(`M <= 8`) with zero host-device synchronization so it remains CUDA-graph
capturable, and lowers through `vxpu_triton::int4_moe` into AOTInductor
packages. It dispatches all active `(token, top_k)` pairs in a fused
gate+up+SwiGLU Triton kernel followed by a parallel weighted INT4
down-projection kernel across `(output_tiles, active_pairs)` and a deterministic
atomic-free Triton reduction across `top_k`, unpacking 4-bit weights in
registers without materializing FP16 or BF16 weights in HBM. Because sparse
MoE reads only active experts rather than all `E` experts in the bank,
`vxpu.kernels.int4_moe.active_bytes` reports the active expert weight and
activation bytes for `kernel-check` and `kernel-score`.

**Packed INT4 MoE SwiGLU (`vxpu::int4_moe_swiglu`).** `vxpu::int4_moe_swiglu`
fuses the top-k grouped packed 4-bit gate projection, up projection, and
SiLU-multiply into one op. The op takes activations `[..., K]`, routing indices
`topk_ids` `[..., top_k]`, and stacked `[E, ...]` packed 4-bit gate and up
weights, scales, and zero points, returning `silu(x @ W_gate) * (x @ W_up)`
with shape `[..., top_k, I]` in the input data type.

The `gpu_triton` variant targets decode on CUDA (`M <= 8`) and lowers through
`vxpu_triton::int4_moe_swiglu` into AOTInductor and CUDA graph packages. It
reads each activation vector once per quantization group, accumulates both gate
and up projections in registers, and writes only the final SwiGLU output to
HBM. `vxpu::int4_moe` shares this fused Triton kernel for its gate+up+SwiGLU
stage, and `vxpu.kernels.int4_moe_swiglu.active_bytes` accounts for active
expert bytes during `kernel-check` and `kernel-score`.

**MoE Router Top-K Softmax (`vxpu::moe_topk_softmax`).** `vxpu::moe_topk_softmax`
fuses fp32 router softmax, deterministic top-k expert selection, and optional
top-k weight renormalization into one op. The op takes router logits `[..., E]`,
`top_k`, and `renormalize`, and returns `(topk_weights [..., top_k], topk_ids [..., top_k])`
with weights in `logits.dtype` and indices in `int64`. Both the `reference` and
`gpu_triton` implementations break equal-probability ties deterministically in
favor of the lowest expert index.

The `gpu_triton` variant targets decode on CUDA (`M <= 8`) and lowers through
`vxpu_triton::moe_topk_softmax` into AOTInductor and CUDA graph packages. Each
program computes fp32 softmax for one token row in registers and selects `top_k`
winners in a single launch without intermediate HBM round-trips.

**Grouped-Query Decode Attention (`vxpu::gqa_attention`).** `vxpu::gqa_attention`
computes causal grouped-query attention over static KV caches. The op takes
queries `q` `[B, Hq, M, D]`, static caches `k_cache` and `v_cache`
`[B, Hkv, S_max, D]`, per-token positions `cache_position` `[M]`, and positive
attention `scale`, returning `[B, Hq, M, D]` in the query data type. The
reference implementation builds the causal mask from `cache_position` and calls
PyTorch `scaled_dot_product_attention` with GQA enabled.

The `gpu_triton` variant targets decode and small-batch speculative
verification on CUDA (`M <= 8`) and lowers through `vxpu_triton::gqa_attention`
into AOTInductor and CUDA graph packages. It packs query heads within each KV
group together with decode tokens so each KV tile loads once per KV head,
computes the active cache prefix `[0, max(cache_position) + 1)` on the GPU with
zero host synchronization, and uses balanced FlashDecoding split-KV stages for
long caches so static launch grids capture cleanly in CUDA graphs.
`vxpu.kernels.gqa_attention.active_bytes` counts only active KV cache entries
during `kernel-check` and `kernel-score`.

**Paged KV Cache Ops (`vxpu::paged_kv_write` and `vxpu::paged_gqa_attention`).**
These two pure-tensor custom ops operate on fixed-shape KV page pools `k_pool`
and `v_pool` of shape `[num_pages, Hkv, page_size, D]`. A per-sequence
`block_table` of shape `[B, max_blocks]` maps logical page indices to physical
pool pages, and `cache_position` of shape `[M]` gives each token's logical
position.

Keeping the KV write separate from attention preserves attention as a pure
non-mutating op. The split also guarantees that all KV writes complete before
split-KV attention thread blocks read the page pools.

`vxpu::paged_kv_write` takes `k` and `v` of shape `[B, Hkv, M, D]`, `k_pool`,
`v_pool`, `block_table`, and `cache_position`, and mutates `k_pool` and `v_pool`
in place. For each batch element `b` and token `m`, the op writes
`k[b, :, m, :]` and `v[b, :, m, :]` to physical page
`block_table[b, pos // page_size]` and slot `pos % page_size`. The op skips
entries whose `cache_position` is negative or outside the addressable table
capacity, and skips entries whose physical page index is outside the pool. The
`gpu_triton` variant writes both K and V in one CUDA kernel launch across
prefill, decode, and speculative verify.

`vxpu::paged_gqa_attention` takes queries `q` of shape `[B, Hq, M, D]`,
`k_pool`, `v_pool`, `block_table`, `cache_position`, and positive attention
`scale`. It returns `[B, Hq, M, D]` in `q.dtype`. Each query token `m` attends
causally to logical KV positions `j <= cache_position[m]`. Query rows with a
negative `cache_position` return zeros. The `gpu_triton` variant lowers into
AOTInductor and CUDA graph packages. It uses FlashDecoding split-KV for decode
and speculative verify, and tiled causal paged attention for longer prefill
sequences. Both paths read `cache_position` and `block_table` on the GPU without
host synchronization. Neither path scans pool pages beyond
`max(cache_position)`. Callers can update `block_table` and `cache_position` in
place across CUDA graph replays without re-capture.
`vxpu.kernels.paged_gqa_attention.active_bytes` counts only active KV tokens and
active `block_table` entries during `kernel-check` and `kernel-score`.

**Paged KV Graph Contract and Session Page Lifecycle.**
The `qwen3_moe` exporter emits `prefill.pt2`, `decode.pt2`, and optional
`verify.pt2` with explicit `k_pool`, `v_pool`, and `block_table` graph inputs
instead of per-layer static KV cache buffers. The Hugging Face exporter in
`export.py` supports the same `(input_ids, cache_position, k_pool, v_pool,
block_table)` contract through the opt-in `--paged-kv` flag for uniform
full-attention GQA models, including Llama, Qwen2, Qwen3, and non-sliding
Mistral. The catalog compiler (`python -m vxpu.compile`) automatically enables
paged KV whenever a Hugging Face model config satisfies
`export_paged.supports_paged_kv(config)`, so dense uniform-GQA models serve up
to their full `max_position_embeddings` by default. Models with unsupported
configs fall back to static KV capped at `--max-cache-len` without error, and
`--static-kv` forces static KV explicitly. During export, `export_paged.py`
wraps the model with a paged cache adapter and a scoped `vxpu_paged` attention
interface. The page-count dimension stays
symbolic through lowering and AOTInductor compilation, while `block_table` spans
the model's full `max_position_embeddings`. This lets one exported artifact and
one compiled package serve any context length up to `max_position_embeddings`
across different GPU memory budgets. `binding.json` records
`max_position_embeddings` and the paged KV geometry so the Go planner can
compute exact per-page memory cost without inspecting Python.

At load time, the executor allocates one shared physical KV page pool and one
resident `block_table` at fixed device addresses. Each session owns only a list
of physical page IDs. Switching sessions updates `block_table` in place without
invalidating captured CUDA graphs. Prefill trims excess pages and allocates
missing pages atomically, returning `RESOURCE_EXHAUSTED` over gRPC if the pool
is full. Decode allocates new pages on demand at page boundaries, stopping
cleanly with `FINISH_REASON_CACHE_LIMIT` if the pool runs out. Resetting or
closing a session returns its pages to the free pool for reuse.

**Planner KV Page Pool Sizing.**
The Go planner owns KV page pool sizing and writes the result to
`PlanFile.kv_page_pool`. For any artifact whose `binding.json` declares
`paged_kv`, the planner resolves the target machine's device memory from
`vxpu/pkg/machines` or the executor's hardware probe, subtracts resident
weights and runtime headroom, and divides the remaining free memory by the
exact per-page byte cost. For separate-draft speculative plans, the planner
counts both models' resident weights and per-page KV costs in the same budget
and requires matching page sizes. The planner caps `num_pages` at the pages
needed for `max_position_embeddings` times the configured concurrency and
returns an error if free memory cannot fit the minimum two pages required by
exported graphs. Large-VRAM GPUs therefore serve full context length while
smaller GPUs scale `num_pages` down to fit safely. AOTInductor package keys
exclude `kv_page_pool` so one compiled package runs across GPUs of different
sizes, while `PlanHash` includes it so plans with different pool sizes carry
distinct identities. At `LoadModel` time, the Python executor validates
`PlanFile.kv_page_pool` synchronously and allocates the exact instructed page
count.

The coordinator can set the plan's switches. A model imported with
`vxpu import --plan VXPU_NAME=VALUE` keeps that plan in modelstore, and
the router sends it with every load of the model (`LoadModelRequest.plan`,
#394). Load and registration requests carry the physical plan document
itself (`PlanFile plan_file`). The router forwards it to the executor unchanged.
Client requests cannot set switches that belong to the router
(`VXPU_REMOTE_NODES`, `VXPU_REMOTE_RANGES`, `VXPU_LAYER_RANGE`). The router
refuses any client request naming them with `InvalidArgument` naming the switch.
The router's own use of those switches when wiring executors continues to
work. A client request on `LoadModel` cannot supply a switch map; the typed plan
message (`plan_file`) carries the physical execution plan instead. A load for a
model already serving under a different plan updates the desired state; the
reconcile loop converges to it by reloading the executor with the new plan and
repeating verification. The executor reads those switches ahead of its environment
and refuses any it may not take: paths and endpoints on its own machine stay
its own. The plan is part of what an executor loads, so a new plan
loads the model again. `LoadModel` accepts the artifact and loads in the
background. The executor reports its load state through `GetLoad` (`NONE`,
`LOADING`, `READY`, `FAILED`), along with any failure message and bytes
rehydrated so far (#446). Once the load reaches `READY`, `GetLoad` and
`NewSession` also report `plan_hash`, copied verbatim from
`LoadModelRequest.plan_file.plan_hash`. The router passes on only what the
executor reported, with no fallback to its own value. The Python front exposes
that identity as `model.plan_hash`. Callers check the load state rather than
matching error messages.

The planner (`pkg/planner`) writes the rest of the plan for each load by
name. Before loading, the router asks the executor what it runs on, and
the planner chooses from that, from what the artifact holds (its dense
weights, and each layer's experts and their bytes) and from what the
model's traffic selected (§5). v0 chooses where the experts live (§4):
in which machine's RAM, then which of the engine's the GPUs hold. The registered plan's switches win over the planner's,
as a person's hints. `vxpu explain MODEL` shows the switches sent and
the reason for each choice.

The plan can be lowered into the decode graph (`lower.py`): each op call
becomes the selected implementation, its Triton kernels visible to the
compiler. Dense segments compile ahead of time with AOTInductor (`aoti.py`)
through the compiler service (`compile_server.py`), never inside the serving
engine. Builds run
concurrently across worker processes (`spawn`), bounded by the compile
request's `parallel_builds` (defaulting to the container's effective CPU quota
from CPU affinity and cgroups). Each compile also caps Inductor's
`compile_threads` to the container's CPU quota unless `TORCHINDUCTOR_COMPILE_THREADS`
or `torch._inductor.config.compile_threads` already sets an explicit value. Segments
that share an identical cache key (such as repeated transformer layers) are
grouped so each package is built only once. Builds stay deterministic: Inductor
deterministic mode is enabled in every builder, ensuring packages have the same
cache keys and produce identical execution results whether compiled in parallel
or alone. Builders write to staging files with process identifiers and move
them into the cache with an atomic replace. If a build fails, all active worker
processes are terminated, temporary files are removed, and the failure names
the segment.

The planner also generates the layouts a model could run in on a set of
machines and ranks them by the cost model (`planner.Candidates`, #409),
without running anything:
- **one machine:** it runs the step and holds every expert;
- **experts spread:** one machine runs the step, every layer's dense half
  on its GPU, and other machines' node servers serve the experts it
  can't hold, a network round trip per remote layer;
- **layer ranges:** each of a few machines runs a contiguous range of
  whole layers, dense half and experts, on its own GPU and RAM, so a
  token crosses the network once per range.

`vxpu explain --artifact DIR --machines g2-standard-48:2,c3d-standard-60:2`
lists them with their predicted parts. The cost model is calibrated from
measurement: the network wire per call, the GPU-CPU crossings, each
machine's dense and expert rates. A CPU's dense half (attention, the
compressor, the hyper-connections) runs at 6.65 GB/s on a c3d-standard-60
against 203 GB/s on an L4. So for DeepSeek-V4.1-Flash on a g2-standard-24
and two c3d-standard-60s, the model rejects moving whole layers to the
c3ds (1050 against 115 ms/token), and on two g2-standard-48s it picks a
layer range on each (66 against 97). The planner arrives at the layout
from the measurements, not from a rule written for it. The same holds
beyond the three shapes: a search over every layer's two placements
(`planner.Search`: random layouts and changes to the best, kept as in
simulated annealing) finds the same layouts, and occasionally better
ones the shapes miss. `vxpu explain --serve` shows it running.

vXPU can split one LLM across machines by layer (#387). Each machine runs
a range of whole layers. An engine started with
`VXPU_LAYER_RANGE=START:END` loads and runs only layers START to END-1:
their slice of the decode and prefill graphs (`dataflow.Graph.slice`),
their experts and n-gram tables, and each session's state for those layers.

The engine that runs the first range is the head. For each step, the head
runs its own layers, then sends the step's inputs and its layers' outputs
to the engine that runs the next range. `VXPU_REMOTE_RANGES` tells the head
where the other ranges are. Each of the other executors serves its range
on a port (`ServeRange`, `rangeserver.py`). While an engine loads its weights,
`ServeRange` reports its load state (`LOADING`, `READY`) in its response. Its server
receives each step as one message in the node wire format, tagged with the head's
session id. Once the range has captured its step graph, the server runs decode
steps in C++, with no Python.

The router chooses ranges when the cost model ranks them cheapest. It asks
the engine's executor where the step can be cut (`DescribeNodes`), loads
each range on its executor, and tells the head where the ranges are.
Ranges produce output bit-identical to one engine's, on the CPU and on the
GPU with the step graph.

On two g2-standard-48s, with layers 0-19 on one and 20-39 on the other,
DeepSeek-V4.1-Flash decodes at 78 ms/token (measured over 10 prompts),
against the 66 ms the cost model predicted. The network round trip takes
1.5 ms of that, less than the 2.2 ms predicted. Most of the gap comes from
the last range, which also runs the logits head; the cost model doesn't
charge that to it yet (#424).

Not every layer boundary can start a range (`cuts.py`): a cut must not
separate state a layer writes every step from the layers that read it.
DeepSeek-V4.1-Flash's layers 2, 8, 14 and 20 write compressed KV caches
read by the layers after them (layer 20's by every layer to 39), so its
step can only be cut before layers 1, 2, 8, 14 and 20, with about 72 KB
crossing a cut each decode step. The planner and the search only start
ranges there.

**Direction.** The planner chooses between plans by cost, the cost model
grows to time to start, cost to start and cost per minute (#349), and in
the end the planner owns all placement (§4, §6; #316, #387).

The planner is part of the coordinator, and the coordinator is Go, next
to the router: it manages cloud machines and runs across the cluster,
and Go is the usual language for that. So the machine database the
planner reasons over is Go too (`pkg/machines`, #394): the machines vXPU
knows, with their CPUs, accelerators (NVIDIA GPUs, Apple Silicon GPUs,
and single-host Cloud TPU v5e and v6e slices), memory, bandwidths, local
storage, prices and what we measured on them (`vxpu machines` lists
them). Cloud TPU catalog entries record per-chip HBM capacity, HBM
bandwidth, peak BF16 compute, and `device: tpu` in the same accelerator
model so the planner compares GPU and TPU placements under one memory,
bandwidth, and cost model. For owned or leased hardware, `pkg/machines`
derives an effective hourly price from amortized purchase cost over a
configurable lifetime plus maximum power draw at a configurable
electricity rate so local and cloud machines compare on equal hourly and
`$/1M tokens` terms. Each executor describes the machine it runs on (the
`Describe` RPC: its own probe), and the router matches that to the
database. The executors stay Python, where torch and the kernels are,
and report what they measure.

### The plan documents

Documents cross the boundary between the Go planner and the Python executor. In database terms, a plan is what `EXPLAIN` prints: what the planner decided to do. The same plan with the measurements of a real run filled in is what `EXPLAIN ANALYZE` prints: the same tree, with the actuals beside each node. Both the plan file and the step plan work this way: one set of messages, with an execution-stats message (`stats`) that is absent until a run fills it in:
- **The kernel table** (`KernelTable`) is what the planner hands an engine: the GPU it targets, the kernels' knobs, and the implementation body to run for each call site. Every entry in the table must match at least one call site of the model being planned, or the planner refuses the table as an error naming the unused entry.
- **The plan file** (`PlanFile`) is one physical plan (the `EXPLAIN` output): the optimizer's choice of operator and knobs for every call site of one model and query shape, derived from the table. It answers "which kernel runs at this site for this plan". This is what `vxpu plan emit --artifact DIR --out plan.pb` emits. It records `artifact_md5` (a checksum of the manifest and binding bytes), `tree_commit`, and the model's call sites across five kinds (`SiteKind`): dense GEMV, expert op, sum site, attention, and drafter. Each site records its tensor shapes, supported row counts, and current default strategy.
- **The kernel record** (`KernelRecord`) is the document that captures compiler lowering rather than run-time execution measurements. After lowering (`VXPU_PLAN_RECORD`), the record captures the chosen body and inlined Triton kernels. The Go planner reads call sites directly from the exported graph in the artifact, planning every call site without a description step from Python.
- **The run record** (a run record is a plan file with its measurements filled in) is the `EXPLAIN ANALYZE` output: what one execution of a plan measured, read back by the optimizer to correct the table. Just as a database `EXPLAIN ANALYZE` fills actual numbers beside estimates in the same plan tree as `EXPLAIN`, the run record shares the plan's message structure (`PlanFile`). The executor preserves the plan's planned choices and fills in execution measurements under `stats` sub-messages. On `PlanFile`, the planner writes `artifact_md5`, `tree_commit`, `sites`, and `plan_hash` (the plan's content identity, computed once in Go via `kernelplan.PlanHash` and traveling with the plan so the executor reports it back and the router compares it without re-hashing non-canonical protobuf serialization across languages); the executor fills `stats` (`PlanExecutionStats`) with `plan_hash` (the hash of the plan file this record was filled from), effective knobs, median step latency in milliseconds, tokens a stream a step, accepted draft tokens a step, verification check results, per-card peak memory on CUDA, and per-class device times when in-graph phase stamps are active. On `PlanSite`, the planner writes `id`, `kind`, `shape`, `row_counts`, and `strategy`; the executor fills `stats` (`SiteExecutionStats`) with `measured_us` and reports executed operator implementation bodies under `executed_bodies` (`ExecutedBody`). For host ops whose choice may vary across calls, the run record lists all bodies that ran alongside the row counts they observed without inventing a single answer. A call site in the record is in one of three states: measured and executed with its bodies listed, measured and did not run, or not measured. Silence in the record reads as not measured. Call sites with no execution observation are reported as not measured. The value `measured_us` records the execution latency of one call to the site in microseconds, as a median across the recorded steps of the run. Nothing measures a site yet: no caller passes site measurements, so the engine leaves `stats` unset on each site during normal runs. Unmeasured fields stay unset, so readers distinguish unmeasured fields from zero. When an engine receives a plan file that already contains measurements, it starts the new record by clearing all run measurements so earlier actuals do not leak into the new record. When enabled through the `VXPU_RUN_RECORD` switch or the engine's `run_record_file` parameter, the record describes the last `generate` call and replaces the file atomically.

We unified the plan file and the run record under the `PlanFile` message structure. We rejected keeping parallel schemas because the plan and the record share the same call site hierarchy. We considered wrapping `PlanFile` in an outer envelope message, but dropped that idea. An envelope adds nesting without changing the site structure. A database plan tree does not wrap its nodes in a container just to report measurements. We also considered sidecar files keyed by site name, but dropped that idea too. Joining documents across files by site name is fragile. It requires verifying that both files describe the exact same run. Grouping execution measurements under `stats` sub-messages on `PlanFile` and `PlanSite` keeps what was chosen and what was measured in one place with no join.

The documents stay separate because their lifecycles differ: the table belongs to the card and outlives any plan; a plan belongs to a model and a query shape; a kernel record belongs to one lowering of one plan; a run record belongs to one run. All four are ours, versioned, and inputs to or outputs of a run; none holds user data.

The proto package `vxpu.plan.v1alpha1` (`vxpu/proto/plan/v1alpha1/plan.proto`) is the single source of truth for these documents. Go and Python share field names and types by construction. Documents that only programs exchange—the step graph description, the step plan, the physical plan file, the run record, the kernel record, and the kernel catalog—travel as binary protobuf because no person reads them. Documents and test fixtures intended for people default to JSON. The kernel table (`KernelTable`) is authored and tuned by engineers by hand to configure knobs and implementation choices, so it is always JSON. Test fixtures checked into the repository remain formatted JSON so reviewers can read changes in pull request diffs. File readers and writers decide between JSON and binary by file extension: files ending in `.json` are formatted as JSON; all other files are binary protobuf. Commands that take `--json` use it for standard output, and refuse a `--json` flag when writing to a file whose extension is not `.json`. Python readers and writers refuse paths ending in `.json`, so a plan written to a `.json` path cannot be given to the engine. Any plan document can be shown as stable JSON using `vxpu plan show --type TYPE --json FILE`.

### Verification checks

Before a speed measurement or serving model is accepted, the workload must demonstrate that it computes the correct tokens. A verification check has three parts:
- **Decided by whom:** The router decides whether to verify a model before serving it based on the model's registered facts, such as a golden reference document registered with the model or provided in an artifact. The golden file's shape is defined once as the protobuf message `GoldenFile` in `vxpu.plan.v1alpha1`. The file on disk stays JSON, read with protojson with unknown fields refused. The executor has no golden-specific logic and does not read reference files or compute their digests. If no golden document is known for a model, verification is skipped and the model transitions directly to passed.
- **Executed how:** The router drives verification through the production serving path: it sends each prompt from the reference document to the executor as an ordinary generation request using greedy sampling, collecting the streamed token IDs. Because it uses the exact same serving path as user requests, the check exercises the true end-to-end execution pipeline.
- **Judged where:** The router evaluates the verdict in Go by comparing the generated token IDs against the reference document. Exact token equality is required. If any prompt produces an unexpected token, the router fails the load, logging an error that names the prompt and the first differing position.

**Model verification standing.** The router serves a model only after its verification check has passed. A model has one standing: `unchecked`, `passed`, or `refused`. The router routes sessions only to models in `passed` standing, and rejects requests for an unchecked or refused model. A successful load moves the model to `passed`, whereas a token mismatch moves it to `refused`. Transport errors and context cancellations leave the standing unchanged so another caller can load the model. The router serializes concurrent loads of the same model so they do not overlap. Reloading a serving model whose executor remains alive is a no-op. If its executor is gone, the model returns to `unchecked` and can be loaded again. When an executor unloads or evicts a model, the router drops the model's placement and standing back to `unchecked`. When the router restarts, its in-memory model table starts empty, so all models start in `unchecked` standing until loaded and verified again. A refused model that is reloaded and passes its check moves to `passed`.

Future verification checks follow this same principle: standard serving requests drive the executor, and Go judges the verdict.

**Plan and op-replacement equivalence verification.** To verify an optimized execution plan or a single custom-operator kernel replacement, Go builds a reference plan and an optimized plan for the same artifact and runs both through the standard `Executor` service on deterministic greedy prompts. The executor runs each plan without equivalence logic and returns only generated tokens, latency measurements, and telemetry facts. Go compares the outputs, checks plan identity and observed kernel bodies, and reports equivalence and speedup so the verdict stays executor-agnostic.

### Model loader and reconciliation

The router is moving model loading out of request paths into Kubernetes-style reconciliation. A model may run under several physical plans at once, one per kind of machine it is loaded on. The loop therefore reconciles an **instance** (a model on an executor, with the plan for that machine) rather than a single model. The queue key, the desired state (`InstanceDesired`), and the status (`InstanceStatus`) are per instance.

The reconciler manages all pod executors, whether loaded by artifact (`LoadModel`) or by name (`RegisterModel` followed by `NewSession`, `TokenizeChat`, or `GetVocab`). External executors keep their direct path (`loadExternalArtifact` and `modelStanding`) until their own move, where contention for a shared executor is designed as multiple instances contending for one resource.

**One status per pod instance.** All pod-executor loads read and write only the reconciler's `InstanceStatus`, which records the lifecycle phase (`not loaded`, `loading`, `checking`, `passed`, `refused`, or `failed`), last error, next attempt due time, observed generation, and `PlanHash` (the identity of the plan loaded on the instance). Legacy `modelStanding` remains only for external executors during transition.

**One planning function.** The router's planner emits a `PlanFile` for every load when none is given, whether the load arrives by artifact or by name, and whether it targets a pod executor or an external executor. For any load with no client-supplied plan, desired state leaves `PlanFile` unset. When loading a pod instance, the reconcile loop probes the executor (`Describe`) and agent (`DescribeMachine`), derives the `PlanFile` from the original artifact bytes by calling `kernelplan.PlanArtifact` for the executor's machine kind and reported software version, and stages any required compiled packages through `Agent.StagePackages` before calling `LoadModel`. The loop does not write the emitted plan back into desired state. External executor loads (`loadExternalArtifact`) call the same planner with the external executor's probed machine kind and refuse plans that require compiled packages because external executors have no agent to stage them. Once the executor reports `READY`, the reconcile loop records only the plan identity from `GetLoad` into `InstanceStatus.PlanHash`, with no fallback to what the router sent. A client-supplied `PlanFile` stays in desired state as given. If the executor's machine is unknown or planning fails, the reconciler records a refusal in `InstanceStatus` with the error and never loads on the executor. On the load-by-name path, the router still runs `planLoad` for traffic-driven placement, multi-executor wiring, and registered hints from `RegisterModel --plan`. Before sending `LoadModelRequest`, the router strips switches that `PlanFile` already governs and omits empty switch maps.

**One reconciler with a work queue.** The router uses a single reconciler backed by a Kubernetes work queue with rate-limited backoff (`workqueue.TypedDelayingInterface[string]`) rather than a dedicated goroutine and timers per instance. The queue keys are instance identifiers. Four sources trigger runs of the reconciliation loop:
1. Desired state changes: when desired state is registered, updated via `SetDesired`, or removed via `DeleteDesired`.
2. Failed step backoff: when a reconcile step fails, the queue requeues the key with exponential backoff.
3. In-progress polling: when background manifest weight caching, on-demand package compilation, or executor weight loading (`LOAD_STATE_LOADING`) is underway, the step returns without blocking and the queue requeues the key after a fixed short polling interval without counting against failure backoff.
4. Periodic resync: the reconciler runs a periodic background resync loop that checks idle keep-alive expiry for desired instances and re-enqueues active ones. If an executor unloads a model or its pod is deleted while desired state remains, the resync pass observes the actual state fresh and restores it.

The work queue guarantees at most one active reconciliation per instance at a time without per-instance locks or goroutine lifecycle management. Rate-limited requeuing handles backoff directly within the queue, and carrying the idle check on the periodic resync avoids per-instance timers.

**Instance status and states.** An instance has one status, defined once across the router. The status records the instance's current phase (`not loaded`, `loading`, `checking`, `passed`, `refused`, or `failed`), the last error encountered (if any), when the next attempt is due if the instance failed, and the observed generation:
- `not loaded`: Desired state is recorded, but loading has not started or the instance was removed.
- `loading`: The router is caching manifest weights, starting the executor runtime process through the agent, compiling missing packages into modelstore, or loading model weights into the executor.
- `checking`: Model weights are loaded and the router is running golden verification prompts. If no golden reference exists for the instance, this step is skipped.
- `passed`: The instance passed verification (or skipped it) and is ready to serve.
- `refused`: The request itself is wrong or cannot be satisfied as it stands (`InvalidArgument`, `FailedPrecondition`, or golden token mismatch). A refused instance is terminal for its current desired state; the reconciler forgets the key and halts until the desired state changes.
- `failed`: An infrastructure, RPC, or process failure occurred (for example, the executor runtime process exited, the executor reported `LOAD_STATE_FAILED`, or an RPC returned `Internal`).

**Failed is retried; refused is not.** Serving an instance is stateless. A failure (such as a runtime process crash or executor `Internal` error) represents an infrastructure fault. The reconciler records `failed` with the error and next attempt timestamp so waiting callers receive the error immediately, and continues retrying with exponential backoff behind them until the environment converges. Transient `Unavailable` transport errors on a live runtime leave status unchanged while retrying. In contrast, a refusal (`InvalidArgument`, `FailedPrecondition`, or golden token mismatch) is deterministic; retrying without changing desired state cannot succeed. The reconciler halts retrying for refused instances until a caller registers a modified desired state.

**Ending an instance.** An instance owned by the reconciler ends when its desired state is removed, either through `DeleteDesired` or when its idle keep-alive expires.
- **Explicit removal:** `DeleteDesired` removes the desired state and enqueues the key for teardown. The reconcile loop closes pooled connections and deletes the executor pod (`vxpu-executor-<key>`). For keys the reconciler never held (such as models on external executors), `DeleteDesired` does nothing and never touches their pods.
- **Keep-alive expiry:** The reconciler starts an instance's idle clock when its current generation first reaches `passed`, not while it is waiting to schedule, loading, or checking. Serving requests (`NewSession`, `Chat`, `ExecuteChat`, `Generate`, `Execute`, `TokenizeChat`, and `GetVocab`) and matching `SetDesired` calls advance a per-instance atomic timestamp without acquiring the reconciler's mutex. On each periodic resync, the reconciler checks whether any instance that has passed and is not currently `not loaded`, `loading`, or `checking` has been idle for at least the keep-alive duration (`VXPU_EXECUTOR_KEEP_ALIVE`, default 3600 seconds). When an instance expires, the reconciler removes its desired state and enqueues it for teardown, deleting the pod once and leaving it deleted across later resyncs.
- **Observations never edit desired state:** Observations made by serving requests (a missing pod in `executorEndpoint`, or `LOAD_STATE_NONE`/`LOAD_STATE_FAILED` in `NewSession`) or by resync never remove desired state for reconciler-owned instances. They return an error and enqueue the instance so the loop restores it.

**Router shutdown and restart.** On shutdown (`Server.Close`), the router stops the reconcile loop, cancels in-flight reconciliation steps and background manifest rewrites, wakes any blocked `LoadModel` waiters with `Unavailable`, shuts down the work queue, waits for all loop goroutines to exit, and closes pooled connections. The router intentionally leaves executor pods and their running runtime processes up on shutdown, logging that it did so. Pods outlive the router so that a router restart or redeployment does not force a cold-start storm of pod rescheduling and multi-GB weight downloads.

When a restarted router comes up, its in-memory tables start empty and it leaves pre-existing pods untouched until desired state asks for them.
- **Artifact instances:** Callers re-issue `LoadModel` to establish desired state on the new router. If a pod from before the restart already exists and matches the planned placement and executor image, the reconciler adopts that pod and its running executor process without recreating either, sends an idempotent `LoadModel` to confirm the artifact and plan, runs golden verification if configured, and serves from it. If the pod's image or placement no longer matches (for example, after an executor image upgrade), the reconciler replaces the pod. Once adopted, the new router owns the instance and takes it down on keep-alive expiry or `DeleteDesired`. The new router leaves any unrequested pre-existing pod untouched, and that pod's executor evicts idle weights after its own `--keep-alive` window.
- **Named models:** Desired state for instances registered by name resides in persistent storage (modelstore). The restarted router resolves them from modelstore, observes existing executor pods fresh from Kubernetes, adopts running executors that are already serving, and reconciles any missing instances.

**The next moves in order.** Subsequent moves follow in order:
1. External executors: external executor discovery and multi-instance contention for shared external resources, retiring the remaining legacy `modelStanding` and `loadExternalArtifact` path.
2. Ranges: chunked pipeline parallelism and layer range loading adopt the reconciliation pattern.

**The planner's contract.**
- *The kernel table* is what the planner hands an
  engine: the GPU it targets, the kernels' knobs, and the implementation
  body to run for each call site. Without a table, the engine picks
  implementations using the registered preference order. A call site is
  the module path that calls the op in the exported graph, such as
  `model.layers.14.engram.wkv`. An entry may target a specific call site,
  an op at specific input shapes, or an op alone. The engine matches
  entries in that precedence order: site first, then shapes, then op
  alone. Every entry in the table must match at least one custom operator call site
  of the model being planned. If an entry matches no call site in the model's
  exported graph (by op, site module path, or shapes), `vxpu plan emit` refuses
  the table as an error, naming the unused entry. A table tailored for one model
  architecture or tensor shape fails rather than silently misapplying overrides
  to another model. An eager call carries no site, so it matches shapes and op
  entries only. A named body that cannot run on an eager call falls back
  to the registry's choice with a plan note. During graph lowering, if a
  named body cannot run, the engine raises an error instead of silently
  falling back. A site entry whose body is not lowerable is kept in the
  graph and then dispatched at run time without the site. The table also
  specifies typed kernel knobs (`knobs` and `knobs_by_rows`). When the
  engine loads a table, it applies the table's knobs to their home modules
  unless an environment variable or coordinator switch `VXPU_<NAME>` overrides
  them. The environment provides the operator's A/B override over table
  choices.
  Per-row knob choices belong to the plan (`knobs_by_rows`) rather than the
  environment, and an engine applies them per batch size at run time.
  The AOTInductor package cache key (`kernel_digest`) includes every
  in-segment knob that a dense package can see. Routed expert kernels and
  collectives run outside compiled packages, so the engine excludes their knob
  families from the package cache digest and applies them at run time. The
  package key includes `kernel_digest` so that changes to in-segment knobs
  produce a different key (#490).
- *The kernel catalog* (`KernelCatalog`) is the canonical declaration of every
  kernel body in the build, stating device targets, execution kinds,
  lowerability, and applicability conditions once for both Go and Python. Most
  conditions bound row counts or data types. Call-site row counts and default
  shapes come from the leading dimensions of the primary activation tensor by
  default, with per-operator overrides reserved for non-standard signatures. The
  Triton sinkhorn kernel's power-of-two width condition is reported as a boolean
  fact `sinkhorn_supported` on the call site rather than embedding Triton kernel
  math into the condition schema, and the body's condition specifies
  `require_sinkhorn_supported`. Go GPU equivalence tests discover lowerable
  operators from the exported fixture and catalog automatically rather than
  maintaining per-operator test functions.
- *The kernel record* (`KernelRecord`) records every call site the graph lowering
  saw, the knobs in effect (`effective_knobs()`), execution device, GPU compute
  capability when on CUDA, and per-site entries (`SiteRecord`). For each site, it
  records the op, module path, fx node name, input shapes, layer index, chosen
  body, origin source (`table`, `registry`, or `kept`), inlined kernels, and
  tensor byte footprints (`weights`, `activations`, and `state`). The byte counts
  determine the site's floor in the roofline ledger, counting weights plus
  activations over device bandwidth.
  Implementation rules:
  - A kernel's selection predicate reads its knob from the module at call time,
    not at import.
  - The engine applies `knobs_for_rows` per batch size in the per-rank decode
    path.

**How call sites relate to plan sites.**
A plan file's sites (`PlanSite`) and a kernel record's call sites (`SiteRecord`) describe the model's operations:
- For the dense kind, the two are nearly the same thing. A plan site's id is the call site's module path plus `.weight` (such as `model.layers.0.attn.wq_a.weight` for the call site at `model.layers.0.attn.wq_a`). Of the 12 dense plan sites in `golden_plan.json`, 8 match an `fp8_linear` call-site path. The other 4 (`wo_a` and `ffn.gate` across two layers) have no `fp8_linear` call of their own: `wo_a` is invoked as a grouped linear (`fp8_grouped_linear`) rather than `fp8_linear`, and `ffn.gate` is the MoE router gating weight invoked via standard PyTorch linear rather than a custom op.
- In the tiny graph, each `fp8_linear` path is called once, but operations without dedicated weights repeat at the same module path. For example, at `model.layers.0`, `hc_sinkhorn` is called twice, and inside `model.layers.0.attn`, `rotary` is called 3 times.
- Because operations repeat at the same module path, `(op, site)` is not unique. The graph node identifier `node` (such as `fp8_linear_7` or `rotary_1`) makes each call site uniquely identifiable within an exported graph. Node names are unique within one export only and change when the model is exported again, so a plan keyed by node name is tied to that specific export. A reader checks that the plan belongs to the artifact via `artifact_md5` on `PlanFile`.
- When both `strategy` and `body` are present, they govern different decisions in the plan. `strategy` selects the macroscopic architectural policy for an operator family (for example, whether `moe_experts` runs `fused` as one C++ call per layer or `per-expert` where each expert decodes individually). `body` selects the exact physical kernel implementation body to execute at a single call site (for example, `gpu-fp8-gemv` or `reference` for an `fp8_linear` call). The plan names the chosen body in one place per site on `PlanSite.body`. For call sites where no strategy was chosen, `strategy` is left unset so that a reader does not take it for a decision.
- The plan file's `sites` list carries an entry for every call site of custom operations in the graph, keyed by graph node name, with each site's chosen kernel body. When `vxpu plan emit` reads an artifact's exported graph, it plans every call site read from the graph directly using the kernel catalog and table, matching graph call sites one for one by node name. Unmatched sites on either side are refused by name. Ops recognized by the reader that have bodies registered in the catalog receive a chosen body matching the target device and conditions. For custom ops where the planner does not choose a body (no candidates registered in the catalog), the planner emits a plan site with body unset, indicating the op executes its default runtime implementation without substitution. For a model with none of our custom operations, `vxpu plan emit` produces a pass-through plan where no call sites have substitutions (all bodies unset); every call site executes the engine's default runtime implementation (plain PyTorch).
- Each condition currently exists in two places: the `applies` lambda in Python (which checks runtime environment flags) and the `condition` data in the catalog. Until the lowering executes plan choices and decides nothing, both copies exist so that the lowering continues to make its own choices and the golden test proves agreement with the planner.
- Some conditions are not visible from the graph (whether an n-gram table is file-backed, and whether a layer has mailboxes or hot experts). Where candidate bodies depend on facts not yet available to the planner, the catalog records `require_external_fact` and the planner never chooses such a body on its own, only when a table names it.
- Note on test fixtures: `golden_plan.json` (2 layers) comes from the hand-crafted illustrative test fixture in `pkg/kernelplan/testdata/manifest.json`, while `golden_call_sites_plan.json` (4 layers, 67 call sites) is the golden plan for `tiny_deepseek_v41`.

### Compiled package planning and cache keys

The planner names and tracks compiled packages centrally before engines load them. For an artifact, a plan, and a machine kind, the planner computes which packages an engine needs, determines the content key for each package, and queries the store to report which packages already exist, which are missing, and which are known to fail (`kernelplan.CheckPackages`). When a compile task reports a failure, the package store records it under the model's failures repository (`vxpu-failures/<model>`). When the planner checks packages for the same plan, machine kind, and software version, packages recorded as failed appear under `failed` with their recorded diagnostic reason, and the planner omits them from `missing` so it does not ask for them again. A different software version or a different machine kind continues to ask for the package. A failure record can be cleared by name for a deliberate retry (`vxpu plan packages --clear NAME`), and a later successful build of the package replaces the failure record.

**What determines a package.**
The planner names a package from its own inputs:
1. The artifact: the checksum over `manifest.json` and `binding.json` bytes (`artifact_md5`).
2. Which segment: the segment identifier within the model (such as `submod_0`).
3. The chosen kernel implementation bodies and compiled-in tuning knobs from the plan. The planner reads the model's segments and call sites directly from the artifact's exported graph (`decode.pt2`). Host-op segments require no package compilation. For each compiled segment, its package name is determined by the kernel implementation bodies chosen for the call sites located in that specific segment, taken in graph execution order (joined by the graph node name). A call site whose plan site specifies an empty body is allowed and is named with an empty body string at that call site position. Changing a chosen body renames only the package of the segment containing that call site; all other segment packages remain unchanged. Each knob's definition in `plan.proto` states whether the planner compiles it into a package (`compiled_in = true`) or whether only code outside every compiled package uses the knob (`compiled_in = false`). Knobs used only outside compiled packages leave package names unchanged. The planner reads `compiled_in` from the knob definition rather than keeping a separate list in code, and refuses any knob that lacks the declaration.
4. The machine kind: identified by hardware facts from the machine database or executor probe.
5. The executor software version: the git tree commit stamped into the executor image at build time (via the `TREE_COMMIT` build argument). A new executor version renames every package, so each release rebuilds once. The agent reports this version in `DescribeMachine` (`Probe.software_version`), and logs at startup when an image was built without one. When the router emits a plan for an executor, it passes the agent's reported software version alongside the machine kind; when the agent reports none, the router still loads plans without packaged segments and refuses plans with packaged segments.

**What a machine kind is for this purpose.**
A machine kind identifies the compilation target using only facts present in the machine database or executor probe: the GPU model name for accelerators, and the host processor model and SIMD feature flags for CPU hosts. Probes do not yet report GPU compute capability or CUDA version, so the planner does not guess them.

The machine kind reads measured and cataloged facts. It does not assert unprobed hardware properties in code or assume cards share architectures when their names differ.

**How planner package keys relate to engine cache keys.**
In `kernelplan.PlanArtifact`, the planner computes each packaged segment's key in one place in Go and writes it to `Segment.package_key` inside the plan. Because `kernelplan.PlanArtifact` fills `Segment.package_key` through `RequiredPackages`, the plan and `RequiredPackages` agree by construction. A package key depends on the target machine kind and executor software version, so a plan targets one machine kind and one software version. `Segment.package_key` is part of the plan's identity in `PlanHash`. When an executor receives a `PlanFile`, it opens `<VXPU_AOTI_CACHE_DIR>/<Segment.package_key>.pt2` directly for each packaged segment. It never builds packages on the serving path and fails the load if any required package is missing.

**Staging packages on the agent.**
When the router creates an executor pod with a configured model store, the router passes `--store` to `vxpu-agent`. The agent starts the `executor` process with `VXPU_AOTI_CACHE_DIR` pointing at `<work-root>/packages` so the agent and executor share one package cache directory, and passes `--modelstore` so the executor fetches tokenizer and generation config files from `modelstore` at the manifest's recorded revision (falling back to the default Hub on 404 for un-imported artifacts). When unset, the agent also sets `TORCHINDUCTOR_CACHE_DIR` to `<work-root>/packages/inductor`, `TORCHINDUCTOR_FX_GRAPH_CACHE` to `1`, `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` to `<work-root>/packages/torchtpu`, and `XLA_PERSISTENT_CACHE_PATH` to `<work-root>/packages/xla` before spawning the worker. Exporting these paths before Python starts ensures Inductor, TorchTPU, and OpenXLA see their persistent compilation caches before importing `torch`. Before the router's reconcile loop calls `LoadModel`, it calls `Agent.StagePackages` with the model name and the unique `Segment.package_key` values from the plan. Callers building packages with `vxpu plan packages --build` must pass the manifest's source repository (`source.repo`), which matches the model name the reconcile loop sends on loads by name and by artifact. If the build and load names differ, the agent looks in a different repository and refuses the load as a missing package. `StagePackages` skips keys already present as `<key>.pt2`, fetches missing keys from `/vxpu-packages/<model>/resolve/<key>/<key>.pt2` through the agent's store client, and writes each file atomically via `fileutil.WriteAtomic` so concurrent agents sharing a cache directory do not corrupt each other. `StagePackages` never builds packages and never retries store requests. When any key is missing from both the local cache and the store, `StagePackages` returns `FailedPrecondition` naming every missing key and the store asked. When the store cannot be reached, `StagePackages` returns `Unavailable`, which the reconcile loop retries with exponential backoff.

**Building missing packages on demand.**
When `StagePackages` reports missing packages and modelstore is configured, the reconciler checks modelstore directly for missing keys and builds them automatically instead of refusing the load. In cluster mode, the reconciler stores the `CompileRequest` in modelstore and runs a dedicated Kubernetes `Job` using the executor image on matching target hardware. Isolating compilation in a `Job` keeps compiler toolchains and scratch work off serving executor pods. The reconciler derives a deterministic `Job` name from the build identity so concurrent loads and multiple router replicas share one build through Kubernetes without in-memory flight tracking. In local-agent mode without Kubernetes, the reconciler runs package compilation asynchronously through the local agent's compiler service so concurrent loads share one build without blocking the reconcile loop.

**Eager fallback and automatic hot-upgrade.**
By default, when missing packages are building in the background, the reconciler derives an uncompiled eager fallback plan (running every segment in plain PyTorch with no package files) and loads it onto the executor immediately. Requests start serving right away instead of blocking for minutes while AOTInductor compiles. The router surfaces fallback status and the optimal plan's target hash in `LoadModelResponse`, `NewSessionResponse`, and the management UI (`FleetInstance`). While serving on eager fallback, the reconciler keeps polling the background build. When the build uploads the compiled packages to modelstore, the reconciler stages them onto the agent, drains any in-flight turns on the executor, and reloads the executor with the optimal compiled plan. Sessions arriving during the reload wait until the compiled plan is ready, and latency metrics reset so eager measurements do not mix with compiled measurements. If a background build fails while serving eager fallback, the reconciler records the error and stops polling so live fallback traffic continues without looping.

Clients that decline eager fallback set `allow_fallback = false` on `LoadModelRequest` or `NewSessionRequest` (or pass `--require-compiled` to `vxpu ask`). On `LoadModel`, declining fallback skips the eager load and waits until the compiled plan is active (or transitions to `refused` if the build fails). On `NewSession`, declining fallback while packages compile or eager fallback is serving returns a retryable `FailedPrecondition` status until the compiled plan is active, or returns the compile error if the background build fails.

### Segment boundaries and graph partitioning

The planner defines which operations cut a segment in Go in `vxpu/pkg/kernelplan` (`HostOps`). The planner owns segment boundaries because dividing a model into executable segments is a structural planning decision, rather than an executor implementation detail. PyTorch is an execution backend that the system may replace. The planner reads the model's exported graph, determines the segment partitions and call sites, and instructs the executor which packages to compile and run. During the transition until the Python graph split is removed (#748, move 4), Python keeps `HOST_OPS` in `segments.py`, verified by tests to stay identical with Go's `HostOps`.

### Planning goals

A caller states a goal (`PlanGoal`) on a plan request (`vxpu plan emit --goal`, `LoadModelRequest.goal`, or `RegisterModelRequest.goal`). The single planning function (`kernelplan.PlanArtifact`), used by both the `vxpu` command and the router, decides how to meet that goal for the target machine. The goal states what the caller wants, never which runtime or kernel body to pick. The emitted `PlanFile` records the goal (`PlanFile.goal`), and the tree page displays it. Registering a model with a non-default goal on `RegisterModel` is refused as not supported yet until the router plans loads by name; pass the goal on `LoadModel` instead.

- **`pass-through` (`PLAN_GOAL_PASS_THROUGH`, default):** The caller asks the planner to run the model faithfully with minimal changes. When a model has no custom vxpu operations with non-reference kernels for the target device (such as static-KV tiny Llama, or a dense paged-KV model on CPU), every segment runs as plain PyTorch (`SEGMENT_RUN_PLAIN_TORCH`) and requires no compiled packages. When the catalog provides non-reference kernels for the target device (such as tiny DeepSeek on CPU or GPU, or a paged-KV model with Triton kernels on GPU), the default goal gives the planner's standard plan: every non-host segment runs from an ahead-of-time compiled package (`SEGMENT_RUN_CAPTURED` on a GPU machine, `SEGMENT_RUN_PACKAGE` on a CPU machine) with the catalog or table's chosen bodies.
- **`speed` (`PLAN_GOAL_SPEED`):** The caller asks the planner to make the model run as fast as possible on the target machine. Every non-host segment of any model runs from an ahead-of-time compiled package, captured into a CUDA graph (`SEGMENT_RUN_CAPTURED`) when the target machine has a GPU and called directly (`SEGMENT_RUN_PACKAGE`) on a CPU machine. Host segments always run as plain PyTorch. For a model the planner has kernels for, `speed` makes the same segment runtime choices as the default goal today and records `PLAN_GOAL_SPEED` on the plan; measurement-driven selection builds on this goal later.

### How each segment runs

The plan specifies how each segment runs on the target machine through `SegmentRun` (`Segment.run`):
- **`plain torch` (`SEGMENT_RUN_PLAIN_TORCH`):** The segment executes directly in PyTorch without ahead-of-time compilation. The executor invokes the segment callable directly as plain torch. The planner sets this for eager host-op segments and for every segment of a model whose custom operations have no non-reference catalog kernels for the target device under the `pass-through` goal (such as static-KV tiny Llama, or a dense paged-KV model on CPU).
- **`jit` (`SEGMENT_RUN_JIT`):** The segment compiles just-in-time at load using `torch.compile`. The engine on main defaults to this runtime when no plan is provided or when JIT compilation is opted into. Plan emit does not choose this value today.
- **`package` (`SEGMENT_RUN_PACKAGE`):** The segment executes from an ahead-of-time compiled package called directly without CUDA graph capture. Dense segments run with this value when the plan targets a CPU machine under `speed`, or under the default goal when the catalog provides non-reference CPU kernels for the model's custom operations.
- **`captured` (`SEGMENT_RUN_CAPTURED`):** The segment executes from an ahead-of-time compiled package captured into a per-segment CUDA graph. Dense segments run with this value when the plan targets a GPU machine (such as NVIDIA L4) under `speed`, or under the default goal when the catalog provides non-reference GPU kernels for the model's custom operations.

The planner decides each segment's run mode for the machine and goal the plan targets; the executor builds each segment's callable from that value and nothing else. Each segment with run mode `SEGMENT_RUN_PACKAGE` or `SEGMENT_RUN_CAPTURED` carries its compiled package key in `Segment.package_key`. Segments that do not run from a package leave `Segment.package_key` empty. Both the planner and the executor refuse any plan that sets a package key on a non-packaged segment. `ExecutorServicer.LoadModel` requires `plan_file` and refuses requests without it with `InvalidArgument`. The executor validates every segment synchronously before starting the load. The executor runs `SEGMENT_RUN_PLAIN_TORCH` eagerly and opens pre-staged packages from `VXPU_AOTI_CACHE_DIR` as `aoti.Segment` for `SEGMENT_RUN_PACKAGE` or `aoti.GraphedSegment` on CUDA for `SEGMENT_RUN_CAPTURED`. It refuses `SEGMENT_RUN_JIT`, `SEGMENT_RUN_UNSPECIFIED`, and non-CUDA `SEGMENT_RUN_CAPTURED` with `InvalidArgument`. If any required package file is absent, the executor refuses the load with `FailedPrecondition` and lists every missing segment and key. The engine does not compile dense segments itself.

From this one fact follow:
1. **Required packages:** `RequiredPackages` includes exactly the segments whose plan value says package (either `SEGMENT_RUN_PACKAGE` or `SEGMENT_RUN_CAPTURED`). Plain PyTorch and JIT compilation require no compiled packages. A segment with an unspecified run mode is refused. Host segments cannot run from a package; a host segment marked as a package is refused. `RequiredPackages` refuses any plan that names a package key on a non-packaged segment or names a key that disagrees with the target machine kind.
2. **CUDA graph capture:** `HasCapture` reports whether any segment runs captured into a CUDA graph (`SEGMENT_RUN_CAPTURED`).
3. **Pass-through plans:** A plan is pass-through when every segment runs as plain torch and no call site names a body (`kernelplan.IsPassThrough`). The tree page shows each segment's run mode and package key as badges, uses the pass-through definition to display its note ("Pass-through plan: Every call site runs the engine's own implementation"), and omits the unmatched plan sites section when pass-through. A plan without segments is not interpreted.

### Segment values: reads and writes

Each segment in the plan declares the values it reads and writes by the names the exported graph gives them. An executor uses these lists to lay out value slots and execute segments in order without analysing the graph.

Values are distinguished by lifecycle:
- **Step inputs** (such as `input_ids` and `cache_position`) are supplied anew for each decode step and do not outlive the step.
- **Resident values** (model weights, KV caches, scratch buffers, and constants) persist across decode steps. Every resident value, whether read or written, names the persistent slot in `resident` and the segment-local tensor in `name`. A later segment reading the output of a buffer mutation carries the same `resident` slot and observes the new state; a later segment reading the pre-step placeholder observes the start-of-step state. At the end of the step, the executor commits the mutated output into `resident`.
- **Intermediate values** pass between segments within a single step. Produced by an earlier segment and consumed by a later segment, they do not outlive the step.
- **Step outputs** (such as logits) are produced by the final segment and returned to the caller.

Every value a segment reads is a step input, a resident value, or an intermediate value written by an earlier segment. The final segment writes the step's outputs. Both `vxpu plan segments` and `vxpu plan emit` extract these reads and writes from the exported graph into the plan proto, and the tree page and its JSON representation display each segment's reads and writes.

The Python executor (`segment_runner.py`) builds a pre-allocated tensor slot table from `Segment.reads` and `Segment.writes`, then runs each step by calling `run_segment` on each entry in the selected `Program.segments` list in order. At load time, the executor populates resident slots once. At each step, the executor writes step inputs into their slots, runs every segment, commits any updated resident tensors, and clears transient slots when the step finishes. When run-record collection is active during the decode loop, `run_segment` measures each segment's elapsed time (wall time on CPU, CUDA events on GPU) and records which implementation body ran at each local host call site under the planner's segment and call-site names, leaving compiled call sites and remote host operations unmeasured. When run-record collection is off, `run_segment` skips timing and recording behind a single branch check.

### Model structure tree visualization

The management interface draws a model's structure offline as a tree (`vxpu plan tree --artifact DIR [--plan FILE] [--record FILE]`). The generated self-contained HTML page displays what the Go planner read from the exported graph in the artifact: the model at the root, its segments in execution order beneath it, and each segment's custom operator call sites showing their op and site identifier (graph node name). Host-op segments are visibly differentiated from runs of ordinary compiled nodes, and segments can be collapsed to keep large models navigable.

When provided with an execution plan (`--plan FILE`), the page draws the plan on the tree (`EXPLAIN`). Each call site displays the implementation body chosen by the planner. Any call site not covered by the plan is explicitly identified rather than left silently blank. Plan sites that match no call site in the graph appear in a collapsible unmatched plan sites section with a count in the header, rather than being silently dropped. The plan's configuration knobs are displayed once for the plan, noting whether each is compiled into packages or executes outside compiled packages.

When provided with a run record (`--record FILE`), the page displays execution actuals beside the planned choices (`EXPLAIN ANALYZE`). Each call site displays its measured time with its unit (`µs`), each segment displays its total measured time, and a slowest call sites section highlights the top time consumers with relative percentages. An interactive sort control allows reordering call sites within segments by measured time. Unmatched measurements appear with their count rather than being dropped. Overall execution figures match the recorded run statistics. Every number on the page states its unit and that it was measured.

The command validates that the plan's artifact checksum matches the artifact directory's manifest and binding checksum, refusing mismatched plans before rendering. The same joined tree and plan data is available as JSON (`--json`), reusing the existing plan documents via protojson.

### Router management UI

The router serves a read-only, unauthenticated management UI on a dedicated HTTP port (`--mgmt-port`, default `8081`, disabled when set to `0`), separate from client inference gRPC (`--port`) and admin gRPC (`--admin-port`). The router pod declares container port `8081` for in-cluster access (such as `kubectl port-forward`), while the client inference Kubernetes Service excludes it so client traffic never reaches management pages.

Each management URL renders a single protobuf message. Requests receive self-contained HTML by default and protobuf JSON (`protojson`) when the request carries `Accept: application/json`. Templates format message fields directly without deriving aggregate statuses. All management endpoints accept only `GET` and `HEAD` requests and reject mutating methods with `405 Method Not Allowed`.

- **Models, Active Executors & Tensor Workers home (`GET /`, `RouterStatus`):** Organizes the landing page around **Models** (each known model's weight totals, active decode bytes, active executor count, per-hardware `active_hardware` breakdown across GPU, TPU, and CPU profiles, best measured throughput when available, and link to `/models/{slug}`), **Active Executors** (every physical model instance tracked by the reconciler and external executors, showing its reconciler phase, matched catalog machine, accelerator device badge, live or benchmarked decode throughput and latency, runtime endpoint, observed and desired generations, `plan_hash`, last error, next retry timestamp, and links to its model, plan, and estimates), and **Tensor Workers** (each active `TensorWorker` pod known to the router, showing its pod and endpoint identity, default device, active session count, resident shared weights, per-tier tensor memory occupancy across device, host RAM, local disk, shared blobs, and dropped lineage, and any live query error). Operational status lives strictly on each physical executor instance and is never aggregated across different physical plans.
- **Model detail (`GET /models/{slug}`, `ModelDetail`):** Uses a deterministic, URL-safe, static-site-safe slug (lowercase ASCII alphanumeric and hyphens, never starting with `.` or `_`). Displays the model's weight inventory, all active hardware profiles (`active_hardware` as `ModelHardwareSummary` entries rather than a single machine), predicted performance across catalog GPU, TPU, and pure-CPU machines (inline SVG chart and table with throughput, latency, memory fit, and hourly/per-million-token pricing), measured benchmarks from `vxpu-bench` and live executor traffic overlaid directly onto each matching hardware row and bar (with `% of predicted`, `% of HBM floor`, and greedy token identity), and the filtered table of active executors serving that model. When a single model runs concurrently across heterogeneous accelerators (such as an L4 GPU, an H100 GPU, and a Cloud TPU v6e), every active catalog machine is marked `is_current` and receives its own live overlay bars. When multiple live executors share one catalog machine, the chart disambiguates each executor by its short instance key. The chart and primary table hide infeasible machines and larger siblings that a cheaper or smaller machine in the same `vxpu/pkg/machines.Family` dominates. Every feasible instance family remains represented, and active or measured feasible machines stay visible. Users can expand a native HTML `<details>` section to inspect hidden machines and their infeasibility or dominance reasons without JavaScript, while `model.json` continues to export the full catalog list. Every horizontal bar in the estimated-performance SVG chart and every machine row in the hardware table links directly to that machine's execution plan at `/models/{slug}/plans/{machine}` (or `plans/{machine}/index.html` in static snapshots).
- **Per-hardware execution plan (`GET /models/{slug}/plans/{machine}`, `ModelHardwarePlan`):** Computes or retrieves the model's hardware-specific execution plan for any machine profile in `vxpu/pkg/machines/catalog` by combining the model's artifact manifest, binding, and exported decode graph with the planner's placement model and kernel plan selector for that machine's target hardware (`cuda` on GPU profiles vs `cpu` on pure-CPU profiles). Each page states whether the plan is modeled from the catalog or backed by an active executor or measured benchmark snapshot on that machine, includes a one-click machine switcher across all catalog profiles, displays placement and step-time breakdowns (or the infeasibility and memory-budget explanation when the model does not fit), and renders a nested, profiler-style `EXPLAIN` execution plan tree (`ExplainTree`). The tree organizes each decode step into segments, model-level stages (such as embeddings, per-layer embeddings, and final norm / LM head), transformer layers, sub-blocks (self-attention, norm / residual, MLP / MoE, and per-layer embeddings), and individual ops or kernel call sites. When a compiled segment carries no lowered custom call sites (such as Gemma 4), the router derives the layer-by-layer structure from the artifact manifest and binding weights so operators still get a readable decode breakdown. Contiguous identical layers collapse by default without requiring client-side JavaScript—showing per-layer time, group total time, template sub-block drill-down, and individual layer rows—while distinct layer variants (such as sliding-window vs full-attention or KV-shared layers) stay separate. Every node carries predicted decode latency, step-time share with an inline horizontal breakdown bar, active bytes read, chosen kernel body and device, and dominant bottleneck class derived from the planner's hardware cost model so leaf and layer predictions roll up consistently to the machine's predicted step time. To support `EXPLAIN ANALYZE`, the Python executor captures raw GPU kernel traces on the live compiled and CUDA-graph-captured decode path during an explicit post-warmup trace window without modifying the graph or adding overhead to timed requests. The Go router caches those raw traces, attributes kernel durations back onto the plan tree (surfacing unattributed kernel and launch overhead remainders so actuals sum to measured step latency), and renders predicted and actual timings side-by-side at every tree level.
- **Instance execution plan (`GET /instances/{key}/plan`, `ModelTree`):** Clicking an instance's plan opens its `EXPLAIN` model tree rendered by the shared HTML tree renderer (`vxpu/pkg/kernelplan.RenderTreeHTML`), showing the same segment partitions, call sites, chosen bodies, and knobs as `vxpu plan tree`, with navigation links back to the home page, model detail page, and hardware estimates.
- **Instance hardware estimates (`GET /instances/{key}/estimates`, `InstanceEstimates`):** Preserves direct per-instance catalog hardware comparisons across every GPU and pure-CPU machine in `vxpu/pkg/machines/catalog`, computed by `vxpu/pkg/planner.EstimateCatalog`, and links directly to the parent model detail page and plan page. The HTML view applies the same default infeasibility and intra-family dominance filtering with a collapsible hidden-instances section, while `estimates.json` retains the complete catalog list.

Management handlers read model and executor fleet state strictly from in-memory router and reconciler snapshots without holding locks across network RPCs or Kubernetes API calls, and omit secrets, tokens, prompt text, and environment variables. To populate `RouterStatus.workers` and `RouterStatus.sessions` on `GET /` and static site exports, the router queries active `TensorWorker` endpoints concurrently via `GetWorkerStatus` and queries tracked serving and interactive sessions via `GetSessionStats` with bounded timeouts and without holding `Server.mu`. Model listing, model detail, and instance plan handlers read only in-memory `fleetStatus`, while per-hardware execution plan pages query only the matching serving instance's tracked sessions once to attach `ExplainTree.function_stats` alongside any `DecodeKernelProfile` actuals. Per-worker failures record `WorkerPodInfo.last_error`. Per-session probe failures set `SessionFunctionStats.stats_unavailable`, and `ExplainTree` omits unavailable stats so slow or unreachable backends degrade gracefully.

The router also exports the management UI as a self-contained read-only static site (`index.html`, `models/{slug}/index.html`, `models/{slug}/model.json`, `models/{slug}/plans/{machine}/index.html`, `models/{slug}/plans/{machine}/plan.json`, and `instances/{dir}/...`) so operators can inspect models, active executors, per-hardware execution plans, `EXPLAIN` and `EXPLAIN ANALYZE` plans, hardware estimates, and measured-vs-predicted benchmark comparisons offline without running a live cluster. The static exporter reuses the live HTML templates and protobuf JSON payloads, marks live-only API controls as disabled behind a read-only snapshot banner, and resolves all links relatively so the site opens from disk or under any URL prefix. Benchmark runs in `vxpu-bench` keep the timed decode loop completely unprofiled, run a short post-warmup GPU kernel trace window on the exact same warm optimized engine, and capture this snapshot from the live router before teardown alongside the matched catalog machine and measured modes while omitting prompt text, generated text, and token IDs. `MergeStaticSiteDirs` (exposed via `vxpu-bench merge-site`) reads multiple captured snapshots and re-renders them into one combined static site with per-model detail pages and per-machine execution plans (preferring observed or measured plans and plans carrying live `EXPLAIN ANALYZE` actuals over modeled plans when merging snapshots of the same model across hardware).

For GitHub Pages, `vxpu-site` (`vxpu/pkg/site`) builds a zero-Node static project website around the merged dashboard without modifying the live management UI. It generates a landing page at `/` with a dynamic summary card extracted from the merged benchmark snapshots, renders `vxpu/docs/concepts/*.md` and top-level architecture docs into HTML pages under `/docs/`, publishes captured interactive Jupyter notebook recordings (`*.recording.json` emitted by `vxpu/dev/tasks/record-notebook-run` during GPU CI via `dev/ci/gpu/record-notebooks-l4`) under `/docs/notebooks/` with shared `player.css` and `player.js` assets, and writes the merged management UI under `/dashboard/` using `router.WriteStaticSite`. `vxpu/pkg/site` then injects one shared top-level navigation bar (**Home**, **Benchmarks**, **Docs**, **Notebooks**, and **GitHub**) with depth-adjusted relative links into every generated HTML page under `/dashboard/` so the entire site works under `/generation-ai/` or directly from disk. Live `vxpu-router` management handlers never embed or serve notebook walkthroughs. When invoked with no snapshot directories or notebook recordings, `vxpu-site` renders offline fallback pages so contributors can preview the landing page and documentation locally.

### Step plan graph visualization

The management interface draws a step plan offline as a graph (`vxpu plan graph --plan FILE [--graph FILE]`). The generated self-contained HTML page displays the decode step nodes and edges placed at the depth their waits give them in a layered grid layout, aligning streams horizontally and flowing downward in execution order. Nodes that can run concurrently sit side by side in the same row. Every wait dependency declared on a node appears as a directed edge. Edges that skip rows and edges between streams route through dedicated gutters outside and between stream columns so that no edge segment passes behind a node. Go computes the layout and edge routing into `StepPlanGraph`, providing bounding boxes for nodes sized to fit their contents without clipping, waypoints and SVG path strings for edges, canvas dimensions, and an edge crossing count. The layout guarantees that no edge passes behind a node and distinct lanes do not share a gutter track; edges entering or exiting the same node share stem endpoints. The edge crossing count tallies perpendicular crossings between different routed edges, without counting collinear overlap along shared stems. Hovering or selecting a node highlights its incoming and outgoing dependency edges; when script is disabled, every routed edge remains fully drawn and visible on the page. When provided with an optional step graph description (`--graph FILE`), the page displays each node's layer kind, execution mode, and answering handler, and marks wait dependencies connecting to peer GPU or remote handlers as card crossings. Without an attached graph description, the step plan records stream assignments and wait dependencies, but does not identify exchange handlers or cross-card answers, and card crossings are reported as not known rather than zero.

When provided with a step plan carrying run measurements (`EXPLAIN ANALYZE`), each node displays its measured execution time with its unit (`ms`) and states that it was measured; without measurements (`EXPLAIN`), no node displays zero. Wait dependencies that reference nodes not present in the step plan appear in an unmatched waits section with their count in the header, rather than being dropped. The page opens without network access and references no external resources. The identical graph structure, layers, streams, edges, card crossings, and measurements are available as JSON (`--json`), rendered from the `StepPlanGraph` protobuf message via protojson.

### Terminal recordings and walkthrough player

Documentation walkthroughs embed real CLI sessions captured directly from Go tests instead of hand-edited command transcripts or third-party video hosts. `vxpu/proto/termrec.proto` defines `TerminalRecording` (title, command line, virtual dimensions, exit code, total duration, and timestamped `TerminalEvent` chunks tagged with `stdout` or `stderr`). The recorder serializes recordings as plain-text `protojson` files (`vxpu/docs/recordings/*.recording.json`) with no binary assets.

`vxpu/pkg/termrec` provides two layers:

- **Recorder (`Recorder`, `RecordCommand`):** Wraps `exec.Cmd` or `io.Writer` streams, clamps event offsets to monotonic non-decreasing milliseconds, coalesces same-millisecond writes on the same stream, and applies literal substring redactions (such as temporary directories and ephemeral loopback ports) across both single writes and adjacent same-stream chunk boundaries.
- **Embedded player (`RenderPlayer`, `PlayerCSS`, `PlayerJS`, `RenderStandalonePage`, `RenderWalkthroughPage`):** Renders a self-contained HTML widget with zero external dependencies. The widget includes Play/Pause/Restart controls, an interactive timeline scrub bar, a `1x` / `2x` / `Instant` speed toggle, and a Copy Command button. Both the Go static pre-renderer and the vanilla-JS runtime parse ANSI SGR color and style sequences into allowlisted CSS classes without using `innerHTML`, and embed a `<noscript>` fallback so every recording stays readable when JavaScript is disabled.

`vxpu/cmd/vxpu/recordings_test.go` builds and runs the real `vxpu` CLI (`vxpu machines`, `vxpu explain`, and `vxpu ask` against an in-process gRPC router) to verify the committed recordings and regenerate them on demand with `-update-recordings`.

### Standalone package compilation

Compiling packages runs in a dedicated compiler process (`python -m vxpu.compile_server`) that `vxpu-agent` starts apart from serving engines. The compiler is not an engine. For bound and stacked weights, it allocates uninitialized device tensors from the exported graph's metadata instead of fetching checkpoint blobs. It keeps derived tensors, constants, state buffers, and aliases intact, allocates no serving state, and takes no inference requests.

**What the service receives.**
The compiler service receives a `CompileRequest` naming an artifact reference in the package store, a required `PlanFile` message, a target machine kind, a software version, a device, and the packages the planner names. Each named package provides its segment name and the key the planner gave it. The planner tells the compiler what to build. The compiler does not work out which packages are missing or compute keys of its own.

**What the service does and reports.**
The compiler builds the named packages, uploads each built `<key>.pt2` directly to the package store, and returns a `PackageReport` message. It refuses any package it lacks enough information to build, such as an unknown segment, a host op, or a missing key. When a package fails to compile, the compiler reports the failure in `PackageReport.failed` as a structured `CompileFailure` naming the package, machine kind, software version, and compiler diagnostic reason. It does not rewrite anything to get past the failure, and it still builds the other requested packages. The driving Go command (`vxpu plan packages`) checks the store, prints failures to stderr, and exits non-zero when a required package could not be built. When asked to build (`--build --agent HOST:PORT`), `vxpu plan packages` compiles missing packages through the compile service on the named agent. The client records returned failures in the store, clears failures for built packages, and re-checks the store to report them present. Subsequent planning requests read recorded failures from the store and stop asking to compile them again on that machine kind. An engine pointed at a directory containing the pre-compiled packages loads all of them and builds none.

When compiling packages, the system records the observed outcomes of building operator bodies on machine kinds:
- **Where the record lives:** Body compile outcomes are facts about an operator's body on a machine kind ("the outcome of building body B of op O on machine kind M with software version V") and hold across all models and packages. The record lives in the package store under the shared repository `vxpu-body-outcomes`, independent of any specific model.
- **Identity and compiler version:** The record's identity is `(op, body, machine_kind, software_version)`. The executor software version identifies the compiler toolchain release (such as PyTorch and C++ compiler revisions). When the software version changes, records under the previous version do not apply to the new release, giving compiler bugfixes a clean opportunity to build the body without manual intervention.
- **Outcomes replace previous observations:** The record holds the last observed outcome: compiled successfully, or failed with the compiler's diagnostic message. A build that fails writes the failure with the compiler's message; a later build that succeeds writes success under the same identity, which replaces it. Nobody edits the record by hand. A wrong record gets corrected by observing again (building that body again and replacing the outcome).
- **Isolating failing bodies:** When a package builds, the coordinator records each distinct body in that segment as compiling for the target machine kind and software version. When a package fails to compile, the coordinator asks the compiler to build each distinct unrecorded body in that segment on its own once, skipping bodies already recorded for that machine kind and software version so repeated failures cost no extra builds. If every body in a failing package compiles on its own, the coordinator records each body as compiling and blames none of them, keeping the failure on the package record instead.
- **Viewing:** `vxpu plan packages` displays observed body compilation outcomes for a machine kind under `body_outcomes`. An engine pointed at a directory containing the pre-compiled packages loads all of them and builds none.
- **Planning around outcomes:** When `vxpu plan emit` or the router runs `kernelplan.PlanArtifact` with a package store and a known software version for the target machine, the planner reads the recorded body compile outcomes for that machine kind once and filters by the plan's software version. The planner treats "recorded as compiling" and "not known" alike. For each call site whose preferred body is recorded as not compiling, the planner selects the next applicable body offered by the kernel catalog and records the reason on `PlanSite.body_reason` and `CallSite.body_reason`, which appears as a reason badge on the tree page. If no alternative body compiles, the planner refuses, naming the call site, the body, and the failure reason. If reading outcomes from the store fails transiently, the router treats the error as unavailable rather than a permanent refusal. When no body is recorded as not compiling, the emitted plan is byte-identical to the baseline plan.

The compiler process serves package compilation over gRPC (`service Compiler` in `proto/vxpu.proto`). The Go client (`pkg/kernelplan.CompilerClient`) connects to this service to build packages: it asks the agent for a serving compile process (`compiler`), finds the endpoint in the agent's process table, verifies readiness over the connection using the standard gRPC health service bounded by the caller's context, sends `Compile` RPCs, deduplicates concurrent requests for the same compilation inputs with shared verdicts, and stops the process when work completes or when the caller fails or is cancelled. The caller and the compile service share only the store and the agent. `CompileRequest` names the artifact by its reference in the store (`repository:tag`) and carries the plan as a message, sending no paths on the caller's disk. When the agent starts the compiler process, it stages the artifact's layer blobs via `StageBlobs`, links them into the process's artifact directory, and passes `--artifact`, `--artifact-ref`, and `--software-version` to the server. If the agent has no software version stamped, it refuses to start the compiler process. A staging failure fails the request and names the artifact, and the server refuses any request whose artifact reference does not match the staged artifact or whose software version differs from the executor's reported version, naming both. If a process exits before serving, the client reports the agent's recorded exit status and output tail immediately rather than timing out. The server serializes compilation builds with a lock so concurrent requests do not race on process-global compiler settings and kernel knobs. The reply carries `PackageReport` with present packages and structured compile failures rather than RPC errors. A single connection serves multiple compilation requests. The compiler authenticates coordinator connections with SPIFFE mutual TLS when started with `--tls-dir` (see §3).

### Drafter artifacts and stated facts

An exported model that includes a drafter carries four programs and states as facts what it supports:
- **`prefill.pt2`**: traces prompt prefill. When a drafter is present, prefill also seeds the drafter's window rings with the initial hidden states.
- **`decode.pt2`**: traces a single-token decode step. The artifact keeps this one-row program beside the verify program so that an engine loading the new artifact with today's plan continues to generate normally.
- **`verify.pt2`**: traces the verify decode step across token rows. It verifies several token rows in one pass (up to `step_tokens`) and updates the drafter's rings with the step's hidden states.
- **`draft.pt2`**: traces the drafter program. Given the row's next token and position, it reads the drafter's window rings and proposes the next block of tokens without mutating cache state.

The artifact records what it can do as facts in `binding.json`:
- `step_tokens`: the number of token rows a verify decode step takes in one pass, such as `block + 1`.
- `draft.block`: the number of tokens the drafter proposes in one pass.
- `min_prefill_len`: the minimum prompt length that `prefill.pt2` accepts. The exporter sets this fact to 4 when exporting a drafter and to 2 otherwise. Starting prefill at 4 tokens guarantees at least two complete ratio-2 KV compression groups (`seq // 2 >= 2`), which avoids single-group symbolic-shape specialization when tracing prefill with the drafter.

When a prompt or a follow-up turn has fewer than `min_prefill_len` new tokens, the engine runs the one-token decode program (`decode.pt2`) once per token in sequence instead of calling `prefill.pt2`. Stepping the one-token decode program produces the same cache state and logits as prefill, so today's engine serves inputs of any length on a drafter artifact.

These entries are facts only. The artifact states what the exported programs support. The exporter chooses no default depth, and exporting requires `--draft` explicitly so default exports of checkpoints that have a drafter keep only `prefill.pt2` and `decode.pt2`. Exporting without `--draft` omits `draft.pt2` and `verify.pt2` as well as the `draft` and `step_tokens` keys in `binding.json`, keeping the same content and producing identical tokens.

### Planner-chosen and fixed-depth speculative execution

`PlanFile.speculation` instructs the executor whether and how to run speculative decoding during decode. When `speculation` is unset or unspecified, the executor runs single-token decode unchanged.

The Go planner (`vxpu/pkg/kernelplan`) owns all speculation policy and depth decisions:
- **Artifact bounds as facts:** the planner reads each artifact's verification span, embedded drafter block size, vocabulary size, and maximum cache length from `manifest.json` and `binding.json`. The planner rejects incompatible draft artifacts before emitting a plan so executors never load mismatched pairs.
- **Executor counts as facts:** after speculative decode, the executor writes raw per-position proposal and acceptance counts along with median draft and verify step latencies onto the run record. The executor never computes acceptance rates or selects a depth.
- **Planner depth selection:** the planner derives per-position survival probabilities from the recorded counts and combines them with measured or weight-estimated draft and verify step latencies to choose the depth that minimizes predicted milliseconds per token. It disables speculation when no depth beats undrafted decode, and uses a conservative artifact-bounded fallback when speculation is explicitly requested before measurements exist.
- **Serving path integration:** `PlanFile.programs` models every executable program uniformly so the planner, package compiler, router, and executor handle single-model decode, verify graphs, and separate draft models through one pipeline. `SpeculationPlan` records only the policy, depth, and program names, while `PlanFile.programs` carries each program's plan under the same goal and machine kind. Package keys include the program name for non-decode graphs so `verify.pt2` packages never collide with `decode.pt2` packages for the same artifact.

When the plan asks for fixed-depth speculation, the executor validates the requested depth against the artifact's exported bounds and refuses unsupported plans at load time. When `PlanFile.speculation.draft_program` is empty, the executor runs the target artifact's embedded `draft.pt2` program. When `PlanFile.speculation.draft_program` names a program in `PlanFile.programs`, the executor loads that program's artifact and applies its `Program` segments (including compiled packages and CUDA graph capture) as the drafter. At `LoadModel` time, the executor synchronously verifies that the draft and target models share the same vocabulary size and export the required programs. During decode, the executor keeps an independent per-session KV cache for the draft model and rolls its KV position back to the accepted prefix after each verification step. On each decode step, the executor drafts the planned number of tokens and verifies them in one multi-row `verify.pt2` pass. It accepts only the matching prefix plus one verified token and advances KV positions by the accepted count. The executor never chooses a speculation policy, draft model, or depth on its own, because policy selection belongs in the Go planner.

In the run record (`PlanExecutionStats`) and on `GenerateResponse.speculation` and `ChatResponse.speculation` (`SpeculationStats`), the executor reports only raw counts and median step latencies: total `decode_steps`, `drafted_by_position`, `accepted_by_position`, `median_draft_ms`, and `median_verify_ms`. Go validates those counts and derives the marginal and conditional acceptance rates by position, the geometric acceptance parameter, `accepted_drafts_a_step`, and `tokens_a_stream_a_step` for both the planner and serving clients (such as `vxpu ask` and `vxpu-bench`). Go also drives the drafted-vs-undrafted exactness check through the executor gRPC path (`LoadModel`, `NewSession`, and `Execute` with `record_run`), comparing emitted tokens and verifying that the raw counts agree with the generated sequence.

## 2. Models by name, and executors

Users import a model by name with `vxpu import REPO[@REVISION]` over
`$VXPU_SERVER` (or `--router`). Instead of blocking inside a single silent RPC,
the router tracks each long-running import as a first-class `Job` (`Engine.StartImportJob`,
`Engine.GetJob`, and `Engine.ListJobs`) decoupled from any single Kubernetes
resource so one operation can span modelstore weight transfer and compilation or
run without Kubernetes. The CLI polls `GetJob` for live transfer counts,
compilation progress, and pod warnings (such as `ImagePullBackOff`, `OOMKilled`,
or scheduling failures), and `--detach` returns the job ID immediately for
follow-up with `vxpu jobs` and `vxpu job [--watch] ID`. The router keeps compile
job identity, deduplication, and metadata on Kubernetes `batch/v1.Job` objects
so multiple router replicas share work and recover cleanly across restarts,
falling back to in-memory tracking only for non-Kubernetes mode and weights-only
imports. `Engine.RegisterModel` builds on the same Job machinery for existing
callers.

The router stores the compiled artifact in modelstore under a tag naming the
commit and the runtime image (`artifactTag(commit, runtimeImage)`), ensuring
the artifact matches the PyTorch and fork versions that the executors run.
Passing `--weights-only` imports the raw weights into modelstore through
`vxpu-router` and skips the compile Job. Users inspect imported, compiled, and
serving models with `vxpu models` (backed by `Engine.ListModels`), which merges
modelstore's repository catalog with the router's active executor state. `vxpu
register` remains as a deprecated alias for `vxpu import`, and `vxpu mirror`
remains as a deprecated alias for `vxpu import --weights-only`. Clients then
serve imported models by name with `vxpu ask --model REPO[@REVISION]`.

**Decoupled runtime and agent overlay images (#1165).** The executor image
definition in `vxpu/images/executor/Dockerfile` defines three multi-stage build
targets from one source of truth:
- `runtime` (`vxpu-runtime`): the heavy, slow-changing ML base image. It holds
  Python, `torch`, the CUDA toolkit, `torchao`, the `transformers` and
  `deepseek_v41` forks, `ninja`, C/C++ build tools, and runtime Python
  dependencies.
- `agent` (`vxpu-agent`): a lightweight `FROM scratch` overlay image. It holds
  the static `vxpu-agent` Go binary at `/bin/vxpu-agent`, the `vxpu` Python
  package (including `csrc/`) at `/python/vxpu/`, the `torch_vxpu` Python
  package (including `_C.cpp`) at `/python/torch_vxpu/`, and the per-op kernel
  catalog files at `/python/vxpu/kernel_catalog/`.
- `executor` (the default target): a single combined image built on top of
  `runtime` and `agent` with pre-warmed C++ extensions, keeping single-image
  dev and CI builds working unchanged.

Operators run split images by passing `--runtime-image` (or `VXPU_RUNTIME_IMAGE`)
and `--agent-image` (or `VXPU_AGENT_IMAGE`) to `vxpu-router`. When
`--agent-image` is unset, `vxpu-router` runs single-image pods using
`--runtime-image` (or `--image` / `VXPU_EXECUTOR_IMAGE`). When `--agent-image`
is set, `vxpu-router` runs executor pods, model compile Jobs, and package
compile Jobs with the `vxpu-runtime` image as the main container and mounts the
`vxpu-agent` overlay read-only at `/opt/vxpu-agent`. The router sets
`PYTHONPATH=/opt/vxpu-agent/python`, points `TORCH_EXTENSIONS_DIR` at the
writable `/tmp/vxpu/.torch_extensions` directory so JIT C++ extensions build
cleanly against the runtime image's PyTorch ABI, and invokes
`/opt/vxpu-agent/bin/vxpu-agent` on pods that run the agent entrypoint.
`--agent-mount-mode` (`VXPU_AGENT_MOUNT_MODE`) selects how Kubernetes attaches
the overlay:
- `image` (default): mounts the `vxpu-agent` image directly via a Kubernetes
  OCI Image Volume Mount (KEP-4639) with no init container.
- `init`: runs `vxpu-agent --copy-overlay=/opt/vxpu-agent` in an init container
  to copy `/bin` and `/python` into a pod `emptyDir` volume for clusters
  without OCI Image Volume Mount support.

Because `artifactTag` derives its image key solely from the `vxpu-runtime`
reference, updating `--agent-image` never changes `artifactTag` and never
invalidates compiled `.pt2` artifacts in modelstore. The router still records
`vxpu.gke-labs.dev/agent-image` and `vxpu.gke-labs.dev/agent-mount-mode` on
executor pods so an agent-only upgrade replaces running executor pods while
reusing existing compiled artifacts.

**Zero-downtime runtime upgrades (#1166).** Updating `vxpu-runtime` (for
example, a PyTorch or `transformers` upgrade) changes `artifactTag` and
requires new compiled artifacts before models can serve on the new runtime.
To roll out a new runtime without interrupting live traffic, the operator sets
`--runtime-image` (`VXPU_RUNTIME_IMAGE`) to the target runtime image and sets
`--fallback-runtime-image` (`VXPU_FALLBACK_RUNTIME_IMAGE`) to the previous
runtime image:

1. **Actively loaded models keep serving on the previous runtime.** Each
   instance records the `vxpu-runtime` image backing its executor pod and
   package compile Jobs. Already-loaded models continue serving on their
   active runtime image. After a router restart, if a requested model lacks a
   target artifact but has a compiled fallback artifact in modelstore, the
   router adopts the running fallback pod without recreating it.
2. **The reconciler compiles target artifacts in the background.** When an
   active instance runs an older runtime image than `--runtime-image`, the
   reconciler creates or observes the Kubernetes compile Job for the target
   runtime artifact. If that compile Job fails, the reconciler records the
   error separately and keeps the model serving on its current runtime.
3. **Each model cuts over once its target artifact is ready.** When the target
   artifact appears in modelstore, the reconciler fetches it while the previous
   runtime continues serving. The reconciler waits for in-flight inference
   turns to finish, holds new session requests across the swap, and replaces
   that model's executor pod with the target runtime image. After the new
   executor passes verification, traffic resumes on the target runtime. Models
   cut over independently as each target artifact finishes compiling.
4. **Idle models rely on lazy auto-compile.** The router never scans
   modelstore to recompile unloaded models during a rollout. An idle model
   compiles only when a client first loads it. Once active models finish
   cutting over, the operator clears `--fallback-runtime-image`.

When a client asks by name for a model whose weights exist in modelstore
without a compiled artifact for the current runtime image, the router
reads the deterministic compile Job from Kubernetes on each request. If
no Job exists, the router creates it and replies with a retryable
`FailedPrecondition` loading status. Concurrent requests and sibling
router replicas share that single Job by its deterministic name. If the
Job fails or its pod stays unschedulable, the router returns the failure
directly. The router keeps reporting a failed Job during a backoff window
measured from the Job's failure timestamp before replacing it, so clients
fail cleanly instead of spinning in a compile loop and router restarts
preserve the same backoff state. An explicit `StartImportJob` or
`RegisterModel` call replaces a finished compile Job immediately. Unimported
models still fail with `FailedPrecondition` telling the caller to register the
model first.

The `vxpu` CLI separates the everyday user workflow from internal tooling.
Top-level help (`vxpu` and `vxpu --help`) lists only the core user commands
(`import`, `models`, `jobs`, `job`, `ask`, `explain`, `stats`, `up`, and
`down`) plus `toolbox`. Advanced, experimental, and developer plumbing commands
(`plan`, `disk`, `race`, `trace`, `bench`, `machines`, and `mirror`) live under
`vxpu toolbox`, which provides its own help output (`vxpu toolbox --help`).
The CLI still accepts legacy top-level invocations of toolbox commands as
hidden aliases so existing scripts and CI suites keep working without
modification.

**Model adapters keep architecture knowledge at the export boundary.**
When a checkpoint format cannot export cleanly through upstream `transformers`
on the `meta` device, a model adapter isolates all checkpoint, module, and
weight-layout knowledge behind `export.py`. The Qwen3-MoE adapter
(`vxpu/python/vxpu/qwen3_moe.py`) handles both sparse `qwen3_moe` and dense
`qwen3` checkpoints (for example, 4-bit `Qwen3-0.6B` draft models) in BF16,
FP16, and 4-bit AWQ or GPTQ formats while leaving FP8 checkpoints on `fp8.py`.
The adapter validates quantization settings early, maps both per-expert and
pre-stacked multi-shard weights onto `vxpu::int4_linear`, `vxpu::int4_moe`,
and `vxpu::int4_moe_swiglu`, and exports standard `prefill.pt2` and
`decode.pt2` graphs so the executor, lowering passes, kernels, and Go planner
remain model-agnostic.

Executors are of two kinds today:
- pods the router creates;
- external executors (a GPU VM, a Mac) running `python -m vxpu.server`,
  which the router dials.

The router holds one connection to each executor it talks to, reuses it for every call, and closes it when the executor is removed. It retries calls that are safe to repeat (such as TokenizeChat, GetVocab, and NewSession) when an executor restarts. A stream already in flight when its executor dies ends with an error, because that cannot be repeated.

Kubernetes keeps the bursty, CPU-only work: compile Jobs, modelstore, the
router. A machine that runs an executor is dedicated to it.

**Direction.**
- Executors and models become separate things: a pool of executors (VMs,
  pods), each holding several models, with placement in between, and each
  executor reporting per-model state (#385).
- An agent on each worker VM lets the engine manage machines directly:
  stage weights ahead of a load, serve them peer to peer, run the executor
  (#384).
- Acquiring capacity: a multi-zone flex-start racer (`pkg/capacity`,
  #483). A flex-start request for scarce GPU VMs in nine
  zones is granted much sooner than a request in one zone. The racer
  queues one request per zone with a deterministic name and polls their
  statuses. The first zone to reach RUNNING wins. The racer immediately
  cancels all other requests in parallel and retries until each is
  confirmed gone, preventing charges for unused VMs. Requests that expire
  are recreated, and zones without the requested machine type are dropped,
  without stopping the race.

**Languages: the agent is Go, the runtime stays Python (later C++), and
a process boundary separates them.** A worker machine runs two programs
with different jobs:
- **The agent** is the machine's control plane. It downloads weights and
  stages them on local SSD, serves them to peers, starts and supervises
  the runtime, and reports the machine and its statistics to the
  coordinator. That is files, HTTP, gRPC and processes, which is what Go
  and its standard library do well, and it shares code with the
  coordinator (the weightstore client, `pkg/machines`, the protos). It
  never loads compiled model code.
- **The runtime** runs the steps. Everything it calls is C or C++:
  libtorch and its AOTInductor package loader, the CUDA driver (graphs,
  stream memory operations), our CPU kernels (`csrc/`), RDMA verbs. Today
  it is the Python executor. With the step graph (§6), Python only
  launches a step and waits, so it can stay Python until measurements say
  otherwise. When it moves off Python, it moves to C++, which calls those
  libraries with no foreign-function layer. Go would be the weakest
  choice there: every call into C goes through cgo, C++ APIs need a C
  shim, Go's rules for sharing memory with C get in the way of pinned
  buffers and mailboxes, and its garbage collector can pause the step.
  Rust's C interface costs nothing, but the hard parts are calls into C++
  libraries, so it would add a toolchain for little gain.
- **The boundary between them is a process boundary**, not a foreign
  function interface: they talk over gRPC or a local socket, and the agent
  stages weights as files that the runtime maps into memory. So neither
  needs the other's language, the agent works the same with today's Python
  runtime and a later C++ one, and the C++ stays small: no HTTP client,
  downloader or process manager written in it.

**Agent supervision and process execution (#657).** The agent (`vxpu-agent`,
`pkg/agent`, `proto/agent.proto`) runs on every machine that runs executors,
both on bare VMs and inside executor pods. When the coordinator tells it to,
the agent mounts weights disks, and starts, stops, and reports the processes on
its machine.

In an executor pod, the agent is process 1. As process 1, the agent reaps
orphaned children that reparent to it, and passes termination signals on to the
runtime so it stops within the pod's grace period. The router asks the pod's agent
to start the runtime process, waits for it to serve, and dials the runtime for
inference execution.

The agent only runs a small set of known-safe tasks (such as `executor`,
`nodeserver`, `compiler`, and `worker`), and does not run arbitrary commands. The
coordinator selects a task by name and supplies typed settings (such as a card
index). When starting a task configured to serve (such as `compiler` or
`worker`), the agent allocates an available port, passes `--port <port>` to the
child process, and publishes the reachable endpoint (`host:port`) in the process
table (`ProcessStatus.endpoint`). Callers connect to the published endpoint
directly without agent forwarding. Readiness is established by the caller over
the network connection; the agent does not probe child sockets. The endpoint
remains in the process table while the process runs, and the agent clears it
when the process exits. The agent tracks each process: when a process exits or
is killed, the agent reports its exit status and recent output without the
caller polling a file.

The `executor` process (`python3 -m vxpu.server`) hosts `Executor`,
`TensorWorker`, and gRPC `Health` in one Python process per accelerator pod.
Running one process per pod gives serving and `TensorWorker` workloads a single
accelerator context, weight pool, swap budget, and rematerialization table
instead of splitting device memory across two competing processes. Default-device
resolution stays lazy so TPU SPMD initialization waits for `LoadModel` or the
first `TensorWorker` session, and a pod can serve `TensorWorker` sessions before
any `LoadModel` call. `TensorWorker` (`proto/worker.proto`) provides
session-scoped remote tensor storage and on-demand `torch.ops.aten.*` and
`torch.ops.vxpu.*` execution under `torch.no_grad()` for passthrough workloads
(#1037). For uncompiled eager workloads that cannot amortize per-op RPC latency
through compiled functions, `RunOps` executes an ordered batch of operators in
one unary RPC with optional client-assigned output handles (partitioned above
server-allocated `< 2^63` handles) and mid-batch or end-of-batch handle cleanup.
`CallFunctionRequest` and `GetTensorRequest` also accept optional `prefix_ops`
in the same `BatchOp` format, and `GetTensorRequest` accepts `free_handles`.
The worker executes queued eager ops inline before resolving function inputs or
reading back a tensor without an extra `RunOps` round-trip.

**Bidirectional `TensorStream` imperative protocol (#1402).** For high-rate
eager workloads driven by `PrivateUse1` (`torch_vxpu`), `TensorWorker` also
exposes a bidirectional `TensorStream(stream StreamRequest) returns (stream
StreamResponse)` RPC alongside the existing unary RPCs. A client sends
`StreamOpen` as frame 0 to bind the stream to an active session, and the worker
replies with `StreamOpened`. After opening the stream, the client pipelines
fire-and-forget frames without per-op replies:

- `StreamInternOp` registers a stream-scoped non-zero `uint32 op_id` for an
  `aten.*` or `vxpu.*` operator name. The worker resolves the callable and its
  static mutation and aliasing traits once per stream so later ops avoid string
  parsing and attribute lookup on the hot path. Each stream caps its interned
  operator table at 4,096 distinct entries and rejects further new `op_id`
  registrations with `RESOURCE_EXHAUSTED`.
- `StreamPutTensor` uploads a contiguous host tensor under a client-assigned
  handle (`>= 2^63`) with optional XLA SPMD `partition_spec` sharding.
- `StreamRunOp` and `StreamRunOpsBatch` execute operators by interned `op_id`
  or inline name with client-assigned `output_handles` (`>= 2^63`) and
  pre-op or post-batch `free_handles`. The worker stores outputs without
  constructing `TensorMeta` or `OpResult` replies. When `output_handles` is
  empty on `StreamRunOp`, the worker discards returned tensor references so
  in-place and `out=` operators do not require temporary handles.
- `StreamCallFunction` invokes a defined or compiled session function with
  client-assigned `output_handles` (`>= 2^63`) and post-call `free_handles`,
  reusing prefetching, read-only guards, and `GetSessionStats` accounting.
- `StreamFreeHandles` releases session tensor handles without a reply frame.

`StreamGetTensor` and `StreamSync` act as ordered synchronization points. Because
the worker executes frames strictly in arrival order and acquires session locks
per frame, each synchronization point reflects all preceding frames and returns
`StreamGetTensorReply` or `StreamSyncReply` echoing the caller's `request_id`.
If any frame fails, the worker emits one `StreamErrorReply` carrying the
failing `frame_index`, `request_id` (when applicable), gRPC status code, and
error message, then closes the stream cleanly without executing queued trailing
frames.

Because the Python worker runs a synchronous gRPC server configured with
`max_workers=10`, each open `TensorStream` pins one server worker thread even
while idle waiting for the next client frame. Opening 10 concurrent streams on
one worker starves unary RPCs until a stream closes or the worker migrates to
async gRPC.

Each session owns a tensor table and a function table on its target
device (CUDA, XLA/TPU, or CPU) and reclaims device memory and functions when
handles are freed, when the session closes, or when an idle session expires.
Because `TensorWorker` mediates every tensor handle, operator call, and function
call, it also provides the virtual-memory boundary for multi-session accelerator
sharing, tiered swapping, and rematerialization (see
[concepts/hypervisor-for-gpus.md](concepts/hypervisor-for-gpus.md), #1055).

To eliminate per-op gRPC round-trip overhead in multi-layer workflows such as
quantization and fine-tuning, `TensorWorker` supports straight-line op-graph
functions within a session (`DefineFunction`, `CallFunction`, and
`FreeFunctions`). `DefineFunction` validates an ordered DAG of `aten.*` and
`vxpu.*` operators over positional value slots (`OpArg.value_slot`), checks all
slot references, argument types, optional per-slot static shape and dtype
metadata (`DefineFunctionRequest.slot_meta`), optional bound session tensor
handles (`DefineFunctionRequest.bound_input_handles`), and optional interned FX
module and source provenance tables (`DefineFunctionRequest.provenance` and
`FunctionOp.provenance_id`) up front, and assigns a session-scoped function
handle. When callers set `DefineFunctionRequest.bound_input_handles`, the
worker validates that every bound handle is non-zero and live in the session,
binds those handles to trailing value slots `num_inputs` through
`num_inputs + len(bound_input_handles) - 1`, and requires `CallFunction` and
`StreamCallFunction` to pass only the `num_inputs` dynamic input handles. The
router planner may also attach `DefineFunctionRequest.bound_input_tiers` to
assign each bound weight explicitly to `DEVICE`, `HOST_RAM`, or `HOST_MMAP`
under accelerator HBM and host RAM budgets. When present, `TensorWorker` obeys
each explicit tier directly rather than applying local size thresholds. When
memory budgets and idle spilling are inactive, `TensorMemoryManager` caches the
resolved resident bound entries per function and invalidates that cache
immediately whenever a bound handle is freed, evicted, spilled, rebound, or
detached, so steady-state decode steps validate and resolve only the dynamic
inputs. When swapping or rematerialization is active, or when a bound handle
has been spilled, `CallFunction` and `StreamCallFunction` pin and fault bound
handles alongside dynamic inputs through `CallPrefetcher`. Freeing a bound
handle before invocation causes `CallFunction` or `StreamCallFunction` to fail
with `NOT_FOUND`. `CallFunction` runs the entire op graph in one
RPC over session tensor handles, drops dead intermediate slots as soon as their
final consumer finishes without adding intermediates to the session tensor table, and
stores only the declared output tensors on success. When a caller sets
`DefineFunctionRequest.compile`, the worker builds a straight-line FX
`GraphModule` from the validated op graph and compiles it on the session's
device with PyTorch Inductor on CUDA or CPU, or with OpenXLA on XLA/TPU. On
CUDA, the worker passes `prologue_fusion=True` in per-compile `torch.compile`
options unless `TORCHINDUCTOR_PROLOGUE_FUSION` sets an explicit override. That
folds dequantization into GEMM operand loads for logical quantized op graphs
without altering CPU or XLA/TPU compilation. Callers can set
`DefineFunctionRequest.compile_mode` to `"reduce-overhead"` to enable
TorchInductor CUDA graphs on CUDA workers, or leave it empty or set it to
`"default"` for standard compilation. `TensorWorker` rejects any other value
with `INVALID_ARGUMENT`. On CUDA, `"reduce-overhead"` sets
`triton.cudagraphs=True` with user-visible generation cloning and bypasses
AOTInductor `.pt2` packaging so repeated calls replay through Inductor
`cudagraph_trees`. Some CUDA-graphed functions take dynamic inputs that are
neither mutated nor read-only, such as LoRA `nn.Parameter` tensors, module
buffers, or `PutTensor` weights. For those functions, the worker runs the first
call eagerly to snapshot each dynamic input's live tensor identity and device
address. Before the second call traces the graph, the worker marks mutated
buffers, read-only weights, bound session handles, and dynamic inputs whose
live tensor and device address stayed unchanged as unguarded static addresses. It then calls
`torch.compiler.cudagraph_mark_step_begin()`. This avoids per-call `copy_`
overhead on persistent weights while keeping transient activations dynamic, and
it keeps retained `TensorTable` outputs and in-place mutations safe across
calls. Non-CUDA workers ignore `"reduce-overhead"` and keep their standard
compilation
behavior. `TensorWorkerServicer` caches compiled op graphs across sessions in a
bounded LRU cache keyed by device, effective Inductor `prologue_fusion` setting,
whether Inductor CUDA graphs are enabled, and a canonical digest of the
validated op graph. The digest excludes `session_id` and function `name` so
sessions running identical graphs share one compiled callable. Each cached entry
serializes its first cold invocation under a per-entry lock so concurrent
sessions do not race inside lazy tracing. On CUDA and CPU, `TensorWorkerServicer`
enables Inductor's persistent FX graph cache when `TORCHINDUCTOR_FX_GRAPH_CACHE`
is unset, and points `TORCHINDUCTOR_CACHE_DIR` at `<package_dir>/inductor` or an
explicit `inductor_cache_dir` when `TORCHINDUCTOR_CACHE_DIR` is unset. Compiled
Inductor graphs then persist across worker restarts without clobbering explicit
user overrides or `lower.py`'s keyed cache directory. On XLA and Cloud TPU,
`TensorWorkerServicer` initializes PyTorch/XLA's persistent HLO compilation
cache once per process at `<package_dir>/xla` (or an explicit `xla_cache_dir`)
before initializing the XLA device or compiling with OpenXLA, unless
`XLA_PERSISTENT_CACHE_PATH` is already set in the environment. Before invoking a compiled op graph,
`CallFunction` synchronizes any async-prefetched input `ready_event`s and
enforces the same read-only mutation checks, output alias propagation, and
`GetSessionStats` accounting as eager execution. On XLA/TPU sessions,
`CallFunction` also issues a non-blocking XLA step barrier (`wait=False`) before
and after calling an OpenXLA-compiled op graph so lazy IR from surrounding eager
`RunOp` or `RunOps` calls does not trigger per-step recompilation. If compilation fails at define
time or call time, the worker evicts the broken cache entry, logs a warning, and
falls back to eager op execution without failing `DefineFunction` or
`CallFunction`. Errors during definition or execution fail without mutating the
session's tensor or function tables.

`DefineFunction` also supports structured `while_loop` control flow through
`FunctionOp.while_loop` (`WhileLoopOp`) and nested `FunctionSubgraph` messages.
Each `WhileLoopOp` specifies initial `carried_slots` (non-empty), optional
`invariant_slots`, a `cond` subgraph returning a single 0-D boolean scalar
tensor, a `body` subgraph returning updated carried state tensors, an optional
`max_iterations` safety bound, an optional `fixed_iterations` count, and an
optional `lowering` mode (`WhileLoopLowering`). Both `cond` and `body` accept
the carried state tensors followed by the invariant tensors. `DefineFunction`
validates subgraph arities, slot ranges, nesting depth, `slot_meta`,
`provenance_id` bounds, `lowering` values (requiring `fixed_iterations > 0` for
`WHILE_LOOP_LOWERING_SCAN`), and read-only purity on `cond` up front. It also
propagates `body` mutations and output aliasing into the enclosing function.
Execution follows `lowering` and the target accelerator:
- `WHILE_LOOP_LOWERING_SUBGRAPHS` compiles the loop's active host subgraphs
  (`body` only when `fixed_iterations > 0`, otherwise `cond` and `body`)
  individually on any backend (`cpu`, `cuda`, `tpu`, or `openxla`) and drives
  the loop on the worker host without attempting whole-graph control-flow
  lowering.
- `WHILE_LOOP_LOWERING_SCAN` lowers `WhileLoopOp` directly to
  `torch.ops.higher_order.scan` in whole-graph FX compilation over
  `fixed_iterations` steps without per-step `cond` evaluation. If `scan`
  compilation or first-call execution fails, the worker records
  `CompileStatus.EAGER_FALLBACK` honestly and runs the loop eagerly for
  `fixed_iterations` steps.
- `WHILE_LOOP_LOWERING_UNSPECIFIED` and `WHILE_LOOP_LOWERING_NATIVE` preserve
  backend defaults. On **CUDA** and **CPU** with `compile=true`, the worker
  compiles `cond` and `body` individually and drives the loop on the host; when
  `compile_mode="reduce-overhead"` on CUDA, the worker compiles `body` with
  TorchInductor CUDA graphs, marks non-mutated carried inputs and pre-loop
  invariant outputs as dynamic, and advances invariant static-address snapshots
  across outer `CallFunction` invocations rather than across iterations of one
  call. On **XLA** and **TPU** with `compile=true`, the worker lowers
  `WhileLoopOp` into `torch.ops.higher_order.while_loop` (carrying a scalar
  `int64` counter when `max_iterations > 0`) and records
  `CompileStatus.EAGER_FALLBACK` on failure.
- When `compile=false` (or when compilation falls back), the worker runs the
  loop eagerly on the host.
In `vxpu-router`, the SSA rewriter treats each `while_loop` op as an opaque
mutation barrier in the enclosing graph and recursively applies target-gated
SSA rewrite rules inside its `cond` and `body` subgraphs. On CUDA sessions,
`vxpu-router` then runs a sound loop buffer-donation pass that rewrites
functional updates of uniquely-owned loop-carried buffers into in-place updates
so `TensorWorker` avoids per-step full-buffer copies and keeps those buffers
static for CUDA graphs. The pass fails closed whenever it cannot prove unique
ownership and non-aliasing. Non-CUDA targets, including XLA/TPU and CPU, leave
functional updates untouched so OpenXLA handles buffer donation natively. On
TPU sessions, `vxpu-router` runs a `WhileLoopOp` lowering pass after SSA
rewrites for every loop whose `lowering` is `WHILE_LOOP_LOWERING_UNSPECIFIED`.
When the router proves a positive constant trip count from a scalar integer
counter or a trivially true condition with `max_iterations`, it sets
`WHILE_LOOP_LOWERING_SCAN` and `fixed_iterations` so TorchTPU compiles the loop
as one on-device program without host syncs. Otherwise, the router sets
`WHILE_LOOP_LOWERING_SUBGRAPHS` so the TPU executor compiles the loop's
subgraphs directly instead of failing on unsupported `higher_order.while_loop`.
On CUDA sessions, the same pass annotates each `WHILE_LOOP_LOWERING_UNSPECIFIED`
loop with a proven positive constant trip count when it is not nested inside an
explicit `WHILE_LOOP_LOWERING_NATIVE` or `WHILE_LOOP_LOWERING_SCAN` loop. It
sets `WHILE_LOOP_LOWERING_SUBGRAPHS` and `fixed_iterations` so `TensorWorker`
runs the fixed host loop without compiling or evaluating `cond`, avoiding
per-step device-to-host synchronization. Dynamic and EOS-stopping loops on CUDA
stay `WHILE_LOOP_LOWERING_UNSPECIFIED`.

After SSA fusion and loop buffer donation, `vxpu-router` runs a lossless
speculative decoding transform on CPU and CUDA `WhileLoopOp` decode graphs at
low batch sizes (`1` to `4`). The router recognizes single-token autoregressive
loops that carry step, current token, output buffer, optional done mask, and
KV-cache state updated only along the sequence axis at the current cache
position with causal attention. It propagates the sequence dimension symbolically
from width `1` to `K + 1` to synthesize a multi-token `verify_body` subgraph
and attaches an explicit `WhileLoopSpeculationPlan` to the `WhileLoopOp`,
including an optional `sample_guard` subgraph when the loop body branches on
runtime sampling flags and the outer `prompt_ids` slot when prefill shares the
embedding weight. Whenever loop structure, non-KV recurrent state, causal
masking, or sampling behavior cannot be verified losslessly, the router fails
closed and leaves the `WhileLoopOp` unchanged. At runtime, `TensorWorker` runs
the drafting strategy selected by `WhileLoopSpeculationPlan.drafter`. By
default, the worker uses the zero-weight prompt and output history n-gram
drafter. When the planner selects `SPECULATION_DRAFTER_MARKOV`, the worker
checks exact n-gram suffixes first and falls back to a bounded online
variable-order Markov table updated from accepted tokens across invocations of
the function. The worker verifies `K + 1` tokens in one forward pass and commits
the longest exact greedy match while stopping cleanly on early EOS. When the
drafter proposes no tokens and at least `K + 1` cache positions remain, the
worker still runs `verify_body` with dummy padding and commits only the first
token so it avoids compiling and capturing a second decode body graph. It falls
back to the original single-token body only when `sample_guard` reports active
sampling, when `speculation_depth` is `0`, or when fewer than `K + 1` cache
positions remain.
The worker reports only raw per-position draft counts, acceptance counts,
active depth and drafter, and step timings in `CallFunctionResponse`,
`GetSessionStats`, and `TensorStream` reply frames.
`vxpu-router` feeds those raw counts into `kernelplan.ChooseSpeculationDepth`
in Go and injects the updated `speculation_depth` and `speculation_drafter` on
subsequent `CallFunction` and `StreamCallFunction` calls. The router starts on
`SPECULATION_DRAFTER_NGRAM`, probes `SPECULATION_DRAFTER_MARKOV` when n-gram
acceptance or suffix coverage is low, keeps whichever drafter delivers higher
net throughput, and backs off to depth `0` when neither drafter beats baseline
while retaining periodic probes for workload shifts.

`TensorWorker` also loads compiled `.pt2` graph packages into the same session
function table through `LoadCompiledFunction`. `vxpu-agent` passes its staged
package and blob directories to the `executor` process. When a client calls
`LoadCompiledFunction` through `vxpu-router`, the router stages the package on
the worker host through `vxpu-agent` `StagePackages` and forwards the load
request to the session's worker. CPU and CUDA sessions load AOTInductor native
packages for their target device and reject exported programs. XLA and Cloud
TPU sessions reject AOTInductor native packages and instead load staged
exported programs, lower vXPU custom ops for TPU, preserve active SPMD
sharding, and compile them with OpenXLA. Compiled functions share the session
function handle namespace, `CallFunction`, `FreeFunctions`, and `CloseSession`
lifecycle with op-graph functions. They accept read-only `LoadModelWeights`
handles zero-copy in non-mutated positions and compose directly with eager
`RunOp` tensors. `CallFunction` derives mutated input positions from package
metadata on AOTInductor packages and from the exported graph signature on XLA
programs, rejecting read-only handles in mutated positions and failing closed
when an AOTInductor package lacks mutation metadata.

`TensorWorker` records per-function call counts and execution latencies inside
each session (for op-graph functions, compiled `.pt2` packages, and serving step
functions) and exposes them alongside live tensor handle and per-tier memory
occupancy through `GetSessionStats`. Each `FunctionStatsInfo` entry reports
cumulative and average latency across all completed calls (`call_count`,
`total_ms`, `mean_ms`, and `last_ms`) and separates cold compiling calls
(`compile_ms`) from warm steady-state calls (`warm_call_count`,
`warm_total_ms`, and `warm_mean_ms`). On CUDA sessions, function execution
brackets work with stream-scoped `torch.cuda.Event` timestamps and drains
completed events without blocking on the hot path. `GetSessionStats`
synchronizes and drains any remaining pending events before reporting totals and
averages. On CPU and XLA sessions, execution records host wall latency directly.
Closing a session frees its recorded stats, and freeing a function preserves
completed call counts and timings while marking the handle freed. `vxpu-router`
forwards `GetSessionStats` for interactive `TensorWorker` sessions and for
routed serving sessions (`modelKey:backendSessionID`), and surfaces the unified
per-function stats on `RouterStatus` and `ExplainTree` so operators inspect
serving and interactive workloads through the same representation.

Clients load model weights through `LoadModelWeights` by naming a `modelstore`
artifact or Hugging Face repository ID instead of streaming weight bytes through
`vxpu-router`. Bare repository IDs default to the `main` tag, and `vxpu-router`
auto-imports missing non-local repositories into `modelstore` before staging
their weight blobs on the worker host via `vxpu-agent` and forwarding the blob
descriptors to `TensorWorker`. `TensorWorker` inspects the staged safetensors
headers and registers read-only session handles backed by those local blobs.
`RunOp` and `CallFunction` reject in-place mutations against read-only handles
and propagate read-only protection to aliased views, while leaving newly
allocated outputs and clones mutable.

**Content-addressed weight sharing and clean eviction (#1181).**
`TensorMemoryManager` deduplicates read-only `modelstore` weights across
sessions on the same device by content hash, file offset, shape, and dtype. When
a second session calls `LoadModelWeights` for a weight that is already resident,
the worker attaches the new handle to the existing device tensor and counts its
bytes once toward the device budget. Under device-memory pressure, the worker
evicts unpinned clean weights in O(1) time by dropping the resident device
tensor with zero writeback to host RAM or scratch disk. Idle spilling drops a
shared weight only after every session referencing that weight is idle. On the
next `RunOp`, `CallFunction`, or `GetTensor` that references an evicted weight,
the worker reloads that tensor's byte range directly from its staged blob and
restores residency for every session sharing it. Freeing handles or closing a
session drops that session's reference and reclaims the shared device tensor
when the last referencing handle closes.

**Converged serving execution (#1146, #1229, #1231).** `ExecutorServicer` creates
one shared `TensorWorkerServicer` with lazy device resolution, passes it to
`Engine`, and registers both `Executor` and `TensorWorker` on the same gRPC
server. `Engine` opens a managed `TensorWorker` model session to hold pinned,
protected read-only weight handles, pinned resident state handles, and compiled
`.pt2` segment packages loaded through `segments.apply_plan`. Each compiled
segment binds its static `get_attr` weights and resident state to those pinned
handles and executes through `TensorWorker`'s `call_compiled_function_local`
contract, enforcing read-only weight protection against `VXPU_MUTATED_INPUTS`
without allocating CUDA events or synchronizing so `GraphedSegment` captures
and replays CUDA graphs at full speed. When `vxpu-agent` stages `modelstore`
checkpoint shards in the local blob directory (`--blob-dir` or `VXPU_BLOB_DIR`),
`Engine` loads its non-repacked `bound` weights through `TensorWorker`'s shared
content-addressed `_SharedWeight` pool and pins those handles while serving.
Co-located `TensorWorker` sessions calling `LoadModelWeights` for the same
staged blobs reuse those resident device tensors with zero duplicate allocation.
Closing `Engine` unpins its handles so shared weights return to clean
`Tier.BLOB` eviction. Graph dtype casts and packed byte-view reinterpretations
run outside the shared tensor without mutating it in place. Unstaged HTTP blobs,
repacked INT4 weights, multi-chip TPU SPMD weights, derived tensors, and
external tables remain on their existing paths. Each serving session uses a
managed `TensorWorker` session with the same session ID. It exposes pinned
read-only weight handles that reuse the `_SharedWeight` entries for staged bound
weights, pinned read-only per-session KV-cache handles, and callable `prefill`,
`decode`, and `verify` step functions. Shared physical paged KV pools are
omitted from per-session handles so one session cannot read another session's
pages. When split decode keeps fixed-address resident KV buffers for CUDA graph
replay, `Engine` rebinds active and swapped-out KV handles without copying extra
bytes and invalidates lineage dependents before in-place writes. `TensorWorker`
serializes managed-session RPCs under `Engine._lock` before acquiring a
re-entrant `session.lock`, runs all defined, compiled, and step functions
through one `CallFunction` execution path, and protects managed sessions and
engine-owned handles from idle reaping, spilling, and external release.
`ExecutorServicer` also counts `TensorWorker` RPC activity toward its model
keep-alive timer. `Executor.NewSession` returns `worker_session_id` whenever
the executor runs on `TensorWorker`. When a caller sets
`NewSessionRequest.include_worker_handles`, the response also lists sorted
handles for weights, per-session KV caches, and callable step functions. Gating
those handle lists keeps ordinary chat sessions small on models with thousands
of weights. `vxpu-router` forwards the request flag and the returned worker
metadata transparently. Workflows can run eager `RunOp`, `GetTensor`, and
`CallFunction` calls directly on live serving session handles without reloading
weights. Legacy multi-node and mailbox exchange transports remain separate
until ported.

**Worker status reporting (#1211).** `TensorWorker` exposes a read-only
`GetWorkerStatus` RPC returning its resolved default device, active session
count, resident shared weight count, and per-tier `MemoryTierInfo` entries for
device memory, host RAM, local disk, evicted shared blobs, and dropped lineage
(with resident bytes, optional configured budgets, handle counts, evictions or
drops, and faults or rematerializations). `vxpu-router` queries active worker
endpoints via `GetWorkerStatus` with a bounded timeout to surface live worker
occupancy on `RouterStatus` and the management UI landing page.

Clients publish fine-tuned checkpoints and adapters back to `modelstore`
through `SaveModelWeights` without downloading weight bytes through the client
or `vxpu-router`. `vxpu-router` validates the target reference and metadata,
resolves any non-weight files inherited from a base artifact, and asks
`TensorWorker` to export only the requested tensor handles. `TensorWorker`
streams each tensor from its current memory tier into a single safetensors file
on local scratch storage and uploads that blob directly to `modelstore`.
`vxpu-router` then uploads any bundled metadata files, records a deterministic
non-Hub commit hash, and writes the weights manifest so `vxpu` can compile and
serve the published artifact immediately or reload it in a later session.

**PyTorch/XLA backend for Cloud TPUs (#1142).** `worker_server.py` imports
`torch_xla` lazily when a session requests an XLA or TPU device or when the
worker selects a default device on a host without CUDA. CPU and CUDA hosts load
no XLA packages. Requesting an XLA or TPU session without `torch_xla` fails
with `FAILED_PRECONDITION`. `torch_xla` traces `RunOp` calls lazily into XLA
HLO graphs without synchronizing after each operator. The worker calls
`torch_xla.sync` before `GetTensor` copies tensor bytes to host memory, on
`Sync` RPCs, and after `CloseSession` releases session tensors. `Sync` blocks
by default when `SyncRequest.wait` is unset or true, and calls
`torch_xla.sync(wait=False)` when `wait` is false.

**Tiered tensor residency and swapping (#1179).** `TensorMemoryManager` in
`vxpu/python/vxpu/worker_memory.py` tracks every `TensorWorker` handle across
five mutually exclusive residency tiers: device memory, host RAM, local scratch
disk, staged `modelstore` blobs, and dropped lineage. Each handle lives in one
tier at a time so in-place writes never leave stale copies behind. The manager
enforces worker-wide device-memory and host-RAM budgets across all sessions
using global least-recently-used order. Clean `modelstore` weights evict
straight to their staged blob with zero writeback, cheap derived CUDA and CPU
intermediates drop to their producer lineage when recomputation beats swapping,
and other mutable CUDA, CPU, and XLA handles evict from device memory to host
RAM and from host RAM to raw binary spill files on local disk. Idle sessions
can also spill out of device memory while staying alive. When a mutable tensor
exceeds the host-RAM budget or a caller spills directly to disk, the manager
writes it from device straight to disk without disturbing existing host-tier
handles. Handles that share device storage with another live device handle stay
co-resident on device so views and in-place mutations keep PyTorch aliasing
semantics, and shared storage counts once toward the device budget. On XLA,
`torch_xla` does not expose raw storage pointers, so the worker links live
handles produced by aliasing operators and functions into explicit alias
groups. Handles in an alias group stay device-resident until freeing peer
handles isolates them. Before copying an XLA tensor to host RAM or disk, the
manager synchronizes pending lazy XLA work, and after releasing evicted XLA
handles it triggers an asynchronous `torch_xla.sync(wait=False)` barrier so TPU
HBM buffers reclaim.

Before `RunOp` or `GetTensor` runs, the worker pins every required input handle
and faults any swapped handle back into device memory. Pinning all inputs up
front prevents one input from evicting another input during the same call.
Faulting a handle from disk deletes its spill file immediately. When the call
stores its outputs and unpins its inputs, the manager re-enforces budgets and
rolls back newly stored handles if budget enforcement fails. `FreeTensors`,
`CloseSession`, idle expiration, and worker shutdown reclaim handles across all
five tiers and remove every spill file on local disk.

**Function-graph asynchronous tensor prefetching (#1184).** To hide host RAM,
local scratch disk, and staged `modelstore` blob transfer latency behind op
execution, `compile_function` records which input slots each op reads and which
input slots pass straight to `output_slots`. During `CallFunction`,
`CallPrefetcher` validates every input handle first and looks ahead up to
`--prefetch-ops` upcoming ops. That flag defaults to `2`, and setting it to `0`
disables asynchronous prefetching. Before dispatching any transfer for a
lookahead window or an op's inputs, `TensorMemoryManager` pins the full batch
of unscheduled handles under one lock so faulting one input cannot evict a
resident co-input. It then dispatches paged-out handles in host RAM, on local
scratch disk, or in staged blobs to a background transfer worker. On CUDA, the
transfer worker stages host buffers in pinned memory, issues asynchronous
host-to-device copies on a dedicated transfer stream, and records a CUDA event.
Before an op executes, the compute stream waits on any incomplete event and
calls `record_stream` on the tensor so compute and swap-in transfers overlap
without corrupting allocator lifetimes. `CallPrefetcher` keeps every prefetched
handle pinned until `CallFunction` finishes, cancels any queued lookahead
transfers on early exit, unpins all handles, and lets `TensorMemoryManager`
enforce device budgets.

**Lineage tracking and cost-based rematerialization (#1182).** When `RunOp` or
`CallFunction` produces a fresh tensor from a deterministic, non-mutating,
non-aliasing operator or op-graph function, the worker records its producer
recipe, its input handles with their version numbers, and its measured compute
duration without retaining tensor references. On CUDA sessions the worker
records stream events and resolves elapsed GPU time lazily during eviction so
the execution path avoids synchronization. Non-deterministic operators such as
`aten.randn`, `aten.dropout`, and uninitialized `aten.empty` factories carry no
lineage and always swap. Under memory pressure or idle spilling, the worker
compares the estimated round-trip swap cost against the total recomputation
cost, including any reload or recursive recomputation cost for non-resident
inputs. When recomputation is cheaper and the chain of consecutive dropped
handles stays within the configured depth bound across both ancestors and
descendants, the worker drops the handle instead of copying it to host RAM or
disk. Handles that hit the depth bound swap normally and serve as materialized
checkpoints. Faulting a dropped handle inside `RunOp`, `CallFunction`, or
`GetTensor` pins its lineage inputs and recomputes the tensor transparently.
Before an in-place mutation or handle release, the worker detaches materialized
direct dependents and materializes any surviving dropped direct dependents
across all live storage aliases so recomputation always yields exact results.

vXPU converges `TensorWorker` and compiled `Executor` graphs into one remote GPU
virtual machine where interpreted ops, op-graph functions, and compiled `.pt2`
functions share live device tensor handles. See
[concepts/unification.md](concepts/unification.md) for the convergence design
and incremental steps.

`vxpu-router` serves `TensorWorker` on its client gRPC listener alongside
`Engine`. On `CreateSession`, the router selects either the configured local
agent from `--agent` or a Kubernetes worker pod starting with
`vxpu-executor-worker`. The router asks `vxpu-agent` to start the `executor`
process, opens the session on the published runtime endpoint, and tracks which
worker owns each active session. In Kubernetes mode, the router persists each
active session in a namespaced `WorkerSession` custom resource (`vxpu.gke-labs.dev/v1alpha1`) so
router restarts reload live sessions before serving RPCs and continue routing
clients to existing worker pods and tensors. A single background reconciliation
loop periodically flushes activity timestamps and prunes closed, expired, or
dead-pod sessions. Local `--agent` development mode keeps sessions in memory
without requiring a Kubernetes API server. The router forwards `PutTensor`,
`GetTensor`, `RunOp`, `RunOps`, `FreeTensors`, `Sync`, `DefineFunction`, `CallFunction`,
`FreeFunctions`, `GetSessionStats`, and `CloseSession` directly over a pooled
gRPC connection, using mTLS when configured. It also proxies bidirectional
`TensorStream` RPCs by resolving the session from frame 0 (`StreamOpen`),
rewriting routed serving session IDs (`modelKey:backendSessionID`) on
`StreamOpen` and `StreamOpened`, enforcing session ownership for the life of
the stream, updating session activity timestamps, and tearing down both
directions cleanly when either side closes or fails. Before forwarding `DefineFunction`,
the router runs a rule-driven Go SSA pattern-rewriting engine when
`DefineFunctionRequest.slot_meta` is present and the kernel catalog provides
a non-reference kernel body for the session's target device. The engine
validates provenance indices, non-zero bound handles, slot counts (accounting
for `num_inputs + len(bound_input_handles)` input slots), and SSA dominance up
front so malformed or untyped requests pass through untouched for
`TensorWorker` to reject. It builds producer-consumer def-use links and exposes
`SlotMeta` along with barrier-aware view, alias, and cast helpers. It enforces
mutation barriers and aliasing safety centrally using an explicit allowlist of
known-pure ops. After rewriting, it prunes dead pure intermediate ops, remaps
value and output slots cleanly, and preserves `Provenance`, `SlotMeta`,
`Compile`, `CompileMode`, and `BoundInputHandles`. Fixed-arity SSA DAG fusion
rules declare `+ssa:rule` and `+ssa:pattern` structs for `ssarulegen`, which
generates zero-reflection structural matchers and static `SSARuleDescriptor`
metadata. Global or variadic compiler passes that require unbounded N-way
fan-out grouping, arbitrary-depth reachability, or joint multi-member
scheduling stay in plain Go so `ssarulegen` remains focused on fixed-arity
patterns. Its first registered rule
fuses residual addition (`aten.add.Tensor` with matching shapes, matching dtypes,
and `alpha == 1`) feeding RMSNorm (`aten.rms_norm.default`) into
`vxpu.fused_add_rmsnorm.default` (`unpack_outputs=2`). That rule assigns the
fused op the RMSNorm op's `provenance_id`, or the add op's `provenance_id` when
RMSNorm has none. `TensorWorker`
treats provenance as advisory metadata. It validates all 1-based indices and
scope acyclicity at `DefineFunction` time, excludes provenance from
compiled-graph cache keys, and does not read provenance during `CallFunction`.
Because `slot_meta` is advisory and
`CallFunction` does not re-check it at runtime, mislabeled graphs rely on
`validate_fused_add_rmsnorm_args` failing closed with `ValueError` at runtime,
and hoisting RMSNorm across pure intervening ops can shift runtime error
ordering. The router also feeds live `GetSessionStats` observations into a
bounded Go plan-feedback controller keyed by device and canonical graph
signature. When a rewritten graph repeatedly triggers an eager compile fallback
or low roofline utilization after enough warm calls, the router backs off to the
unrewritten baseline graph on subsequent `DefineFunction` calls for that
signature. The controller retains warm mean latency for both variants so it
recovers to the rewritten plan if the baseline proves measurably slower. It
annotates `FunctionStatsInfo` with `plan_variant` and `plan_backoff_reason` and
surfaces active backoff in the management UI Function Health table. Operators opt in to capturing `DefineFunction` opstreams and observed
timings with `--function-trace-dir`, `VXPU_FUNCTION_TRACE_DIR`, or
`Server.UseFunctionTraceDir`. When enabled, the router atomically writes one
`FunctionTraceArtifact` `protojson` file for each defined function. Each
artifact records the target device and hardware label, the pre-rewrite and
post-rewrite `DefineFunctionRequest` graphs with `SlotMeta` and
`FunctionProvenance`, and a summary of applied rewrite rules. The router
updates the artifact on disk with the latest `FunctionStatsInfo` whenever
`GetSessionStats` runs or immediately before `CloseSession` closes the backend
session. Capture stays off by default and performs no disk I/O or extra RPCs
when unset. For routed serving session IDs
(`modelKey:backendSessionID`), `GetSessionStats` dispatches directly to the
serving executor's `TensorWorker` endpoint without querying Kubernetes
`WorkerSession` objects. For `LoadModelWeights`, the router resolves the
artifact in `modelstore`, stages its blobs through `vxpu-agent` `StageBlobs`,
and forwards the staged blob descriptors to the session's worker. For
multi-shard artifacts, the router stages and loads weight shards in bounded
chunks of two shards by default so each staging call stays small and the router
refreshes the session keep-alive between chunks. When a chunk fails mid-load,
the router best-effort frees any handles created by earlier chunks through
`FreeTensors`. For
`LoadCompiledFunction`, the router stages `<package_key>.pt2` through
`vxpu-agent` `StagePackages` and forwards the load request to the session's
worker. Each forwarded RPC makes one attempt and returns
worker errors without request-level retries. When `CloseSession` completes,
when a worker restarts on a new endpoint, when `PutTensor`, `FreeTensors`,
`Sync`, `DefineFunction` (without `bound_input_handles`), `FreeFunctions`, or
`GetSessionStats` reports `NotFound`, or when `TensorStream` reports `NotFound`
on frame 0 (`StreamOpen`), the router drops the stale session mapping and
deletes its `WorkerSession` object.

**Multi-session GPU multiplexing and overcommit (#1213).** Operators enable
`TensorWorker` pod packing and scale-out with `--worker-max-sessions-per-pod`,
`--worker-memory-overcommit-ratio`, and `--worker-max-pods`, or the matching
`VXPU_` environment variables. When neither per-pod limit is set, the router
keeps single-pod placement on `vxpu-executor-worker` or the local `--agent`.
When a limit is active, the router packs compatible sessions onto the fullest
healthy worker pod that still has session and five-tier memory headroom so
co-located sessions share read-only `modelstore` weights while idle pods stay
empty. When every compatible pod is full or unreachable, the router scales out
to additional worker pools named `worker-p1`, `worker-p2`, and so on (avoiding
collision with multi-host TPU slice peer pods `vxpu-executor-worker-0..N-1`) up
to `--worker-max-pods`, and rejects further sessions with `RESOURCE_EXHAUSTED`
once all pods reach capacity.

**Co-locating `TensorWorker` sessions on live serving pods (#1230).** Each
accelerator pod runs `Executor` and `TensorWorker` in one `vxpu.server`
process. Callers set `CreateSessionRequest.model` as an advisory affinity hint
to prefer a live single-host serving pod that already holds that model's
weights. Python clients pass this hint through
`vxpu.remote.enable(..., model=...)`. When a matching serving pod is ready,
device-compatible, and has headroom under `WorkerMultiplexPolicy`,
`vxpu-router` places the new session on that pod and leaves the pod running
when the session closes. Otherwise `vxpu-router` falls back transparently to
standalone worker-pool placement. Engine-managed serving sessions do not count
toward `GetWorkerStatus.active_sessions`, so serving traffic does not consume
`MaxSessionsPerPod`, while serving weights and KV caches still count toward
memory overcommit. Callers can also pass a routed serving session ID
(`modelKey:backendSessionID`) from `Executor.NewSession` directly to
`TensorWorker` RPCs. `vxpu-router` unwraps the backend session ID and forwards
the RPC to the live serving pod. Calling `CloseSession` on a routed serving
session ID fails with `FAILED_PRECONDITION` so engine-owned serving state stays
intact.

In CPU-only notebooks, `vxpu.remote.enable(...)` (`vxpu/python/vxpu/remote.py`,
re-exported from `vxpu`) opens a `TensorWorker` session on `vxpu-router` (via
an explicit address, `VXPU_SERVER`, `VXPU_ROUTER`, or `kubectl port-forward`)
and activates PyTorch's `TorchDispatchMode`, a thin `TorchFunctionMode`, and a
`RemoteTensor` subclass holding remote handles, shapes, strides, and dtypes.
`RemoteSession.device` reflects the worker's resolved backend (`xla:0` for
TPU/XLA workers and `cuda:0` otherwise). Factory ops targeting the session
device, `.to(...)` transfers, and ATen compute ops stay on the remote worker
until the caller materializes host bytes with `.cpu()`, `.numpy()`,
`.tolist()`, or `.item()`. Callers can also trigger an explicit worker barrier
with `session.sync()` or `vxpu.remote.sync()`, or issue a non-blocking step
barrier with `session.sync(wait=False)`, `session.mark_step()`, or
`vxpu.remote.mark_step()`. Because `TensorWorker` runs
each `aten.*` operator under `torch.no_grad()`, PyTorch traces forward passes
with client-side autograd and dispatches backward ops, gradient clipping, and
optimizer updates back to the worker. Cross-device transfers preserve autograd
edges, `scaled_dot_product_attention` decomposes through autograd when any
input requires gradients, and `torch.amp.autocast("cuda", ...)` casts remote
floating-point inputs above autograd so forward and backward dtypes stay
aligned. For CUDA sessions on GPU-less hosts, a narrowly scoped, reversible
`torch.cuda` shim supports device, `bfloat16`, and RNG queries and restores
every attribute on `vxpu.remote.disable()`. The RNG shim provides client-local
compatibility so seeding and checkpoint helpers do not fail on GPU-less hosts;
it does not seed random ops executed on the remote worker. XLA sessions omit
the `torch.cuda` shim so libraries do not mistake a TPU worker for CUDA.
While a remote session is active on the calling thread and
`VXPU_REMOTE_PRETRAINED` is not `0`, `vxpu.remote` intercepts Hugging Face
checkpoint downloads and safetensors reads (`vxpu/python/vxpu/remote_pretrained.py`)
during `PreTrainedModel.from_pretrained` calls that target the remote device for
a remote repository ID. On the first `.safetensors` request, the hook loads
weights directly on the worker via `LoadModelWeights`, returns minimal temporary
stub files (partitioned per shard when an index is present), and serves worker
`RemoteTensor` handles through a virtual `safe_open` reader so `transformers`'s
own loading pipeline runs unmodified with zero client weight uploads. Local
paths, non-remote `device_map` targets, `VXPU_REMOTE_PRETRAINED=0`, and
unavailable `LoadModelWeights` responses fall straight through to stock
downloads. Exiting `from_pretrained` removes temporary stubs and flushes freed
handles, and closing the last active session restores all patched hooks.
Garbage-collected `RemoteTensor` handles piggyback onto `RunOp`, `RunOps`,
`CallFunction`, and `GetTensor` free lists, and flush in batches via
`FreeTensors`. For eager execution outside `vxpu.remote.capture`,
`RemoteSession` infers output shapes, dtypes, and strides locally on `meta`
tensors, allocates conflict-free client handles (`>= 2^63`), and queues
statically shaped ops for batched execution. The session piggybacks queued ops
directly onto `CallFunction` and `GetTensor` RPCs. It flushes via `RunOps`
before data-dependent ops such as `torch.nonzero`, before dependent session
RPCs, and whenever the queue reaches its bounded batch ceiling. Independent
`PutTensor` uploads allocate fresh server handles and skip flushing queued ops
unless pending tensor frees reach the free-batch limit. Set `VXPU_SYNC_OPS=1`
to bypass queueing and dispatch every op synchronously via `RunOp` for
debugging. Callers can wrap repeated evaluation or training steps with
`vxpu.remote.capture` to trace the first step's remote ops into a
`TensorWorker.DefineFunction` DAG. Subsequent matching calls replay through a
single `CallFunction` RPC that also piggybacks queued eager ops and pending
tensor frees.
Replaying a step in one `CallFunction` RPC avoids per-op gRPC overhead and
keeps each XLA step contiguous on the worker. Stateful optimizers that lazily
allocate device state on their first step, such as `SGD` with momentum or
`AdamW(capturable=True)`, must pass `warmup=1` or run one eager step before
tracing so capture records steady-state in-place updates rather than step-0
zero initialization. Input signature changes, host readbacks, local host ops,
and unrepresentable ops fall back transparently to eager `RunOp` execution.
For workloads that need Python-level guards and automatic graph breaks, callers
can pass `backend=vxpu.remote.backend` (`vxpu/python/vxpu/remote_compile.py`) to
`torch.compile`. `RemoteTensor` implements PyTorch's traceable wrapper subclass
protocol backed by a `meta` tensor so TorchDynamo traces functions and
`nn.Module`s under `FakeTensorMode` without sending `RunOp` RPCs. For inference
graphs, the backend lowers each Dynamo FX `GraphModule` directly into `aten.*`
and `vxpu.*` ops via `TensorWorker.DefineFunction`, attaches static per-slot
shapes and dtypes from `FakeTensorMode` as `DefineFunctionRequest.slot_meta`,
and replays matching calls through `CallFunction`. The backend also lowers
`torch._higher_order_ops.while_loop` nodes into `WhileLoopOp` subgraphs with
carried state, invariant inputs, and per-slot metadata so multi-step loops
execute in a single `CallFunction` or `StreamCallFunction` RPC. When autograd is active and
at least one remote input or `nn.Parameter` requires gradients, the backend
wraps lowering with PyTorch's `aot_autograd` (`fw_compiler` and `bw_compiler`,
with `keep_inference_input_mutations=True`) so both the forward and backward graphs
compile into `TensorWorker.DefineFunction` callables, including in-place buffer
and parameter mutations handled by `AOTAutograd`. A weak-referenced registry in
`vxpu/python/vxpu/remote.py` tracks the worker handle backing each unwrapped
`_elem` tensor across saved activations and backward execution without
introducing reference cycles. Callers who want fused accelerator kernels on the
worker can pass `backend=vxpu.remote.compiled_backend` or
`backend=vxpu.remote.make_backend(compile=True)` so lowered forward and backward
graphs set `DefineFunctionRequest.compile` on `TensorWorker`. While a remote
session is active, `vxpu.remote` intercepts default `torch.compile(...)` calls
on the session thread when the caller omits `backend` or passes
`backend="inductor"`. The auto-routing backend sends FX graphs that touch
`RemoteTensor` values or the remote device to `vxpu.remote.compiled_backend`,
and delegates local CPU graphs to Inductor. Explicit non-default backends pass
through unchanged. Closing the session or calling `vxpu.remote.disable()`
restores the original `torch.compile`. Unsupported ops, host transfers, and
mixed-session or non-remote inputs fall back cleanly to eager execution.

**TPU executor container image.** Cloud TPU workloads use a dedicated executor
image (`vxpu/images/executor-tpu/Dockerfile`, built with
`vxpu/cloudbuild-tpu.yaml`) separate from the CUDA executor image
(`vxpu/images/executor/Dockerfile`). The TPU image packages `vxpu-agent`, the
`vxpu` Python package, CPU-only PyTorch, `torch_xla[tpu]`, and `libtpu`, sets
`PJRT_DEVICE=TPU` for supervised `worker` processes, and omits CUDA toolkits
and NVIDIA library paths. Separating the images keeps CUDA and CPU builds free
of XLA and `libtpu` dependencies while preserving the same `vxpu-agent` process
contract.

**Prototype TorchTPU executor backend (#1393).** PyTorch/XLA is deprecated,
and its final `2.9.0` release pins an older PyTorch version whose persistent
compilation cache fails to deserialize executables on restart. The repository
therefore carries a prototype TorchTPU (`torch_tpu`) worker backend and
container image (`vxpu/images/executor-torchtpu/Dockerfile`, built with
`vxpu/cloudbuild-torchtpu.yaml`) alongside the legacy PyTorch/XLA path. The
worker detects `torch_tpu` lazily, prefers it for `tpu` sessions while leaving
explicit `xla` and SPMD mesh sessions on PyTorch/XLA, persists Tier-3 compiled
artifacts under `<package_dir>/torchtpu`, and compiles `DefineFunction` graphs
with TorchTPU's `tpu` backend without OpenXLA step barriers. Remote clients on
CPU-only hosts accept `tpu` sessions without requiring `torch_tpu` locally or
enabling the CUDA shim.

**Compiled model serving on Cloud TPUs (#1145).** Single-host Cloud TPU serving
runs through the same kernel catalog, Go planner, and Python executor pipeline
as CPU and GPU serving. The kernel catalog marks portable pure-PyTorch
implementations of core ops as supporting TPUs, and both Go and Python treat
`xla` and `tpu` device specifiers as the canonical TPU target while refusing
CUDA-only Triton kernels. When planning for a TPU machine, the Go planner
assigns dense segments `SEGMENT_RUN_XLA` instead of AOTInductor packages or
CUDA graphs, keeps host segments on plain PyTorch, omits CUDA-only runtime
switches, and costs decode latency from a roofline combining the TPU catalog's
HBM bandwidth and effective BF16 peak compute.

On the executor, a shared lazy-import runtime loads `torch_xla` only when a
worker or engine targets an XLA or TPU device so CPU and GPU hosts carry no XLA
dependency. When a plan requests `SEGMENT_RUN_XLA`, the executor lowers custom
ops into their XLA-compatible PyTorch bodies and compiles the dense prefill and
decode segments with PyTorch's `openxla` backend. During generation, the engine
triggers an XLA sync barrier after prefill and after each decode step to
materialize KV-cache updates and keep compiled HLO graphs bounded per step.

**Multi-chip TPU ICI cost model and tensor sharding (#1180).** Single-host
multi-chip Cloud TPU catalog entries record each host's Inter-Chip Interconnect
(ICI) topology, per-link bandwidth, bisection bandwidth, and hop latency
alongside its per-chip HBM and BF16 specifications.

When planning for a multi-chip TPU host, the Go planner checks dense weight fit
against the host's aggregate HBM budget across chips rather than a single chip.
It evaluates every power-of-two tensor-parallel degree that divides the host
chip count and the model's attention and key-value head counts. For each
feasible degree, the planner scales aggregate HBM bandwidth and effective BF16
compute by the shard count and adds ICI collective latency for activation
reductions in each layer and embedding plus final logit gathering. Each
collective uses an alpha-beta ring model combining fixed launch overhead, ring
hop latency, and message volume over effective ICI bandwidth.

The planner encodes the chosen device mesh and per-tensor partition rules in
the plan file's sharding plan and folds that sharding plan into the canonical
plan hash. The rules explicitly partition projection weights, embedding and
language-model head weights, and both static and paged KV cache tensors along
the model mesh axis. Recording explicit mesh axes and tensor partition rules in
Go keeps the Python SPMD executor free of sharding heuristics.

**Single-host multi-chip PyTorch/XLA SPMD execution (#1183).** Multi-chip
single-host Cloud TPU serving runs one Python executor process across all chips
on a 4-chip or 8-chip host using PyTorch/XLA SPMD. The router sets
`PJRT_DEVICE=TPU` on TPU executor pods and adds `XLA_USE_SPMD=1` on multi-chip
pods so the runtime initializes in SPMD mode from startup. The agent preserves
inherited TPU environment variables and supplies the same defaults for
supervised child processes on TPU hosts when the environment leaves them unset.

The Python executor keeps `torch_xla` strictly optional so CPU and CUDA hosts
incur no XLA dependency, and it refuses sharding plans on non-XLA devices.
Before initializing the XLA device, the engine enables SPMD mode, verifies the
visible chip count against the plan, and builds the planned device mesh. As
weights stream onto the TPU, the engine applies the first matching planner rule
to each tensor, replicates unmatched tensors, and flushes XLA barriers
periodically so models larger than one chip's HBM partition across chips during
loading rather than exhausting chip 0. The engine partitions static and paged
KV caches with the same rules, replicates step inputs across the mesh, and runs
compiled OpenXLA prefill and decode graphs while XLA GSPMD inserts cross-chip
ICI collectives.

**Multi-chip SPMD TensorWorker sessions (#1185).** Interactive workloads such as
large-model quantization and fine-tuning can open a multi-chip PyTorch/XLA SPMD
session on a 4-chip or 8-chip TPU host through `TensorWorker`. The worker
defers XLA device initialization until a session is created so standalone
workers can activate SPMD mode before PJRT starts. Because PyTorch/XLA SPMD
mode is process-global and irreversible, the worker tracks a one-way XLA mode
under a lock, rejecting mixed SPMD and non-SPMD XLA sessions while leaving CPU
sessions unaffected. When a session requests a device mesh, the worker
validates the device target and mesh shape first, reuses an identical active
mesh, and rejects conflicting meshes while another XLA session is open.

Clients annotate uploaded tensors or existing handles, including read-only
checkpoint weights, with explicit per-dimension partition specs. Sharding an
unaliased sole reference to a shared read-only weight detaches it into a
private read-only handle without copying, while handles backed by or aliasing a
shared weight or another live handle are rejected so sharding never mutates
another handle in place. Re-sharding a handle clears its previous XLA sharding
annotation before applying the new spec. Non-TPU hosts never import
`torch_xla`.

**Machine discovery and verification (#663).** The coordinator queries the
agent (`DescribeMachine`) to learn the machine's hardware facts and the
executor's software version (`Probe.software_version`) before assigning work. In
a pod, the hardware facts describe the pod's share rather than the entire host
node, and the software version carries the git tree commit stamped into the
executor image at build time. When the host exposes no NVIDIA GPU device nodes,
the agent inspects accessible VFIO IOMMU groups under `/dev/vfio` (and
`/dev/accel*` fallback nodes) and matches known Google Cloud TPU PCI devices
(or PCI Processing Accelerator class `0x12xxxx` devices under Google vendor
`0x1ae0`) to detect Cloud TPU chips without matching gVNIC or NVMe devices. On
a TPU host, `DescribeMachine` reports `device: "tpu"`, the chip model, per-chip
HBM capacity, and the accessible chip count so `machines.Match` and
`machines.Check` verify TPU hosts with the same rules as GPU hosts.

**GKE accelerator placement.** The router sizes executor pods and package
compile jobs from the configured GKE accelerator label (`--accelerator` or
`VXPU_ACCELERATOR`) and the model's weight bytes. For NVIDIA GPUs (such as
`nvidia-l4`), the router requests `nvidia.com/gpu`, sets the
`cloud.google.com/gke-accelerator` node selector, tolerates `nvidia.com/gpu`,
and sets NVIDIA library path environment variables. For single-host Cloud TPU
slices (such as `tpu-v5-lite-podslice`, `tpu-v6e-slice`, or an explicit
single-host topology like `tpu-v6e-slice:2x2`), the router computes the HBM
budget across the slice's chips, requests and limits `google.com/tpu` for the
chip count, sets `cloud.google.com/gke-tpu-accelerator` and
`cloud.google.com/gke-tpu-topology` node selectors, tolerates
`google.com/tpu`, and omits NVIDIA library paths.

**Multi-host GKE TPU slices.** Larger Cloud TPU v5e and v6e topologies such as
`4x4` and `4x8` span multiple hosts connected over ICI, so the router computes
aggregate slice HBM from the topology and rejects invalid or single-host-only
combinations. For a multi-host slice, `vxpu-router` creates a headless Service
with `publishNotReadyAddresses: true` alongside indexed worker pods `0..N-1`
that set `hostname`, `subdomain`, `TPU_WORKER_HOSTNAMES`, and `TPU_WORKER_ID`
for peer discovery. The router Role grants access to `services` so it can create
and delete these headless Services. The router starts runtimes concurrently
across all workers `0..N-1` so lockstep SPMD initialization succeeds, then routes
serving traffic to worker 0. Multi-host model-load fan-out and slice-wide
sharding planning follow separately. When a model moves between a multi-host slice and a
single pod, or when the router tears down a multi-host model, the router deletes
all slice pods and the headless Service while leaving single-pod teardown free
of `services` calls.

**Blob staging onto local disk.** The coordinator asks the agent to make blobs
present on local disk (`StageBlobs`), each identified by its sha256 content
hash. The agent checks what is already on disk, fetches missing blobs from its
configured content-addressed store (modelstore), verifies that their bytes
hash to their names, and places them into the local blob directory
(`<work-root>/blobs`). A second call for the same blobs transfers nothing.

A single stage call transfers up to eight missing blobs concurrently, each as
one whole transfer without range splitting. Eight is a chosen bound that runs
several transfers at once while keeping stream buffer memory and store
connections bounded. When a blob transfer fails, the agent reports which blob
failed and stops the remaining transfers for that call. Any unfinished temporary
files are removed, while blobs that already finished stay on disk.

Where the agent fetches from is configuration the agent starts with, never
part of the coordinator's call. Staging takes content-addressed names, not
URLs: a root process that fetches whatever URL the network hands it is the
same hazard as running whatever command it is handed. The content address is
the integrity check: an interrupted transfer or mismatched blob is never left
under that name. The coordinator can query staged blobs and their sizes
without transferring anything (`ListBlobs`).

Staged blobs live in the layout used by the executor runtime's local weight
tier (`VXPU_BLOB_DIR`): files named directly by their sha256 under
`<work-root>/blobs`. The machine's deployment (such as a VM bring-up script
or a pod's container volume mounts) sets both the agent's work root and the
runtime's `VXPU_BLOB_DIR` to `<work-root>/blobs`. When the agent checks
whether a blob is already present, it trusts any regular file at
`<work-root>/blobs/<sha256>` with that name without re-hashing its contents
from disk on every call. The runtime places files there checked by size, and
once placed, the agent treats the file as the complete blob.

The agent bounds `<work-root>/blobs` with least-recently-used eviction so
sequential model loads do not fill local storage. Before writing a missing blob,
the agent evicts unpinned blobs from oldest to newest until the cache stays
within `--max-blob-cache-bytes` (when set) and keeps at least 15% of the
underlying filesystem free, staying above kubelet's 10% `nodefs.available`
eviction threshold. Both cache hits and new downloads update blob recency. The
agent pins every blob in an active `StageBlobs` request and keeps an artifact's
blobs pinned until the process using that artifact exits, so concurrent
downloads and running artifact-backed processes never have their blobs evicted.
If a blob still cannot fit after the agent evicts all unpinned blobs,
`StageBlobs` returns `ResourceExhausted` rather than filling the disk.

The agent only reports facts; decisions belong to the coordinator.

**Trust model and mutual TLS (#662).** Only the coordinator may call
`vxpu-agent` and its serving children (`executor` and `compiler`). The
coordinator is `vxpu-router` or an operator CLI command holding the coordinator
certificate. Both sides negotiate TLS 1.3 and verify a single SPIFFE URI Subject
Alternative Name chained to the deployment certificate authority (`vxpu-ca`).
Certificates carry no DNS or IP Subject Alternative Names, so each side checks
cryptographic identity rather than network addresses.

*How each side proves its identity.*
- **Trust root.** The `vxpu-pki-init` Job runs in a dedicated `vxpu-pki`
  namespace and stores the deployment CA certificate and private key in Secret
  `vxpu-ca`. Isolating `vxpu-ca` in `vxpu-pki` prevents the router from mounting
  the CA private key onto workload pods. Neither the router nor executor service
  accounts hold Kubernetes RBAC to read Secrets in `vxpu-pki`. In the workload
  namespace, the Job writes ConfigMap `vxpu-ca-bundle` with `ca.crt` only,
  Secret `vxpu-coordinator-tls`, and Secret `vxpu-agent-tls`. Re-running the Job
  keeps valid objects unchanged, updates stale bundles, and re-mints missing or
  invalid leaves from `vxpu-ca`. For single-machine development without a
  cluster, `vxpu-pki-init --out-dir` writes the same SPIFFE identities to a
  local directory with mode `0600` private keys and keeps `ca.key` out of the
  workload directories.
- **Coordinator.** The coordinator presents
  `spiffe://<trust-domain>/ns/<ns>/sa/vxpu-router` with `ClientAuth` extended
  key usage. In Kubernetes, the router mounts `vxpu-coordinator-tls` and
  `vxpu-ca-bundle` read-only at `/var/run/vxpu/tls` and runs with
  `--tls-dir=/var/run/vxpu/tls`. When dialing an agent, executor, or compiler,
  the coordinator verifies the server chain against `ca.crt` with `ServerAuth`
  extended key usage and accepts only
  `spiffe://<trust-domain>/ns/<ns>/sa/vxpu-agent` or
  `spiffe://<trust-domain>/ns/<ns>/vm/<vm-name>` in its own trust domain and
  namespace. When targeting a named VM, the coordinator can require that exact
  `vm/<vm-name>` identity.
- **Pod agent and serving children.** Every executor pod runs under the
  zero-RBAC `vxpu-agent` ServiceAccount with `automountServiceAccountToken:
  false`. The router mounts `vxpu-agent-tls` and `vxpu-ca-bundle` read-only at
  `/var/run/vxpu/tls` and starts `vxpu-agent` with
  `--tls-dir=/var/run/vxpu/tls`. The pod agent presents
  `spiffe://<trust-domain>/ns/<ns>/sa/vxpu-agent` with `ServerAuth` extended key
  usage. `vxpu-agent` forwards `--tls-dir` to its serving child processes
  (`executor` and `compiler`), which present the same certificate and
  enforce the same coordinator SPIFFE check.
- **VM agent.** A VM agent presents a per-VM leaf
  `spiffe://<trust-domain>/ns/<ns>/vm/<vm-name>` with `ServerAuth` extended key
  usage. The VM scripts (`vxpu/dev/vm/setup.sh` and `boot.sh`) mint that leaf
  from `vxpu-ca` or a local CA directory using `vxpu-pki-init --vm`. Both
  scripts deliver `ca.crt`, `tls.crt`, and `tls.key` with mode `0600` and root
  ownership exclusively to RAM-backed `/run/vxpu/tls` (`tmpfs`) and start
  `vxpu-agent` with `--tls-dir=/run/vxpu/tls`. Private keys never touch
  persistent disk, GCS, VM metadata, or container images. `setup.sh` streams the
  bundle straight into `tmpfs` over SSH. `boot.sh` stages a single-use Secret
  Manager version for the boot window, destroys prior versions on re-run, and
  destroys the new version once the VM extracts it into `tmpfs`. Strict
  VM-to-VM isolation during that boot window requires a dedicated service
  account per VM.
- **Enforcement.** When an operator passes `--tls-dir`, `vxpu-agent`,
  `executor`, and `compiler` each validate their own certificate at startup and
  exit without binding a port if any credential is missing, unreadable, expired,
  or invalid. During every TLS 1.3 handshake, each server requires a client
  certificate chained to `ca.crt` with `ClientAuth` extended key usage and the
  exact coordinator SPIFFE ID before any RPC handler runs, which guards future
  methods automatically. Each server logs every refused connection with the peer
  address and presented identity and never logs private key material.

*What an attacker on the same network can and cannot do.*
- **Cannot do.** An attacker without the coordinator private key cannot invoke
  any RPC on `vxpu-agent`, `executor`, or `compiler`, so the attacker cannot
  mount disks, stage blobs, start or stop agent-managed processes, run
  inference, or compile packages. An attacker without an agent private key
  signed by `vxpu-ca` cannot impersonate an agent or serving child to the
  coordinator. An attacker on the wire cannot read or tamper with mTLS traffic
  because TLS 1.3 encrypts and authenticates every connection. An attacker with
  access to VM disks, GCS buckets, VM metadata, or container images cannot
  recover a VM agent private key because keys live only in `tmpfs` on the VM
  and briefly in a single-use Secret Manager version during `boot.sh`. A
  compromised router or executor pod cannot mint new certificates because
  `vxpu-ca` lives in `vxpu-pki`. A compromised agent cannot call another agent
  or serving child because its leaf carries `ServerAuth` rather than
  `ClientAuth` and an agent SPIFFE ID rather than the coordinator ID.
- **Can do.** An attacker on the same network can reach open TCP ports to force
  TLS handshakes, observe connection timing and packet sizes, and reach raw TCP
  data-plane ports (`nodeserver` and `rangeserver`) that do not yet use mTLS. A
  compromised coordinator can command every agent and serving child in its trust
  domain and namespace. A compromised VM holds only its own `vm/<vm-name>` leaf
  and cannot impersonate another VM, provided VMs bootstrapped with `boot.sh`
  run under dedicated per-VM service accounts.

*Known current limits.*
- Every executor pod shares one leaf certificate (`vxpu-agent-tls`) until
  per-pod identities replace it, so one compromised executor pod can impersonate
  another pod agent.
- VMs bootstrapped with `boot.sh` that share the default Compute Engine service
  account can read another VM's single-use Secret Manager version during its
  boot window unless each VM uses a dedicated service account.
- Certificate renewal is manual. An operator deletes the leaf Secret or lets it
  expire, re-runs `vxpu-pki-init`, and restarts affected pods, or re-runs
  `setup.sh` or `boot.sh` to deliver a fresh leaf to `/run/vxpu/tls` and restart
  `vxpu-agent`.
- Omitting `--tls-dir` keeps plaintext gRPC for local single-machine workflows
  and unit tests.

*Open items.*
- Automatic certificate rotation without restarting pods or VMs.
- Swapping the issuer from `vxpu-pki-init` to SPIRE or another SPIFFE workload
  identity provider without changing verification code.
- Securing raw TCP `nodeserver` and `rangeserver` data-plane connections.

## 3. Where weights live

Weights are content-addressed by sha256 at every tier:

| tier | what | code |
|---|---|---|
| bucket | modelstore's blobs (`gs://…/_blobs/<sha256>`) | modelstore |
| weights disk | a checkpoint's blobs on a GCE disk, attached read-only | `pkg/weightdisk`, `pkg/agent` |
| executor's disk | the local weight tier, filled from the bucket | `localblobs.py` |
| checkpoint files (in place) | expert weights and n-gram tables | `engine.py` |
| local SSD (`external_dir`) | n-gram tables when step graph native packages require resident tensors | `engine.py` (`external_dir`) |
| GPU | dense weights; hot experts (§4) | `engine.py`, `experts_gpu.py` |

The engine addresses expert weights in place straight from the checkpoint
files, with no assembled copy on disk or in RAM (#488). Shard files are
memory-mapped read-only (`MAP_PRIVATE`), and each layer builds an
`ExpertTable` holding narrow views of its projections (`w1`, `w2`, `w3`) and
block scales alongside 1D pointer tensors of their data addresses. When the
engine places hot experts on a GPU, it copies each expert straight from its
shard memory map in parallel across experts, with no intermediate tensor.
The CPU kernels take the pointer tensors directly into the shard memory map.
Prefill routing and the expert mover read from the same table.

The tables a token reads a few rows of (the n-gram tables, ~200 GB on
DeepSeek-V4.1-Flash) stay on disk: when local (on a weights disk or in
the local weight tier) and the engine runs without the step graph, the
engine reads their rows straight from the checkpoint files at their byte
offsets using io_uring, with no copy into `external_dir` and no
memory-mapping (#452). A pread fallback runs when io_uring is
unavailable. When the step graph is on, native packages require resident
tensors, so the tables are copied and memory-mapped (#470). Tables from a
remote source are copied into `external_dir` and memory-mapped.

**Weights disks (#407).** Today each executor VM copies its checkpoint
from the bucket before it can load a model. The copy is slow for two
reasons. Downloading uses the VM's CPU for TLS and checksums. And many
machines write to local SSD slower than they can download: a
g2-standard-24 copies at 0.83 GB/s, the speed of its local SSD. A weights
disk removes the copy. The checkpoint goes onto a disk once, and executor
VMs attach that disk:
- **Layout:** the disk uses the same layout as the executor's local
  weight tier, one file per checkpoint file (`blobs/<sha256>`), plus an
  index (`weights.json`). The executor reads the files in place
  (`VXPU_BLOB_DIR`).
- **Making one:** once per checkpoint, a disk factory, which is a
  short-lived VM, copies the files from the bucket onto a fresh disk. We
  then make a snapshot of that disk. A GCE snapshot is a global resource:
  a zone in any region can make disks from it. Its data, though, is
  stored in one location, by default a multi-region such as `us`.
- **Using one:** the coordinator makes a disk from the snapshot in the
  executor's zone and attaches it read-only. Many VMs can attach the same
  Hyperdisk ML disk at once. The machine's agent (`vxpu-agent`, the start
  of #384) mounts the disk and checks it against the index.

`vxpu disk build`, `attach` and `detach` run their GCE operations
through the Compute Engine API (`cloud.google.com/go/compute/apiv1`).

**What a disk saves.** We measured both ways of getting weights onto a new
VM on Oct 23 2026. The VM was a g2-standard-48 in us-central1-b, and it
loaded layers 20 to 39 of DeepSeek-V4.1-Flash (154 GB) into a cold
engine. Time to first token here means the time until the engine is
loaded, not counting the VM's boot or the prompt's prefill:

| step | copy from the bucket | weights disk |
|---|---|---|
| put the checkpoint on the VM | 338 s: 511 GB to local SSD at 1.5 GB/s | 6 s: attach 5.7 s, mount 0.3 s |
| load the engine | 221 s | 230 s |
| time to first token (sum) | about 9 minutes | about 4 minutes |

Making the disk from the snapshot took 476 s, once for the zone. Raw
reads on this VM reach 2.94 GB/s from local SSD and 2.52 GB/s from the
disk. The disk stops at 2,400 MiB/s although it is provisioned for
13,080 MB/s, so the limit is probably the VM's (inferred). The engine
reads at 1.35 to 1.5 GB/s from either source, so today the engine, not
the storage, limits how fast a model loads.

**Disks are caches.** The bucket holds the canonical copy of every
checkpoint, and we don't copy it per region or per zone. It should be one
multi-region bucket. Today it is a regional bucket in us-central1
(`modelstore/README.md`), which is enough while everything runs there.
Snapshots and disks are caches of the bucket:
- A snapshot costs its stored bytes. It saves rerunning the factory,
  which copies the whole checkpoint from the bucket.
- A disk serves one zone. It costs its capacity and provisioned
  throughput by the minute, and every VM that attaches it shares them.

The planner decides when each cache is worth its cost (#349). It makes a
disk in a zone when the VMs it expects there, each ready about 5 minutes
sooner, are worth the disk's cost. It can make the disk ahead of demand,
so that a scale-up doesn't wait 476 s for it. It deletes a disk that sits
idle, because the snapshot can make it again in about 8 minutes. A VM
without a disk copies its checkpoint from the bucket, which suits a VM
that starts once.

**Open questions:**
- **Where the bucket and snapshots are stored.** A VM that copies from
  a bucket in another region, or a disk made far from its snapshot's
  storage location, probably runs more slowly and pays for inter-region
  transfer; we haven't measured either. When we run outside us-central1,
  the bucket moves to a multi-region, and we would keep a copy of the
  snapshot near each geography. On
  GCP, that is a snapshot or image with its own `--storage-location`.
  AWS works the same way at a different scope. An EBS snapshot belongs
  to one region, so we would copy it to each region we use. On both
  clouds, disks belong to one zone.
- **Volumes that fill as they're read.** On AWS, a volume made from a
  snapshot loads each block from S3 the first time it is read, unless
  Fast Snapshot Restore is on. A new volume is not at full speed
  straight away.
- **Mapping straight from the disk.** The engine copies n-gram tables to
  local SSD before it memory-maps them. With a weights disk, it could map
  them from the disk instead (#452).

**Direction.** Hierarchical placement: RAM as a cache over SSD when the
expert banks don't fit (#348, #259), and weight blocks shared across
processes on a machine (#322).

## 4. The experts

A mixture-of-experts layer's banks stay on the host. They are the
authoritative copy, and the CPU kernels compute any expert from them.
Expert use is skewed, so the hottest experts are also held on the GPUs,
one slot pool per GPU (`experts_gpu.py`). An expert op computes a token's
held pairs on the GPUs and the rest on the CPU at the same time. Because
weights are immutable, a GPU slot is a copy: dropping it costs nothing,
and no copy goes back.

Which experts are hot is a placement: the hottest experts across all
layers, by the engine's own statistics (§5), that fit each GPU's budget.
The planner chooses it at every load by name (§1), with each GPU's budget
derived from the machine: its memory, less headroom, and on the engine's
GPU less the dense weights and caches (2.5x the dense bytes, measured on
DeepSeek). `expert_stats --placement-gb` does the same offline with
budgets a person gives.

Before the GPUs, the planner decides whose RAM holds each layer's
experts. The engine keeps the layers that fit its budget (85% of its
RAM, less 16 GiB, less the dense weights when it has no GPU). The next
layers go to other free executors, each up to its own budget. Each of
those executors serves the experts nodes of its layers from a native
node server (§6, the `ServeNodes` RPC), and the router wires the engine's
mailboxes for those nodes to it (`VXPU_REMOTE_NODES`, which only the
router sets). Layers that fit no machine stay on the
engine, paged from its disk. The GPUs then hold the hottest experts of
the layers the engine keeps. So a model that fits no single machine runs
on several smaller ones: GPUs with 24 GB, or none, and CPU machines for
the experts that do not fit.

With `gpu_experts_moves`, the placement then follows the traffic
(`experts_gpu.Mover`). Each layer scores its experts by all traffic so far
mixed with the current request's own selections. At each request's
prefill it plans swaps of cold experts that outscore held ones, and a
worker copies them while the prefill computes. This is off by default:
on DeepSeek, the static placement already serves most pairs, and moves
during decode cost more than they saved.

**Direction.**
- A node can be in several places at once because its weights are
  immutable: experts on the CPU and a GPU, dense layers on both GPUs
  (#387).
- Experts on another machine, in another process that holds their banks
  (§6).
- Open question: who decides placement. A central planner can coordinate
  across a cluster of executor nodes, while an executor deciding locally
  responds far faster. A likely shape is both: the planner sets policy
  and budgets (what may be held where, how many moves may be in flight),
  and each executor reacts within them.

## 5. Statistics

The router records every request served by name: the generation's sizes
and timings, and the engine's execution telemetry (on every request by
default; every Nth with `--telemetry-every`). That
includes which experts each layer selected, and each segment's and host
op's time. Records are batched into modelstore (`vxpu-stats/<model>`, one
tag per day). `vxpu stats` summarizes them, and `expert_stats` reads them
to analyze expert frequency and placement budgets.

The planner predicts each plan's decode time (`pkg/planner/cost.go`,
#349): decode is memory-bound, so each part costs its bytes over the
bandwidth that reads them. The dense weights a step reads go over the
GPU's GEMV bandwidth. Each layer's top-k experts go partly over GPU
bandwidth and partly over the CPU expert kernel's, in parallel, or over
another executor's CPU and a network round trip. Each host op adds a
fixed crossing cost, and without the step graph each dense segment adds
Python's launch. The bandwidths come from the machine catalog: measured
where we measured them (an L4's GEMVs reach 252 of 300 GB/s, bf16 and
fp8 alike), otherwise a measured share of the memory bandwidth. The
constants are fitted to the hero run, which the model reproduces within
9% (35.9 ms/token with every expert on the CPU, 26.4 with 68 GB on a
GPU). `vxpu explain` shows the prediction by part, and telemetry
measures what ran.

**Why.** A database keeps statistics about its tables (row counts, value
distributions) because its optimizer can only choose between plans by
predicting what each will cost. vXPU is building the same kind of
prediction system: given a model, a machine and a candidate plan, predict
the step time, the memory and the numerics. Statistics have two jobs.
They are its inputs: which experts real traffic selects, and how long
each segment and host op takes on each machine. They also check it: a
prediction for a plan that then ran can be compared with what it
measured.

**Direction.** The statistics feed the planner (§1): placement chosen
from measured traffic, and plans compared by predicted cost on a model of
the hardware (#349). Every plan that runs reports predicted next to
measured, so we can see how far the predictions are off.

## 6. Executing a step

The executor runs a decode step in one of two ways:

1. **Sequential segment execution (`segment_runner.py`):** `SegmentRunner`
   iterates through the plan's segments in order and calls `run_segment` on
   each one. It passes tensors through a pre-allocated slot table wired
   from `Segment.reads` and `Segment.writes`, or from a sliced
   `dataflow.Graph` when running a layer range. Dense segments call their
   AOTInductor packages or eager PyTorch modules. Host ops such as routed
   experts and n-gram lookups run eagerly, and the engine calls them
   directly rather than through torch's dispatcher. CPU execution,
   uncaptured GPU execution, layer-range slices, and step 1 of CUDA graph
   capture all run through this single loop.
2. **Whole-step CUDA graph replay (`stepgraph.py`, `VXPU_STEP_GRAPH=1`):**
   On CUDA with packaged dense segments and the CPU kernels, `StepGraph`
   runs step 1 through `SegmentRunner.run_and_capture`. That warmup step
   executes every segment via `run_segment` and snapshots exchange-node
   shapes, dtypes, and runtime indices. Step 2 captures the whole step into
   one CUDA graph, and subsequent steps replay that graph without a
   per-segment Python loop.

`dataflow.Graph` (`dataflow.py`, enabled by `VXPU_DATAFLOW=1`) describes the
step's structure for `StepGraph`, layer-range slicing, and
`StepGraphDescription`:
- **nodes:** the segments (dense, experts, engram);
- **edges:** the tensors one segment passes to another;
- **resident tensors:** weights and caches, which never travel.

**Direction: a dataflow executor with mailboxes (#372).**
- Every node is placed by the planner on a GPU, the CPU or another
  machine, with its inputs arriving through inboxes its producers write
  into.
- The routed experts are nodes too: a token's (token, k) pairs go to the
  experts' owners, and the replies are summed in a fixed order, so the
  result does not depend on who answered.
- On one machine, the whole step is one CUDA graph (`stepgraph.py`):
  host ops become mailboxes the GPU waits on itself (a flag in pinned
  memory). The step host, a native thread (#409), answers them: it sees
  a node's flag, runs the node on the pinned inputs (its native package,
  or a node server through the native client), writes the reply and
  raises the flag back. No Python runs between the GPU's flag and the
  reply, and the step host times each crossing.
- Code on the data path, per message or per step, is native from the
  start, with its timers built in: we don't build a Python version to
  measure first and replace later. Python sets things up (graphs,
  lowerings, packages, residents) and gets out of the way.
- Across machines, a node runs on a node server (`nodeserver.py`,
  `csrc/node_server.cpp`, #394): the node compiled to an AOTInductor
  package, a host op lowered to the native kernels (`nodes.py`), its
  residents loaded once and passed by address (so every layer's experts
  node is the same package, compiled once), answering its mailbox over TCP (`tcp://`, a
  small binary framing) with no Python per message. The engine's side is
  a native client: the step host calls it directly, and `SegmentRunner`
  and prefill reach it from the host op. The
  coordinator places nodes by name: an executor describes the decode
  step's nodes (`DescribeNodes`) and serves those it is given
  (`ServeNodes`). Remote nodes are bit-identical to local ones. RDMA
  verbs, with Soft-iWARP where there is no RDMA NIC (#386), and shared
  memory are further mailbox addresses for the same messages.
- Chains of mailboxes that traffic always takes compile as one unit
  (#387).
- The coordinator places subgraph nodes by name, on CPUs, GPUs, SSDs and
  nodes across a cluster, and wires up the mailboxes between them,
  across machines too.
- A node fires when all of its inputs have arrived. For a dense node that
  is a fixed set of inboxes. For an expert that is its own node, the
  messages per step vary (zero to n tokens, from one router or, with
  sessions batched, several), so "all" needs an end marker: every router
  feeding the layer has finished posting for the step, or a batch is full
  or a deadline passes. Until experts batch across sessions, one experts
  node per layer, with the owners behind it, avoids the question.
- The coordinator (the engine layer) shows the graphs as placed (which
  nodes are on which CPU, GPU, SSD or machine) with the traffic and
  latency through each node and mailbox. It builds this from the
  statistics the executors report. Only the coordinator sees across
  nodes and mailboxes; executors grow simpler about placement, carrying
  out what they are given and reporting what they measure. The telemetry
  already records most of it: each segment's and host op's time, and the
  experts each layer selected. The site is Go, served by the coordinator
  (#331).

**The un-profiled timeline: in-graph stamps and the account per class.**
Wait and launch claims come only from in-graph stamps or host events with the
profiler turned off. Profiling with CUPTI serializes kernel launches on the
device, creating an artificial launch stagger that does not reflect real
execution.

Under `VXPU_PHASE_TRACE=1`, the step graph stamps the GPU's `%globaltimer`
onto each node's stream at the node's start and end using lightweight Triton
kernels (`phase_stamp`). Each stamp costs about 2 µs, adding roughly 4 µs per
node. An atomic addition (`phase_bump`) advances the device step counter at
the end of each captured replay, cycling through eight steps round-robin
(`PHASE_STEPS = 8`).

The executor reads these stamps after a run through `StepGraph.phase_table`,
which decodes the buffer into rows ordered from oldest step to newest. The
pure function `phase_account` summarizes each step's rows into the account's
columns:
- **wall**: the elapsed duration from the earliest node start to the latest
  node end.
- **covered**: the union of node execution intervals, collapsing concurrent
  spans.
- **gaps**: the uncovered time, computed as wall minus covered.
- **per-class sums**: the total execution span for each class. A graph node's
  class is the vxpu op its segment calls, and an exchange node's class is its
  layer kind label. If a graph segment calls multiple vxpu ops, each op class
  receives the segment's duration. When an exchange node encloses a graph island
  running on a concurrent stream, the account reports the full span of the
  exchange node and the full span of the graph island inside it under their
  respective classes.

**The step graph description document.**
`dataflow.Graph` (`vxpu/python/vxpu/dataflow.py`) already holds the step: a
list of nodes in call order. A node is one segment of the model, carrying a
layer kind label (`dense`, `experts` or `engram`) for humans and timings. A node
executes in one of two ways:
- **graph**: the node executes on the GPU inside the captured graph as a compiled segment.
- **exchange**: the node executes through an exchange with something outside the graph, answered through a mailbox by the CPU, a peer GPU, or a GPU pool.

Each argument of a node is one of three things: a step input, a resident tensor
(weights or state that live across steps, such as a cache), or an edge (an output
of an earlier node). Some nodes write a resident in place, for example a node that
appends to a cache. Two nodes may not run at the same time when they touch the same
resident and at least one of them writes it. That rule needs exactly these facts,
and nothing else.

When `VXPU_STEP_GRAPH_FILE=<path>` is set (requiring `VXPU_DATAFLOW=1`), the
engine writes this description as JSON atomically when it builds its dataflow
graph.

Seven protobuf messages and three enums in `vxpu.plan.v1alpha1` (`proto/plan/v1alpha1/stepgraph.proto`)
record the step and its plan:
- **`StepGraphDescription`**: the step graph as facts: its nodes in call order,
  step input names, output value references, and host mappings available outside the graph.
- **`StepNode`**: one segment node with its name, execution mode (`EXECUTION_GRAPH`
  or `EXECUTION_EXCHANGE`), layer kind label, decoder layers covered, flattened
  argument reads (`ValueRef`, omitting constant arguments), in-place resident
  writes, host op target if answered through an exchange with the CPU, and who
  answers it (`answer`).
- **`HostMapping`**: a host tensor mapping outside the graph, with its name and
  whether it is backed by a file mapping on the host (`file_backed`).
- **`Execution`**: how a node executes: inside the graph on the GPU (`EXECUTION_GRAPH`),
  or through an exchange outside it (`EXECUTION_EXCHANGE`).
- **`Answer`**: who answers an exchange node: the CPU (`ANSWER_CPU`), a GPU pool
  on this GPU (`ANSWER_GPU_POOL`), a peer GPU (`ANSWER_PEER_GPU`), or a remote
  node server (`ANSWER_REMOTE`).
- **`HostCall`**: a host operation answered by the CPU, with its collection
  name and index.
- **`EdgeRef`**: an output edge from an earlier node, with the producer node
  name and an optional output index.
- **`ValueRef`**: a reference to a step input, a resident tensor, an output
  edge from an earlier node, or a host mapping.
- **`StepPlan`**: the ordered execution plan for the step graph, containing
  `NodePlan` entries in call order, the names of file-backed host mappings to
  release (`release_host_mappings`), and execution measurements for released host
  mappings (`stats`).
- **`HostMappingReleaseStats`**: resident bytes before and after releasing a
  host mapping (`bytes_before` and `bytes_after`).
- **`StepPlanExecutionStats`**: execution measurements recorded when the step plan
  is run, holding `HostMappingReleaseStats` entries in `host_mappings`.
- **`NodePlan`**: one segment node's stream assignment (`STREAM_MAIN` or
  `STREAM_PARALLEL`), sorted wait dependencies, and optional execution measurements
  (`NodeExecutionStats`).
- **`NodeExecutionStats`**: measurements recorded from a real-world run of a step node,
  including median device execution duration in milliseconds (`device_time_ms`)
  and sample count (`sample_count`).
- **`Stream`**: execution stream assigned to a node (`STREAM_MAIN` or `STREAM_PARALLEL`).

**Host mappings and exchange handlers.**
Nodes answered outside the graph interact with tensors that sit outside the
captured graph (such as expert banks or n-gram tables). The description reports
these as `HostMapping` entries with a boolean indicating whether each is backed
by a file mapping on the host (`file_backed`). Exchange nodes reference their
external tables in their argument reads as `ValueRef.host_mapping`.

Who answers each exchange node is reported directly on `StepNode.answer`:
`ANSWER_CPU` when answered by the CPU (including partial placements where cold
items run on the CPU), `ANSWER_GPU_POOL` when wholly handled by a pool on this
GPU, `ANSWER_PEER_GPU` when wholly handled by peer GPUs on the same machine, and
`ANSWER_REMOTE` when served by a remote node server. Graph nodes leave `answer`
unspecified. These facts are reported directly by `External` when pools and
remote nodes are attached, without altering node placement or execution order.

**Releasing host mappings.**
The planner decides which host mappings to release from the step graph description
alone. It writes their names to `release_host_mappings` in the step plan. A mapping
is released when it is file-backed, read by at least one node, and read by no node
the CPU answers. A mapping with no known reader remains in host memory. A mapping
read by any node the CPU answers, or by a node whose answerer is not stated, remains
in host memory. This rule does not name layer kinds.

The engine releases exactly the host mappings the plan names. It resolves each
mapping name to its host tensors, finds their page ranges in memory, and advises
the kernel with `MADV_PAGEOUT` to drop their clean pages. Other host mappings
remain intact. Because releasing is kernel advice on an active mapping, the
process keeps the memory addresses valid. When the release completes, the engine
reports the resident bytes before and after for each named mapping and records
them in `StepPlan.stats` on the step plan it writes back.

The document holds facts and the planner derives the order from them. The description
carries execution as an explicit enum (`Execution execution = 7`) alongside `host`.
We chose separate fields with strict validation over a `oneof`: an explicit enum makes
how a node executes directly visible on every node in JSON and queryable in code
(`node.Execution == ExecutionGraph`) without unwrapping `oneof` structures. The planner
validates that a graph node cannot define a host call and an exchange node must define
one, so contradictory states are refused.

As a worked example, the 11 segments of a 4-layer MoE model produce nodes that
alternate between graph computation and exchange ops:
```
submod_0   graph    dense    layer 0      reads: input_ids, cache_position        writes: engram_hash.cache, layers.0 window_kv_cache
submod_1   exchange experts  layer 0      reads: submod_0[0..2]                   host op experts 0
submod_2   graph    dense    layer 0      reads: submod_0[3..7], submod_1
submod_3   exchange engram   layer 1      reads: submod_2[0]                      host op engram 1
submod_4   graph    dense    layers 0-1   reads: submod_3, submod_2[1], submod_0[8,9]
                                          writes: layers.1 window_kv_cache, compressor kv_state and score_state, indexer k_cache, compress_kv_cache
submod_5   exchange experts  layer 1      reads: submod_4[0..2]                   host op experts 1
submod_6   graph    dense    layers 1-2   reads: submod_4[3..9], submod_5, and the resident layers.1 compress_kv_cache (written by submod_4)
                                          writes: layers.2 window_kv_cache
submod_7   exchange experts  layer 2      reads: submod_6[0..2]                   host op experts 2
submod_8   graph    dense    layers 2-3   reads: submod_6[3..8], submod_7         writes: layers.3 window_kv_cache, indexer k_cache, compress_kv_cache
submod_9   exchange experts  layer 3      reads: submod_8[0..2]                   host op experts 3
submod_10  graph    dense    layer 3      reads: submod_8[3..7], submod_9         -> the step's output
```
Every graph segment that owns an attention layer writes that layer's caches.
`submod_6` reads the cache `layers.1 compress_kv_cache` that `submod_4` wrote.
The cache travels as a resident, not as an edge. In this model `submod_6` also
reads edges from `submod_4`, so the order between them is the same either way;
the document still states the write, because the planner must not depend on
that coincidence.

**The step plan: ordering rules and stream assignments.**
The Go planner (`vxpu/pkg/stepplan`) computes each node's wait dependencies
and stream assignment from the `StepGraphDescription`.

A stream is a queue of GPU work that runs in order; work on two streams can
run at the same time. A wait is a dependency where a node starts only after
every node it waits on has finished; nodes placed on one stream are in order
as well.

Two nodes may not run at the same time when they touch the same memory and
at least one of them writes it. From the step graph description, for each
node in call order:
- it waits on every earlier node whose output it reads (an edge);
- if it reads a resident, it waits on the last earlier node that wrote that resident;
- if it writes a resident, it waits on the last earlier writer of it and on every node that read it since that write.

Nothing else orders two nodes. In particular, how a node executes (graph or exchange)
does not order them.

A step runs on a main stream. A graph node may run on a second, parallel stream
when nothing it waits on is the node placed last on the main stream. An exchange
node stays on the main stream. The main stream joins the parallel stream before
the step produces its output.

Consider a step graph with five nodes in call order:
- `H`: an exchange node that writes a resident cache.
- `D1`: a graph node that reads an edge from `H`.
- `D2`: a graph node that reads an edge from `D1` and reads the resident cache that `H` wrote.
- `D3`: a graph node that reads only a step input.
- `D4`: a graph node that writes the resident cache.

The planner computes the following waits and streams:
- `H`: waits on nothing (`[]`). Because `H` is an exchange node, it stays on the main stream. The last node placed on the main stream is now `H`.
- `D1`: reads an edge from `H`, so it waits on `[H]`. Because `D1` waits on `H`, which is the node placed last on the main stream, `D1` stays on the main stream. The last node placed on the main stream is now `D1`.
- `D2`: reads an edge from `D1` and the cache that `H` wrote, so it waits on `[D1, H]`. Because `D1` is the node placed last on the main stream, `D2` stays on the main stream. The last node placed on the main stream is now `D2`.
- `D3`: reads only a step input, so it waits on nothing (`[]`). Because `D3` is a graph node and none of its waits is `D2` (the node placed last on the main stream), `D3` runs on the parallel stream. With no waits, `D3` starts at once on the parallel stream and runs alongside `H`, `D1` and `D2`. The last node placed on the main stream remains `D2`, and the main stream joins the parallel stream before the step's output.
- `D4`: writes the resident cache, so it waits on `H`, the last writer of that cache, and on `D2`, which read the cache since that write: `[D2, H]`. Because `D4` waits on `D2`, which is the node placed last on the main stream, `D4` stays on the main stream. The last node placed on the main stream is now `D4`.

**Executing a step plan during capture.**
The Python runtime executes a step plan without making ordering decisions of
its own. When `VXPU_STEP_PLAN_FILE=<path>` is set (requiring `VXPU_STEP_GRAPH=1`),
the engine reads the plan and hands it to the step graph capture.

`StepGraph._capture_all` captures each node on the stream the plan names
(`STREAM_MAIN` or `STREAM_PARALLEL`). The capture loop iterates over the ordered
nodes: graph segments run on the GPU as compiled AOTInductor runners, while
exchange nodes execute through an exchange (`_exchange`) with the outside that
records the copies to pinned memory, the flag the CPU thread waits for, the wait
for the reply, and the copy back. For cross-stream waits, the stream waits on the
recorded events of the dependency nodes before launching the node's kernels.
Same-stream waits rely on stream execution order. Before producing the step's output,
the main stream joins the parallel stream. Without a plan, every node runs on the
main stream in call order with no extra streams or events.

The capture verifies that the plan matches the graph. The plan reader refuses a
plan whose node names do not match the graph's nodes in call order, including
any duplicate, missing or extra node. It also refuses any stream that is
unspecified or out of range, and any wait that names an unknown node, a later
node, or the node itself. The capture does not judge whether the waits are
sufficient; it relies on the planner's decisions.

While a graph is captured across multiple streams, the CUDA caching allocator
can return intermediate scratch memory from a kernel on one stream to its
capture pool. If another stream allocates memory before the first kernel
completes, the allocator hands that same memory to the second stream and
corrupts concurrent computations. To prevent this, the capture holds all
intermediate scratch tensors (`capture_scratch` in `triton_ops.py`) until the
graph is built: no scratch address is reused while the graph is being captured.

**Step actuals attached to the plan (EXPLAIN ANALYZE for the step).**
After a run with `VXPU_STEP_PLAN_FILE=<path>`, the engine writes the step plan with
actual execution times attached to each node (`NodePlan.stats`). A plan that no
run has touched carries no statistics sub-message at all. This produces `EXPLAIN ANALYZE`
for the decode step (§1, The plan documents): the same plan the planner wrote,
with actual device times beside each node.

By default, the engine writes the analyzed plan back in-place to `VXPU_STEP_PLAN_FILE`.
When `VXPU_STEP_PLAN_OUT=<path>` is set, the engine writes to that separate destination
instead. This handles three operational cases:
1. *Multiple processes per card or host*: when multiple worker processes share a
   single input plan, each process can point `VXPU_STEP_PLAN_OUT` to its own
   card-specific path (for example `stepplan-card0.json`), preventing concurrent
   processes from overwriting each other's measurements.
2. *Read-only plan delivery*: when the input plan is mounted read-only (such as
   from a Kubernetes ConfigMap or a container image layer), setting `VXPU_STEP_PLAN_OUT`
   directs actuals to a writable scratch volume. If `VXPU_STEP_PLAN_OUT` is omitted
   and writing in-place fails due to a read-only filesystem or permission error,
   the engine logs a warning without aborting the inference run.
3. *Preserving the planner's input*: setting `VXPU_STEP_PLAN_OUT` keeps the original
   plan file untouched on disk while emitting the measured actuals document alongside it.

We group all measurements taken from a real run into one sub-message, `NodeExecutionStats`
(`stats` on `NodePlan`), apart from the planner's decisions (the stream and the waits).
Across plan documents the field is `stats`, typed as `NodeExecutionStats` on nodes,
`SiteExecutionStats` on call sites, and `PlanExecutionStats` on the plan file.
An unexecuted plan omits the message entirely, so checking whether a plan has run is a single
presence check (`node.Stats != nil` in Go, `node.HasField("stats")` in Python). Inside `NodeExecutionStats`,
`device_time_ms` records the median device execution duration in milliseconds, alongside an
integer `sample_count` recording how many step executions contributed to the median.
Optional fields preserve presence, so an unmeasured metric remains unset and distinct
from a measurement of zero. When in-graph phase stamps are active (`VXPU_PHASE_TRACE=1`),
the engine records device timestamps for each node across the steps of the call. It takes
the median duration in milliseconds for each node over those recorded steps (`select_phase_rows`),
excluding steps from earlier calls in the same process. We choose the median because GPU execution
times occasionally experience host scheduling or CUDA driver outliers. The median
captures typical node cost, matching `median_step_ms` and `per_class_device_times` in
the run record, while `sample_count` allows the planner to weigh sample reliability.
When stamps are inactive, the run completes normally and the engine clears `stats` on
every node so readers see that times were not measured. Handing a previously measured plan
back to an engine clears any existing statistics so that output actuals reflect only the
current run.

The Go tool displays the plan actuals using `vxpu plan show [--graph FILE] PLAN_FILE`.
It prints one line per node with the node name, where it ran (its stream), its
execution mode (`graph` or `exchange` when `--graph` is supplied), and its measured
device time.

**Mailboxes as message rings.**
In `vxpu/python/vxpu/mailboxes.py`, a mailbox is the communication boundary
where an exchange posts inputs to owners of computation and collects their
replies. The message ring (`csrc/ring.h`, `rings.py`) is the concrete,
lock-free transport that mailboxes will use between processes on one machine;
no mailbox uses it yet. They are one vocabulary, not two: an inbox and outbox
across a placement boundary, with the ring serving as the zero-copy, timed
transport under the mailbox interface.

A message ring is a single-producer, single-consumer queue of fixed-size slots
in shared memory (or pinned host memory), backed by a memory-backed file (such
as in `/dev/shm`, created readable and writable by its owner only with mode
`0600`; unlinked by the coordinating process or by calling `close(unlink=True)`
when the exchange finishes). It guarantees:
- **Lock-free and system-call-free message passing**: producers publish with an
  atomic release store, and consumers poll with an acquire load. No mutex,
  semaphore, or system call sits on the fast path.
- **Intact and ordered delivery**: every message arrives intact and in published
  order, including when the ring wraps repeatedly and when the reader runs slower
  than the writer.
- **Timers on every crossing**: each message slot header records steady-clock
  timestamps (`written_ns` and `read_ns`), so every crossing duration is directly
  measured and reported rather than inferred.
- **Liveness detection without spinning forever**: if a writer or reader dies,
  the survivor detects the dead process (via process state in `/proc` or `ESRCH`)
  and aborts with a clear message instead of spinning indefinitely.
- **Busy-wait polling**: a waiting process spins with CPU pauses (`_mm_pause`
  or `yield`) and then yields the thread, deliberately occupying a core until a
  message arrives, an attached peer dies, or its timeout expires. A peer that
  has not attached yet is not an error; the waiter keeps waiting until the peer
  attaches, or until the caller's timeout expires.

A Go process uses the ring by mapping the shared memory file into its address space
with `syscall.Mmap`, indexing the little-endian `RingControl` and `SlotHeader` structures
at the 64-byte aligned offsets that `ring_layout` reports, and reading and publishing
messages using `sync/atomic` (e.g. `atomic.LoadUint64` and `atomic.StoreUint64` on
`head`, `tail`, and `seq`, and `atomic.LoadUint32` on `closed`) with no locks or cgo.
Because Go atomic loads and stores are sequentially consistent, they fully synchronize
with the C++ acquire/release memory orders across the process boundary.

## 7. Numerics

Every implementation declares whether it is bit-identical to the model's
own computation or equal up to rounding, and the selftest holds it to
that: token-exact against a reference, and with logits compared, for
every tiny model. The kernel check is where a variant's class is first
held to the reference, before any engine runs it. Where a choice changes
the result (an expert computed on the GPU instead of the CPU rounds
differently), that is a property of the plan, recorded with every result
the engine returns.

**Direction.** Sums whose order does not depend on placement (§6), so
that moving work between devices changes the speed and not the answer.

## 8. Benchmarking

The `vxpu bench` command runs the league benchmark, measuring served models behind an OpenAI-compatible chat completions endpoint (`POST <base>/v1/chat/completions`) using the method from the sparkDash benchmark tool used in published DeepSeek evaluations. It measures throughput and latency across concurrency levels (1, 2, 4, 8, and 16 streams) for prose and code prompt sets.

**What the tool measures and excludes.**
The tool measures aggregate tokens a second across each concurrency wave, tokens a second for each stream, their median, and the median time to first token (TTFT).

The throughput calculation excludes both the model prefill and the first generated token. The client records the arrival timestamp of the first stream event carrying content as `tFirst`, and the arrival timestamp of the last event carrying content as `tLast`. The server reports total generated tokens in `usage.completion_tokens`. For each stream, throughput is `(completion_tokens - 1) / (tLast - tFirst)`. For a wave of concurrent streams, aggregate throughput sums `(completion_tokens - 1)` across all streams and divides by the wave span from the earliest `tFirst` to the latest `tLast`. The request start time to `tFirst` defines the time to first token.

Times come from the client's own clock as stream events arrive. Token counts come from the server's reported usage. When a single stream event carries several tokens, the arrival timestamp of that event marks `tLast` (or `tFirst` if it is the initial content event), and the server's reported `completion_tokens` provides the exact token count. Multiple tokens in one event do not change the count, though they quantize event timing to network chunk boundaries.

**Prompt format.**
The benchmark takes prompts from an external JSON file rather than hardcoded strings:

```json
{
  "prose": {
    "base": "Describe the water cycle and weather patterns across different climates."
  },
  "code": {
    "tasks": [
      "task_00\ndef task_00(): pass",
      ...
    ],
    "tail": "Return runnable Python with no markdown fences.",
    "warmup_task": "echo_value\ndef echo_value(x): return x"
  }
}
```

The prose benchmark runs a warm-up request with the base prompt and `max_tokens: 32`. At concurrency 1, it sends the base prompt alone. At concurrency n greater than 1, stream i (counting from 1 to n) receives the base prompt with ` (stream i/n)` appended. The code benchmark runs a warm-up request combining the warm-up task, a newline, and the instruction tail. For measured levels, stream i (counting from 0 to n minus 1) sends task i from the task list followed by a newline and the tail. The file must provide at least as many code tasks as the highest concurrency level requested.

**Reaching our own engine.**
The router provides an OpenAI-compatible HTTP endpoint for our engine so `vxpu bench` and standard clients can reach it without speaking internal gRPC. An OpenAI-compatible endpoint keeps benchmark tools protocol-agnostic, allowing them to measure vXPU and other serving engines identically while opening vXPU to standard LLM clients, evaluation suites, and frontends.

**Chat tokenization and the vocabulary fact.**
The router provides the OpenAI-compatible HTTP chat endpoint, but the model artifact owns the tokenizer and its Jinja chat template. Tokenization therefore runs on the executor holding the model rather than in the router. When the router receives a chat completion request, it sends a `TokenizeChat` RPC to the executor holding the model. The executor renders the chat messages into prompt token IDs using the model's chat template and template options. Template options are carried as JSON so boolean and numeric types are preserved for the Jinja template renderer.

Decoding generated tokens into text avoids per-token RPCs to Python. Instead, the router fetches the model's vocabulary table once via `GetVocab` when the model loads. The vocabulary fact reports the exact byte slice each token ID contributes to the output text, defined as what decoding adds after a prompt: `decode(prompt + reply)` minus `decode(prompt)`. Special tokens and control tokens produce empty byte slices. During streaming generation, Go concatenates the byte pieces directly from the table, handling multi-byte UTF-8 sequences and prefixes without calling into the Python runtime.

Benchmark suites such as league benchmarks require generating an exact number of tokens. The `GenerateRequest` carries an `ignore_eos` boolean flag. When set, the generation loop continues past end-of-sequence tokens until it reaches the requested token limit, reporting `length` as the finish reason.


# vXPU as a hypervisor for GPUs

Interactive notebooks and bursty workloads often pin entire 16–80 GB GPUs for
hours while sitting mostly idle. At the same time, a single session whose
working set exceeds GPU high-bandwidth memory (HBM) crashes with a CUDA
out-of-memory error. `TensorWorker` holds tensors on a remote GPU and runs
operators on them, which lets vXPU act as a hypervisor for GPUs with
virtualized tensor memory and multi-session multiplexing (#1055).

## Why `TensorWorker` is the virtual-memory boundary

In a standard PyTorch process, user code holds raw device pointers, so the
runtime cannot move or reclaim tensors behind the program's back. In vXPU,
`TensorWorker` replaces raw device pointers with opaque tensor handles and
mediates every computation through `RunOp` and `CallFunction`.

Each call declares its input handles before execution. That indirection places
`TensorWorker` at the exact operating-system virtual-memory boundary for a GPU.
A tensor handle acts like a virtual address, and the worker's handle table acts
like a page table. The worker can share, evict, swap, or recompute a handle's
backing memory behind the client's back, then ensure every required input
resides in GPU HBM before launching kernels.

## Three tensor residency and eviction classes

`TensorWorker` places every tensor handle into one of three residency classes
so its memory manager chooses the cheapest eviction policy for each tensor.

1. **Clean `modelstore`-backed tensors (weights).** Model weights loaded from
   `modelstore` are content-addressed and read-only. Multiple sessions on the
   same GPU point their handles at one shared device copy. If a session mutates
   a shared weight in place, the worker performs copy-on-write by duplicating
   the tensor before writing so other sessions keep the original bytes. Under
   HBM pressure, the worker evicts clean weights in O(1) time with zero
   writeback and reloads them from the local blob cache or `modelstore` on the
   next access.
2. **Dirty and mutable tensors.** Activations, KV caches, optimizer state, LoRA
   weights, and client uploads from `PutTensor` hold session-specific state
   that the worker cannot discard without losing data. Under HBM pressure, the
   worker swaps cold mutable tensors down a tiered hierarchy from GPU HBM to
   host RAM and then to local NVMe SSD. Before running `RunOp` or
   `CallFunction`, the worker transparently pages any swapped-out input handles
   back into HBM. When running a `Function` graph (#1053), the worker reads the
   graph's upcoming operations and prefetches swapped inputs asynchronously to
   overlap data transfers with compute.
3. **Derived, lineage-tracked tensors.** When `RunOp` or `CallFunction` creates
   a tensor, the worker records its producer lineage and measured compute cost.
   Producer lineage consists of the operator or function plus its input
   handles. Under HBM pressure, the worker compares the cost of swapping the
   tensor out and back in against the cost of dropping it and recomputing it
   from its inputs. When rematerialization costs less than a PCIe or NVMe round
   trip, the worker drops the tensor and recomputes it on demand. This turns
   activation checkpointing into a hypervisor-level policy for large, cheap
   intermediates whose inputs remain resident or cost less to reload. Any
   in-place mutation such as `aten.add_` or `aten.copy_` invalidates the
   mutated tensor's lineage and triggers copy-on-write on inputs referenced by
   other handles, so recomputation never reads modified inputs.

## Multi-session GPU multiplexing

Virtualized tensor memory lets two or more `TensorWorker` sessions share one
physical GPU without manual checkpointing or CUDA out-of-memory errors. For
example, multiple interactive notebooks can share a card, or an idle notebook
can coexist with live serving traffic once serving and `TensorWorker` share one
runtime (#1053).

While a session sits idle, the worker migrates its cold mutable tensors to host
RAM or local NVMe SSD and drops its clean `modelstore` weights with zero
writeback. Active sessions immediately reclaim that HBM capacity. When the idle
session issues its next `RunOp` or `CallFunction`, the worker faults its input
handles back into HBM transparently. Because session memory scales across
tiers, `vxpu-router` can overcommit and multiplex compatible sessions onto
shared GPUs instead of dedicating a physical GPU to every idle client.

## What exists today and planned steps

Today, `TensorWorker` (`vxpu/proto/worker.proto` and
`vxpu/python/vxpu/worker_server.py`) runs under `vxpu-agent` and implements
`CreateSession`, `PutTensor`, `GetTensor`, `RunOp` over `aten.*`,
`FreeTensors`, and `CloseSession`. Each session pins its own tensors directly
in GPU or CPU memory until the client frees handles, closes the session, or
lets an idle session expire. Separately, the compiled serving engine
(`Executor`) already caches content-addressed read-only weights across
`modelstore`, local disk, host RAM, and GPU memory (see
[../design.md](../design.md), §3 and §4).

The GPU hypervisor builds on `TensorWorker` in four planned steps (#1055):

1. **Content-addressed weight sharing and clean eviction.** Share
   `modelstore`-backed weight handles across sessions on one GPU with
   copy-on-write protection and zero-writeback eviction.
2. **Tiered swapping across HBM, host RAM, and local NVMe SSD.** Swap cold
   mutable handles out under HBM pressure and page them back transparently
   before `RunOp` or `CallFunction` to enable multi-session multiplexing.
3. **Lineage tracking and cost-based rematerialization.** Record producer
   lineage and measured compute cost per handle so the worker drops and
   recomputes cheap derived tensors instead of swapping them.
4. **Graph-aware prefetching and router multiplexing.** Prefetch paged-out
   inputs asynchronously inside `Function` graphs and teach `vxpu-router` to
   overcommit compatible `TensorWorker` sessions onto shared GPUs.

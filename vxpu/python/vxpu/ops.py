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

"""Custom ops for the tensors a graph does not hold.

A model larger than its device keeps its biggest tensors outside the
graph: the mixture-of-experts banks (272 GB of fp4 for
DeepSeek-V4.1-Flash) and the n-gram tables (2 x 98 GB). The exporter
traces calls to the two ops below in their place, so the artifact's
graphs carry the dense model only, and the executor answers the calls
from wherever it placed those tensors: host memory, a memory-mapped
file on local SSD, or another device. The math is the fork's own code
on the same bytes, so the result does not depend on the placement.

Each engine owns what it placed (an External) and makes it the ops'
source only while it runs a graph; the exporter only records the shape
information tracing needs. The two ops that do host work are tagged
cudagraph_unsafe and, for torch.compile, kept out of the compiled graph
(prepare_compile), so CUDA graphs cover the dense segments between.
"""

from collections.abc import Callable, Sequence
import contextlib
import keyword
import threading
import time
from typing import Any, Optional, TypeVar

import torch
from torch._subclasses.fake_tensor import is_fake
from torch.library import custom_op

from . import experts_cpu, kernels, tp_runtime, triton_ops
from .kernels._triton_util import side_stream_context
from .kernels.csa2_attention import validate_csa2_attention_args
from .kernels.fp8_block_indexed_matvec import validate_fp8_block_indexed_matvec_args
from .kernels.fp8_block_linear import (
    DEFAULT_BLOCK_K as _FP8_BLOCK_K,
    DEFAULT_BLOCK_N as _FP8_BLOCK_N,
    validate_fp8_block_linear_args,
)
from .kernels.fused_add_rmsnorm import validate_fused_add_rmsnorm_args
from .kernels.fused_qk_norm_rope import validate_fused_qk_norm_rope_args
from .kernels.gqa_attention import validate_gqa_attention_args
from .kernels.int4_linear import validate_int4_linear_args
from .kernels.int4_moe import validate_int4_moe_args
from .kernels.int4_moe_swiglu import validate_int4_moe_swiglu_args
from .kernels.moe_topk_softmax import validate_moe_topk_softmax_args
from .kernels.paged_gqa_attention import validate_paged_gqa_attention_args
from .kernels.paged_kv_write import validate_paged_kv_write_args
from .plan import Impl, Plan, default_plan, implementation


class External:
    """The tensors one engine placed outside its graphs: the fork's MoE
    module per layer (holding that layer's banks) and the fork's n-gram
    table module per engram layer. Owned by the engine, so they go when
    it goes, and active only while that engine runs a graph (see bound):
    two engines in one process, or a load superseded while in flight,
    never see each other's banks."""

    def __init__(self):
        self.experts = {}
        self.engram = {}
        # host nodes a node server serves: (collection, index) -> RemoteNode
        self.remote_nodes = {}
        # fp8 dense weights dequantized to bf16 on first use on a GPU, keyed
        # by the weight's storage address (see fp8_linear): engine-owned so
        # the copies go with the engine, and shared by its two graphs
        self.bf16 = {}
        # bf16 weights widened to fp32 once where no kernel reads bf16
        # directly (the output head off the Triton path, see head_linear)
        self.f32 = {}
        # the engine's physical plan (plan.Plan): which implementation of
        # each op runs here; ops called with no engine bound use a default
        self.plan = None
        # a telemetry.Recorder while a generate call asked for telemetry
        self.telemetry = None
        # pinned host buffers for the expert op's device crossings in decode
        # (see _to_host and _to_device), reused call to call
        self.pinned = {}

    @staticmethod
    def host_mapping_name(collection: str, index: int) -> str:
        """The canonical name for a host mapping outside the graph."""
        return f"{collection}.{index}"

    def iter_host_mappings(self):
        """Yields (name, tensors, file_backed) for each declared host mapping outside the graph."""
        from . import rehydrate
        for layer, moe in sorted(self.experts.items(), key=lambda kv: kv[0]):
            name = self.host_mapping_name("experts", layer)
            tensors = []
            if moe.expert_table is not None:
                for proj in moe.expert_table.projections.values():
                    tensors.extend(proj.tensors)
            file_backed = any(rehydrate.is_file_backed(t) for t in tensors)
            yield name, tensors, file_backed

        for layer, embed in sorted(self.engram.items(), key=lambda kv: kv[0]):
            name = self.host_mapping_name("engram", layer)
            tensors = [embed.weight, embed.scale]
            file_backed = any(rehydrate.is_file_backed(t) for t in tensors)
            yield name, tensors, file_backed

        for (col, idx) in sorted(self.remote_nodes.keys(), key=lambda k: (k[0], k[1])):
            name = self.host_mapping_name(col, idx)
            yield name, [], False

    def host_mappings(self) -> list["stepgraph_pb2.HostMapping"]:
        """Declared host mappings outside the graph and whether each is file-backed."""
        from . import stepgraph_pb2
        return [
            stepgraph_pb2.HostMapping(name=name, file_backed=file_backed)
            for name, _, file_backed in self.iter_host_mappings()
        ]

    def answer_for(self, collection: str, index: int, local_device: torch.device | None = None) -> "stepgraph_pb2.Answer":
        """Who answers an exchange node for (collection, index)."""
        from . import stepgraph_pb2
        if (collection, index) in self.remote_nodes:
            return stepgraph_pb2.Answer.ANSWER_REMOTE
        if collection == "experts":
            moe = self.experts[index]
            if hasattr(moe, "_vxpu_hot") and moe._vxpu_hot is not None:
                hot = moe._vxpu_hot
                if hot.held_cpu.all():
                    if local_device is not None and all(p.device == local_device for p in hot.pools):
                        return stepgraph_pb2.Answer.ANSWER_GPU_POOL
                    return stepgraph_pb2.Answer.ANSWER_PEER_GPU
        return stepgraph_pb2.Answer.ANSWER_CPU

    def mapping_tensors(self, name: str) -> list[torch.Tensor] | None:
        """Tensors belonging to a named host mapping, or None if the mapping is unknown."""
        for m_name, tensors, _ in self.iter_host_mappings():
            if m_name == name:
                return tensors
        return None

    def release_host_mapping(self, name: str) -> tuple[int | None, int | None, int]:
        """Releases the named host mapping and reports (resident_before, resident_after, errno).

        Raises ValueError if the name does not match any declared host mapping.
        """
        from . import rehydrate
        tensors = self.mapping_tensors(name)
        if tensors is None:
            raise ValueError(f"step plan names unknown host mapping {name!r}")
        ranges = rehydrate.ranges_from_tensors(tensors)
        if not ranges:
            return 0, 0, 0
        resident_before = rehydrate.resident_bytes_ranges(ranges)
        ok, err = rehydrate.release_ranges(ranges)
        resident_after = rehydrate.resident_bytes_ranges(ranges)
        return resident_before, resident_after, err


# layer id -> row width, for shape inference while tracing (set by the exporter)
ENGRAM_DIM = {}

_active = threading.local()


@contextlib.contextmanager
def bound(external):
    """Make `external` what the ops answer from, in this thread, for the
    duration of the block (an engine wraps each graph call)."""
    previous = getattr(_active, "external", None)
    _active.external = external
    try:
        yield
    finally:
        _active.external = previous


def _plan(device_type):
    """The bound engine's plan, or the default plan for device_type."""
    ext = getattr(_active, "external", None)
    plan = getattr(ext, "plan", None) if ext is not None else None
    return plan if plan is not None else default_plan(device_type)


class RemoteNode:
    """A host node served by a node server (nodeserver.py): its host op
    sends the op's tensors to the node's mailbox (address, the server's
    node index) and returns the reply, on the inputs' device."""

    def __init__(self, client, index, address):
        self.client, self.index, self.address = client, index, address

    def __call__(self, *tensors):
        out = self.client.call(self.index, [t.cpu() for t in tensors])
        return out[0].to(tensors[0].device)


def _remote(what, key):
    """The node server that serves what[key], if one does."""
    ext = getattr(_active, "external", None)
    return getattr(ext, "remote_nodes", {}).get((what, key)) if ext is not None else None


def _current(what, key):
    ext = getattr(_active, "external", None)
    table = getattr(ext, what, None) if ext is not None else None
    if table is None or key not in table:
        raise RuntimeError(f"vxpu::{what}: no {what} bound for {key} (the engine binds the artifact's "
                           "external tensors and runs its graphs under ops.bound)")
    return table[key]


def run_moe_experts(
    x_in: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    layer: int,
) -> tuple[torch.Tensor, str | None, int | None]:
    """Runs routed experts for one layer and reports the executed body and row count.

    Returns (output, None, None) when a remote node serves the layer or when
    running on meta tensors, so remote host ops stay unmeasured.
    """
    if x_in.is_meta:  # a graph walked on the meta device (loading, device passes): shape only
        return x_in.new_empty((x_in.shape[0], x_in.shape[1]), dtype=torch.float32), None, None
    remote = _remote("experts", layer)
    if remote is not None:  # a node server holds the layer: its mailbox computes it
        rec = _recorder()
        t0 = time.perf_counter() if rec is not None else 0.0
        y = remote(x_in, weights, indices)
        if rec is not None:
            rec.host_op("moe_experts", impl_ms=(time.perf_counter() - t0) * 1e3, remote_pairs=float(indices.numel()))
            rec.selected_experts(layer, indices.flatten().tolist())
        return y, None, None
    moe = _current("experts", layer)
    host = moe.w1.device if not moe.w1.is_meta else torch.device("cpu")  # meta: the banks are elsewhere
    # decode-sized inputs cross through the engine's pinned buffers; a
    # prefill keeps plain copies (its crossing is noise against its compute,
    # and pinned buffers sized for the longest prompt would stay pinned)
    rows = int(x_in.shape[0])
    crossing = x_in.device.type == "cuda" and host.type == "cpu" and rows <= PINNED_MAX_ROWS
    rec = _recorder()
    t0 = time.perf_counter() if rec is not None else 0.0
    boxes = getattr(moe, "_vxpu_mailboxes", None)
    if boxes is not None and rows <= PINNED_MAX_ROWS:
        impl = _plan(host.type).select("vxpu::moe_experts", host.type, key=f"rows={rows}", moe=moe,
                                       rows=rows, mailboxes=True)
        if impl.fn is _moe_mailboxes:
            return _moe_mailboxes(moe, boxes, x_in, weights, indices, layer, rec, t0, crossing), str(impl.name), rows
    hot = getattr(moe, "_vxpu_hot", None) if crossing else None
    impl = _plan(host.type).select("vxpu::moe_experts", host.type, key=f"rows={rows}", moe=moe, rows=rows,
                                   hot=hot is not None)
    if impl.fn is _moe_gpu_hot:
        return _moe_gpu_hot(moe, hot, x_in, weights, indices, layer, rec, t0), str(impl.name), rows
    if crossing:
        x, w, i = _to_host(x_in, weights, indices)
    else:
        x, w, i = x_in.to(host), weights.to(host), indices.to(host)
    res = getattr(moe, "_vxpu_hot", None)
    if rec is None:
        y = impl.fn(moe, x, w, i)
        if res is not None and res.mover is not None:  # a prefill: the request's selections, while the CPU works
            res.mover.observe(res, i.flatten().tolist())
        out = _to_device(y, x_in.device) if crossing else y.to(x_in.device)
        return out, str(impl.name), rows
    t1 = time.perf_counter()
    y = impl.fn(moe, x, w, i)
    if res is not None and res.mover is not None:
        res.mover.observe(res, i.flatten().tolist())
    t2 = time.perf_counter()
    out = _to_device(y, x_in.device) if crossing else y.to(x_in.device)
    t3 = time.perf_counter()
    # wait_to_host includes waiting for the GPU's preceding work (the copy
    # synchronizes the stream): on the hybrid placement, the CPU idle while
    # the GPU finishes the segment before
    rec.host_op("moe_experts", wait_to_host_ms=(t1 - t0) * 1e3, impl_ms=(t2 - t1) * 1e3, to_device_ms=(t3 - t2) * 1e3)
    rec.selected_experts(layer, i.flatten().tolist())
    return out, str(impl.name), rows


@custom_op("vxpu::moe_experts", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def moe_experts(x_in: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
                layer: int) -> torch.Tensor:
    """The routed experts of `layer` applied to x_in [n, dim] (already
    input-quantized, as the module does), with gate weights and expert
    indices [n, topk]. Returns y [n, dim] float32, what the module's own
    routings return. One token takes the batched routing (gather the
    chosen experts), more take the grouped one (sorted by expert), the
    same choice the exporter made per graph."""
    return run_moe_experts(x_in, weights, indices, layer)[0]


# inputs of up to this many token rows cross through pinned buffers
PINNED_MAX_ROWS = 8


def _recorder():
    """The telemetry recorder of the engine running a graph, if it asked for one."""
    ext = getattr(_active, "external", None)
    return getattr(ext, "telemetry", None) if ext is not None else None


def _cpu_experts(plan, moe=None, **_):
    return plan["kernels"] and experts_cpu.applicable(moe)


@implementation("vxpu::moe_experts", "mailboxes",
                when="decode: each (token, k) pair answered by its expert's owner (the CPU kernels, a GPU pool) and the "
                     "replies summed in k order, so the sum does not depend on where each expert ran (mailboxes.py)",
                applies=lambda plan, rows=0, mailboxes=False, **ctx: mailboxes and rows <= PINNED_MAX_ROWS
                and plan["fused_experts"] and _cpu_experts(plan, **ctx))
def _moe_mailboxes(moe, boxes, x_in, weights, indices, layer, rec, t0, crossing):
    host = _to_host(x_in, weights, indices) if crossing else None
    t1 = time.perf_counter()
    y, counts = boxes.forward(x_in, weights, indices, host_inputs=host)
    t2 = time.perf_counter()
    res = boxes.residency
    selected = indices.flatten().tolist() if (rec is not None or (res is not None and res.mover is not None)) else None
    started = completed = 0
    if res is not None and res.mover is not None:
        started, completed = res.mover.observe(res, selected)
    if rec is not None:
        t3 = time.perf_counter()
        gpu = sum(v for k, v in counts.items() if k not in ("cpu", "remote"))
        rec.host_op("moe_experts", wait_to_host_ms=(t1 - t0) * 1e3, impl_ms=(t2 - t1) * 1e3, to_device_ms=(t3 - t2) * 1e3,
                    gpu_pairs=float(gpu), cpu_pairs=float(counts.get("cpu", 0)),
                    **({"remote_pairs": float(counts["remote"])} if "remote" in counts else {}),
                    **({"moves_started": float(started), "moves_completed": float(completed)} if res and res.mover else {}))
        rec.selected_experts(layer, selected)
    return y


@implementation("vxpu::moe_experts", "gpu-hot+cpu",
                when="a placement holds this layer's hot experts on the GPUs (experts_gpu.py): the token's hot pairs computed "
                     "there on side streams while the CPU kernels compute the cold ones, and the sums added",
                applies=lambda plan, rows=0, hot=False, **ctx: hot and rows <= PINNED_MAX_ROWS and plan["triton"]
                and _cpu_experts(plan, **ctx))
def _moe_gpu_hot(moe, res, x_in, weights, indices, layer, rec, t0):
    dev = x_in.device
    current = torch.cuda.current_stream(dev)
    partial = []
    for pool in res.pools:  # every GPU's share is launched before the host waits for anything
        pool.stream.wait_stream(current)  # the dense work before produces x_in
        with torch.cuda.stream(pool.stream):
            if pool.device == dev:
                x, w, i = x_in, weights, indices
            else:  # a few KB to the other GPU
                x, w, i = (t.to(pool.device, non_blocking=True) for t in (x_in, weights, indices))
            slots = pool.slot_gpu[i - moe.experts_start_idx]
            partial.append((pool, triton_ops.fp4_experts_decode(x, w, slots, pool.w1, pool.s1, pool.w3, pool.s3,
                                                                pool.w2, pool.s2, moe.swiglu_limit)))
    x, w, i = _to_host(x_in, weights, indices)  # the GPUs compute the hot pairs meanwhile
    t1 = time.perf_counter()
    cold = ~res.held_cpu[i - moe.experts_start_idx]
    n_cold = int(cold.sum())
    y_cold = None
    if n_cold:
        fused = _plan("cpu")["fused_experts"]
        if x.shape[0] == 1:  # one token: only its cold pairs reach the CPU kernels
            y_cold = experts_cpu.forward_batched(moe, x, w[cold].view(1, -1), i[cold].view(1, -1), fused=fused)
        else:  # hot pairs weigh 0: h = w * silu(g) * u = 0, so they add exactly nothing
            y_cold = experts_cpu.forward_batched(moe, x, torch.where(cold, w, torch.zeros_like(w)), i, fused=fused)
    t2 = time.perf_counter()
    y = _to_device(y_cold, dev) if y_cold is not None else None
    for pool, y_pool in partial:
        if pool.device == dev:
            current.wait_stream(pool.stream)
            y_pool.record_stream(current)
        else:  # only now does this device's stream wait for the other GPU
            with torch.cuda.stream(pool.stream):
                y_pool = y_pool.to(dev, non_blocking=True)
            current.wait_stream(pool.stream)
            y_pool.record_stream(current)
        y = y_pool if y is None else y + y_pool
    selected = i.flatten().tolist()
    started = completed = 0
    if res.mover is not None:  # after this call's kernels, so a move's unmapping is ordered after them
        started, completed = res.mover.observe(res, selected)
    if rec is not None:
        t3 = time.perf_counter()
        rec.host_op("moe_experts", wait_to_host_ms=(t1 - t0) * 1e3, impl_ms=(t2 - t1) * 1e3, to_device_ms=(t3 - t2) * 1e3,
                    gpu_pairs=float(i.numel() - n_cold), cpu_pairs=float(n_cold),
                    **({"moves_started": float(started), "moves_completed": float(completed)} if res.mover else {}))
        rec.selected_experts(layer, selected)
    return y


# The routed experts' implementations, run on the banks' device: the fused
# fp4 kernels (csrc/; same routings, no dequantized copy), or the module's
# own routings (the reference computation).
@implementation("vxpu::moe_experts", "cpu-fused",
                when="decode (one token), kernels on, fused experts on: one C++ call per layer",
                applies=lambda plan, rows=0, **ctx: rows == 1 and plan["fused_experts"] and _cpu_experts(plan, **ctx))
def _moe_cpu_fused(moe, x, w, i):
    return experts_cpu.forward_batched(moe, x, w, i, fused=True)


@implementation("vxpu::moe_experts", "cpu-three-call",
                when="decode (one token), kernels on, fused experts off: three kernel calls with the module's SwiGLU between",
                applies=lambda plan, rows=0, **ctx: rows == 1 and _cpu_experts(plan, **ctx))
def _moe_cpu_three_call(moe, x, w, i):
    return experts_cpu.forward_batched(moe, x, w, i, fused=False)


@implementation("vxpu::moe_experts", "cpu-grouped",
                when="prefill (several tokens), kernels on: each expert decoded once, torch's GEMM over its tokens",
                applies=lambda plan, rows=0, **ctx: rows > 1 and _cpu_experts(plan, **ctx))
def _moe_cpu_grouped(moe, x, w, i):
    return experts_cpu.forward_grouped(moe, x, w, i)


@implementation("vxpu::moe_experts", "reference",
                when="the module's own routings (batched for one token, grouped for more)", reference=True)
def _moe_reference(moe, x, w, i):
    return moe._forward_batched(x, w, i) if x.shape[0] == 1 else moe._forward_grouped(x, w, i)


def _pinned(name, like):
    """A pinned host tensor shaped and typed like `like`, kept by the bound
    engine (the op has already required one) and reused call to call;
    regrown when a call needs more, at most PINNED_MAX_ROWS rows."""
    table = _active.external.pinned
    nbytes = like.numel() * like.element_size()
    buf = table.get(name)
    if buf is None or buf.numel() < nbytes:
        buf = table[name] = torch.empty(max(nbytes, 1 << 16), dtype=torch.uint8, pin_memory=True)
    return buf[:nbytes].view(like.dtype).view(like.shape)


def _to_host(x_in, weights, indices):
    """The expert op's three inputs to the host with one synchronize:
    three asynchronous copies into pinned buffers, then the stream waits
    once. Three .to("cpu") calls are three synchronizing pageable copies,
    about 28 us a layer against about 13."""
    out = []
    for name, t in (("x", x_in), ("w", weights), ("i", indices)):
        host = _pinned(name, t)
        host.copy_(t, non_blocking=True)
        out.append(host)
    torch.cuda.current_stream(x_in.device).synchronize()
    return tuple(out)


def _to_device(y, device):
    """The result back without blocking: staged in a pinned buffer and
    copied asynchronously on the current stream. The buffer is reused by
    the next call only after that call's input copy has synchronized the
    same stream, by which point this copy has completed."""
    host = _pinned("y", y)
    host.copy_(y)
    return host.to(device, non_blocking=True)


@moe_experts.register_fake
def _(x_in, weights, indices, layer):
    return x_in.new_empty((x_in.shape[0], x_in.shape[1]), dtype=torch.float32)


def run_engram_rows(
    indices: torch.Tensor,
    table: int,
) -> tuple[torch.Tensor, str | None, int | None]:
    """Runs one n-gram table lookup and reports the executed body name.

    Returns (output, None, None) when a remote node serves the table or when
    running on meta tensors, so remote host ops stay unmeasured.
    """
    if indices.is_meta:
        out = indices.new_empty(tuple(indices.shape) + (ENGRAM_DIM[table],), dtype=torch.bfloat16)
        return out, None, None
    remote = _remote("engram", table)
    if remote is not None:  # a node server holds the table
        rec = _recorder()
        t0 = time.perf_counter() if rec is not None else 0.0
        out = remote(indices)
        if rec is not None:
            rec.host_op("engram_rows", total_ms=(time.perf_counter() - t0) * 1e3)
        return out, None, None
    embed = _current("engram", table)
    host = embed.weight.device
    impl = _plan(host.type).select("vxpu::engram_rows", host.type, embed=embed)
    rec = _recorder()
    if rec is None:
        return impl.fn(embed, indices.to(host)).to(indices.device), str(impl.name), None
    t0 = time.perf_counter()
    out = impl.fn(embed, indices.to(host)).to(indices.device)
    rec.host_op("engram_rows", total_ms=(time.perf_counter() - t0) * 1e3)
    return out, str(impl.name), None


@custom_op("vxpu::engram_rows", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def engram_rows(indices: torch.Tensor, table: int) -> torch.Tensor:
    """The rows of n-gram table `table` for hash ids `indices`, dequantized
    to bf16 [..., dim], what the module's lookup returns."""
    return run_engram_rows(indices, table)[0]


@implementation("vxpu::engram_rows", "host-file",
                when="kernels on: the rows read straight from the checkpoint file with io_uring (or pread fallback); "
                     "dequantized as the module does",
                applies=lambda plan, embed=None, **_: plan["kernels"] and kernels.available() and getattr(embed, "file_backed", None) is not None)
def _engram_file(embed, indices):
    k = kernels.load()
    mask = (indices < embed.vocab_start_idx) | (indices >= embed.vocab_end_idx)
    local = (indices - embed.vocab_start_idx).masked_fill(mask, 0)
    fb = embed.file_backed
    values, scales = k.gather_table_rows(
        fb.fd, fb.weight_offset, fb.weight_row_bytes,
        fb.scale_offset, fb.scale_row_bytes, fb.rows, local)
    if fb.weight_dtype != values.dtype:
        values = values.view(fb.weight_dtype)
    if fb.scale_dtype != scales.dtype:
        scales = scales.view(fb.scale_dtype)
    values = values.float().unflatten(-1, (-1, embed.block_size)) * scales.float().unsqueeze(-1)
    values = values.flatten(-2).to(torch.bfloat16)
    return values.masked_fill(mask.unsqueeze(-1), 0)


@implementation("vxpu::engram_rows", "host-parallel",
                when="kernels on: the rows gathered by the kernel threads, so a table memory-mapped from SSD reads a "
                     "step's rows concurrently (one page fault per thread, not one after another); dequantized as the "
                     "module does",
                applies=lambda plan, embed=None, **_: plan["kernels"] and kernels.load() is not None and getattr(embed, "file_backed", None) is None)
def _engram_parallel(embed, indices):
    k = kernels.load()
    mask = (indices < embed.vocab_start_idx) | (indices >= embed.vocab_end_idx)
    local = (indices - embed.vocab_start_idx).masked_fill(mask, 0)
    # the module's lookup with its two F.embedding gathers made concurrent;
    # the arithmetic is the module's, so the rows are bit-identical
    values = k.gather_rows(embed.weight, local)
    scales = k.gather_rows(embed.scale, local)
    values = values.float().unflatten(-1, (-1, embed.block_size)) * scales.float().unsqueeze(-1)
    values = values.flatten(-2).to(torch.bfloat16)
    return values.masked_fill(mask.unsqueeze(-1), 0)


@implementation("vxpu::engram_rows", "host-lookup",
                when="the module's own lookup, on the table's device (RAM or a memory-mapped file)", reference=True)
def _engram_lookup(embed, indices):
    if getattr(embed, "file_backed", None) is not None:
        raise RuntimeError("this n-gram table is read from its checkpoint file and needs the CPU kernels")
    return embed.lookup(indices)


@engram_rows.register_fake
def _(indices, table):
    return indices.new_empty(tuple(indices.shape) + (ENGRAM_DIM[table],), dtype=torch.bfloat16)


@custom_op("vxpu::fp8_linear", mutates_args=())  # pure tensor work on every device: capturable
def fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The fork's fp8 linear: x [..., K] bf16, weight [N, K] fp8 with
    [N/32, K/32] e8m0 block scales -> [..., N] in x's dtype. The
    activation is quantized per 32-block (the fork's act_quant) as the
    reference does; on the CPU the fused kernel reads the fp8 weight once
    (one token: a GEMV per row; more: decode once and GEMM); on a GPU a
    bf16 copy of the weight, made once and kept while memory allows
    (_bf16_weight); elsewhere the fork's own fp8_gemm."""
    if x.is_meta:
        return x.new_empty(tuple(x.shape[:-1]) + (weight.shape[0],))
    return select("vxpu::fp8_linear", x, weight, scale).fn(x, weight, scale)


def _fp8_linear_context(x, weight, scale):
    rows = x.numel() // x.shape[-1]
    return x.device.type, f"{rows}x{x.shape[-1]}->{weight.shape[0]}", {"rows": rows}


@implementation("vxpu::fp8_linear", "cpu-kernel",
                when="kernels on: the fused kernel reads the fp8 weight once and quantizes the activation itself",
                applies=lambda plan, **_: plan["kernels"] and kernels.load() is not None)
def _fp8_linear_cpu(x, weight, scale):
    K = x.shape[-1]
    y = kernels.load().fp8_linear(x.reshape(-1, K).contiguous().to(torch.bfloat16), weight, scale)
    return y.reshape(tuple(x.shape[:-1]) + (weight.shape[0],)).to(x.dtype)


# inputs up to this many rows take the fp8 GEMV on a GPU; longer ones the
# bf16 copy and a GEMM (the GEMV reads the weight once per row)
FP8_GEMV_MAX_ROWS = 4


# On a GPU the reference expands the fp8 weight to fp32 on every call, about
# 15x the cost of the matmul. The quantized activation is exact in bf16, and
# one Triton kernel computes it (the aten version is a dozen kernels). A
# decode step's few rows then go through the fp8 GEMV, which reads the fp8
# weight and its scales directly; longer inputs use a bf16 copy of the
# weight (fp8 values times a power-of-two block scale are exact in bf16),
# dequantized once and kept, and torch's GEMM.
@implementation("vxpu::fp8_linear", "gpu-fp8-gemv",
                when=f"Triton, at most {4} rows (decode): the activation quantized by one kernel, the fp8 weight read directly",
                applies=lambda plan, rows=0, **_: plan["triton"] and rows <= FP8_GEMV_MAX_ROWS)
def _fp8_linear_gemv(x, weight, scale, tk=triton_ops):
    xf = tk.act_quant_dequant(x)
    y = tk.fp8_gemv(xf.reshape(-1, xf.shape[-1]), weight, scale)
    return y.reshape(tuple(x.shape[:-1]) + (weight.shape[0],)).to(x.dtype)


@implementation("vxpu::fp8_linear", "gpu-bf16-copy",
                when="longer inputs (prefill), or no Triton: torch's GEMM over a bf16 copy of the weight, made once and "
                     "kept while memory allows")
def _fp8_linear_bf16(x, weight, scale):
    if triton_ops.available():
        xf = triton_ops.act_quant_dequant(x)
    else:
        ds, ka = _fork_kernels()
        K = x.shape[-1]
        xq, xs = ka.act_quant(x, ds.fp8_block_size, ds.scale_fmt, ds.scale_dtype)
        xf = (xq.to(torch.bfloat16).unflatten(-1, (K // 32, 32)) * xs.to(torch.bfloat16).unsqueeze(-1)).flatten(-2)
    return torch.nn.functional.linear(xf, _bf16_weight(weight, scale)).to(x.dtype)


@implementation("vxpu::fp8_linear", "reference",
                when="the fork's act_quant and fp8_gemm (aten)", reference=True)
def _fp8_linear_reference(x, weight, scale):
    ds, ka = _fork_kernels()
    xq, xs = ka.act_quant(x, ds.fp8_block_size, ds.scale_fmt, ds.scale_dtype)
    return ka.fp8_gemm(xq, xs, weight, scale, ds.scale_dtype, ds.fp8_block_size).to(x.dtype)


def _fork_kernels():
    from .deepseek_v41 import _fork
    ds = _fork()
    import kernel_aten as ka
    return ds, ka


@custom_op("vxpu::fp8_grouped_linear", mutates_args=())  # pure tensor work: capturable
def fp8_grouped_linear(o: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The fork's grouped output projection (wo_a): o [b, s, g, d], already
    on the fp8 grid, times a block-diagonal fp8 weight [g * r, d] with
    [g * r / 32, d / 32] e8m0 block scales -> [b, s, g, r] in o's dtype.
    The reference dequantizes the whole weight and runs an einsum on every
    call. On a GPU a decode step's rows take the fp8 GEMV (the weight read
    once, as fp8) and longer inputs the bf16 copy and an einsum; elsewhere
    the fork's own computation (bit-identical)."""
    *lead, g, d = o.shape
    if o.is_meta:
        return o.new_empty(tuple(lead) + (g, weight.shape[0] // g))
    return select("vxpu::fp8_grouped_linear", o, weight, scale).fn(o, weight, scale)


def _grouped_context(o, weight, scale):
    *lead, g, d = o.shape
    r = weight.shape[0] // g
    rows = o.numel() // (g * d)
    return o.device.type, f"{rows}x{g}x{d}->{g}x{r}", {"rows": rows}


@implementation("vxpu::fp8_grouped_linear", "gpu-fp8-gemv",
                when="Triton, at most 4 rows (decode): the grouped fp8 GEMV, the weight read once as fp8",
                applies=lambda plan, rows=0, **_: plan["triton"] and rows <= FP8_GEMV_MAX_ROWS)
def _grouped_gemv(o, weight, scale, tk=triton_ops):
    *lead, g, d = o.shape
    r = weight.shape[0] // g
    rows = o.numel() // (g * d)
    y = tk.fp8_gemv(o.reshape(rows, g * d), weight, scale, group_rows=r, out_dtype=o.dtype)
    return y.reshape(tuple(lead) + (g, r))


@implementation("vxpu::fp8_grouped_linear", "gpu-bf16-copy",
                when="Triton, longer inputs (prefill): an einsum over the cached bf16 copy",
                applies=lambda plan, **_: plan["triton"])
def _grouped_bf16(o, weight, scale):
    *lead, g, d = o.shape
    r = weight.shape[0] // g
    return torch.einsum("bsgd,grd->bsgr", o, _bf16_weight(weight, scale).view(g, r, d)).contiguous()


@implementation("vxpu::fp8_grouped_linear", "reference",
                when="the fork's dequantize and einsum", reference=True)
def _grouped_reference(o, weight, scale):
    *lead, g, d = o.shape
    r = weight.shape[0] // g
    from .deepseek_v41 import _fork
    w = _fork()._dequantized(weight, scale).view(g, r, d)
    return torch.einsum("bsgd,grd->bsgr", o, w).contiguous()


@fp8_grouped_linear.register_fake
def _(o, weight, scale):
    *lead, g, d = o.shape
    return o.new_empty(tuple(lead) + (g, weight.shape[0] // g))


def _bf16_weight(weight, scale):
    """weight [N, K] fp8 with [N/32, K/32] e8m0 block scales as bf16 (exact),
    cached in the active engine's External when there is one and the copy
    leaves enough device memory free (_may_cache_bf16). A weight that is
    not cached is dequantized again on its next call: slower, but an
    engine whose fp8 weights fit always runs."""
    ext = getattr(_active, "external", None)
    key = (weight.untyped_storage().data_ptr(), weight.storage_offset(), tuple(weight.shape))
    if ext is not None and key in ext.bf16:
        return ext.bf16[key]
    N, K = weight.shape
    w = (weight.to(torch.bfloat16).view(N // 32, 32, K // 32, 32)
         * scale.to(torch.bfloat16).view(N // 32, 1, K // 32, 1)).view(N, K)
    if ext is not None and _may_cache_bf16(ext, w):
        ext.bf16[key] = w
    return w


def _may_cache_bf16(ext, w):
    """Whether to keep w (a bf16 copy just made): the copies double the
    dense weights' footprint, which is the difference between fitting a
    card and not. The plan's bf16_weight_cache=False never keeps them;
    otherwise a copy is kept while free device memory (the driver's plus
    torch's reserved-but-unused) stays above the plan's headroom. The first
    refusal is reported once (and noted in the plan); later weights keep
    the per-call path."""
    plan = _plan(w.device.type)
    if not plan["bf16_weight_cache"]:
        return False
    if not w.is_cuda:
        return True
    headroom = int(plan["bf16_cache_headroom_gb"] * 1e9)
    free, _ = torch.cuda.mem_get_info(w.device)
    free += torch.cuda.memory_reserved(w.device) - torch.cuda.memory_allocated(w.device)
    if free >= headroom:
        return True
    if not getattr(ext, "bf16_full", False):
        ext.bf16_full = True
        held = sum(t.numel() * t.element_size() for t in ext.bf16.values())
        msg = (f"bf16 weight cache stopped at {held / 1e9:.1f} GB ({len(ext.bf16)} weights): less than "
               f"{headroom / 1e9:.1f} GB of device memory would remain; the other fp8 linears dequantize per call")
        print(f"[vxpu] {msg}", flush=True)
        plan.note(msg)
    return False


@custom_op("vxpu::hc_sinkhorn", mutates_args=())
def hc_sinkhorn(mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, hc_mult: int,
                sinkhorn_iters: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The fork's hyper-connection mixing (hc_split_sinkhorn): pre, post and
    the doubly stochastic comb from the mixes. One Triton kernel on a GPU;
    the fork's own function everywhere else (so the CPU is bit-identical)."""
    impl = select("vxpu::hc_sinkhorn", mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
    return impl.fn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


def _sinkhorn_context(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    return mixes.device.type, f"tokens={mixes.numel() // mixes.shape[-1]} hc={hc_mult}", {"hc_mult": hc_mult}


@implementation("vxpu::hc_sinkhorn", "gpu-triton",
                when="Triton, power-of-two width: one kernel per call, the matrix in registers",
                applies=lambda plan, hc_mult=0, **_: plan["triton"] and triton_ops.hc_split_sinkhorn_supported(hc_mult))
def _sinkhorn_triton(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps, tk=triton_ops):
    return tk.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


@implementation("vxpu::hc_sinkhorn", "reference",
                when="the fork's hc_split_sinkhorn (aten)", reference=True)
def _sinkhorn_reference(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    from .deepseek_v41 import _fork
    _fork()
    import kernel_aten as ka
    pre, post, comb = ka.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
    return pre.contiguous(), post.contiguous(), comb.contiguous()  # outputs must not alias the input


@hc_sinkhorn.register_fake
def _(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    lead = tuple(mixes.shape[:-1])
    new = mixes.new_empty
    return (new(lead + (hc_mult,), dtype=torch.float32), new(lead + (hc_mult,), dtype=torch.float32),
            new(lead + (hc_mult, hc_mult), dtype=torch.float32))


@fp8_linear.register_fake
def _(x, weight, scale):
    return x.new_empty(tuple(x.shape[:-1]) + (weight.shape[0],))

@custom_op("vxpu::head_linear", mutates_args=())  # pure tensor work: capturable
def head_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The output head: x [..., K] times weight [N, K] transposed, in fp32
    (the fork's F.linear(x.float(), weight) with its fp32 weight), for a
    weight held in the checkpoint's bf16. Widening bf16 to fp32 is exact,
    so the products are the reference's; on a GPU one Triton kernel reads
    the bf16 bytes and accumulates in fp32 (a different summation order:
    equal to fp32 rounding), elsewhere torch's fp32 linear over an fp32
    copy of the weight, widened once and kept by the engine, as it held
    the fork's fp32 weight before (bit-identical)."""
    if x.is_meta:
        return x.new_empty(tuple(x.shape[:-1]) + (weight.shape[0],), dtype=torch.float32)
    return _call_head(select("vxpu::head_linear", x, weight).fn, x, weight)


def _call_head(fn, x, weight):
    """head_linear's implementations take the rows as one [rows, K] matrix."""
    return fn(x.reshape(-1, x.shape[-1]), weight).reshape(tuple(x.shape[:-1]) + (weight.shape[0],))


def _head_context(x, weight):
    rows = x.numel() // x.shape[-1]
    dtype_name = str(weight.dtype).removeprefix("torch.")
    return (x.device.type, f"{rows}x{x.shape[-1]}->{weight.shape[0]} {dtype_name}",
            {"rows": rows, "dtype": weight.dtype})


@implementation("vxpu::head_linear", "gpu-triton-bf16",
                when="Triton, bf16 weight, at most 8 rows: reads the bf16 weight, accumulates in fp32",
                applies=lambda plan, rows=0, dtype=None, **_: plan["triton"] and dtype == torch.bfloat16 and rows <= 8)
def _head_triton(x2, weight, tk=triton_ops):
    return tk.linear_f32(x2, weight)


@implementation("vxpu::head_linear", "f32-copy",
                when="torch's fp32 linear over an fp32 copy of the weight, widened once and kept (the fork's computation)",
                reference=True)
def _head_f32(x2, weight):
    return torch.nn.functional.linear(x2.float(), _f32_weight(weight))


def _f32_weight(weight):
    """weight widened to fp32 once, kept in the active engine's External
    (keyed by storage address, like the bf16 copies); without an engine
    bound, widened for this call only."""
    if weight.dtype == torch.float32:
        return weight
    ext = getattr(_active, "external", None)
    key = (weight.untyped_storage().data_ptr(), weight.storage_offset(), tuple(weight.shape))
    if ext is not None and key in ext.f32:
        return ext.f32[key]
    w = weight.float()
    if ext is not None:
        ext.f32[key] = w
    return w


@head_linear.register_fake
def _(x, weight):
    return x.new_empty(tuple(x.shape[:-1]) + (weight.shape[0],), dtype=torch.float32)


# ---------------------------------------------------------------------------
# rotary: rotary embedding for interleaved complex pairs

@custom_op("vxpu::rotary", mutates_args=())
def rotary(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate adjacent element pairs in x by the angles encoded in freqs_cis
    (complex64). Accepts [b, s, d] and [b, s, h, d]; freqs_cis has angles
    either [s, d/2] (shared by every row) or [b, s, d/2] (one position per row).
    inverse conjugates the rotation. The reference implementation uses the fork's
    complex arithmetic; on CUDA the gpu-triton implementation rotates interleaved
    pairs in registers via a Triton kernel, lowered through vxpu_triton::rotary."""
    if x.is_meta:
        return torch.empty_like(x)
    return select("vxpu::rotary", x, freqs_cis, inverse).fn(x, freqs_cis, inverse)


def _rotary_context(x, freqs_cis, inverse=False):
    shape = "x".join(str(d) for d in x.shape)
    inv = " inv" if inverse else ""
    return x.device.type, f"{shape}{inv}", {}


@implementation("vxpu::rotary", "gpu-triton",
                when="Triton kernel: interleaved pairs rotated in registers",
                applies=lambda plan, **_: plan["triton"])
def _rotary_triton(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False, tk: Any = triton_ops) -> torch.Tensor:
    c = freqs_cis.real
    s = -freqs_cis.imag if inverse else freqs_cis.imag
    return tk.rotary(x, c, s)


@implementation("vxpu::rotary", "reference",
                when="the fork's complex arithmetic", reference=True)
def _rotary_reference(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    if x.ndim not in (3, 4):
        raise ValueError(f"rotary: x must have rank 3 [b, s, d] or 4 [b, s, h, d], got {x.ndim} {tuple(x.shape)}")
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"rotary: x last dimension ({d}) must be even")
    b = x.shape[0]
    s = x.shape[1]
    D = d // 2
    if freqs_cis.shape != (s, D) and freqs_cis.shape != (b, s, D):
        raise ValueError(
            f"rotary: x {tuple(x.shape)} needs freqs_cis [{s}, {D}] or [{b}, {s}, {D}], "
            f"got freqs_cis {tuple(freqs_cis.shape)}"
        )
    x_c = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    rows = x_c.size(0) if freqs_cis.ndim == 3 else 1
    if x_c.ndim == 3:
        freqs_cis = freqs_cis.view(rows, x_c.size(1), x_c.size(-1))
    else:
        freqs_cis = freqs_cis.view(rows, x_c.size(1), 1, x_c.size(-1))
    return torch.view_as_real(x_c * freqs_cis).flatten(-2).to(x.dtype)


@rotary.register_fake
def _(x, freqs_cis, inverse=False):
    return torch.empty_like(x)


@custom_op("vxpu::allreduce", mutates_args=())
def allreduce(buffers: torch.Tensor) -> torch.Tensor:
    """Sums rank partial results across buffers.

    buffers: tensor of shape [ranks, ...] containing each rank's partial.
    Returns the elementwise sum across ranks in buffers.dtype.
    """
    return select("vxpu::allreduce", buffers).fn(buffers)


def _allreduce_context(buffers: torch.Tensor) -> tuple[str, str, dict[str, Any]]:
    ranks = buffers.shape[0]
    shape = "x".join(str(d) for d in buffers.shape)
    return buffers.device.type, shape, {"ranks": ranks}


@implementation("vxpu::allreduce", "reference",
                when="sums rank partials in rank order with fp32 accumulation rounded once (the reference)",
                reference=True)
def _allreduce_reference(buffers: torch.Tensor) -> torch.Tensor:
    """The reference sum in rank order with fp32 accumulation rounded once."""
    ranks = buffers.shape[0]
    if ranks <= 1:
        return buffers[0].clone() if ranks == 1 else buffers.new_empty(buffers.shape[1:])
    acc = buffers[0].float()
    for r in range(1, ranks):
        acc = acc + buffers[r].float()
    return acc.to(buffers.dtype)


@allreduce.register_fake
def _(buffers: torch.Tensor) -> torch.Tensor:
    return buffers.new_empty(buffers.shape[1:])


@custom_op("vxpu::tp_all_reduce_sum", mutates_args=())  # functional collective: capturable
def tp_all_reduce_sum(
    x: torch.Tensor,
    prefetch_w0: Optional[torch.Tensor] = None,
    prefetch_w1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sums x elementwise across all active tensor-parallel worker ranks.

    Returns an unaliased copy of x when world_size == 1 or no tensor-parallel
    process group is active. Optional prefetch_w0 and prefetch_w1 warm
    downstream CUDA weights into L2 cache on a side stream during symmetric-
    memory all-reduce.
    """
    if x.is_meta:
        return torch.empty_like(x)
    return tp_runtime.all_reduce_sum(x, prefetch_w0=prefetch_w0, prefetch_w1=prefetch_w1)


@tp_all_reduce_sum.register_fake
def _(
    x: torch.Tensor,
    prefetch_w0: Optional[torch.Tensor] = None,
    prefetch_w1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    del prefetch_w0, prefetch_w1
    return torch.empty_like(x)


@custom_op("vxpu::tp_all_gather", mutates_args=())  # functional collective: capturable
def tp_all_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Gathers x across all active tensor-parallel worker ranks along dim.

    Returns an unaliased copy of x when world_size == 1 or no tensor-parallel
    process group is active.
    """
    return tp_runtime.all_gather(x, dim)


@tp_all_gather.register_fake
def _(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x.new_empty(tp_runtime.all_gather_shape(x, dim))


# ---------------------------------------------------------------------------
# int4_linear: packed 4-bit quantized linear projection (group-wise affine)

@custom_op("vxpu::int4_linear", mutates_args=())  # pure tensor work on every device: capturable
def int4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
) -> torch.Tensor:
    """Computes a packed 4-bit quantized linear projection with per-group scales and zero points.

    Expects x [..., K], qweight [K // 8, N] (int32 packing 8 unsigned 4-bit values along K in
    little-endian nibble order), scales [K // group_size, N], and qzeros [K // group_size, N // 8]
    (int32 packing 8 unsigned 4-bit zero points along N in little-endian nibble order). Returns
    [..., N] in x.dtype using float32 accumulation.
    """
    _, N, _, _ = validate_int4_linear_args(x, qweight, scales, qzeros)
    if x.is_meta:
        return x.new_empty(tuple(x.shape[:-1]) + (N,))
    return select("vxpu::int4_linear", x, qweight, scales, qzeros).fn(x, qweight, scales, qzeros)


def _dequant_int4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    K: int,
    N: int,
    n_groups: int,
    group_size: int,
) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    q = ((qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(n_groups, group_size, N)
    z = ((qzeros.unsqueeze(2) >> shifts.view(1, 1, 8)) & 0xF).reshape(n_groups, 1, N)
    return ((q - z).to(torch.float32) * scales.unsqueeze(1).to(torch.float32)).reshape(K, N)


def _dequant_int4_batched(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    K: int,
    N: int,
    n_groups: int,
    group_size: int,
) -> torch.Tensor:
    batch = qweight.shape[0]
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    q = ((qweight.unsqueeze(2) >> shifts.view(1, 1, 8, 1)) & 0xF).reshape(batch, n_groups, group_size, N)
    z = ((qzeros.unsqueeze(3) >> shifts.view(1, 1, 1, 8)) & 0xF).reshape(batch, n_groups, 1, N)
    return ((q - z).to(torch.float32) * scales.unsqueeze(2).to(torch.float32)).reshape(batch, K, N)


@implementation(
    "vxpu::int4_linear",
    "reference",
    when="unpacks 4-bit weights and zero points, dequantizes with per-group scales, and multiplies in float32",
    reference=True,
)
def _int4_linear_reference(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
) -> torch.Tensor:
    K, N, n_groups, group_size = validate_int4_linear_args(x, qweight, scales, qzeros)
    w = _dequant_int4(qweight, scales, qzeros, K, N, n_groups, group_size)
    y = torch.matmul(x.reshape(-1, K).to(torch.float32), w)
    return y.reshape(tuple(x.shape[:-1]) + (N,)).to(x.dtype)


@int4_linear.register_fake
def _(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
) -> torch.Tensor:
    _, N, _, _ = validate_int4_linear_args(x, qweight, scales, qzeros)
    return x.new_empty(tuple(x.shape[:-1]) + (N,))


# ---------------------------------------------------------------------------
# int4_moe: fused top-k grouped 4-bit SwiGLU MoE expert block


@custom_op("vxpu::int4_moe", mutates_args=())  # pure tensor work on every device: capturable
def int4_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
    down_qweight: torch.Tensor,
    down_scales: torch.Tensor,
    down_qzeros: torch.Tensor,
) -> torch.Tensor:
    """Computes a top-k grouped packed 4-bit SwiGLU MoE block.

    Accepts activations x [..., K], routing indices topk_ids [..., top_k],
    routing weights topk_weights [..., top_k], and E stacked packed 4-bit
    expert projections (gate/up K -> I and down I -> K) in the vxpu::int4_linear
    layout. Returns [..., K] in x.dtype using float32 accumulation.
    """
    validate_int4_moe_args(
        x,
        topk_ids,
        topk_weights,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        down_qweight,
        down_scales,
        down_qzeros,
    )
    if x.is_meta:
        return x.new_empty(x.shape)
    return select(
        "vxpu::int4_moe",
        x,
        topk_ids,
        topk_weights,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        down_qweight,
        down_scales,
        down_qzeros,
    ).fn(
        x,
        topk_ids,
        topk_weights,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        down_qweight,
        down_scales,
        down_qzeros,
    )


@implementation(
    "vxpu::int4_moe",
    "reference",
    when="loops over active experts, unpacks 4-bit gate/up/down weights, applies SwiGLU, and sums weighted outputs in float32",
    reference=True,
)
def _int4_moe_reference(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
    down_qweight: torch.Tensor,
    down_scales: torch.Tensor,
    down_qzeros: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    E, K, I, top_k, n_groups_k, group_size_k, n_groups_i, group_size_i = validate_int4_moe_args(
        x,
        topk_ids,
        topk_weights,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        down_qweight,
        down_scales,
        down_qzeros,
    )
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    if M == 0:
        return x.new_empty(x.shape)

    ids2 = topk_ids.reshape(M, top_k)
    weights2 = topk_weights.reshape(M, top_k).to(torch.float32)

    if tk is not None or x.device.type == "xla":
        # Use static-shape gathers during lowering and on XLA so AOTInductor,
        # CUDA graph capture, and OpenXLA compile without host synchronization.
        flat_ids = ids2.reshape(-1).to(torch.int64)
        w_gate = _dequant_int4_batched(
            torch.index_select(gate_qweight, 0, flat_ids),
            torch.index_select(gate_scales, 0, flat_ids),
            torch.index_select(gate_qzeros, 0, flat_ids),
            K,
            I,
            n_groups_k,
            group_size_k,
        )
        w_up = _dequant_int4_batched(
            torch.index_select(up_qweight, 0, flat_ids),
            torch.index_select(up_scales, 0, flat_ids),
            torch.index_select(up_qzeros, 0, flat_ids),
            K,
            I,
            n_groups_k,
            group_size_k,
        )
        x_exp = x2.to(torch.float32).unsqueeze(1).expand(M, top_k, K).reshape(M * top_k, 1, K)
        h = torch.nn.functional.silu(torch.bmm(x_exp, w_gate)) * torch.bmm(x_exp, w_up)
        w_down = _dequant_int4_batched(
            torch.index_select(down_qweight, 0, flat_ids),
            torch.index_select(down_scales, 0, flat_ids),
            torch.index_select(down_qzeros, 0, flat_ids),
            I,
            K,
            n_groups_i,
            group_size_i,
        )
        pair_out = torch.bmm(h, w_down).reshape(M, top_k, K)
        y = (pair_out * weights2.unsqueeze(-1)).sum(dim=1)
        return y.reshape(x.shape).to(x.dtype)

    pair_out = torch.empty((M, top_k, K), dtype=torch.float32, device=x.device)

    active_experts: list[int] = torch.unique(ids2).tolist()
    for e in active_experts:
        if e < 0 or e >= E:
            raise ValueError(f"int4_moe: expert index {e} out of range [0, {E})")
        tok_idx, k_idx = (ids2 == e).nonzero(as_tuple=True)
        w_gate = _dequant_int4(gate_qweight[e], gate_scales[e], gate_qzeros[e], K, I, n_groups_k, group_size_k)
        w_up = _dequant_int4(up_qweight[e], up_scales[e], up_qzeros[e], K, I, n_groups_k, group_size_k)
        w_down = _dequant_int4(down_qweight[e], down_scales[e], down_qzeros[e], I, K, n_groups_i, group_size_i)

        x_e = x2[tok_idx].to(torch.float32)
        h = torch.nn.functional.silu(torch.matmul(x_e, w_gate)) * torch.matmul(x_e, w_up)
        pair_out[tok_idx, k_idx] = torch.matmul(h, w_down)

    y = (pair_out * weights2.unsqueeze(-1)).sum(dim=1)
    return y.reshape(x.shape).to(x.dtype)


@int4_moe.register_fake
def _(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
    down_qweight: torch.Tensor,
    down_scales: torch.Tensor,
    down_qzeros: torch.Tensor,
) -> torch.Tensor:
    validate_int4_moe_args(
        x,
        topk_ids,
        topk_weights,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        down_qweight,
        down_scales,
        down_qzeros,
    )
    return x.new_empty(x.shape)


# ---------------------------------------------------------------------------
# int4_moe_swiglu: fused top-k grouped 4-bit MoE gate+up+SiLU-multiply


@custom_op("vxpu::int4_moe_swiglu", mutates_args=())  # pure tensor work on every device: capturable
def int4_moe_swiglu(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
) -> torch.Tensor:
    """Computes fused top-k grouped packed 4-bit MoE gate, up, and SiLU-multiply.

    Accepts activations x [..., K], routing indices topk_ids [..., top_k], and E
    stacked packed 4-bit expert gate and up projections (K -> I) in the
    vxpu::int4_linear layout. Returns silu(x @ W_gate) * (x @ W_up) with shape
    [..., top_k, I] in x.dtype using float32 accumulation.
    """
    _, _, I, _, _, _ = validate_int4_moe_swiglu_args(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
    )
    if x.is_meta:
        return x.new_empty(tuple(topk_ids.shape) + (I,))
    return select(
        "vxpu::int4_moe_swiglu",
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
    ).fn(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
    )


@implementation(
    "vxpu::int4_moe_swiglu",
    "reference",
    when="loops over active experts, unpacks 4-bit gate and up weights, and computes silu(gate) * up in float32",
    reference=True,
)
def _int4_moe_swiglu_reference(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    E, K, I, top_k, n_groups_k, group_size_k = validate_int4_moe_swiglu_args(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
    )
    out_shape = tuple(topk_ids.shape) + (I,)
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    if M == 0:
        return x.new_empty(out_shape)

    ids2 = topk_ids.reshape(M, top_k)

    if tk is not None or x.device.type == "xla":
        flat_ids = ids2.reshape(-1).to(torch.int64)
        w_gate = _dequant_int4_batched(
            torch.index_select(gate_qweight, 0, flat_ids),
            torch.index_select(gate_scales, 0, flat_ids),
            torch.index_select(gate_qzeros, 0, flat_ids),
            K,
            I,
            n_groups_k,
            group_size_k,
        )
        w_up = _dequant_int4_batched(
            torch.index_select(up_qweight, 0, flat_ids),
            torch.index_select(up_scales, 0, flat_ids),
            torch.index_select(up_qzeros, 0, flat_ids),
            K,
            I,
            n_groups_k,
            group_size_k,
        )
        x_exp = x2.to(torch.float32).unsqueeze(1).expand(M, top_k, K).reshape(M * top_k, 1, K)
        pair_out = torch.nn.functional.silu(torch.bmm(x_exp, w_gate)) * torch.bmm(x_exp, w_up)
        return pair_out.reshape(out_shape).to(x.dtype)

    pair_out = torch.empty((M, top_k, I), dtype=torch.float32, device=x.device)

    active_experts: list[int] = torch.unique(ids2).tolist()
    for e in active_experts:
        if e < 0 or e >= E:
            raise ValueError(f"int4_moe_swiglu: expert index {e} out of range [0, {E})")
        tok_idx, k_idx = (ids2 == e).nonzero(as_tuple=True)
        w_gate = _dequant_int4(gate_qweight[e], gate_scales[e], gate_qzeros[e], K, I, n_groups_k, group_size_k)
        w_up = _dequant_int4(up_qweight[e], up_scales[e], up_qzeros[e], K, I, n_groups_k, group_size_k)
        x_e = x2[tok_idx].to(torch.float32)
        pair_out[tok_idx, k_idx] = torch.nn.functional.silu(torch.matmul(x_e, w_gate)) * torch.matmul(x_e, w_up)

    return pair_out.reshape(out_shape).to(x.dtype)


@int4_moe_swiglu.register_fake
def _(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
) -> torch.Tensor:
    _, _, I, _, _, _ = validate_int4_moe_swiglu_args(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
    )
    return x.new_empty(tuple(topk_ids.shape) + (I,))


# ---------------------------------------------------------------------------
# fp8_block_indexed_matvec: indexed block-scaled FP8 matvec for MoE decode


@custom_op("vxpu::fp8_block_indexed_matvec", mutates_args=())  # pure tensor work on every device: capturable
def fp8_block_indexed_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    """Computes indexed block-scaled FP8 matvec for MoE decode.

    Multiplies each row x[m] against weight[indices[m]] dequantized by block
    scales weight_scale_inv[indices[m]] with float32 accumulation, returning
    shape (M, N) in x.dtype.
    """
    _, N, _, _, _ = validate_fp8_block_indexed_matvec_args(
        x, weight, weight_scale_inv, indices, block_n, block_k
    )
    if x.is_meta:
        return x.new_empty((x.shape[0], N))
    return select(
        "vxpu::fp8_block_indexed_matvec", x, weight, weight_scale_inv, indices, block_n, block_k
    ).fn(x, weight, weight_scale_inv, indices, block_n, block_k)


def _fp8_block_indexed_matvec_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> tuple[str, str, dict[str, Any]]:
    M, K = x.shape[0], x.shape[1]
    E, N = weight.shape[0], weight.shape[1]
    return x.device.type, f"{M}x{K}->{N} e={E} bn={block_n} bk={block_k}", {"rows": M}


@implementation(
    "vxpu::fp8_block_indexed_matvec",
    "reference",
    when="gathers selected expert FP8 weights, applies float32 block scales, and computes float32 matvec",
    reference=True,
)
def _fp8_block_indexed_matvec_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    E, N, K, sn, sk = validate_fp8_block_indexed_matvec_args(
        x, weight, weight_scale_inv, indices, block_n, block_k
    )
    if x.shape[0] == 0:
        return x.new_empty((0, N))
    idx = indices.to(torch.int64).clamp(0, E - 1)
    w = torch.index_select(weight, 0, idx).to(torch.float32)
    s = torch.index_select(weight_scale_inv, 0, idx).to(torch.float32)
    if N % block_n == 0 and K % block_k == 0:
        w = (w.reshape(-1, sn, block_n, sk, block_k) * s.reshape(-1, sn, 1, sk, 1)).reshape(-1, N, K)
    else:
        s_full = s.repeat_interleave(block_n, dim=1)[:, :N, :].repeat_interleave(block_k, dim=2)[:, :, :K]
        w = w * s_full
    return torch.bmm(w, x.to(torch.float32).unsqueeze(-1)).squeeze(-1).to(x.dtype)


@fp8_block_indexed_matvec.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    _, N, _, _, _ = validate_fp8_block_indexed_matvec_args(
        x, weight, weight_scale_inv, indices, block_n, block_k
    )
    return x.new_empty((x.shape[0], N))


# ---------------------------------------------------------------------------
# fused_add_rmsnorm: fused residual addition and RMSNorm


@custom_op("vxpu::fused_add_rmsnorm", mutates_args=())  # pure tensor work on every device: capturable
def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes hidden = x + residual and normed = rmsnorm(hidden, weight, eps).

    Returns (normed, hidden) with the same shape and dtype as x.
    """
    validate_fused_add_rmsnorm_args(x, residual, weight, eps)
    if x.is_meta:
        return x.new_empty(x.shape), x.new_empty(x.shape)
    return select("vxpu::fused_add_rmsnorm", x, residual, weight, eps).fn(x, residual, weight, eps)


@implementation(
    "vxpu::fused_add_rmsnorm",
    "reference",
    when="adds residual in input dtype then applies float32 RMSNorm and weight scaling",
    reference=True,
)
def _fused_add_rmsnorm_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_fused_add_rmsnorm_args(x, residual, weight, eps)
    hidden = x + residual
    xf = hidden.to(torch.float32)
    normed = weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(hidden.dtype)
    return normed, hidden


@fused_add_rmsnorm.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_fused_add_rmsnorm_args(x, residual, weight, eps)
    return x.new_empty(x.shape), x.new_empty(x.shape)


# ---------------------------------------------------------------------------
# fused_qk_norm_rope: fused per-head QK RMSNorm and rotate-half RoPE


@custom_op("vxpu::fused_qk_norm_rope", mutates_args=())  # pure tensor work on every device: capturable
def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies per-head RMSNorm to q and k followed by rotate-half RoPE with cos and sin.

    Expects q [B, S, Hq, D], k [B, S, Hkv, D], q_weight [D], k_weight [D], and
    cos/sin [S, D], [1, S, D], or [B, S, D]. Returns (q_out, k_out) matching input shapes.
    """
    validate_fused_qk_norm_rope_args(q, k, q_weight, k_weight, cos, sin, eps)
    if q.is_meta:
        return q.new_empty(q.shape), k.new_empty(k.shape)
    return select("vxpu::fused_qk_norm_rope", q, k, q_weight, k_weight, cos, sin, eps).fn(
        q, k, q_weight, k_weight, cos, sin, eps
    )


def _fused_qk_norm_rope_context(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[str, str, dict[str, Any]]:
    b, s, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    hkv = int(k.shape[2])
    return q.device.type, f"{b}x{s}x{hq}+{hkv}x{d}", {"rows": b * s}


@implementation(
    "vxpu::fused_qk_norm_rope",
    "reference",
    when="applies float32 per-head RMSNorm to Q and K then rotate-half rotary embeddings",
    reference=True,
)
def _fused_qk_norm_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, d = validate_fused_qk_norm_rope_args(q, k, q_weight, k_weight, cos, sin, eps)
    qf = q.to(torch.float32)
    qn = q_weight * (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).to(q.dtype)
    kf = k.to(torch.float32)
    kn = k_weight * (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).to(k.dtype)
    half = d // 2
    c = cos.unsqueeze(-2)
    s = sin.unsqueeze(-2)
    q_out = (qn * c) + (torch.cat((-qn[..., half:], qn[..., :half]), dim=-1) * s)
    k_out = (kn * c) + (torch.cat((-kn[..., half:], kn[..., :half]), dim=-1) * s)
    return q_out, k_out


@fused_qk_norm_rope.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_fused_qk_norm_rope_args(q, k, q_weight, k_weight, cos, sin, eps)
    return q.new_empty(q.shape), k.new_empty(k.shape)


@custom_op("vxpu::moe_topk_softmax", mutates_args=())
def moe_topk_softmax(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fp32 softmax, deterministic top-k expert selection, and optional weight renormalization.

    Takes router logits with shape [..., E], selects the top_k experts per row with
    lowest-index tie-breaking, optionally divides selected weights by their sum, and
    returns (topk_weights [..., top_k] in logits.dtype, topk_ids [..., top_k] in int64).
    """
    validate_moe_topk_softmax_args(logits, top_k, renormalize)
    if logits.is_meta:
        out_shape = tuple(logits.shape[:-1]) + (top_k,)
        return (
            logits.new_empty(out_shape),
            logits.new_empty(out_shape, dtype=torch.int64),
        )
    impl = select("vxpu::moe_topk_softmax", logits, top_k, renormalize)
    return impl.fn(logits, top_k, renormalize)


@implementation(
    "vxpu::moe_topk_softmax",
    "reference",
    when="fp32 softmax, stable descending top-k selection, and optional renormalization",
    reference=True,
)
def _moe_topk_softmax_reference(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_moe_topk_softmax_args(logits, top_k, renormalize)
    probs = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    weights = sorted_probs[..., :top_k]
    indices = sorted_ids[..., :top_k]
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(logits.dtype).contiguous(), indices.to(torch.int64).contiguous()


@moe_topk_softmax.register_fake
def _(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_moe_topk_softmax_args(logits, top_k, renormalize)
    out_shape = tuple(logits.shape[:-1]) + (top_k,)
    return (
        logits.new_empty(out_shape),
        logits.new_empty(out_shape, dtype=torch.int64),
    )


# ---------------------------------------------------------------------------
# gqa_attention: grouped-query causal attention over static KV caches


@custom_op("vxpu::gqa_attention", mutates_args=())  # pure tensor work on every device: capturable
def gqa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Computes causal grouped-query attention over static KV caches.

    Accepts queries q [B, Hq, M, D], static caches k_cache and v_cache
    [B, Hkv, S_max, D], per-token cache positions [M], and attention scale.
    Query m attends to cache entries j <= cache_position[m]. Returns [B, Hq, M, D]
    in q.dtype.
    """
    validate_gqa_attention_args(q, k_cache, v_cache, cache_position, scale)
    if q.is_meta:
        return q.new_empty(q.shape)
    return select("vxpu::gqa_attention", q, k_cache, v_cache, cache_position, scale).fn(
        q, k_cache, v_cache, cache_position, scale
    )


def _gqa_attention_context(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> tuple[str, str, dict[str, Any]]:
    bsz, hq, seq_len, head_dim = q.shape
    hkv = int(k_cache.shape[1])
    s_max = int(k_cache.shape[2])
    rows = bsz * seq_len
    return (
        q.device.type,
        f"{bsz}x{seq_len} hq={hq} hkv={hkv} d={head_dim} kv={s_max}",
        {"rows": rows, "head_dim": int(head_dim)},
    )


@implementation(
    "vxpu::gqa_attention",
    "reference",
    when="builds the causal mask from cache_position and calls PyTorch scaled_dot_product_attention with GQA enabled",
    reference=True,
)
def _gqa_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    validate_gqa_attention_args(q, k_cache, v_cache, cache_position, scale)
    s_max = k_cache.shape[2]
    positions = torch.arange(s_max, device=q.device, dtype=cache_position.dtype)
    attn_mask = (positions.unsqueeze(0) <= cache_position.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    return torch.nn.functional.scaled_dot_product_attention(
        q,
        k_cache,
        v_cache,
        attn_mask=attn_mask,
        scale=scale,
        enable_gqa=q.shape[1] != k_cache.shape[1],
    ).contiguous()


@gqa_attention.register_fake
def _(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    validate_gqa_attention_args(q, k_cache, v_cache, cache_position, scale)
    return q.new_empty(q.shape)


# ---------------------------------------------------------------------------
# csa2_attention: DeepSeek-V4.1 sink-augmented CSA2 attention core


@custom_op("vxpu::csa2_attention", mutates_args=())  # pure tensor work on every device: capturable
def csa2_attention(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float,
) -> torch.Tensor:
    """Computes sink-augmented CSA2 attention over shared single-head KV rows."""
    validate_csa2_attention_args(q, rows, valid, attn_sink, scale)
    if q.is_meta:
        return q.new_empty(q.shape)
    return select("vxpu::csa2_attention", q, rows, valid, attn_sink, scale).fn(q, rows, valid, attn_sink, scale)


def _csa2_attention_context(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float,
) -> tuple[str, str, dict[str, Any]]:
    bsz, seq_len, num_heads, head_dim = q.shape
    ctx: dict[str, Any] = {"head_dim": int(head_dim)}
    if type(bsz) is int and type(seq_len) is int:
        ctx["rows"] = bsz * seq_len
    return q.device.type, f"{bsz}x{seq_len} h={num_heads} t={rows.shape[2]} d={head_dim}", ctx


@implementation(
    "vxpu::csa2_attention",
    "reference",
    when="computes float32 sink-augmented attention over shared KV rows matching DeepSeekV41Attention",
    reference=True,
)
def _csa2_attention_reference(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float,
) -> torch.Tensor:
    bsz, seq_len, num_heads, t_len, _ = validate_csa2_attention_args(q, rows, valid, attn_sink, scale)
    if (type(bsz) is int and bsz == 0) or (type(seq_len) is int and seq_len == 0):
        return q.new_empty(q.shape)
    if type(t_len) is int and t_len == 0:
        return torch.zeros_like(q)
    rows_f = rows.float()
    scores = torch.einsum("bmhd,bmtd->bmht", q.float(), rows_f) * scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, num_heads, 1)
    smax = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    safe_smax = torch.where(torch.isneginf(smax), 0.0, smax)
    p = torch.exp(scores - safe_smax)
    denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink - safe_smax)
    safe_denom = torch.where(denom > 0.0, denom, 1.0)
    num = torch.einsum("bmht,bmtd->bmhd", p, rows_f)
    return torch.where(denom > 0.0, num / safe_denom, 0.0).to(q.dtype)


@csa2_attention.register_fake
def _(q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float) -> torch.Tensor:
    validate_csa2_attention_args(q, rows, valid, attn_sink, scale)
    return q.new_empty(q.shape)


# ---------------------------------------------------------------------------
# paged_kv_write: scatter new K/V tokens into physical KV page pools


@custom_op("vxpu::paged_kv_write", mutates_args=("k_pool", "v_pool"))
def paged_kv_write(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
) -> None:
    """Scatters K and V tokens into physical KV page pool slots.

    Writes k and v [B, Hkv, M, D] into k_pool and v_pool
    [num_pages, Hkv, page_size, D] at physical page block_table[b, pos // page_size]
    and slot pos % page_size for each pos in cache_position [M]. Entries with
    pos < 0, pos >= max_blocks * page_size, or an out-of-range physical page
    index are skipped without modifying the pools.
    """
    validate_paged_kv_write_args(k, v, k_pool, v_pool, block_table, cache_position)
    if k.is_meta:
        return
    select("vxpu::paged_kv_write", k, v, k_pool, v_pool, block_table, cache_position).fn(
        k, v, k_pool, v_pool, block_table, cache_position
    )


def _paged_kv_write_context(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
) -> tuple[str, str, dict[str, Any]]:
    bsz, hkv, seq_len, head_dim = k.shape
    page_size = int(k_pool.shape[2])
    max_blocks = int(block_table.shape[1])
    return (
        k.device.type,
        f"{bsz}x{seq_len} hkv={hkv} d={head_dim} ps={page_size} blocks={max_blocks}",
        {"rows": bsz * seq_len, "head_dim": int(head_dim)},
    )


@implementation(
    "vxpu::paged_kv_write",
    "reference",
    when="computes physical page and slot indices from block_table and cache_position and writes K/V into the pools",
    reference=True,
)
def _paged_kv_write_reference(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
) -> None:
    bsz, hkv, seq_len, num_pages, page_size, max_blocks, head_dim = validate_paged_kv_write_args(
        k, v, k_pool, v_pool, block_table, cache_position
    )
    if seq_len == 0:
        return
    s_cap = max_blocks * page_size
    pos = cache_position.to(torch.int64)
    pos_valid = (pos >= 0) & (pos < s_cap)
    safe_pos = torch.where(pos_valid, pos, 0)
    block_idx = torch.div(safe_pos, page_size, rounding_mode="floor")
    slot_idx = torch.remainder(safe_pos, page_size)
    phys_pages = block_table[:, block_idx].to(torch.int64)
    slot_2d = slot_idx.unsqueeze(0).expand_as(phys_pages)
    valid = pos_valid.unsqueeze(0) & (phys_pages >= 0) & (phys_pages < num_pages)

    # Route invalid entries to (page=0, slot=0) without dynamic shapes (so make_fx/export stay static),
    # then deterministically restore (0, 0) or apply the valid write targeting (0, 0) so invalid
    # entries can never clobber either the previous value or a valid write at (0, 0).
    old_k0 = k_pool[0, :, 0, :].clone()
    old_v0 = v_pool[0, :, 0, :].clone()
    safe_phys = torch.where(valid, phys_pages, 0)
    safe_slot = torch.where(valid, slot_2d, 0)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    valid_4d = valid.unsqueeze(-1).unsqueeze(-1)
    k_pool[safe_phys, :, safe_slot, :] = torch.where(valid_4d, k_t, old_k0.view(1, 1, hkv, head_dim))
    v_pool[safe_phys, :, safe_slot, :] = torch.where(valid_4d, v_t, old_v0.view(1, 1, hkv, head_dim))

    targets_zero = (valid & (safe_phys == 0) & (safe_slot == 0)).reshape(-1)
    has_zero = targets_zero.any()
    flat_idx = torch.arange(bsz * seq_len, device=k.device, dtype=torch.int64)
    last_zero_idx = torch.where(targets_zero, flat_idx, -1).max().clamp(min=0).unsqueeze(0)
    k_flat = k_t.reshape(bsz * seq_len, hkv, head_dim)
    v_flat = v_t.reshape(bsz * seq_len, hkv, head_dim)
    k_pool[0, :, 0, :] = torch.where(has_zero, k_flat.index_select(0, last_zero_idx).squeeze(0), old_k0)
    v_pool[0, :, 0, :] = torch.where(has_zero, v_flat.index_select(0, last_zero_idx).squeeze(0), old_v0)


@paged_kv_write.register_fake
def _(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
) -> None:
    validate_paged_kv_write_args(k, v, k_pool, v_pool, block_table, cache_position)


# ---------------------------------------------------------------------------
# paged_gqa_attention: grouped-query causal attention over paged KV pools


@custom_op("vxpu::paged_gqa_attention", mutates_args=())  # pure tensor work on every device: capturable
def paged_gqa_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Computes causal grouped-query attention over paged KV pools.

    Accepts queries q [B, Hq, M, D], page pools k_pool and v_pool
    [num_pages, Hkv, page_size, D], per-sequence block_table [B, max_blocks],
    per-token cache_position [M], and positive attention scale. Query m attends
    to logical KV positions j <= cache_position[m]; query rows with
    cache_position[m] < 0 return zeros. Returns [B, Hq, M, D] in q.dtype.
    """
    validate_paged_gqa_attention_args(q, k_pool, v_pool, block_table, cache_position, scale)
    if q.is_meta:
        return q.new_empty(q.shape)
    return select("vxpu::paged_gqa_attention", q, k_pool, v_pool, block_table, cache_position, scale).fn(
        q, k_pool, v_pool, block_table, cache_position, scale
    )


def _paged_gqa_attention_context(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> tuple[str, str, dict[str, Any]]:
    bsz, hq, seq_len, head_dim = q.shape
    hkv, page_size = int(k_pool.shape[1]), int(k_pool.shape[2])
    max_blocks = int(block_table.shape[1])
    return (
        q.device.type,
        f"{bsz}x{seq_len} hq={hq} hkv={hkv} d={head_dim} ps={page_size} blocks={max_blocks}",
        {"rows": bsz * seq_len, "head_dim": int(head_dim)},
    )


@implementation(
    "vxpu::paged_gqa_attention",
    "reference",
    when="gathers logical KV entries through block_table, masks beyond cache_position, and calls PyTorch SDPA with GQA",
    reference=True,
)
def _paged_gqa_attention_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    bsz, hq, hkv, seq_len, num_pages, page_size, max_blocks, head_dim = validate_paged_gqa_attention_args(
        q, k_pool, v_pool, block_table, cache_position, scale
    )
    if seq_len == 0:
        return q.new_empty(q.shape)
    s_cap = max_blocks * page_size
    positions = torch.arange(s_cap, device=q.device, dtype=cache_position.dtype)
    active_tok = (positions <= cache_position.max()).view(1, 1, s_cap, 1)
    phys = block_table.to(torch.int64).clamp(0, num_pages - 1)
    k = k_pool[phys].permute(0, 2, 1, 3, 4).reshape(bsz, hkv, s_cap, head_dim)
    v = v_pool[phys].permute(0, 2, 1, 3, 4).reshape(bsz, hkv, s_cap, head_dim)
    zero = torch.zeros((), dtype=k.dtype, device=k.device)
    k = torch.where(active_tok, k, zero)
    v = torch.where(active_tok, v, zero)
    row_valid = (cache_position >= 0).view(1, 1, seq_len, 1)
    attn_mask = (positions.unsqueeze(0) <= cache_position.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    # Unmask slot 0 for negative-position rows so SDPA softmax avoids 0/0 NaNs, then zero those rows.
    safe_attn_mask = attn_mask | (~row_valid & (positions.view(1, 1, 1, s_cap) == 0))
    out = torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=safe_attn_mask,
        scale=scale,
        enable_gqa=hq != hkv,
    )
    return torch.where(row_valid, out, zero).contiguous()


@paged_gqa_attention.register_fake
def _(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    validate_paged_gqa_attention_args(q, k_pool, v_pool, block_table, cache_position, scale)
    return q.new_empty(q.shape)


# ---------------------------------------------------------------------------
# fp8_block_linear: block-scaled float8_e4m3fn dense linear with float32 weight_scale_inv


@custom_op("vxpu::fp8_block_linear", mutates_args=())  # pure tensor work on every device: capturable
def fp8_block_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = _FP8_BLOCK_N,
    block_k: int = _FP8_BLOCK_K,
    side_stream: bool = False,
) -> torch.Tensor:
    """Computes y = x @ dequant(weight, weight_scale_inv).T + bias for block-scaled FP8 weights.

    Expects x (..., K) in bfloat16/float16/float32, weight (N, K) in float8_e4m3fn,
    weight_scale_inv (ceil(N / block_n), ceil(K / block_k)) in float32, optional bias (N,),
    and positive block_n, block_k. Returns (..., N) with dtype matching x. When
    ``side_stream`` is True on CUDA, runs on the cached per-device side stream so
    main-stream ops can overlap until a consumer calls ``wait_side_stream``.
    """
    _, N = validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    if x.is_meta:
        return x.new_empty(tuple(x.shape[:-1]) + (N,))
    return select(
        "vxpu::fp8_block_linear", x, weight, weight_scale_inv, bias, block_n, block_k, side_stream
    ).fn(x, weight, weight_scale_inv, bias, block_n, block_k, side_stream)


@implementation(
    "vxpu::fp8_block_linear",
    "reference",
    when="dequantizes block-scaled float8_e4m3fn weight in float32 and computes matmul + optional bias",
    reference=True,
)
def _fp8_block_linear_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = _FP8_BLOCK_N,
    block_k: int = _FP8_BLOCK_K,
    side_stream: bool = False,
) -> torch.Tensor:
    K, N = validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    out_shape = tuple(x.shape[:-1]) + (N,)
    use_side = side_stream and not is_fake(x)
    main_stream = torch.cuda.current_stream(x.device) if (use_side and x.is_cuda) else None
    stream_ctx = side_stream_context(x.device) if use_side else contextlib.nullcontext()
    with stream_ctx as side:
        if side is not None:
            for tensor in (x, weight, weight_scale_inv, bias):
                if tensor is not None:
                    tensor.record_stream(side)
        x2 = x.reshape(-1, K)
        sn, sk = int(weight_scale_inv.shape[0]), int(weight_scale_inv.shape[1])
        if N % block_n == 0 and K % block_k == 0:
            w_f32 = (
                weight.to(torch.float32).reshape(sn, block_n, sk, block_k)
                * weight_scale_inv.reshape(sn, 1, sk, 1)
            ).reshape(N, K)
        else:
            scale = (
                weight_scale_inv.repeat_interleave(block_n, dim=0)[:N, :]
                .repeat_interleave(block_k, dim=1)[:, :K]
            )
            w_f32 = weight.to(torch.float32) * scale
        y = torch.matmul(x2.to(torch.float32), w_f32.t())
        if bias is not None:
            y = y + bias.to(torch.float32)
        out = y.to(x.dtype).reshape(out_shape)
        if side is not None and main_stream is not None:
            out.record_stream(main_stream)
    return out


@fp8_block_linear.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = _FP8_BLOCK_N,
    block_k: int = _FP8_BLOCK_K,
    side_stream: bool = False,
) -> torch.Tensor:
    del side_stream
    _, N = validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    return x.new_empty(tuple(x.shape[:-1]) + (N,))


def _fp8_block_linear_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = _FP8_BLOCK_N,
    block_k: int = _FP8_BLOCK_K,
    side_stream: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    del side_stream
    rows: int | torch.SymInt = x.numel() // x.shape[-1]
    ctx: dict[str, Any] = {"rows": rows} if type(rows) is int else {}
    return x.device.type, f"{rows}x{x.shape[-1]}->{weight.shape[0]}", ctx


@implementation("vxpu::read", "reference",
                when="reads every byte into registers and sums to a scalar", reference=True)
def _read_reference(x):
    return x.to(torch.int64).sum()


def _read_context(x):
    return x.device.type, f"bytes={x.numel()}", {"bytes": x.numel()}


def _moe_context(x_in, weights, indices, layer):
    rows = x_in.shape[0] if x_in.dim() > 1 else 1
    return x_in.device.type, f"rows={rows}", {"rows": rows, "layer": layer}


def _engram_context(indices, table):
    return indices.device.type, f"table={table}", {"table": table}


class NoTensorContextError(ValueError):
    """Raised by default_context when an op call has no tensor argument."""


def default_context(*args: Any) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and row count from the primary activation tensor."""
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.ndim >= 1 and arg.shape[-1] > 0:
                rows = arg.numel() // arg.shape[-1]
                shape = f"{rows}x{arg.shape[-1]}"
            else:
                rows = arg.numel()
                shape = "x".join(str(d) for d in arg.shape)
            return arg.device.type, shape, {"rows": rows}
    raise NoTensorContextError("cannot derive selection context without a tensor argument")


# Per-op overrides for ops whose selection context cannot be derived from
# the leading dimensions of the primary activation tensor (default_context);
# and, where it is not fn(*args), how the op calls the implementation.
SELECTION: dict[str, Callable[..., tuple[str, str, dict[str, Any]]]] = {
    "vxpu::fp8_linear": _fp8_linear_context,
    "vxpu::fp8_block_linear": _fp8_block_linear_context,
    "vxpu::fp8_grouped_linear": _grouped_context,
    "vxpu::fp8_block_indexed_matvec": _fp8_block_indexed_matvec_context,
    "vxpu::fused_qk_norm_rope": _fused_qk_norm_rope_context,
    "vxpu::gqa_attention": _gqa_attention_context,
    "vxpu::csa2_attention": _csa2_attention_context,
    "vxpu::paged_kv_write": _paged_kv_write_context,
    "vxpu::paged_gqa_attention": _paged_gqa_attention_context,
    "vxpu::hc_sinkhorn": _sinkhorn_context,
    "vxpu::head_linear": _head_context,
    "vxpu::rotary": _rotary_context,
    "vxpu::read": _read_context,
    "vxpu::moe_experts": _moe_context,
    "vxpu::engram_rows": _engram_context,
    "vxpu::allreduce": _allreduce_context,
}
CALL = {"vxpu::head_linear": _call_head}

_F = TypeVar("_F", bound=Callable[..., Any])
_OPS: dict[str, Any] = {}


def _parse_vxpu_op_name(op: str) -> str:
    """Validates a 'vxpu::<name>' op name and returns its short attribute name."""
    prefix = "vxpu::"
    if not op.startswith(prefix):
        raise ValueError(f"expected op name 'vxpu::<name>', got {op!r}")
    short = op[len(prefix):]
    if not short or not short.isidentifier() or keyword.iskeyword(short):
        raise ValueError(f"invalid op name {op!r}: {short!r} is not a valid attribute name")
    return short


def register_op(
    op: str,
    *,
    mutates_args: str | Sequence[str] = (),
    device_types: str | Sequence[str] | None = None,
    schema: str | None = None,
    tags: Sequence[torch.Tag] | None = None,
) -> Callable[[Callable[..., Any]], Any]:
    """Defines a torch custom op and exposes it as vxpu.ops.<name>."""
    short = _parse_vxpu_op_name(op)

    def bind(fn: Callable[..., Any]) -> Any:
        if short in _OPS or short in globals():
            raise ValueError(f"{op} is already registered on vxpu.ops")
        op_def = custom_op(
            op,
            mutates_args=mutates_args,
            device_types=device_types,
            schema=schema,
            tags=tags,
        )(fn)
        _OPS[short] = op_def
        return op_def

    return bind


def register_fake(op: str) -> Callable[[_F], _F]:
    """Registers a fake-tensor implementation for op with torch.library."""
    _parse_vxpu_op_name(op)

    def bind(fn: _F) -> _F:
        torch.library.register_fake(op, fn)
        return fn

    return bind


def register_context(op: str) -> Callable[[_F], _F]:
    """Registers a custom selection context extractor for op in SELECTION."""
    _parse_vxpu_op_name(op)

    def bind(extractor: _F) -> _F:
        if op in SELECTION:
            raise ValueError(f"selection context for {op} is already registered")
        SELECTION[op] = extractor
        return extractor

    return bind


def __getattr__(name: str) -> Any:
    """Resolves custom ops self-registered by kernel packages."""
    op = _OPS.get(name)
    if op is not None:
        return op
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Lists module attributes including self-registered custom ops."""
    return sorted(set(globals()) | set(_OPS))


def context(op: str, *args: Any) -> tuple[str, str, dict[str, Any]]:
    """Returns (device_type, shape_key, ctx) for an op call, falling back to default_context."""
    extractor = SELECTION.get(op)
    if extractor is not None:
        return extractor(*args)
    return default_context(*args)


def select(
    op: str,
    *args: Any,
    plan: Plan | None = None,
    device_type: str | None = None,
    **extra: Any,
) -> Impl:
    """Returns the implementation to use for this op call.

    Dispatches with tensors when running eager ops, or with fake tensors
    when lowering a graph. Defaults to the plan of the bound engine."""
    arg_device_type, key, ctx = context(op, *args)
    target_device = device_type or arg_device_type
    return (plan or _plan(target_device)).select(op, target_device, key=key, **ctx, **extra)


def call(op, fn, *args):
    """op's result from implementation fn, as the op itself calls it."""
    return CALL[op](fn, *args) if op in CALL else fn(*args)


@custom_op("vxpu::host_embedding", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def host_embedding(
    weight: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int = -1,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> torch.Tensor:
    """Gathers rows from a host-resident embedding table and moves the result to indices' device."""
    target_device = indices.device
    cpu_weight = weight if weight.device.type == "cpu" else weight.detach().to(device="cpu")
    cpu_indices = indices if indices.device.type == "cpu" else indices.detach().to(device="cpu")
    out = torch.ops.aten.embedding.default(
        cpu_weight, cpu_indices, padding_idx, scale_grad_by_freq, sparse
    )
    return out if target_device.type == "cpu" else out.to(device=target_device)


@host_embedding.register_fake
def _host_embedding_fake(
    weight: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int = -1,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> torch.Tensor:
    del padding_idx, scale_grad_by_freq, sparse
    return indices.new_empty((*indices.shape, weight.shape[1]), dtype=weight.dtype)


torch._dynamo.disallow_in_graph(torch.ops.vxpu.host_embedding)
torch._dynamo.disallow_in_graph(torch.ops.vxpu.host_embedding.default)


@custom_op("vxpu::host_bf16_indexed_matvec", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def host_bf16_indexed_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Computes indexed BF16 expert matvecs on a host-resident weight bank and returns the result on x's device."""
    target_device = x.device
    cpu_x = x if x.device.type == "cpu" else x.detach().to(device="cpu")
    cpu_weight = weight if weight.device.type == "cpu" else weight.detach().to(device="cpu")
    cpu_indices = (
        expert_indices
        if expert_indices.device.type == "cpu"
        else expert_indices.detach().to(device="cpu")
    )
    out: torch.Tensor = torch.ops.vxpu.bf16_indexed_matvec.default(cpu_x, cpu_weight, cpu_indices)
    return out if target_device.type == "cpu" else out.to(device=target_device)


@host_bf16_indexed_matvec.register_fake
def _host_bf16_indexed_matvec_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], expert_indices.shape[1], weight.shape[1]), dtype=x.dtype)


torch._dynamo.disallow_in_graph(torch.ops.vxpu.host_bf16_indexed_matvec)
torch._dynamo.disallow_in_graph(torch.ops.vxpu.host_bf16_indexed_matvec.default)


@custom_op("vxpu::host_fp4_indexed_matvec", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def host_fp4_indexed_matvec(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Computes indexed FP4 expert matvecs on host-resident weight and scale banks and returns the result on x's device."""
    target_device = x.device
    cpu_x = x if x.device.type == "cpu" else x.detach().to(device="cpu")
    cpu_weight = (
        packed_weight
        if packed_weight.device.type == "cpu"
        else packed_weight.detach().to(device="cpu")
    )
    cpu_scale = scale if scale.device.type == "cpu" else scale.detach().to(device="cpu")
    cpu_indices = (
        expert_indices
        if expert_indices.device.type == "cpu"
        else expert_indices.detach().to(device="cpu")
    )
    out: torch.Tensor = torch.ops.vxpu.fp4_indexed_matvec.default(
        cpu_x, cpu_weight, cpu_scale, cpu_indices
    )
    return out if target_device.type == "cpu" else out.to(device=target_device)


@host_fp4_indexed_matvec.register_fake
def _host_fp4_indexed_matvec_fake(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    del scale
    return x.new_empty((x.shape[0], expert_indices.shape[1], packed_weight.shape[1]), dtype=x.dtype)


torch._dynamo.disallow_in_graph(torch.ops.vxpu.host_fp4_indexed_matvec)
torch._dynamo.disallow_in_graph(torch.ops.vxpu.host_fp4_indexed_matvec.default)

kernels.discover()

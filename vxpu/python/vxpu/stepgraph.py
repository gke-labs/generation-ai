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

"""The whole decode step in one CUDA graph, host ops through mailboxes (#372).

With the decode step running through SegmentRunner and run_segment
(segment_runner.py) and its dense segments compiled as AOTInductor
packages (aoti.py), every dense node is native code that a CUDA graph
can capture. What still breaks a step into pieces is the host ops:
without capture, Python waits for the GPU before each host op, runs it,
and launches the next segment after, and the GPU waits for Python in
between (on DeepSeek-V4.1-Flash, 43 dense segments take 20.7 ms a step
in the engine and 11.3 ms replayed back to back, #277).

Here a host op is a mailbox inside the graph instead:

  GPU   copy the node's inputs into pinned host inboxes, then write 1 to
        the node's to-CPU flag (cuStreamWriteValue32, a system-wide fence
        first), then wait for its from-CPU flag to be 1
        (cuStreamWaitValue32), clear it, and copy the reply from the
        pinned outbox into the consumers' inboxes on the GPU
  CPU   the step host, a native thread (csrc/node_server.cpp, #409),
        waits for each host node's to-CPU flag in turn, clears it, runs
        the node on the pinned inputs, writes the reply into the pinned
        outbox, then sets the from-CPU flag. A node the engine keeps runs
        as its native package (nodes.py: the host op lowered to the
        native kernels, its residents passed by address), one a node
        server holds through the native client (nodeserver.py): no
        Python between the GPU's flag and the reply

So a decode step is one graph replay: the GPU runs the dense segments
and blocks on the host ops' flags itself; Python launches the step and
waits for its end. The flags and buffers have fixed addresses and fixed
values, so the same graph replays every step.

Hot experts (a placement's GPU pools, experts_gpu.py) take part too. An
experts node whose layer has a pool on the engine's GPU runs the pool's
kernels inside the graph, on a forked stream, while the CPU worker
answers the pairs no GPU holds; a pool on another GPU runs in that GPU's
own graph, replayed alongside, with nothing in host memory: the engine's
GPU copies the node's inputs straight into an inbox on the other GPU and
writes a flag in that GPU's memory; the other GPU, waiting on the flag,
computes, copies its per-pair replies straight back and writes a flag in
the engine's GPU's memory. The engine's graph then takes each
pair's reply from whoever holds the expert and sums them in k order, as
the mailboxes do (mailboxes.py). The step host answers such a node's
other pairs with nodes.py's cold lowering, reading the pools' slot maps
in place.

The first decode step after a load runs through SegmentRunner.run_and_capture
(executing every segment via run_segment and snapshotting exchange-node shapes,
dtypes, and indices); the second step captures the CUDA graph and replays it;
later steps replay. Telemetry records the host ops from the step host's clock
(when it saw each flag, when the reply was ready, when it raised the flag back)
after the step, and the steps; the segments' own times, which only a
segment-by-segment run can take, are left out.
"""

import ctypes
import gc
import os
import tempfile
from typing import Any, Callable
import weakref

from google.protobuf.message import DecodeError
import torch

from . import aoti, dataflow, kernels, nodes, stepgraph_pb2, triton_ops
from .physplan import check_binary_path

# When VXPU_PHASE_TRACE is set, the step graph stamps the device global timer on each
# node stream at node start and end. The stamps cycle across eight steps round-robin.
# StepGraph.phase_table reads these stamps after execution. Each stamp costs roughly
# two microseconds. Wait and launch durations come from these stamps or from host
# event timing with the profiler disabled.
PHASE_TRACE = os.environ.get("VXPU_PHASE_TRACE") in ("1", "all")
PHASE_STEPS = 8

CU_STREAM_WAIT_VALUE_EQ = 0x1
CU_STREAM_WRITE_VALUE_DEFAULT = 0x0  # with a system-wide memory fence before the write


def phase_account(rows):
    """The account per class over one step's rows."""
    spans = []
    classes = {}
    for _, kind, _, ops, start, end in rows:
        if end <= start:
            continue
        spans.append((start, end))
        span = end - start
        for op in ops or [kind]:
            classes[op] = classes.get(op, 0) + span
    if not spans:
        return {"wall": 0, "covered": 0, "gaps": 0, "classes": classes}
    spans.sort(key=lambda x: x[0])
    merged = []
    cur_start, cur_end = spans[0]
    for s, e in spans[1:]:
        if s <= cur_end:
            cur_end = max(cur_end, e)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = s, e
    merged.append((cur_start, cur_end))
    covered = sum(e - s for s, e in merged)
    wall = max(e for _, e in spans) - min(s for s, _ in spans)
    gaps = wall - covered
    return {"wall": wall, "covered": covered, "gaps": gaps, "classes": classes}


def decode_phase_table(buf, nodes, k):
    """Decode a phase buffer shaped [PHASE_STEPS, len(nodes), 2] written up to step k,
    returning rows per step oldest first and skipping empty slots."""
    buf_list = buf.tolist() if hasattr(buf, "tolist") else buf
    phase_steps = len(buf_list)
    if phase_steps == 0 or not nodes:
        return []
    order = [(k - 1 - i) % phase_steps for i in range(phase_steps)][::-1]
    res = []
    for j in order:
        if not any(buf_list[j][i][0] for i in range(len(nodes))):
            continue
        res.append([(name, kind, layers, ops, buf_list[j][i][0], buf_list[j][i][1])
                    for i, (name, kind, layers, ops) in enumerate(nodes)])
    return res


def select_phase_rows(k_start, k_end, rows, max_steps=PHASE_STEPS):
    """Keeps the newest min(k_end - k_start, max_steps) rows from rows (ordered oldest first)."""
    count = min(max(0, k_end - k_start), max_steps)
    if count == 0:
        return []
    return list(rows[-count:])


def read_step_plan(path: str | os.PathLike[str]) -> stepgraph_pb2.StepPlan:
    """Reads a StepPlan protobuf message from a binary file."""
    str_path = check_binary_path(path)
    if not os.path.exists(str_path):
        raise FileNotFoundError(f"step plan file not found: {str_path!r}")
    plan = stepgraph_pb2.StepPlan()
    with open(str_path, "rb") as f:
        data = f.read()
    try:
        plan.ParseFromString(data)
    except DecodeError as e:
        raise ValueError(f"invalid step plan binary in {str_path!r}: {e}") from e
    return plan


def write_step_plan(
    path: str | os.PathLike[str],
    plan: stepgraph_pb2.StepPlan,
) -> None:
    """Writes the StepPlan as binary protobuf atomically.

    Writes through a temporary file created in the target directory and renames
    it so readers never see a partial document. Cleans up the temporary file on
    failure.
    """
    str_path = check_binary_path(path)
    target = os.path.abspath(str_path)
    dir_name = os.path.dirname(target)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    data = plan.SerializeToString()
    tmp_path = f"{target}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def plan_order(
    nodes: list[dataflow.Node],
    plan: stepgraph_pb2.StepPlan | None = None,
) -> list[tuple[dataflow.Node, int, list[str]]]:
    """Orders nodes for capture according to plan, or in call order on STREAM_MAIN when plan is None."""
    if plan is None:
        return [(n, int(stepgraph_pb2.Stream.STREAM_MAIN), []) for n in nodes]

    if len(plan.nodes) != len(nodes):
        min_len = min(len(plan.nodes), len(nodes))
        for i in range(min_len):
            if plan.nodes[i].name != nodes[i].name:
                raise ValueError(
                    f"step plan mismatch at index {i}: expected node {nodes[i].name!r}, "
                    f"got {plan.nodes[i].name!r}"
                )
        if len(plan.nodes) < len(nodes):
            raise ValueError(
                f"step plan mismatch at index {min_len}: plan misses node {nodes[min_len].name!r}"
            )
        raise ValueError(
            f"step plan mismatch at index {min_len}: plan has extra node {plan.nodes[min_len].name!r}"
        )

    earlier_nodes: set[str] = set()
    ordered: list[tuple[dataflow.Node, int, list[str]]] = []
    for i, (np, node) in enumerate(zip(plan.nodes, nodes)):
        if np.name != node.name:
            raise ValueError(
                f"step plan mismatch at index {i}: expected node {node.name!r}, got {np.name!r}"
            )
        if np.stream not in (stepgraph_pb2.Stream.STREAM_MAIN, stepgraph_pb2.Stream.STREAM_PARALLEL):
            raise ValueError(
                f"step plan: node {np.name!r} has invalid stream {np.stream}"
            )
        for dep in np.waits:
            if dep not in earlier_nodes:
                raise ValueError(
                    f"step plan: node {np.name!r} wait {dep!r} is not an earlier node"
                )
        earlier_nodes.add(node.name)
        ordered.append((node, int(np.stream), list(np.waits)))

    return ordered


def _node_ops(split, node):
    """The vxpu ops a graph node's segment calls, or its kind for an exchange node."""
    if node.execution == "exchange":
        return [node.kind]
    sub = getattr(split, node.name, None)
    sub = getattr(sub, "_orig_mod", sub)
    if sub is None or not hasattr(sub, "graph"):
        return [node.kind]
    ops = []
    for n in sub.graph.nodes:
        if n.op != "call_function":
            continue
        t = str(n.target)
        if "vxpu" not in t:
            continue
        name = t.replace("vxpu_triton::", "").replace("vxpu_triton.", "").replace("vxpu::", "").replace("vxpu.", "").split(".")[0]
        if name not in ops:
            ops.append(name)
    return ops or [node.kind]


class _Driver:
    """The CUDA driver's stream memory operations, through ctypes."""

    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.write = self.lib.cuStreamWriteValue32_v2
        self.wait = self.lib.cuStreamWaitValue32_v2
        for fn in (self.write, self.wait):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
            fn.restype = ctypes.c_int
        self.copy = self.lib.cuMemcpyAsync
        self.copy.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.copy.restype = ctypes.c_int
        self.dptr = self.lib.cuMemHostGetDevicePointer_v2
        self.dptr.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        self.dptr.restype = ctypes.c_int

    def device_address(self, pinned):
        out = ctypes.c_uint64()
        _check(self.dptr(ctypes.byref(out), ctypes.c_void_p(pinned.data_ptr()), 0), "cuMemHostGetDevicePointer")
        return out.value

    def write_value(self, stream, address, value):
        _check(self.write(ctypes.c_void_p(stream.cuda_stream), address, value, CU_STREAM_WRITE_VALUE_DEFAULT),
               "cuStreamWriteValue32")

    def memcpy(self, stream, dst, src):
        """dst <- src on stream, whichever devices they are on (unified
        addressing; peer access enabled): a copy node in a capture."""
        _check(self.copy(dst.data_ptr(), src.data_ptr(), src.numel() * src.element_size(),
                         ctypes.c_void_p(stream.cuda_stream)), "cuMemcpyAsync")

    def wait_value(self, stream, address, value):
        _check(self.wait(ctypes.c_void_p(stream.cuda_stream), address, value, CU_STREAM_WAIT_VALUE_EQ),
               "cuStreamWaitValue32")


def _check(status, what):
    if status != 0:
        raise RuntimeError(f"step graph: {what} failed (CUresult {status})")


def _experts_call(sub):
    """For a host segment that calls the routed experts: (layer, the
    positions of x, weights and indices among the segment's inputs)."""
    placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
    for n in sub.graph.nodes:
        if n.op == "call_function" and "moe_experts" in str(getattr(n.target, "__name__", n.target)):
            x, w, i, layer = n.args[:4]
            return int(layer), [placeholders.index(a) for a in (x, w, i)]
    return None, None


def _experts_pools(external, sub, dev):
    """An experts node's (layer, [x, w, i], here_pools, peer_pools) on `dev`,
    or (None, None, [], []) without pools or if sub does not call moe_experts."""
    layer, where = _experts_call(sub)
    if where is None or layer is None:
        return None, None, [], []
    res = getattr(external.experts.get(layer), "_vxpu_hot", None)
    if res is None or not res.pools:
        return layer, where, [], []
    here = [p for p in res.pools if p.device == dev]
    peers = [p for p in res.pools if p.device != dev]
    return layer, where, here, peers


def _slot_maps(pools):
    """An experts node's GPU pools' slot maps (expert - start -> slot, -1
    where the pool does not hold it); None without pools."""
    return [p.slot_cpu for p in pools] if pools else None


def _exchange(
    node: dataflow.Node,
    args_: list[Any],
    kwargs_: dict[str, Any],
    cur_stream: torch.cuda.Stream,
    boxes: dict[str, tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]],
    pooled: dict[str, Any],
    mailboxes: list[Any],
    events: list[tuple[torch.cuda.Event, torch.cuda.Event]],
    driver: _Driver,
    flag: Callable[[int, int], int],
    F: int,
    side: torch.cuda.Stream,
    dev: torch.device,
) -> torch.Tensor:
    """Returns the node's reply tensor after recording its exchange with the outside on cur_stream:
    copies inputs to pinned memory and peer GPUs, raises the GPU flag, and waits on the host thread's
    reply flag. For mixture-of-experts nodes, the exchange also launches local pool kernels on the
    side stream and combines replies from local, peer, and host sources.
    """
    i = len(mailboxes)
    pinned, outbox, like = boxes[node.name]
    moe, here, peer_boxes, where, _ = pooled.get(node.name, (None, [], {}, None, None))
    hot = []
    if here:
        x_, w_, i_ = (args_[k] for k in where)
        side.wait_stream(cur_stream)
        with torch.cuda.stream(side):
            for pool in here:
                hot.append((pool, triton_ops.fp4_experts_decode(
                    x_, w_, pool.slot_gpu, pool.w1, pool.s1, pool.w3, pool.s3, pool.w2, pool.s2,
                    moe.swiglu_limit, per_pair=True, indices=i_, start=moe.experts_start_idx)))
    for pdev, (pool, inbox, flag_in, _, _, _) in peer_boxes.items():  # the other GPUs first: they
        for dst, k in zip(inbox, where):                              # wait on copies, not on the CPU
            driver.memcpy(cur_stream, dst, args_[k])
        driver.write_value(cur_stream, flag_in.data_ptr(), 1)
    for p, a in zip(pinned, args_):
        if isinstance(a, torch.Tensor):
            p.copy_(a, non_blocking=True)
    sent, back = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
    sent.record(cur_stream)  # the GPU's side of the crossing: from raising its flag to seeing the reply's
    driver.write_value(cur_stream, flag(i, 0), 1)
    driver.wait_value(cur_stream, flag(i, 1), 1)
    driver.write_value(cur_stream, flag(i, 1), 0)
    back.record(cur_stream)
    events.append((sent, back))
    reply = torch.empty_like(like, device=dev)
    reply.copy_(outbox, non_blocking=True)
    if moe is not None:  # per-pair replies: each from whoever holds the expert, then the k-order sum
        i_ = args_[where[2]]
        start = moe.experts_start_idx
        for pdev, (pool, _, _, theirs, flag_back, slot_here) in peer_boxes.items():
            driver.wait_value(cur_stream, flag_back.data_ptr(), 1)
            driver.write_value(cur_stream, flag_back.data_ptr(), 0)
        if hot:
            cur_stream.wait_stream(side)
        if len(hot) <= 1 and len(peer_boxes) <= 1:  # one kernel for the choice and the sum
            peer = next(iter(peer_boxes.values()), None)
            reply = triton_ops.combine_replies(
                reply, i_, start, local=hot[0][1] if hot else None, local_map=hot[0][0].slot_gpu if hot else None,
                peer=peer[3] if peer else None, peer_map=peer[5] if peer else None)
        else:
            for pool, _, _, theirs, _, slot_here in peer_boxes.values():
                reply = torch.where((slot_here[i_ - start] >= 0).unsqueeze(-1), theirs, reply)
            for pool, replies in hot:
                reply = torch.where((pool.slot_gpu[i_ - start] >= 0).unsqueeze(-1), replies, reply)
            y = torch.zeros(reply.shape[0], reply.shape[2], dtype=torch.float32, device=dev)
            for k in range(reply.shape[1]):
                y = y + reply[:, k]
            reply = y
    mailboxes.append((node, pinned, kwargs_, outbox, F * i, pooled.get(node.name)))
    return reply


class StepGraph(torch.nn.Module):
    """Captures and replays a decode step as one CUDA graph.

    Runs step 1 through SegmentRunner.run_and_capture to execute every segment
    via run_segment and collect exchange-node shapes, dtypes, and indices.
    Step 2 captures the CUDA graph, and subsequent steps replay it.
    """

    def __init__(
        self,
        step_runner: Any,
        plan: stepgraph_pb2.StepPlan | None = None,
        phase_trace: bool | None = None,
        aoti_cache_dir: str | None = None,
        device: str | torch.device | None = None,
        dataflow_graph: dataflow.Graph | None = None,
    ) -> None:
        super().__init__()
        self.step_runner = step_runner
        self.dataflow_graph: dataflow.Graph = (
            dataflow_graph if dataflow_graph is not None else step_runner.graph
        )
        self.split = step_runner.split
        self.vxpu_segments = step_runner.vxpu_segments
        self._device = torch.device(device) if device is not None else getattr(step_runner, "device", None)
        self.plan = plan
        self.phase_trace = phase_trace if phase_trace is not None else PHASE_TRACE
        self._aoti_cache_dir = aoti_cache_dir
        self.graph = None
        self._peer_graphs = []
        self.steps = 0
        self.recorder = None
        self._host = None
        self._phase_nodes = []
        self._phase_buf = None
        self._phase_idx = None
        self.phase_replays = 0
        self._branched = 0
        self._answers = None
        self._exchange_examples: dict[str, tuple[tuple[Any, ...], Any]] = {}

    @property
    def device(self) -> torch.device:
        dev = self._device
        if dev is None:
            return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        if dev.index is None and dev.type == "cuda":
            return torch.device(dev.type, torch.cuda.current_device())
        return dev

    def stamping(self) -> bool:
        """Whether device phase stamps are recorded."""
        return self.phase_trace

    def set_recorder(self, recorder):
        self.recorder = recorder
        self.step_runner.set_recorder(recorder)

    def forward(self, *args, **kwargs):
        if self.steps == 0:
            exchange_names = {n.name for n in self.dataflow_graph.nodes if n.execution == "exchange"}
            out, self._exchange_examples = self.step_runner.run_and_capture(exchange_names, *args, **kwargs)
            self.steps = 1
            return out
        self.steps += 1
        if self.graph is None:
            gc.disable()  # a collection inside a capture can unload a kernel's module, which a capture forbids
            try:
                self._capture(args, kwargs)
                self._exchange_examples = {}
            finally:
                gc.enable()
        for buf, a in zip(self._inputs, self._input_values(args, kwargs)):
            buf.copy_(a)
        self._host.go()
        self.graph.replay()
        # the other GPUs' graphs after this one's: launched first, a graph
        # that opens by waiting on a flag held the launching thread ~5 ms
        for pdev, g in self._peer_graphs:
            with torch.cuda.device(pdev):
                g.replay()
        torch.cuda.current_stream().synchronize()
        for pdev, _ in self._peer_graphs:
            torch.cuda.current_stream(pdev).synchronize()
        error = self._host.take_error()
        if error:
            # the host raised every from-CPU flag to release the GPU, and
            # the to-CPU flags after the failed node are still up: the next
            # step starts clean (the GPU is idle and the host done)
            self._flags.zero_()
            raise RuntimeError(f"step graph: {error}")
        self._record()
        out = self._output
        if self.dataflow_graph.output_names is not None:  # a range's slice (#387): its outputs by name
            return {name: o.clone() for name, o in zip(self.dataflow_graph.output_names, out)}
        out = out[0] if isinstance(out, (tuple, list)) and len(out) == 1 else out
        return out.clone() if isinstance(out, torch.Tensor) else out

    def _input_values(self, args, kwargs):
        values = dict(zip(self.dataflow_graph.inputs, args), **kwargs)
        return [values[name] for name in self.dataflow_graph.inputs]

    def _capture(self, args, kwargs):
        from . import ops
        graph = self.dataflow_graph
        driver = _Driver()
        self._inputs = [v.clone() for v in self._input_values(args, kwargs)]
        inputs = dict(zip(graph.inputs, self._inputs))
        exchange_nodes = [n for n in graph.nodes if n.execution == "exchange"]
        produced = {}  # node -> its output tensors on the GPU, as captured
        dev = self.device
        external = ops._active.external

        def resolve(r):
            if isinstance(r, (tuple, list)):
                return type(r)(resolve(x) for x in r)
            if not isinstance(r, dataflow.Ref):
                return r
            if r.kind == "input":
                return inputs[r.name]
            if r.kind == "resident":
                return dataflow._attr(self.split, r.name)
            out = produced[r.node]
            return out if r.index is None else out[r.index]

        # Allocate every pinned buffer before capture (allocating pinned memory
        # while a stream captures is forbidden), shaped from step 1's captured
        # exchange inputs and outputs. An experts node whose layer has pools
        # gets per-pair outboxes: one the CPU fills, one per peer GPU holding
        # some of its experts.
        boxes, pooled, peers = {}, {}, []
        for node in exchange_nodes:
            example, like = self._exchange_examples[node.name]
            out_like, peer_boxes = like, {}
            layer, where, here, peer_pools = _experts_pools(external, getattr(self.split, node.name), dev)
            if here or peer_pools:
                x_, _, i_ = (example[k] for k in where)
                out_like = torch.empty(i_.shape[0], i_.shape[1], x_.shape[1], dtype=torch.float32)
                for pool in peer_pools:
                    peers += [pool.device] if pool.device not in peers else []
                    # straight between the GPUs: the inputs into an inbox on the other GPU, its
                    # replies into one here, each followed by a flag in the receiver's memory
                    inbox = [torch.empty_like(example[k], device=pool.device) for k in where]
                    peer_boxes[pool.device] = (pool, inbox, torch.zeros(1, dtype=torch.int32, device=pool.device),
                                               torch.empty_like(out_like, device=dev),
                                               torch.zeros(1, dtype=torch.int32, device=dev),
                                               pool.slot_cpu.to(dev))  # its slot map, here, for the combine
                pooled[node.name] = (external.experts[layer], here, peer_boxes, where, layer)
            boxes[node.name] = ([torch.empty_like(a, device="cpu").pin_memory() if isinstance(a, torch.Tensor) else a
                                 for a in example],
                                torch.empty_like(out_like, device="cpu").pin_memory(), out_like)
        for pdev in peers:  # peer access, both ways, before any capture
            torch.empty(1, device=pdev).copy_(torch.empty(1, device=dev))
            torch.empty(1, device=dev).copy_(torch.empty(1, device=pdev))
        # per exchange node i: its to-CPU and from-CPU flags
        F = 2
        flags = torch.zeros(max(1, F * len(exchange_nodes)), dtype=torch.int32, pin_memory=True)
        base = driver.device_address(flags)

        def flag(i, k):
            return base + 4 * (F * i + k)

        mailboxes = []  # per host node: (node, pinned inputs, kwargs, outbox, flag offset, pooled)
        side = torch.cuda.Stream(device=dev)  # this GPU's pools' kernels, forked from the step and joined back
        if self._answers is None:
            raise RuntimeError("step graph: exchange packages have not been built")
        answers = self._answers
        self._warm(pooled, dev)
        torch.cuda.synchronize()
        if triton_ops.capture_scratch is not None:
            raise RuntimeError("capture_scratch is already active; concurrent captures are forbidden")
        keep: list[torch.Tensor] = []
        triton_ops.capture_scratch = keep
        try:
            self._capture_all(graph, mailboxes, boxes, pooled, peers, driver, flags, F, flag, side, dev, resolve,
                              produced, exchange_nodes, answers)
        finally:
            triton_ops.capture_scratch = None
            keep.clear()

    def _warm(self, pooled: dict[str, Any], dev: torch.device) -> None:
        """Runs each Triton kernel once on step 1's captured inputs before capture.

        Triton compiles and loads a kernel on its first call, which CUDA graph
        capture forbids.
        """
        for name, (moe, here, peer_boxes, where, _) in pooled.items():
            example, _ = self._exchange_examples[name]
            x_, w_, i_ = (example[k] for k in where)
            start = moe.experts_start_idx
            local = None
            for pool in here:
                local = triton_ops.fp4_experts_decode(x_, w_, pool.slot_gpu, pool.w1, pool.s1, pool.w3, pool.s3,
                                                      pool.w2, pool.s2, moe.swiglu_limit, per_pair=True,
                                                      indices=i_, start=start)
            peer = None
            for pdev, (pool, inbox, _, theirs, _, slot_here) in peer_boxes.items():
                with torch.cuda.device(pdev):
                    xs, ws, is_ = (t.to(pdev) for t in (x_, w_, i_))
                    triton_ops.fp4_experts_decode(xs, ws, pool.slot_gpu, pool.w1, pool.s1, pool.w3, pool.s3,
                                                  pool.w2, pool.s2, moe.swiglu_limit, per_pair=True,
                                                  indices=is_, start=start)
                peer = (theirs, slot_here)
            cpu = torch.zeros(i_.shape[0], i_.shape[1], x_.shape[1], dtype=torch.float32, device=dev)
            if len(here) <= 1 and len(peer_boxes) <= 1:
                triton_ops.combine_replies(cpu, i_, start, local=local, local_map=here[0].slot_gpu if here else None,
                                           peer=peer[0] if peer else None, peer_map=peer[1] if peer else None)
        for pdev in {d for _, _, boxes_, _, _ in pooled.values() for d in boxes_}:
            torch.cuda.synchronize(pdev)

    def build_packages(self, external):
        """Build or load native packages for every local exchange node before
        the engine reports ready."""
        if kernels.load() is None:
            raise RuntimeError(f"step graph: the step host needs the CPU kernels: {kernels.why_not()}")
        graph_nodes = [n for n in self.dataflow_graph.nodes if n.execution == "graph"]
        if (
            self._aoti_cache_dir is not None
            and all(isinstance(getattr(self.split, n.name), aoti.Segment) for n in graph_nodes)
        ):
            packages = aoti.Packages(self._aoti_cache_dir)
        else:
            raise RuntimeError("step graph: no AOTInductor packages cache found on split segments")
        remote_nodes = external.remote_nodes
        dev = self.device
        answers = {}
        exchange_tasks = []
        local_nodes = []
        for node in self.dataflow_graph.nodes:
            if node.execution != "exchange":
                continue
            sub = getattr(self.split, node.name)
            example_inputs = aoti.example_args(self.split, node.name, sub, "cpu")
            if node.kwargs or not all(isinstance(p, torch.Tensor) for p in example_inputs):
                raise RuntimeError(f"step graph: exchange node {node.name} takes more than tensors")
            remote = remote_nodes.get(nodes.host_call(sub))
            layer, where, here, peers = _experts_pools(external, sub, dev)
            slot_maps = _slot_maps(here + peers)
            if remote is not None:
                if slot_maps is not None:
                    raise RuntimeError(f"step graph: {node.name} is on a node server and in GPU pools")
                answers[node.name] = ("remote", remote)
                continue
            nat_node = nodes.NativeNode(sub, external, slot_maps)
            args, dynamic = nodes.native_args(nat_node, example_inputs)
            exchange_tasks.append((node.name, nat_node, args, dynamic, nat_node.cache_extra() + "tokens", nat_node.code))
            local_nodes.append((node.name, sub, example_inputs, slot_maps))

        if exchange_tasks:
            packages.build_all(exchange_tasks)

        for name, sub, example_inputs, slot_maps in local_nodes:
            try:
                path, residents = nodes.native_package(packages, sub, external, example_inputs, slot_maps)
                aoti.load_package(path)
            except (RuntimeError, OSError, ValueError) as e:
                raise RuntimeError(f"failed to load or build package for segment {name}: {e}") from e
            answers[name] = ("local", path, residents)
        self._answers = answers
        packages.report()

    def _record(self):
        """The step's host ops into telemetry (#409), from the step host's
        clock and the GPU's:
          impl_ms        from the GPU's flag seen to the reply in the outbox
                         (the step host's work: the node, or the call)
          crossing_ms    the GPU's round trip (raising its flag to seeing the
                         reply's) less the step host's time between seeing
                         the flag and raising it back: both PCIe crossings
                         and the flags' notice, nothing else
        and for a node on a node server
          server_run_ms  the server running the node
          wire_ms        impl_ms less the server's run: the network both ways,
                         serialization, the server reading the request"""
        from . import ops
        rec = ops._recorder()
        if rec is None:
            return
        times = self._host.times()
        for (kind, layer, remote, i, slot_maps, start), t, (sent, back) in zip(self._box_info, times.tolist(),
                                                                             self._events):
            impl_ms = (t[1] - t[0]) / 1e6
            crossing_ms = sent.elapsed_time(back) - (t[2] - t[0]) / 1e6
            fields = {"impl_ms": impl_ms, "crossing_ms": crossing_ms}
            if remote:
                fields.update(server_run_ms=t[4] / 1e6, wire_ms=impl_ms - t[4] / 1e6)
            if kind == "engram":
                rec.host_op("engram_rows", total_ms=impl_ms, **{k: v for k, v in fields.items() if k != "impl_ms"})
                continue
            if remote:
                rec.host_op("moe_experts", remote_pairs=float(i.numel()), **fields)
            else:
                held = torch.zeros_like(i, dtype=torch.bool)
                for slots in slot_maps or ():
                    held |= slots[i - start] >= 0
                n_held = int(held.sum())
                rec.host_op("moe_experts", gpu_pairs=float(n_held), cpu_pairs=float(i.numel() - n_held), **fields)
            rec.selected_experts(layer, i.flatten().tolist())

    def _node_ops(self, node):
        """The vxpu ops a dense node's segment calls (for the un-profiled timeline's classes); a
        host or collective node names its kind."""
        return _node_ops(self.split, node)

    def phase_table(self):
        """The un-profiled timeline (PHASE_TRACE): per captured step (the last PHASE_STEPS, oldest
        first), per node of the first GPU's graph: (name, kind, layers, ops, start ns, end ns)."""
        if not getattr(self, "_phase_nodes", None):
            return []
        torch.cuda.synchronize(self._phase_buf.device)
        buf = self._phase_buf.cpu().view(PHASE_STEPS, len(self._phase_nodes), 2)
        k = int(self._phase_idx.cpu().item())
        self.phase_replays = k
        return decode_phase_table(buf, self._phase_nodes, k)

    def phase_step_count(self):
        """The total number of phase trace steps recorded so far."""
        if getattr(self, "_phase_idx", None) is None:
            return 0
        return int(self._phase_idx.cpu().item())

    def phase_account(self, k_start=None):
        """The account per class for each captured step in phase_table()."""
        rows = [phase_account(step) for step in self.phase_table()]
        if k_start is None:
            return rows
        return select_phase_rows(k_start, self.phase_step_count(), rows)

    def _capture_all(self, graph, mailboxes, boxes, pooled, peers, driver, flags, F, flag, side, dev, resolve,
                     produced, exchange_nodes, answers):
        from . import aoti
        events = []  # per host node: (sent, back), timing events recorded in the graph
        stamping = self.phase_trace
        if stamping:
            mine = graph.nodes
            self._phase_nodes = [(n.name, n.kind, list(n.layers or []), self._node_ops(n)) for n in mine]
            self._phase_buf = torch.zeros(PHASE_STEPS * len(mine) * 2, dtype=torch.int64, device=dev)
            self._phase_idx = torch.zeros(1, dtype=torch.int32, device=dev)
            phase_slot = {n.name: i for i, n in enumerate(mine)}
            stream = torch.cuda.current_stream()
            triton_ops.phase_stamp(self._phase_buf, self._phase_idx, 0, 0, len(phase_slot), PHASE_STEPS, stream)
            triton_ops.phase_bump(self._phase_idx, stream)
            torch.cuda.synchronize(dev)
            self._phase_buf.zero_()
            self._phase_idx.zero_()
        ordered_nodes = plan_order(graph.nodes, self.plan)
        has_parallel = any(stream == stepgraph_pb2.Stream.STREAM_PARALLEL for _, stream, _ in ordered_nodes)
        par = torch.cuda.Stream(device=dev) if has_parallel else None

        # A node records an event only when a node on another stream waits on it.
        stream_by_name = {node.name: s for node, s, _ in ordered_nodes}
        needs_event = {
            dep
            for _, consumer_stream, waits in ordered_nodes
            for dep in waits
            if stream_by_name[dep] != consumer_stream
        }

        branched = 0
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            stream = torch.cuda.current_stream()
            if has_parallel:
                par.wait_stream(stream)
            done = {}  # name -> (stream, event)
            for node, stream_choice, waits in ordered_nodes:
                on_par = stream_choice == stepgraph_pb2.Stream.STREAM_PARALLEL
                cur_stream = par if on_par else stream
                if on_par:
                    branched += 1

                for dep in waits:
                    if dep in needs_event:
                        dep_stream, dep_event = done[dep]
                        cur_stream.wait_event(dep_event)

                with torch.cuda.stream(cur_stream):
                    if stamping:
                        triton_ops.phase_stamp(self._phase_buf, self._phase_idx, phase_slot[node.name], 0,
                                               len(phase_slot), PHASE_STEPS, cur_stream)
                    args_ = [resolve(r) for r in node.args]
                    kwargs_ = {k: resolve(r) for k, r in node.kwargs.items()}
                    if node.execution == "graph":
                        module = getattr(self.split, node.name)
                        if not isinstance(module, aoti.Segment) or module.runner is None:
                            raise RuntimeError(f"step graph: {node.name} is not a loaded AOTInductor segment")
                        produced[node.name] = module.runner(*args_)
                    else:
                        produced[node.name] = _exchange(
                            node, args_, kwargs_, cur_stream, boxes, pooled, mailboxes, events,
                            driver, flag, F, side, dev,
                        )
                    if stamping:
                        triton_ops.phase_stamp(self._phase_buf, self._phase_idx, phase_slot[node.name], 1,
                                               len(phase_slot), PHASE_STEPS, cur_stream)

                if node.name in needs_event:
                    node_event = torch.cuda.Event()
                    node_event.record(cur_stream)
                    done[node.name] = (cur_stream, node_event)

            if has_parallel:
                stream.wait_stream(par)
            if stamping:
                triton_ops.phase_bump(self._phase_idx, stream)
            output = resolve(graph.output)
        self._branched = branched
        peer_graphs = [self._capture_peer(pdev, peers.index(pdev), driver, flags, F, exchange_nodes, boxes, pooled)
                       for pdev in peers]
        host = kernels.load().StepHost(flags)
        info = []
        for node, pinned, _, outbox, _, entry in mailboxes:  # in step order: flags 2i and 2i+1
            answer = answers[node.name]
            kind, layer = nodes.host_call(getattr(self.split, node.name))
            if answer[0] == "remote":
                host.add_remote(pinned, outbox, answer[1].client, answer[1].index)
            else:
                host.add_local(pinned, outbox, answer[1], answer[2])
            start = entry[0].experts_start_idx if entry is not None else 0
            _, where = _experts_call(getattr(self.split, node.name))
            indices = pinned[where[2]] if where is not None else None
            pools = list(entry[1]) + [box[0] for box in entry[2].values()] if entry is not None else []
            info.append((kind, layer, answer[0] == "remote", indices, _slot_maps(pools), start))
        host.start()
        # all at once: a capture that fails leaves the step graph as it was, and the next step tries again
        self.graph, self._output, self._peer_graphs, self._host = g, output, peer_graphs, host
        self._flags, self._box_info, self._events = flags, info, events
        # what the graphs use that lives outside their memory pools (the pinned boxes, the other
        # GPUs' inboxes, flags and reply buffers, the slot maps' copies): freed, that memory would
        # be reused under the graphs. The Python worker held it through its mailboxes.
        self._keep = (boxes, pooled, mailboxes)
        weakref.finalize(self, host.stop)  # the engine dropped: the thread lets go of the model

    def _capture_peer(self, pdev, p, driver, flags, F, exchange_nodes, boxes, pooled):
        """Another GPU's part of the step, as its own graph: for each
        experts node with a pool there, in step order, wait for the node's
        flag in this GPU's memory, run the pool's kernels on the inbox the
        engine's GPU filled, copy the per-pair replies straight into the
        engine's GPU and raise the flag there."""
        with torch.cuda.device(pdev):
            work = []
            for node in exchange_nodes:
                if node.name in pooled and pdev in pooled[node.name][2]:
                    moe, _, peer_boxes, _, _ = pooled[node.name]
                    work.append((moe,) + tuple(peer_boxes[pdev][:5]))
            stream = torch.cuda.Stream(device=pdev)
            torch.cuda.synchronize(pdev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                s = torch.cuda.current_stream()
                for moe, pool, inbox, flag_in, theirs, flag_back in work:
                    driver.wait_value(s, flag_in.data_ptr(), 1)
                    driver.write_value(s, flag_in.data_ptr(), 0)
                    x_, w_, i_ = inbox
                    replies = triton_ops.fp4_experts_decode(x_, w_, pool.slot_gpu, pool.w1, pool.s1, pool.w3, pool.s3,
                                                            pool.w2, pool.s2, moe.swiglu_limit, per_pair=True,
                                                            indices=i_, start=moe.experts_start_idx)
                    driver.memcpy(s, theirs, replies)
                    driver.write_value(s, flag_back.data_ptr(), 1)
        return pdev, g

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

"""Serving engine: shared weights and compiled graphs, per-session KV.

The binding's three categories map directly onto serving:

    bound   -> fetched once, shared read-only across sessions
    derived -> computed once from config, shared
    state   -> allocated fresh per session; the graphs mutate it in
               place, so a session IS its state tensors

The two graphs (prefill, decode) are built and compiled exactly once
per model. Compilation is the expensive step (tens of seconds), and the
decode graph is identical across sessions — only the state buffers it
reads and mutates differ. So a session owns just its state tensors, and
each turn binds them into the shared modules (a reference swap the
compiled graph re-reads at call time — no recompile). One GPU serves
turns serially anyway, so a lock around bind+run costs nothing real.

Multi-turn conversation costs only the new tokens: the prefill graph
has a dynamic sequence dimension and explicit cache positions, so a
follow-up turn prefills only the tokens beyond the cached prefix.
"""

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
import concurrent.futures
import contextlib
import hashlib
import json
import os
import re
import statistics
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch

from typing import Any, NamedTuple

from . import (
    kernels,
    ops,
    paged_kv,
    physplan,
    plan_pb2,
    segment_runner,
    segments,
    speculation,
    vxpu_pb2,
    worker_memory,
    worker_pb2,
    worker_server,
    xla_runtime,
)  # noqa: F401  (registers vxpu::* before a graph that calls them is loaded)
from .localblobs import external_files_dir
from .plan import ConfigError, Plan, env_text
from .plan import record as plan_record
from .stepgraph import StepGraph
from .telemetry import Recorder, segment_info
from .rehydrate import (DTYPES, advise_random, derived_tensor, fetch_stacked_batch, fetch_tensor,
                        fetch_tensors, load_program, share_state)


class FileTable:
    """An n-gram table read straight from checkpoint files via io_uring (#452)."""

    def __init__(self, fd, sha, weight_offset, weight_row_bytes,
                 scale_offset, scale_row_bytes, rows, weight_dtype, scale_dtype):
        self.fd = fd
        self.sha = sha
        self.weight_offset = weight_offset
        self.weight_row_bytes = weight_row_bytes
        self.scale_offset = scale_offset
        self.scale_row_bytes = scale_row_bytes
        self.rows = rows
        self.weight_dtype = weight_dtype
        self.scale_dtype = scale_dtype


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json",
                   "tokenizer.model", "vocab.json", "spiece.model")


def fetch_engram_tensors(manifest, specs_by_layer, cas_dir, mmap_root, layers=None, stop_event=None):
    """Fetch the raw engram table tensors for layers, and return them as
    {layer: (weight, scale)} with the bytes fetched. Stop early, before
    the next tensor, if stop_event is set."""
    out, fetched = {}, 0
    for key, spec in specs_by_layer.items():
        if stop_event is not None and stop_event.is_set():
            return None, fetched
        layer = int(key)
        if layers is not None and layer not in layers:
            continue
        weight, n = fetch_tensor(manifest["tensors"][spec["weight"]], manifest["files"], cas_dir, mmap_dir=mmap_root, stop_event=stop_event)
        fetched += n
        if stop_event is not None and stop_event.is_set():
            return None, fetched
        scale, n = fetch_tensor(manifest["tensors"][spec["scale"]], manifest["files"], cas_dir, mmap_dir=mmap_root, stop_event=stop_event)
        fetched += n
        if mmap_root:
            advise_random(weight)
            advise_random(scale)
        out[layer] = (weight, scale)
    return out, fetched


def load_engram_tables(manifest, specs_by_layer, cas_dir, mmap_root, layers=None):
    """The n-gram tables of an artifact's layers (binding external.engram;
    `layers` limits them), each as the model's own embedding module on the
    host: ({layer: module}, bytes fetched). Memory-mapped from files under
    mmap_root when set, read row by row at random (no readahead, #364).
    The engine and a node server (nodeserver.py) load them the same way."""
    from . import deepseek_v41 as ds
    tensors_by_layer, fetched = fetch_engram_tensors(manifest, specs_by_layer, cas_dir, mmap_root, layers=layers)
    tables = {}
    for layer, (weight, scale) in tensors_by_layer.items():
        spec = specs_by_layer[str(layer)]
        tables[layer] = ds.host_engram(layer, spec["num_embeddings"], spec["dim"], weight, scale)
        ops.ENGRAM_DIM[layer] = spec["dim"]
    return tables, fetched


class Projection(NamedTuple):
    tensors: list
    ptrs: torch.Tensor


class ExpertTable:
    """The routed experts of one layer addressed in place from checkpoint
    files (safetensors shards), with no assembled copy on disk or in RAM."""

    def __init__(self, layer_id, n_experts, intermediate_size, dim, projections,
                 w1_dtype, w1_scale_dtype, w2_scale_dtype, w3_scale_dtype):
        self.layer_id = layer_id
        self.n_experts = n_experts
        self.intermediate_size = intermediate_size
        self.dim = dim
        self.projections = projections  # name -> Projection(tensors, ptrs)
        self.w1_dtype = w1_dtype
        self.w1_scale_dtype = w1_scale_dtype
        self.w2_scale_dtype = w2_scale_dtype
        self.w3_scale_dtype = w3_scale_dtype
        self.device = torch.device("cpu")

    def tensor(self, expert, name):
        """The expert's tensor (a narrow view of its shard memory map)."""
        return self.projections[name].tensors[expert]

    def kernel_args(self):
        """The six pointer tensors (w1, s1, w3, s3, w2, s2) for CPU kernels."""
        p = self.projections
        return (p["w1"].ptrs, p["w1_scale"].ptrs, p["w3"].ptrs,
                p["w3_scale"].ptrs, p["w2"].ptrs, p["w2_scale"].ptrs)


def _resolve_shard(src, tensor_name, sha, shard_cache):
    """Resolve a checkpoint file's source to a read-only memory map."""
    if not src.startswith("file://"):
        raise RuntimeError(
            f"in-place expert tensor {tensor_name} (file {sha}) has non-local source {src!r}; "
            f"in-place experts need the checkpoint on local disk (VXPU_BLOB_DIR or a weights disk)"
        )
    path = src[len("file://"):]
    if path not in shard_cache:
        size = os.path.getsize(path)
        shard_cache[path] = torch.from_file(path, shared=False, size=size, dtype=torch.uint8)
    return shard_cache[path]


def _build_projection(spec, tensors, files, shard_cache):
    """Build one projection's narrow views and 1D pointer tensor."""
    parts = spec["parts"]
    tensor_list = []
    for part in parts:
        tensor_name = part[0]
        ref = tensors[tensor_name]
        sha = ref["file_sha256"]
        src = files[sha]["source"]
        shard = _resolve_shard(src, tensor_name, sha, shard_cache)
        t = shard.narrow(0, ref["offset"], ref["length"])
        dtype = DTYPES[ref["dtype"]]
        if dtype == torch.int8:
            t = t.view(torch.uint8)
        else:
            t = t.view(dtype)
        tensor_list.append(t.view(ref["shape"]))
    ptrs = torch.tensor([t.data_ptr() for t in tensor_list], dtype=torch.int64)
    return Projection(tensors=tensor_list, ptrs=ptrs)


def load_expert_tables(manifest, specs_by_layer, layers=None, shard_cache=None, stop_event=None):
    """Build per layer an ExpertTable with memory-mapped narrow views
    for each expert's w1, w2, w3 and scales."""
    if shard_cache is None:
        shard_cache = {}
    tensors = manifest["tensors"]
    files = manifest["files"]

    out = {}
    for key, specs in specs_by_layer.items():
        if stop_event is not None and stop_event.is_set():
            return None
        layer = int(key)
        if layers is not None and layer not in layers:
            continue
        projections = {}
        for name in ("w1", "w1_scale", "w3", "w3_scale", "w2", "w2_scale"):
            spec = specs.get(name)
            if spec is None:
                continue
            projections[name] = _build_projection(spec, tensors, files, shard_cache)

        w1_proj = projections["w1"]
        intermediate_size = w1_proj.tensors[0].shape[0]
        dim = w1_proj.tensors[0].shape[1] * 2
        w1_dtype = w1_proj.tensors[0].dtype
        w1_scale_dtype = projections["w1_scale"].tensors[0].dtype if "w1_scale" in projections else None
        w2_scale_dtype = projections["w2_scale"].tensors[0].dtype if "w2_scale" in projections else None
        w3_scale_dtype = projections["w3_scale"].tensors[0].dtype if "w3_scale" in projections else None

        out[layer] = ExpertTable(
            layer, len(w1_proj.tensors), intermediate_size, dim, projections,
            w1_dtype, w1_scale_dtype, w2_scale_dtype, w3_scale_dtype)
    return out


def load_expert_layers(manifest, specs_by_layer, args, layers=None, shard_cache=None):
    """The routed experts of an artifact's layers (binding external.experts;
    `layers` limits them), each as the model maker's MoE module holding
    its ExpertTable with in-place references to checkpoint files."""
    from . import deepseek_v41 as ds
    tables = load_expert_tables(manifest, specs_by_layer, layers=layers, shard_cache=shard_cache)
    return {layer: ds.host_experts(layer, args, table) for layer, table in tables.items()}


def _has_tokenizer_files(repo):
    """False only for a local checkpoint directory with none of the
    usual tokenizer files; a Hub repo is always attempted."""
    if not os.path.isdir(repo):
        return True
    return any(os.path.exists(os.path.join(repo, f)) for f in TOKENIZER_FILES)


_METADATA_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "*tokenizer*",
    "*vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
    "*.model",
    "*.tiktoken",
    "processor_config.json",
    "preprocessor_config.json",
)


def _source_revision(source: Mapping[str, Any]) -> str | None:
    """Returns the Hub revision for a non-local manifest source, or None for a local directory."""
    repo = str(source["repo"])
    if os.path.isdir(repo):
        return None
    rev = source.get("commit_sha") or source.get("revision")
    return str(rev) if rev else None


def _is_modelstore_not_found(err: BaseException) -> bool:
    """Reports whether err or its cause indicates a 404 repo or revision miss in modelstore."""
    from huggingface_hub.errors import (
        HfHubHTTPError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    cur: BaseException | None = err
    while cur is not None:
        if isinstance(cur, (RepositoryNotFoundError, RevisionNotFoundError)):
            return True
        if isinstance(cur, HfHubHTTPError):
            resp = cur.response
            if resp is not None and resp.status_code == 404:
                return True
        cur = cur.__cause__
    return False


PREFETCH_MAX_ITEMS = 32
PREFETCH_MAX_BYTES = 256 << 20
PIN_MEMORY_MAX_BYTES = 64 << 20


def fetch_bound_tensors(
    bound: Sequence[tuple[str, Mapping[str, Any]]],
    files: Mapping[str, Mapping[str, Any]],
    shared: dict[str, torch.Tensor],
    device: str | torch.device,
    cas_dir: str | None = None,
    stop_event: threading.Event | None = None,
    bytes_callback: Callable[[int], Any] | None = None,
    copy_worker_hook: Callable[[tuple[str, torch.Tensor, int]], Any] | None = None,
    max_queue_items: int = PREFETCH_MAX_ITEMS,
    max_queue_bytes: int = PREFETCH_MAX_BYTES,
    pin_memory_max_bytes: int = PIN_MEMORY_MAX_BYTES,
    sharding: xla_runtime.SPMDSharding | None = None,
) -> float:
    """Fetches bound tensors with coalesced range reads and copies them to device.

    Bounds host prefetching by both item count and in-flight bytes, while always
    allowing one tensor in flight so a tensor larger than max_queue_bytes makes
    progress. On CUDA, copies tensors up to pin_memory_max_bytes asynchronously
    through pinned memory on a dedicated stream and copies larger tensors
    directly via tensor.to(device) to avoid doubling host RAM. Updates
    bytes_callback per downloaded tensor and stops early when stop_event is set.
    """
    if not bound:
        return 0.0
    t_start = time.time()
    queue_cond = threading.Condition()
    pending: collections.deque[tuple[tuple[str, torch.Tensor, int], int] | None] = collections.deque()
    in_flight_items = 0
    in_flight_bytes = 0
    stream = torch.cuda.Stream(device=device) if str(device).startswith("cuda") else None
    copy_error: list[Exception] = []

    def device_copy_worker() -> None:
        nonlocal in_flight_items, in_flight_bytes
        pinned_since_sync = 0
        sharded_since_sync = 0
        ctx = torch.cuda.stream(stream) if stream else contextlib.nullcontext()
        with ctx:
            while True:
                with queue_cond:
                    while not pending:
                        queue_cond.wait()
                    entry = pending.popleft()
                if entry is None:
                    break
                item, nbytes = entry
                entry = None
                tensor: torch.Tensor | None = None
                pinned: torch.Tensor | None = None
                try:
                    if stop_event is not None and stop_event.is_set():
                        continue
                    if copy_error:
                        continue
                    if copy_worker_hook:
                        copy_worker_hook(item)
                    fqn, tensor, downloaded = item
                    item = None
                    if stream:
                        if nbytes <= pin_memory_max_bytes:
                            pinned = tensor.pin_memory()
                            tensor = None
                            shared[fqn] = pinned.to(device, non_blocking=True)
                            pinned = None
                            pinned_since_sync += nbytes
                            if pinned_since_sync >= max_queue_bytes:
                                stream.synchronize()
                                pinned_since_sync = 0
                        else:
                            shared[fqn] = tensor.to(device)
                            tensor = None
                            stream.synchronize()
                            pinned_since_sync = 0
                    else:
                        device_tensor = tensor.to(device)
                        tensor = None
                        if sharding is not None:
                            sharding.shard_tensor(fqn, device_tensor)
                            sharded_since_sync += nbytes
                            if sharded_since_sync >= max_queue_bytes:
                                xla_runtime.sync()
                                sharded_since_sync = 0
                        shared[fqn] = device_tensor
                    if bytes_callback:
                        bytes_callback(downloaded)
                except Exception as e:  # noqa: BLE001
                    copy_error.append(e)
                finally:
                    pinned = None
                    tensor = None
                    item = None
                    with queue_cond:
                        in_flight_items -= 1
                        in_flight_bytes -= nbytes
                        queue_cond.notify_all()
        if stream and not copy_error:
            try:
                stream.synchronize()
            except Exception as e:  # noqa: BLE001
                copy_error.append(e)
        if sharding is not None and sharded_since_sync > 0 and not copy_error:
            try:
                xla_runtime.sync()
            except Exception as e:  # noqa: BLE001
                copy_error.append(e)

    copy_thread = threading.Thread(target=device_copy_worker, daemon=True)
    copy_thread.start()

    def wait_for_capacity() -> bool:
        with queue_cond:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return False
                if copy_error:
                    raise copy_error[0]
                if in_flight_items == 0 or (
                    in_flight_items < max_queue_items and in_flight_bytes < max_queue_bytes
                ):
                    return True
                queue_cond.wait(timeout=0.1)

    refs = [ref for _, ref in bound]
    tensor_iter = fetch_tensors(
        refs,
        files,
        cas_dir=cas_dir,
        stop_event=stop_event,
    )

    try:
        while True:
            if not wait_for_capacity():
                break
            try:
                idx, tensor, downloaded = next(tensor_iter)
            except StopIteration:
                break
            if stop_event is not None and stop_event.is_set():
                tensor = None
                break
            if copy_error:
                tensor = None
                raise copy_error[0]
            nbytes = tensor.numel() * tensor.element_size()
            entry_item = (bound[idx][0], tensor, downloaded)
            tensor = None
            with queue_cond:
                pending.append((entry_item, nbytes))
                in_flight_items += 1
                in_flight_bytes += nbytes
                queue_cond.notify_all()
            entry_item = None
    except RuntimeError:
        if stop_event is None or not stop_event.is_set():
            raise
    finally:
        tensor_iter.close()
        with queue_cond:
            pending.append(None)
            queue_cond.notify_all()
        copy_thread.join()
    if stop_event is not None and stop_event.is_set():
        return time.time() - t_start
    if copy_error:
        raise copy_error[0]
    return time.time() - t_start


def fetch_stacked_tensors(stacked, tensors_manifest, files, shared, device, cas_dir=None,
                          stop_event=None, bytes_callback=None,
                          sharding: xla_runtime.SPMDSharding | None = None):
    """Fetch stacked parameters assembled from checkpoint per-expert tensors."""
    if not stacked:
        return 0.0
    t_start = time.time()
    sharded_since_sync = 0
    try:
        for fqn, tensor, downloaded in fetch_stacked_batch(
            stacked, tensors_manifest, files, cas_dir=cas_dir, stop_event=stop_event
        ):
            if stop_event is not None and stop_event.is_set():
                return time.time() - t_start
            nbytes = tensor.numel() * tensor.element_size()
            device_tensor = tensor.to(device)
            del tensor
            if sharding is not None:
                sharding.shard_tensor(fqn, device_tensor)
                sharded_since_sync += nbytes
                if sharded_since_sync >= PREFETCH_MAX_BYTES:
                    xla_runtime.sync()
                    sharded_since_sync = 0
            shared[fqn] = device_tensor
            if bytes_callback:
                bytes_callback(downloaded)
        if sharding is not None and sharded_since_sync > 0:
            xla_runtime.sync()
    except RuntimeError:
        if stop_event is None or not stop_event.is_set():
            raise
    return time.time() - t_start


def _allocate_empty_weights(
    binding: Mapping[str, Any],
    probe_meta: Mapping[str, Any],
    shared: dict[str, torch.Tensor],
    device: str | torch.device,
    sharding: xla_runtime.SPMDSharding | None = None,
) -> None:
    """Allocates uninitialized device tensors for bound and stacked weights without fetching blobs.

    Reads each tensor's shape and dtype from probe_meta (or an alias in
    probe_meta when only the alias is lifted in this program), skipping weights
    the program does not reference. load_dense_decode still materializes
    derived tensors, constants, state buffers, and aliases normally.
    """
    alias_metas: dict[str, torch.Tensor] = {}
    for alias, canonical in binding.get("aliases", {}).items():
        if canonical not in probe_meta and alias in probe_meta:
            meta = probe_meta[alias]
            if isinstance(meta, torch.Tensor):
                alias_metas.setdefault(canonical, meta)

    for group in (binding.get("bound", {}), binding.get("stacked", {})):
        for fqn in group:
            meta = probe_meta.get(fqn)
            if not isinstance(meta, torch.Tensor):
                meta = alias_metas.get(fqn)
            if isinstance(meta, torch.Tensor):
                tensor = torch.empty(meta.shape, dtype=meta.dtype, device=device)
                if sharding is not None:
                    sharding.shard_tensor(fqn, tensor)
                shared[fqn] = tensor


def _split_staged_bound_weights(
    bound: Sequence[tuple[str, Mapping[str, Any]]],
    files: Mapping[str, Mapping[str, Any]],
    blob_dir: str,
    sharding: xla_runtime.SPMDSharding | None,
) -> tuple[
    list[tuple[str, worker_memory.WeightSource]],
    list[tuple[str, Mapping[str, Any]]],
]:
    """Splits bound weights into staged safetensors WeightSources and fallback entries.

    Returns shared WeightSources only for non-repacked entries whose complete
    safetensors shard is staged under blob_dir and when multi-chip SPMD sharding
    is inactive so shared read-only weights are never annotated in place.
    """
    if not blob_dir or not bound or sharding is not None:
        return [], list(bound)

    offsets_by_sha: dict[str, set[int]] = {}
    for _, ref in bound:
        if ref.get("repack"):
            continue
        sha = ref.get("file_sha256")
        if not isinstance(sha, str) or not worker_server.SHA256_RE.fullmatch(sha):
            continue
        entry = files.get(sha)
        if entry is None or not str(entry.get("name", "")).endswith(".safetensors"):
            continue
        if sha not in offsets_by_sha:
            path = os.path.join(blob_dir, sha)
            if not (os.path.isfile(path) and os.path.getsize(path) == int(entry["size"])):
                continue
            offsets_by_sha[sha] = set()
        offsets_by_sha[sha].add(int(ref["offset"]))

    if not offsets_by_sha:
        return [], list(bound)

    by_key: dict[
        tuple[str, int, tuple[int, ...], torch.dtype],
        worker_memory.WeightSource,
    ] = {}
    for sha in sorted(offsets_by_sha):
        blob = worker_pb2.WeightBlob(
            sha256=sha,
            filename=str(files[sha].get("name", "")),
        )
        try:
            inspected = worker_server.inspect_safetensors_blobs(
                blob_dir,
                [blob],
                (),
                requested_offsets=sorted(offsets_by_sha[sha]),
            )
        except (OSError, ValueError):
            continue
        for src in inspected:
            by_key[(src.blob_sha256, src.data_offset, src.shape, src.dtype)] = src

    shared_sources: list[tuple[str, worker_memory.WeightSource]] = []
    fallback: list[tuple[str, Mapping[str, Any]]] = []
    for fqn, ref in bound:
        if ref.get("repack"):
            fallback.append((fqn, ref))
            continue
        dtype = DTYPES.get(ref["dtype"])
        src = (
            by_key.get(
                (
                    str(ref["file_sha256"]),
                    int(ref["offset"]),
                    tuple(int(d) for d in ref["shape"]),
                    dtype,
                )
            )
            if dtype is not None
            else None
        )
        if src is not None:
            shared_sources.append((fqn, src))
        else:
            fallback.append((fqn, ref))
    return shared_sources, fallback


def load_dense_decode(
    artifact_dir: str,
    manifest: Mapping[str, Any],
    binding: Mapping[str, Any],
    config: Any,
    device: str | torch.device,
    cas_dir: str | None = None,
    stop_event: threading.Event | None = None,
    bytes_callback: Callable[[int], Any] | None = None,
    copy_worker_hook: Callable[[str], Any] | None = None,
    program_name: str = "decode.pt2",
    load_weights: bool = True,
    sharding: xla_runtime.SPMDSharding | None = None,
    worker: worker_server.TensorWorkerServicer | None = None,
    worker_session_id: str | None = None,
    blob_dir: str = "",
    weight_handles: dict[str, int] | None = None,
    shared_weight_sources: dict[str, worker_memory.WeightSource] | None = None,
) -> tuple[
    torch.fx.GraphModule,
    dict[str, torch.Tensor],
    dict[str, tuple[torch.Size, torch.dtype]],
    dict[str, torch.Tensor],
    torch.export.ExportedProgram,
    float,
    float,
    float,
]:
    """Load the decode (or verify) program and dense weights without external expert banks.

    Uses TensorWorker's shared content-addressed weight pool for staged
    safetensors bound weights when worker, worker_session_id, and blob_dir are
    provided, and falls back to coalesced range reads for unstaged, repacked,
    or SPMD-sharded weights. When load_weights is False, allocates uninitialized
    tensors matching each bound and stacked tensor's shape and dtype on device
    instead of fetching checkpoint weights.
    """
    shared: dict[str, torch.Tensor] = {}
    if load_weights:
        stop_event = stop_event or threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            def fetch_dense():
                bound_items = list(binding.get("bound", {}).items())
                t_b = 0.0
                if worker is not None and worker_session_id and blob_dir:
                    shared_sources, fallback_bound = _split_staged_bound_weights(
                        bound_items,
                        manifest["files"],
                        blob_dir,
                        sharding,
                    )
                    if shared_sources:
                        t_shared = time.time()
                        try:
                            loaded = worker.load_shared_weights_local(
                                worker_session_id,
                                [src for _, src in shared_sources],
                                protect=True,
                                stop_event=stop_event,
                                bytes_callback=bytes_callback,
                            )
                        except RuntimeError:
                            if stop_event is None or not stop_event.is_set():
                                raise
                            return time.time() - t_shared, 0.0
                        for (fqn, src), (handle, tensor) in zip(shared_sources, loaded):
                            shared[fqn] = tensor
                            if weight_handles is not None:
                                weight_handles[fqn] = handle
                            if shared_weight_sources is not None:
                                shared_weight_sources[fqn] = src
                        t_b += time.time() - t_shared
                else:
                    fallback_bound = bound_items
                if fallback_bound:
                    t_b += fetch_bound_tensors(
                        fallback_bound,
                        manifest["files"],
                        shared,
                        device,
                        cas_dir=cas_dir,
                        stop_event=stop_event,
                        bytes_callback=bytes_callback,
                        copy_worker_hook=copy_worker_hook,
                        sharding=sharding,
                    )
                t_s = 0.0
                if binding.get("stacked"):
                    t_s = fetch_stacked_tensors(
                        binding["stacked"],
                        manifest["tensors"],
                        manifest["files"],
                        shared,
                        device,
                        cas_dir=cas_dir,
                        stop_event=stop_event,
                        bytes_callback=bytes_callback,
                        sharding=sharding,
                    )
                return t_b, t_s

            f_dense = pool.submit(fetch_dense)
            t_probe_start = time.time()
            probe = torch.export.load(os.path.join(artifact_dir, program_name))
            probe_meta = {**probe.state_dict, **probe.constants}
            t_probe = time.time() - t_probe_start
            timing_bound, timing_stacked = f_dense.result()
    else:
        t_probe_start = time.time()
        probe = torch.export.load(os.path.join(artifact_dir, program_name))
        probe_meta = {**probe.state_dict, **probe.constants}
        t_probe = time.time() - t_probe_start
        timing_bound, timing_stacked = 0.0, 0.0
        _allocate_empty_weights(binding, probe_meta, shared, device, sharding=sharding)

    for fqn in binding.get("derived", []):
        tensor = derived_tensor(fqn, probe_meta[fqn], config).to(device)
        if sharding is not None:
            sharding.shard_tensor(fqn, tensor)
        shared[fqn] = tensor
    for fqn in binding.get("unused", []):
        meta = probe_meta[fqn]
        shared[fqn] = torch.empty(0, dtype=meta.dtype, device=device)
    state_specs = {
        fqn: (probe_meta[fqn].shape, probe_meta[fqn].dtype)
        for fqn in binding.get("state", [])
    }
    scratch = {
        fqn: torch.zeros(shape, dtype=dtype, device=device)
        for fqn, (shape, dtype) in state_specs.items()
    }
    if sharding is not None:
        for fqn, tensor in scratch.items():
            sharding.shard_tensor(fqn, tensor)
        xla_runtime.sync()
    tensors = {**shared, **scratch}
    aliases = binding.get("aliases", {})
    tensors.update({alias: tensors[canonical]
                    for alias, canonical in aliases.items()
                    if canonical in tensors})
    decode = load_program(probe, tensors, device, sharding=sharding).module()
    return decode, shared, state_specs, scratch, probe, t_probe, timing_bound, timing_stacked


def load_dense_decode_artifact(
    artifact_dir: str,
    plan: Any,
    device: str = "cpu",
    cas_dir: str | None = None,
    program_name: str = "decode.pt2",
    load_weights: bool = True,
) -> torch.fx.GraphModule:
    """Loads the dense decode (or verify) module for an artifact and plan."""
    with open(os.path.join(artifact_dir, "manifest.json")) as f:
        manifest = json.load(f)
    if load_weights and plan["blob_dir"]:
        from . import localblobs
        manifest["files"], _ = localblobs.localize(
            manifest["files"], plan["blob_dir"], plan["blob_bucket"])
    with open(os.path.join(artifact_dir, "binding.json")) as f:
        binding = json.load(f)
    model_type = manifest["config"].get("model_type")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if model_type in CONFIG_MAPPING:
        config = CONFIG_MAPPING[model_type].from_dict(manifest["config"])
    else:
        from transformers import PretrainedConfig
        config = PretrainedConfig.from_dict(manifest["config"])
    decode, _, _, _, _, _, _, _ = load_dense_decode(
        artifact_dir, manifest, binding, config, device, cas_dir=cas_dir,
        program_name=program_name, load_weights=load_weights)
    return decode


class Engine:
    _copy_worker_hook = None

    def __init__(self, artifact_dir, device="cpu",
                 cas_dir=None, external_dir=None, plan_given=None,
                 _copy_worker_hook=None, progress_callback=None,
                 plan: plan_pb2.PlanFile | None = None,
                 run_record_file=None, step_plan_file=None,
                 step_plan_out_file=None,
                 apply_process_knobs: bool = True,
                 worker: worker_server.TensorWorkerServicer | None = None,
                 modelstore_url: str = "",
                 aoti_cache_dir: str | None = None,
                 blob_dir: str | None = None):
        from transformers import AutoTokenizer
        from transformers.models.auto.configuration_auto import (
            CONFIG_MAPPING)

        self.artifact_dir = artifact_dir
        self.modelstore_url = modelstore_url.rstrip("/")
        self._is_xla = xla_runtime.is_xla_device_name(str(device))
        self._sharding: xla_runtime.SPMDSharding | None = xla_runtime.activate_spmd(
            plan, str(device)
        )
        if self._is_xla:
            self.device = str(xla_runtime.resolve_device(str(device)))
            self._plan_device = "tpu"
        else:
            self.device = str(device)
            self._plan_device = self.device
        self._cas_dir = cas_dir
        self._copy_worker_hook = _copy_worker_hook or self._copy_worker_hook
        self.progress_callback = progress_callback

        merged_given = dict(plan_given or {})
        run_record_path, _ = env_text("VXPU_RUN_RECORD", None)
        self.run_record_file = (
            run_record_path if run_record_file is None else (run_record_file or None)
        )
        self.checks = {}

        self._artifact_dir = artifact_dir
        self._plan_file: plan_pb2.PlanFile | None = plan
        self._program: plan_pb2.Program | None = physplan.select_program(plan)
        self._plan_hash = None
        self._tree_commit = None
        self._artifact_md5 = None
        if self._program is not None:
            for k, v in physplan.apply_program_env(self._program).items():
                if k in merged_given and merged_given[k] != v:
                    raise ConfigError(
                        f"plan switch {k}={v} conflicts with coordinator switch {k}={merged_given[k]}"
                    )
                merged_given[k] = v

        if self.run_record_file:
            if plan is not None:
                self._plan_hash = (
                    plan.plan_hash
                    or hashlib.sha256(plan.SerializeToString()).hexdigest()
                )
                if plan.tree_commit:
                    self._tree_commit = plan.tree_commit
            if plan is not None and plan.artifact_md5:
                self._artifact_md5 = plan.artifact_md5
            else:
                self._artifact_md5 = physplan.compute_artifact_md5(artifact_dir)

        # The physical plan: every choice about how this engine runs the
        # artifact, made here once and reported by explain() (plan.py).
        effective_blob_dir = blob_dir or (worker.blob_dir if worker is not None else "") or None
        self.plan = Plan(
            self._plan_device,
            external_dir=external_dir,
            given=merged_given,
            program=self._program,
            apply_process_knobs=apply_process_knobs,
            aoti_cache_dir=aoti_cache_dir,
            blob_dir=effective_blob_dir,
        )
        speculation.check_plan_compatibility(self._plan_file, self.plan)
        if self._plan_file is not None and self._plan_file.programs:
            segments.check_plan(self._plan_file, self._plan_device, self.plan["aoti_cache_dir"])
        self.step_plan_file = step_plan_file or self.plan["step_plan_file"]
        self.step_plan_out_file = step_plan_out_file or self.plan["step_plan_out_file"] or self.step_plan_file
        # Where the tensors the graphs call out for (expert banks, n-gram
        # tables) are placed: None keeps them in host memory; a directory
        # (local SSD) memory-maps them from files there, the page cache
        # being the RAM tier. VXPU_EXTERNAL_DIR sets it for the executor.
        self.external_dir = self.plan["external_dir"]
        self._blob_dir: str = self.plan["blob_dir"] or ""
        with open(os.path.join(artifact_dir, "manifest.json")) as f:
            self.manifest = json.load(f)
        # this machine's local weight tier: read checkpoint files from local
        # disk, copying the missing ones from the weight bucket first
        if self._blob_dir:
            from . import localblobs
            self.manifest["files"], summary = localblobs.localize(
                self.manifest["files"], self._blob_dir, self.plan["blob_bucket"])
            if summary["local"] > 0 or self.plan["blob_dir"]:
                print(f"[vxpu] local weight tier: {summary['local']} of {summary['files']} files on local disk", flush=True)
        with open(os.path.join(artifact_dir, "binding.json")) as f:
            self.binding = json.load(f)
        self._speculation = speculation.resolve_speculation(
            self._plan_file, self.artifact_dir, self.binding, self.manifest
        )
        if cas_dir:
            os.makedirs(cas_dir, exist_ok=True)

        model_type = self.manifest["config"].get("model_type")
        if model_type in CONFIG_MAPPING:
            self.config = CONFIG_MAPPING[model_type].from_dict(self.manifest["config"])
        else:
            # A model transformers does not implement (DeepSeek-V4.1 runs
            # from the model maker's module): a plain config carries what
            # generation needs (eos ids, vocab size).
            from transformers import PretrainedConfig
            self.config = PretrainedConfig.from_dict(self.manifest["config"])
        self.max_cache_len = int(self.binding.get("max_cache_len", 1024))
        # Tokenizer/processor files are not yet part of the manifest.
        # Generate (ids in, ids out) needs none; Chat does. A local
        # checkpoint without tokenizer files (the test fixtures) loads
        # without one; for a Hub repo a failed fetch fails the load, so
        # a transient Hub error is reported as one rather than as a
        # model with no tokenizer.
        self.tokenizer, self.generation_config = self._load_tokenizer_and_generation_config()
        self.eos_ids = self._eos_ids()
        self._vocab_cache = None
        if self.tokenizer is not None and getattr(self.tokenizer, "chat_template", None) is None:
            self.tokenizer.chat_template = (
                "{% for message in messages %}"
                "{{ message['role'] | capitalize }}: {{ message['content'] }}\\n"
                "{% endfor %}"
                "{% if add_generation_prompt %}"
                "Assistant:"
                "{% endif %}"
            )

        # Weights move to the device once: both programs then
        # alias the same storage (device pass no-ops on tensors already
        # in place), so a session costs cache memory, not a weight copy.
        self.shared = {}
        self._shard_cache = {}
        self.bytes_fetched: int = 0
        self.external_bytes_fetched: int = 0
        self._timing_bound = 0.0
        self._timing_banks = 0.0
        self._timing_stacked = 0.0
        self._timing_graph = 0.0
        # What the graphs call out for (ops.py), owned here: it is freed
        # with the engine and seen by the ops only while this engine runs
        # a graph (external_scope).
        self.external = ops.External()
        self.expert_mover = None  # experts_gpu.Mover, when hot experts move with the traffic
        self.external.plan = self.plan  # the ops dispatch by this engine's plan
        # Names the graphs use for a tensor that is also known under a
        # canonical name (a cache tensor lifted both as a wrapper buffer
        # and as a constant); bound to the same tensor as the canonical.
        self.aliases = self.binding.get("aliases", {})
        self.min_prefill_len = self.binding.get("min_prefill_len", 1)
        self._paged_kv_spec, kv_num_pages = paged_kv.resolve_plan_kv_pool(
            self._plan_file,
            self.binding,
            int(self.plan["kv_pool_pages"]) or None,
        )
        self._kv_pool: paged_kv.KVPagePool | None = None
        if self._paged_kv_spec is not None and kv_num_pages is not None:
            if self._plan_file is not None and self._plan_file.HasField("kv_page_pool"):
                self.plan._set(
                    "kv_pool_pages",
                    kv_num_pages,
                    "plan_file",
                    (),
                    "physical KV page count instructed by PlanFile.kv_page_pool",
                )
            self._kv_pool = paged_kv.KVPagePool(self._paged_kv_spec, kv_num_pages, self.device)
            if self._sharding is not None:
                self._sharding.shard_tensor("k_pool", self._kv_pool.k_pool)
                self._sharding.shard_tensor("v_pool", self._kv_pool.v_pool)
                self._sharding.shard_tensor("block_table", self._kv_pool.block_table)
                xla_runtime.sync()

        self.sessions = {}
        self._lock = threading.Lock()
        self._draft = None
        self._drafter: speculation.DraftRuntime | None = None
        self._verify = None
        self._verify_run = None
        self._verify_split = None
        self._decode_split = None
        self._dataflow_graph = None
        self._resident = None  # set when the split decode keeps one bound state
        self._resident_owner = None
        self._resident_owner_session: dict[str, Any] | None = None
        self._owns_worker = worker is None
        self.worker: worker_server.TensorWorkerServicer = (
            worker
            if worker is not None
            else worker_server.TensorWorkerServicer(
                default_device=self.device,
                keep_alive_s=0,
                blob_dir=self._blob_dir,
                package_dir=self.plan["aoti_cache_dir"],
            )
        )
        self._worker_model_session_id, _ = self.worker.open_session(
            self.device, managed=True, engine_lock=self._lock
        )
        self.shared: dict[str, torch.Tensor]
        self.weight_handles: dict[str, int] = {}
        self._shared_weight_sources: dict[str, worker_memory.WeightSource] = {}
        self._ranges = []  # the ranges of layers after this engine's, on other engines (attach_ranges)
        self._current = None  # the session being generated for

        self._bytes_lock = threading.Lock()

        def on_bytes(downloaded):
            with self._bytes_lock:
                self.bytes_fetched += downloaded
                fetched = self.bytes_fetched
            if self.progress_callback:
                self.progress_callback(fetched)

        has_external = bool(self.binding.get("external"))
        stop_event = threading.Event()
        pool = ThreadPoolExecutor(max_workers=2 if has_external else 1)
        try:
            f_external = None
            if has_external:
                from . import deepseek_v41 as ds
                args = ds.model_args(self.manifest["source"]["repo"], self.max_cache_len)
                mm = external_files_dir(self.external_dir, self.manifest)
                self.external.remote_nodes = self._connect_remote_nodes()
                self._remote_layers = {i for kind, i in self.external.remote_nodes if kind == "experts"}
                remote_tables = {i for kind, i in self.external.remote_nodes if kind == "engram"}
                specs = self.binding["external"].get("experts", {})
                if self.plan["layer_range"]:
                    self._remote_layers |= {int(layer) for layer in specs if not self._in_range(int(layer))}
                    remote_tables |= {int(k) for k in self.binding["external"].get("engram", {}) if not self._in_range(int(k))}
                local = {int(layer) for layer in specs} - self._remote_layers
                local_tables = {int(k) for k in self.binding["external"].get("engram", {})} - remote_tables
                f_external = pool.submit(
                    self._fetch_external_tensors, self.binding["external"], cas_dir, mm, local, local_tables, stop_event)

            (self._decode, self.shared, self.state_specs, scratch, probe, t_probe,
             self._timing_bound, self._timing_stacked) = load_dense_decode(
                artifact_dir, self.manifest, self.binding, self.config, self.device,
                cas_dir=cas_dir, stop_event=stop_event, bytes_callback=on_bytes,
                copy_worker_hook=self._copy_worker_hook,
                sharding=self._sharding,
                worker=self.worker,
                worker_session_id=self._worker_model_session_id,
                blob_dir=self._blob_dir,
                weight_handles=self.weight_handles,
                shared_weight_sources=self._shared_weight_sources)
            for name, tensor in sorted(self.shared.items()):
                if isinstance(tensor, torch.Tensor) and name not in self.weight_handles:
                    self.weight_handles[name] = self.worker.register_tensor(
                        self._worker_model_session_id,
                        tensor,
                        read_only=True,
                        protect=True,
                    )

            if f_external is not None and f_external.done() and f_external.exception() is not None:
                raise f_external.exception()

            # Build the graphs while another thread fetches external tensors.
            # The graphs do not hold external banks as attributes, so _build
            # runs concurrently with fetching expert banks and n-gram tables.
            if has_external:
                f_build = pool.submit(self._build, probe, scratch)
                done, not_done = concurrent.futures.wait(
                    [f_build, f_external], return_when=concurrent.futures.FIRST_EXCEPTION)
                for f in done:
                    if f.exception() is not None:
                        raise f.exception()
                if not_done:
                    done2, _ = concurrent.futures.wait(not_done)
                    for f in done2:
                        if f.exception() is not None:
                            raise f.exception()
                fetched_experts, fetched_engram = f_external.result()
                self._assemble_external(self.binding["external"], args, mm, local, remote_tables, fetched_experts, fetched_engram)
            else:
                self._build(probe, scratch)
            if self.plan["step_graph"]:
                self._decode_split.build_packages(self.external)
            if self.plan["dataflow"] and self.plan["step_graph_file"]:
                self._write_step_graph()
            self._release_host_mappings()
        except Exception:
            stop_event.set()
            pool.shutdown(wait=True)
            self.close()
            raise
        pool.shutdown(wait=True)

        if self._blob_dir:
            # the weights are loaded: the blob files' cached pages would only
            # crowd out what the engine reads every token (tables read every
            # token keep their pages)
            from . import localblobs
            keep_shas = {t.file_backed.sha for t in getattr(self.external, "engram", {}).values()
                         if getattr(t, "file_backed", None) is not None} if hasattr(self, "external") else set()
            released = localblobs.release(self.manifest["files"], self._blob_dir, exclude_shas=keep_shas)
            if released > 0 or self.plan["blob_dir"]:
                print(f"[vxpu] released the page cache of {released} local blob files", flush=True)

        parts = []
        concurrent_fetch = []
        if self._timing_bound > 0 or self.binding.get("bound"):
            concurrent_fetch.append(f"bound {self._timing_bound:.1f}s")
        if self._timing_stacked > 0 or self.binding.get("stacked"):
            concurrent_fetch.append(f"stacked {self._timing_stacked:.1f}s")
        if concurrent_fetch:
            parts.append(
                f"concurrent phases: {', '.join(concurrent_fetch)}, probe {t_probe:.1f}s")
        else:
            parts.append(f"probe {t_probe:.1f}s")

        if self.binding.get("external"):
            parts.append(
                f"concurrent phases: external {self._timing_banks:.1f}s, "
                f"graph {self._timing_graph:.1f}s")
        else:
            parts.append(f"graph {self._timing_graph:.1f}s")

        self.load_breakdown = ", ".join(parts)
        self.plan.note(f"load: {self.load_breakdown}")

        print("[vxpu] " + self.plan.summary(self.plan_ops()).replace("\n", "\n[vxpu] "), flush=True)

    def _on_bytes(self, downloaded):
        with self._bytes_lock:
            self.bytes_fetched += downloaded
            fetched = self.bytes_fetched
        if self.progress_callback:
            self.progress_callback(fetched)

    def _fetch_bound(self, cas_dir, stop_event=None):
        """Fetch bound tensors concurrently. Copy them to the device on a
        worker thread, using a dedicated CUDA stream when running on CUDA.
        Stop early if stop_event is set."""
        self._timing_bound = fetch_bound_tensors(
            list(self.binding.get("bound", {}).items()),
            self.manifest["files"],
            self.shared,
            self.device,
            cas_dir=cas_dir,
            stop_event=stop_event,
            bytes_callback=self._on_bytes,
            copy_worker_hook=self._copy_worker_hook,
        )

    def _fetch_stacked(self, cas_dir, stop_event=None):
        """Fetch stacked parameters assembled from checkpoint per-expert tensors.
        Stop early if stop_event is set."""
        self._timing_stacked = fetch_stacked_tensors(
            self.binding.get("stacked", {}),
            self.manifest["tensors"],
            self.manifest["files"],
            self.shared,
            self.device,
            cas_dir=cas_dir,
            stop_event=stop_event,
            bytes_callback=self._on_bytes,
        )

    def _fetch_external_tensors(self, external, cas_dir, mm, local_experts, local_tables, stop_event=None):
        """Fetch expert tables and n-gram table tensors into host memory without
        constructing modules. Stop early if stop_event is set."""
        t_start = time.time()
        specs = external.get("experts", {})
        fetched_experts = load_expert_tables(
            self.manifest, specs, layers=local_experts, shard_cache=self._shard_cache,
            stop_event=stop_event)
        if stop_event is not None and stop_event.is_set():
            return None, None

        use_file_tables = not self.plan["step_graph"] and kernels.available()
        if self.plan["step_graph"] and external.get("engram"):
            self.plan.note("n-gram tables copied: step graph native packages require resident tensors (#470)")

        fetched_engram = {}
        for key, spec in external.get("engram", {}).items():
            layer = int(key)
            if local_tables is not None and layer not in local_tables:
                continue
            if stop_event is not None and stop_event.is_set():
                return None, None
            w_ref = self.manifest["tensors"][spec["weight"]]
            s_ref = self.manifest["tensors"][spec["scale"]]
            w_url = self.manifest["files"][w_ref["file_sha256"]]["source"]
            s_url = self.manifest["files"][s_ref["file_sha256"]]["source"]
            if (use_file_tables
                    and w_url.startswith("file://") and s_url.startswith("file://")
                    and w_ref["file_sha256"] == s_ref["file_sha256"]):
                path = w_url[len("file://"):]
                fd = os.open(path, os.O_RDONLY)
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    except OSError:
                        pass
                rows = w_ref["shape"][0]
                file_table = FileTable(
                    fd=fd,
                    sha=w_ref["file_sha256"],
                    weight_offset=w_ref["offset"],
                    scale_offset=s_ref["offset"],
                    weight_row_bytes=w_ref["length"] // rows,
                    scale_row_bytes=s_ref["length"] // rows,
                    rows=rows,
                    weight_dtype=DTYPES[w_ref["dtype"]],
                    scale_dtype=DTYPES[s_ref["dtype"]],
                )
                weakref.finalize(file_table, os.close, fd)
                fetched_engram[layer] = file_table
                continue
            weight, downloaded = fetch_tensor(w_ref, self.manifest["files"], cas_dir, mmap_dir=mm, stop_event=stop_event)
            with self._bytes_lock:
                self.bytes_fetched += downloaded
                self.external_bytes_fetched += downloaded
                fetched = self.bytes_fetched
            if self.progress_callback:
                self.progress_callback(fetched)
            if stop_event is not None and stop_event.is_set():
                return None, None
            scale, downloaded = fetch_tensor(s_ref, self.manifest["files"], cas_dir, mmap_dir=mm, stop_event=stop_event)
            with self._bytes_lock:
                self.bytes_fetched += downloaded
                self.external_bytes_fetched += downloaded
                fetched = self.bytes_fetched
            if self.progress_callback:
                self.progress_callback(fetched)
            if mm:  # memory-mapped, read row by row at random: no readahead (#364)
                advise_random(weight)
                advise_random(scale)
            fetched_engram[layer] = (weight, scale)
        self._timing_banks = time.time() - t_start
        return fetched_experts, fetched_engram

    def _assemble_external(self, external, args, mm, local_experts, remote_tables, fetched_experts, fetched_engram):
        """Assemble host-side external modules from fetched tensors.

        The host_experts and host_engram functions construct modules under
        deepseek_v41.bf16_default(), which sets PyTorch's default dtype to
        bfloat16 process-wide. Run this method only after _build finishes on
        the other thread. That prevents tensors created during graph construction
        or lowering from silently turning into bfloat16.
        """
        from . import deepseek_v41 as ds
        from . import ops
        specs = external.get("experts", {})
        if fetched_experts:
            for layer, table in fetched_experts.items():
                self.external.experts[layer] = ds.host_experts(layer, args, table)
        for layer in sorted({int(layer) for layer in specs} & self._remote_layers):
            self.external.experts[layer] = ds.host_experts(layer, args)
        if self.plan["gpu_experts"] and self.external.experts:
            self._place_hot_experts(self.plan["gpu_experts"])
        if self.plan["expert_mailboxes"] and self.external.experts:
            self._attach_mailboxes()
        if fetched_engram:
            engram = external.get("engram", {})
            has_file_tables = False
            for layer, item in fetched_engram.items():
                spec = engram[str(layer)]
                if isinstance(item, FileTable):
                    has_file_tables = True
                    embed = ds.host_engram(int(layer), spec["num_embeddings"], spec["dim"])
                    embed.file_backed = item
                    self.external.engram[int(layer)] = embed
                else:
                    weight, scale = item
                    self.external.engram[int(layer)] = ds.host_engram(
                        int(layer), spec["num_embeddings"], spec["dim"], weight, scale)
                ops.ENGRAM_DIM[int(layer)] = spec["dim"]
            if has_file_tables:
                k = kernels.load()
                if k is not None and k.io_uring_ready():
                    self.plan.note("n-gram tables: rows read straight from checkpoint files with io_uring")
                else:
                    self.plan.note("n-gram tables: rows read straight from checkpoint files with pread (io_uring unavailable)")
        for key in remote_tables:
            ops.ENGRAM_DIM[key] = external.get("engram", {})[str(key)]["dim"]

    def _bind_external(self, external, cas_dir):
        """Tensors the graphs call out for (ops.py): the expert banks and
        the n-gram tables. They stay on the host, assembled as the model's
        own modules so the fork's code computes on them; the graphs, on
        whatever device they run, reach them through the ops. A device
        copy of 272 GB of experts is exactly what this avoids."""
        from . import deepseek_v41 as ds
        args = ds.model_args(self.manifest["source"]["repo"], self.max_cache_len)
        mm = external_files_dir(self.external_dir, self.manifest)
        self.external.remote_nodes = self._connect_remote_nodes()
        self._remote_layers = {i for kind, i in self.external.remote_nodes if kind == "experts"}
        remote_tables = {i for kind, i in self.external.remote_nodes if kind == "engram"}
        specs = external.get("experts", {})
        if self.plan["layer_range"]:  # another executor runs the other ranges, with their experts (#387)
            self._remote_layers |= {int(layer) for layer in specs if not self._in_range(int(layer))}
            remote_tables |= {int(k) for k in external.get("engram", {}) if not self._in_range(int(k))}
        local = {int(layer) for layer in specs} - self._remote_layers
        local_tables = {int(k) for k in external.get("engram", {})} - remote_tables
        fetched_experts, fetched_engram = self._fetch_external_tensors(external, cas_dir, mm, local, local_tables)
        self._assemble_external(external, args, mm, local, remote_tables, fetched_experts, fetched_engram)

    def _in_range(self, layer):
        """Whether this engine runs `layer` (all of them without a layer range)."""
        rng = self.plan["layer_range"]
        return rng is None or (layer >= rng[0] and (rng[1] is None or layer < rng[1]))

    def _connect_remote_nodes(self):
        """{(collection, index): ops.RemoteNode} for the plan's remote_nodes
        (name=tcp://host:port/index, ...): the host node of each name, from
        the decode graph split as it is split everywhere, and a connection
        per server."""
        from . import kernels, nodes
        spec = self.plan["remote_nodes"]
        if not spec:
            return {}
        calls = nodes.host_calls(nodes.decode_split(self.artifact_dir))
        k = kernels.load()
        if k is None:
            raise RuntimeError(f"remote_nodes: the node client needs the CPU kernels: {kernels.why_not()}")
        clients, remote = {}, {}
        for item in spec.split(","):
            name, address = item.split("=", 1)
            if name not in calls:
                raise ValueError(f"remote_nodes: {name} is not a host node of this artifact's decode step")
            if not address.startswith("tcp://"):
                raise ValueError(f"remote_nodes: {address}: only tcp:// mailboxes so far")
            server, index = address[len("tcp://"):].rsplit("/", 1)
            if server not in clients:
                host, port = server.rsplit(":", 1)
                clients[server] = k.NodeClient(host, int(port))
            remote[calls[name]] = ops.RemoteNode(clients[server], int(index), address)
        print(f"[vxpu] remote nodes: {', '.join(f'{k}.{i}' for k, i in sorted(remote))}", flush=True)
        return remote

    def _attach_mailboxes(self):
        """Decode's experts as mailboxes (mailboxes.py): per layer, the GPU
        pools of its residency, and the CPU here for the rest. (A layer a
        node server serves never reaches its mailboxes.)"""
        from . import mailboxes
        owners = collections.Counter()
        for layer, moe in self.external.experts.items():
            if layer in self._remote_layers:
                continue
            res = getattr(moe, "_vxpu_hot", None)
            moe._vxpu_mailboxes = mailboxes.Layer(moe, layer, residency=res)
            owners["cpu"] += 1
            for pool in (res.pools if res else []):
                owners[str(pool.device)] += 1
        msg = "expert mailboxes, layers per owner: " + ", ".join(f"{k} {v}" for k, v in sorted(owners.items()))
        print(f"[vxpu] {msg}", flush=True)
        self.plan.note(msg)

    def _place_hot_experts(self, spec):
        """Hold the placement's hot experts on the GPUs (experts_gpu.py)."""
        from . import experts_gpu
        gpus = experts_gpu.load_placement(spec)
        devices = experts_gpu.devices_for(self.device)
        if len(gpus) > len(devices):
            raise ValueError(f"the placement names {len(gpus)} GPUs; {len(devices)} are visible")
        for layer, moe in self.external.experts.items():
            if layer in self._remote_layers:
                continue  # a node server holds its banks: none here to copy from
            by_device = [(dev, gpu.get(layer)) for dev, gpu in zip(devices, gpus)]
            if any(ids for _, ids in by_device):
                moe._vxpu_hot = experts_gpu.Residency(moe, by_device)
        placed = [m._vxpu_hot for m in self.external.experts.values() if getattr(m, "_vxpu_hot", None)]
        if self.plan["gpu_experts_moves"] and self.plan["step_graph"]:
            self.plan.note("hot experts stay where the placement put them: moving them would rewrite slot maps "
                           "while the step graph replays")
        elif self.plan["gpu_experts_moves"]:
            self.expert_mover = experts_gpu.Mover(self.plan["gpu_experts_moves"],
                                                  self.plan["gpu_experts_request_weight"])
            counts = experts_gpu.load_counts(spec)
            for layer, moe in sorted(self.external.experts.items()):
                if getattr(moe, "_vxpu_hot", None):
                    self.expert_mover.attach(moe._vxpu_hot, counts.get(layer))
        total = sum(m.n_local_experts for m in self.external.experts.values())
        per_device = []
        for dev in devices:
            pools = [p for r in placed for p in r.pools if p.device == dev]
            if pools:
                per_device.append(f"{dev} {sum(p.count for p in pools)} ({sum(p.bytes for p in pools) / 1e9:.1f} GB)")
        msg = (f"hot experts on {', '.join(per_device)}: {sum(r.count for r in placed)} of {total}, "
               f"in {len(placed)} layers" + (f"; moving with the traffic, {self.plan['gpu_experts_moves']} at once, "
                                             f"request weight {self.plan['gpu_experts_request_weight']:g}"
                                             if self.expert_mover else ""))
        print(f"[vxpu] {msg}", flush=True)
        self.plan.note(msg)

    def external_scope(self):
        """The context in which this engine's graphs must run: the ops
        answer from this engine's external tensors. generate() enters it;
        a caller invoking the programs directly (a per-layer probe) must."""
        return ops.bound(self.external)

    def _load_tokenizer_from(
        self,
        repo: str,
        revision: str | None,
        *,
        check_local_files: bool = True,
    ) -> Any:
        """Loads a tokenizer from repo at revision, or returns None for a local checkpoint without tokenizer files."""
        from transformers import AutoTokenizer

        if check_local_files and not _has_tokenizer_files(repo):
            print(f"[vxpu] {repo} has no tokenizer files; "
                  "Chat is unavailable, Generate works", flush=True)
            return None
        if revision is not None:
            return AutoTokenizer.from_pretrained(repo, revision=revision)
        return AutoTokenizer.from_pretrained(repo)

    def _load_generation_config_from(self, repo: str, revision: str | None) -> dict[str, Any]:
        """Returns generation_config.json from repo as a dict, or an empty dict if unavailable.

        It carries the token IDs that end a chat turn (for example, Gemma 4's
        <end_of_turn>, <turn|>, and <|tool_response>) and the sampling defaults
        that transformers' generate() uses. Like the tokenizer, Engine fetches
        it from the source repo until it is part of the manifest.
        """
        from transformers import GenerationConfig

        try:
            if revision is not None:
                return GenerationConfig.from_pretrained(repo, revision=revision).to_dict()
            return GenerationConfig.from_pretrained(repo).to_dict()
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] no generation_config: {e}", flush=True)
            return {}

    def _load_tokenizer_and_generation_config(self) -> tuple[Any, dict[str, Any]]:
        """Loads tokenizer and generation config from a local checkpoint, modelstore, or the default Hub."""
        source = self.manifest["source"]
        repo = str(source["repo"])
        if os.path.isdir(repo):
            return (
                self._load_tokenizer_from(repo, None),
                self._load_generation_config_from(repo, None),
            )

        revision = _source_revision(source)
        if self.modelstore_url:
            from huggingface_hub import snapshot_download

            with tempfile.TemporaryDirectory(prefix="vxpu-modelstore-meta-") as tmp_dir:
                local_dir = os.path.join(tmp_dir, "repo")
                cache_dir = os.path.join(tmp_dir, "cache")
                try:
                    snapshot_download(
                        repo,
                        revision=revision,
                        endpoint=self.modelstore_url,
                        local_dir=local_dir,
                        cache_dir=cache_dir,
                        allow_patterns=list(_METADATA_ALLOW_PATTERNS),
                    )
                except Exception as e:  # noqa: BLE001
                    if not _is_modelstore_not_found(e):
                        raise
                    print(
                        f"[vxpu] {repo} not found in modelstore ({self.modelstore_url}); "
                        "falling back to default Hub",
                        flush=True,
                    )
                else:
                    return (
                        self._load_tokenizer_from(local_dir, None, check_local_files=False),
                        self._load_generation_config_from(local_dir, None),
                    )

        return (
            self._load_tokenizer_from(repo, revision),
            self._load_generation_config_from(repo, revision),
        )

    def _eos_ids(self):
        """Every id that ends a turn.

        Chat models stop on more than the tokenizer's eos: Gemma emits
        <end_of_turn> (config eos_token_id lists several ids). Union the
        model config, its text config, and the tokenizer.
        """
        sources = [self.manifest["config"],
                   self.manifest["config"].get("text_config") or {},
                   self.generation_config]
        ids = set()
        for source in sources:
            eos = source.get("eos_token_id")
            if isinstance(eos, int):
                ids.add(eos)
            elif isinstance(eos, (list, tuple)):
                ids.update(int(i) for i in eos)
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        return ids

    def _build(self, probe, scratch):
        """Build and compile the prefill and decode graphs once with real weights in place.
        Bind scratch state now and overwrite it per session at chat time."""
        t_start = time.time()
        tensors = {**self.shared, **scratch}
        # Aliases must be placed too (an unplaced constant stays on the
        # meta device); _bind below re-points them at the canonical
        # tensors once the programs are on the device.
        tensors.update({alias: tensors[canonical]
                        for alias, canonical in self.aliases.items()
                        if canonical in tensors})
        self._prefill = load_program(
            os.path.join(self.artifact_dir, "prefill.pt2"),
            tensors, self.device, sharding=self._sharding).module()
        self._decode = load_program(
            probe,
            tensors, self.device, sharding=self._sharding).module()
        if self._kv_pool is None:
            shared = share_state(self._prefill, self._decode,
                                 self.binding["state"])
            assert shared > 0, "prefill/decode share no cache state"
        if self._speculation is not None:
            spec = self._speculation.spec
            self._verify = load_program(
                os.path.join(self.artifact_dir, spec.verify_program),
                tensors, self.device, sharding=self._sharding).module()
            if self._kv_pool is None:
                verify_shared = share_state(
                    self._prefill, self._verify, self.binding["state"])
                assert verify_shared > 0, "prefill/verify share no cache state"
            if spec.is_separate_model:
                draft_kv_pool = (
                    self._plan_file.kv_page_pool
                    if self._plan_file is not None and self._plan_file.HasField("kv_page_pool")
                    else None
                )
                self._drafter = self._speculation.adapter.load_draft_runtime(
                    spec,
                    self.device,
                    cas_dir=self._cas_dir,
                    draft_program=self._speculation.draft_program,
                    kv_page_pool=draft_kv_pool,
                    aoti_cache_dir=self.plan["aoti_cache_dir"],
                    blob_dir=self.plan["blob_dir"],
                )
            else:
                self._draft = load_program(
                    os.path.join(self.artifact_dir, spec.draft_program),
                    tensors, self.device, sharding=self._sharding).module()
                if self._kv_pool is None:
                    draft_shared = share_state(
                        self._prefill, self._draft, self.binding["state"])
                    assert draft_shared > 0, "prefill/draft share no cache state"
        self._bind(scratch)  # aliases -> the canonical tensors, all graphs
        if self._sharding is not None:
            xla_runtime.sync()
            self.plan.note(f"tpu spmd: {self._sharding.describe()}")
        self._decode_run = self._decode
        self._verify_run = self._verify
        self._prefill_run = self._prefill
        if self._program is not None and self._program.segments:
            captured = sum(
                1 for seg in self._program.segments
                if seg.run == plan_pb2.SEGMENT_RUN_CAPTURED
            )
            xla_segs = sum(
                1 for seg in self._program.segments
                if seg.run == plan_pb2.SEGMENT_RUN_XLA
            )
            if self._speculation is not None:
                assert self._verify is not None
                self._verify_split = segments.apply_plan(
                    self._verify,
                    self._program,
                    self._plan_device,
                    self.plan["aoti_cache_dir"],
                    direct=self.plan["direct_host_ops"],
                    plan=self.plan,
                    worker=self.worker,
                    worker_session_id=self._worker_model_session_id,
                )
                self._segment_info = segment_info(self._verify_split.split)
                total, packaged = self._verify_split.vxpu_segments
                print(
                    f"[vxpu] verify graph follows plan: {total} segments, {packaged} packaged, {captured} captured, {xla_segs} xla",
                    flush=True,
                )
                self._verify_run = self._verify_split
            else:
                self._decode_split = segments.apply_plan(
                    self._decode,
                    self._program,
                    self._plan_device,
                    self.plan["aoti_cache_dir"],
                    direct=self.plan["direct_host_ops"],
                    plan=self.plan,
                    worker=self.worker,
                    worker_session_id=self._worker_model_session_id,
                )
                self._segment_info = segment_info(self._decode_split.split)
                total, packaged = self._decode_split.vxpu_segments
                print(
                    f"[vxpu] decode graph follows plan: {total} segments, {packaged} packaged, {captured} captured, {xla_segs} xla",
                    flush=True,
                )
                self._decode_run = self._decode_split
            if self._is_xla and xla_segs > 0:
                self._prefill_run = segments.compile_prefill_xla(
                    self._prefill,
                    direct=self.plan["direct_host_ops"],
                )
            self._resident = scratch
            self._resident_owner = None
            if packaged > 0 and str(self.device).startswith("cuda"):
                for tensor in scratch.values():
                    torch._dynamo.mark_static_address(tensor)
        if self.plan["dataflow"]:
            self._configure_step_execution(scratch)
        if self.plan["remote_ranges"]:  # other executors run the layers after this engine's range (#387)
            from .rangeserver import RemoteRange
            ranges = []
            for item in self.plan["remote_ranges"].split(","):
                span, address = item.split("=", 1)
                ranges.append(RemoteRange(address, self.device))
                print(f"[vxpu] layers {span} on {address}", flush=True)
            self.attach_ranges(ranges)
        if self._kv_pool is not None:
            self._prefill_run = self._wrap_paged(self._prefill_run)
            self._decode_run = self._wrap_paged(self._decode_run)
            self._verify_run = self._wrap_paged(self._verify_run)
        self._timing_graph = time.time() - t_start

    def _configure_step_execution(self, scratch) -> None:
        """Configures step graph metadata, layer-range slicing, and CUDA graph capture."""
        from . import dataflow
        decode_runner = self._decode_split
        if decode_runner is None:
            split_mod, host = segments.split_at_host_ops(self._decode)
            if self.plan["direct_host_ops"]:
                for name in host:
                    segments.call_host_ops_directly(getattr(split_mod, name))
            decode_graph = dataflow.Graph.from_split(split_mod)
            decode_runner = segment_runner.build_segment_runner_from_graph(split_mod, decode_graph)
            self._resident, self._resident_owner = scratch, None
        else:
            split_mod = decode_runner.split
            decode_graph = dataflow.Graph.from_split(split_mod)
            decode_runner.graph = decode_graph
        if self.plan["layer_range"]:  # only this engine's range of layers, decode and prefill (#387)
            decode_graph = self._range_slice(decode_graph)
            _, loaded = decode_runner.vxpu_segments
            decode_runner = segment_runner.build_segment_runner_from_graph(split_mod, decode_graph, loaded)
            prefill, _ = segments.split_at_host_ops(self._prefill)
            prefill_graph = self._range_slice(dataflow.Graph.from_split(prefill))
            self._prefill_run = segment_runner.build_segment_runner_from_graph(prefill, prefill_graph)
            print(f"[vxpu] layers {self._range_text()}: decode {len(decode_graph.nodes)} nodes, "
                  f"prefill {len(prefill_graph.nodes)}", flush=True)
        self._dataflow_graph = decode_graph
        self._decode_split = decode_runner
        if self.plan["step_graph"]:
            from .stepgraph import StepGraph, read_step_plan
            step_plan = read_step_plan(self.step_plan_file) if self.step_plan_file else None
            self._decode_split = StepGraph(
                decode_runner, plan=step_plan, phase_trace=self.plan["phase_trace"],
                aoti_cache_dir=self.plan["aoti_cache_dir"], device=self.device,
                dataflow_graph=decode_graph,
            )
        self._segment_info = segment_info(self._decode_split.split)
        self._decode_run = self._decode_split
        msg = decode_graph.describe() + (", the step one CUDA graph" if self.plan["step_graph"] else "")
        print(f"[vxpu] {msg}", flush=True)
        self.plan.note(msg)

    def _write_step_graph(self) -> None:
        """Write the step graph description file with declared host mappings and exchange handlers."""
        if not self.plan["step_graph_file"]:
            return
        from . import dataflow
        graph = self._dataflow_graph
        if graph is None:
            return
        host_mappings = self.external.host_mappings()
        for n in graph.nodes:
            if n.execution == "exchange" and n.host is not None:
                n.answer = self.external.answer_for(n.host[0], n.host[1], self.device)
        dataflow.write_step_graph(self.plan["step_graph_file"], graph.description(host_mappings=host_mappings))

    def _release_host_mappings(self):
        """Release file-backed host mappings named by the step plan."""
        sg = self._decode_split
        if not isinstance(sg, StepGraph) or sg.plan is None:
            return
        for name in sg.plan.release_host_mappings:
            before, after, err = self.external.release_host_mapping(name)
            stat = sg.plan.stats.host_mappings.add()
            stat.mapping = name
            if before is not None:
                stat.bytes_before = before
            if after is not None:
                stat.bytes_after = after
            if err != 0:
                stat.errno = err
                msg = f"host mapping {name}: release failed (errno {err}): {before} -> {after} resident bytes"
            elif before is not None and after is not None:
                msg = f"host mapping {name}: released {before} -> {after} resident bytes"
            else:
                msg = f"host mapping {name}: released (resident bytes unmeasured)"
            print(f"[vxpu] {msg}", flush=True)
            self.plan.note(msg)
        if self.step_plan_out_file:
            from . import stepgraph
            try:
                stepgraph.write_step_plan(self.step_plan_out_file, sg.plan)
            except OSError as e:
                import logging
                logging.getLogger("vxpu").warning("failed to write step plan to %s: %s", self.step_plan_out_file, e)

    def _range_slice(self, graph):
        """graph's slice for this engine's layer range."""
        first, end = self.plan["layer_range"]
        start = graph.cut_position(first) if first > 0 else 0
        # an END with no layer after it (END = the layer count) is the last range: it keeps the head
        last = end is None or not any(n.host == ("experts", end) for n in graph.nodes)
        stop = len(graph.nodes) if last else graph.cut_position(end)
        return graph.slice(start, stop)

    def _range_text(self):
        first, end = self.plan["layer_range"]
        return f"{first}-" + (str(end - 1) if end is not None else "last")

    def _phase_graph(self, phase: str):
        """Returns the dataflow.Graph for phase ("decode" or "prefill")."""
        run = self._decode_run if phase == "decode" else self._prefill_run
        if isinstance(run, StepGraph):
            return run.dataflow_graph
        return run.graph

    def range_inputs(self, phase: str) -> list[str]:
        """The names of the values this engine's range takes in a step of
        phase ("decode" or "prefill"): step inputs, and what earlier
        ranges made for it (cross:...)."""
        return list(self._phase_graph(phase).inputs)

    def range_numbers(self, phase: str) -> set[str]:
        """The names of this range's inputs that are plain numbers rather than
        tensors, such as a prefill's length. The wire format carries only
        tensors, so the range server turns these back into numbers when they
        arrive."""
        run = self._decode_run if phase == "decode" else self._prefill_run
        graph = self._phase_graph(phase)
        numbers = set()
        for node in graph.nodes:
            sub = getattr(run.split, node.name)
            phs = [n for n in getattr(sub, "_orig_mod", sub).graph.nodes if n.op == "placeholder"]
            for r, ph in zip(node.args, phs):
                if getattr(r, "kind", None) == "input" and not isinstance(ph.meta.get("val"), torch.Tensor):
                    numbers.add(r.name)
        return numbers

    def run_range(self, session_id, phase, values):
        """Run this engine's range of layers for session_id (#387): its
        state bound (a session this engine has not seen starts empty), the
        decode or prefill slice run on values. Returns what the ranges after
        it need (by name), or the step's output from the last range."""
        with self._lock:
            session = self.sessions.get(session_id)
            if session is None:
                session = self.sessions[session_id] = {
                    "id": session_id, "messages": [], "cached_ids": [], "pages": [],
                    "state": self._new_state()}
            self._bind_session(session)
            values = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in values.items()}
            if self._sharding is not None:
                for v in values.values():
                    if isinstance(v, torch.Tensor):
                        self._sharding.replicate_tensor(v)
            with self.external_scope():
                out = (self._decode_run if phase == "decode" else self._prefill_run)(**values)
                if self._is_xla:
                    xla_runtime.sync()
                return out

    def reset_range(self, session_id):
        """Zero a session's state here: the head engine started it over."""
        with self._lock:
            if session_id in self.sessions:
                self._reset_state(self.sessions[session_id])

    def attach_ranges(self, ranges):
        """Run the layers after this engine's range on ranges, in order
        (#387): each takes the step's inputs and what the ranges before it
        made, the last returns the step's output. A range is an object with
        inputs(phase), run(session_id, phase, values) and reset(session_id):
        another engine in this process (LocalRange), or one on another
        machine."""
        self._ranges = list(ranges)
        self._decode_run = RangeChain(self, self._decode_run, "decode", self._ranges)
        self._prefill_run = RangeChain(self, self._prefill_run, "prefill", self._ranges)

    def plan_ops(self):
        """The vxpu ops this engine's graphs call."""
        found = set()
        for module in (self._prefill, self._decode, self._verify):
            if module is None:
                continue
            for _, sub in module.named_modules():  # a split module's ops are in its segments
                graph = getattr(sub, "graph", None)
                for node in graph.nodes if isinstance(graph, torch.fx.Graph) else ():
                    target = str(node.target)
                    if node.op == "call_function" and target.startswith("vxpu."):
                        found.add("vxpu::" + target.split(".")[1])
        return found

    def explain(self):
        """This engine's physical plan (plan.Plan.explain), limited to the
        ops its graphs call, with the implementations selected so far."""
        return self.plan.explain(self.plan_ops())

    def _wrap_paged(
        self, runner: Callable[..., torch.Tensor] | None
    ) -> Callable[..., torch.Tensor] | None:
        """Injects the engine's fixed-address k_pool, v_pool, and block_table into a graph runner."""
        pool = self._kv_pool
        if pool is None or runner is None:
            return runner

        def _run(*, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
            return runner(
                input_ids=input_ids,
                cache_position=cache_position,
                k_pool=pool.k_pool,
                v_pool=pool.v_pool,
                block_table=pool.block_table,
            )

        return _run

    def _new_state(self) -> dict[str, torch.Tensor]:
        """Allocates zeroed session state buffers and applies planned SPMD sharding."""
        state = {
            fqn: torch.zeros(shape, dtype=dtype, device=self.device)
            for fqn, (shape, dtype) in self.state_specs.items()
        }
        if self._sharding is not None and state:
            for fqn, tensor in state.items():
                self._sharding.shard_tensor(fqn, tensor)
            xla_runtime.sync()
        return state

    def _replicate_step_inputs(
        self, input_ids: torch.Tensor, cache_position: torch.Tensor
    ) -> None:
        if self._sharding is not None:
            self._sharding.replicate_tensor(input_ids)
            self._sharding.replicate_tensor(cache_position)

    def _prepare_kv_mutation(self, session: dict[str, Any]) -> None:
        kv_handles = session.get("kv_handles")
        if kv_handles:
            self.worker.prepare_mutation_local(
                str(session["id"]), tuple(kv_handles.values())
            )

    def _reset_state(self, session):
        """Zero a session's state tensors in place (the graphs stay bound),
        here and in the ranges after this engine's (#387)."""
        self._prepare_kv_mutation(session)
        for r in self._ranges:
            r.reset(session["id"])
        if self._kv_pool is not None:
            self._kv_pool.release(session["pages"], active=(self._current is session))
        for tensor in session["state"].values():
            tensor.zero_()
        if self._resident is not None and self._resident_owner is session["state"]:
            for tensor in self._resident.values():
                tensor.zero_()
        if self._drafter is not None and session.get("draft_session_id") is not None:
            self._drafter.reset_session(session["draft_session_id"])

    def reset_session(self, session_id: str) -> None:
        """Zeroes the KV cache state and cached token history for session_id."""
        with self._lock:
            session = self._session(session_id)
            self._reset_state(session)
            session["cached_ids"] = []

    def close_session(self, session_id: str) -> None:
        """Closes session_id, returns any allocated KV pages, and releases TensorWorker handles."""
        with self._lock:
            session = self._session(session_id)
            self._reset_state(session)
            if self._current is session:
                self._current = None
            if self._resident_owner_session is session:
                self._resident_owner = None
                self._resident_owner_session = None
            self.worker.close_session_local(session_id)
            del self.sessions[session_id]

    def close(self) -> None:
        """Closes all serving sessions and releases engine-owned TensorWorker resources."""
        with self._lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
            self._current = None
            self._resident_owner = None
            self._resident_owner_session = None
            for session in sessions:
                self._reset_state(session)
                self.worker.close_session_local(session["id"])
            if self._worker_model_session_id:
                self.worker.close_session_local(self._worker_model_session_id)
                self._worker_model_session_id = ""
            # Release direct Python references to shared weights and graph
            # modules so Tier.BLOB eviction can reclaim device memory even if
            # a caller retains the closed Engine instance briefly.
            self.shared.clear()
            self.weight_handles.clear()
            self._shared_weight_sources.clear()
            self._prefill = None
            self._decode = None
            self._verify = None
            self._draft = None
            self._drafter = None
            self._prefill_run = None
            self._decode_run = None
            self._verify_run = None
            self._decode_split = None
            self._verify_split = None
            self._dataflow_graph = None
            self._resident = None
            self._kv_pool = None
        if self._owns_worker:
            self.worker.close()

    def _rebind_session_kv_handles(
        self,
        session: dict[str, Any],
        tensors: Mapping[str, torch.Tensor],
    ) -> None:
        kv_handles = session.get("kv_handles")
        if not kv_handles:
            return
        sid = str(session["id"])
        for fqn, handle in kv_handles.items():
            tensor = tensors.get(fqn)
            if tensor is not None:
                self.worker.rebind_tensor(sid, handle, tensor, allow_read_only=True)

    def _bind_session(self, session: dict[str, Any]) -> None:
        if self._kv_pool is not None:
            if self._current is not session:
                self._kv_pool.bind(session["pages"])
        else:
            prev_owner = self._resident_owner_session
            if (
                self._resident is not None
                and prev_owner is not None
                and prev_owner is not session
            ):
                # Materialize any dropped dependents of prev_owner's KV handles
                # while self._resident still holds prev_owner's data.
                self._prepare_kv_mutation(prev_owner)
            self._bind(session["state"])
            if self._resident is not None and prev_owner is not session:
                if prev_owner is not None:
                    self._rebind_session_kv_handles(prev_owner, prev_owner["state"])
                self._rebind_session_kv_handles(session, self._resident)
                self._resident_owner_session = session
        self._current = session

    def bind_session(self, session_id: str) -> None:
        """Binds this engine's graphs to session_id's KV cache state."""
        with self._lock:
            self._bind_session(self._session(session_id))

    def _ensure_step_pages(self, cache_position: torch.Tensor) -> None:
        if self._kv_pool is None or self._current is None or cache_position.numel() == 0:
            return
        needed = int(cache_position.max().item()) + 1
        if needed > 0:
            self._kv_pool.ensure_capacity(self._current["pages"], needed)

    def _make_step_callable(
        self,
        phase_runner_name: str,
        session: dict[str, Any],
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        def _run(input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
            if self.sessions.get(session["id"]) is not session:
                raise KeyError(f"session {session['id']!r} not found")
            self._bind_session(session)
            self._prepare_kv_mutation(session)
            self._ensure_step_pages(cache_position)
            self._replicate_step_inputs(input_ids, cache_position)
            with self.external_scope():
                runner = getattr(self, phase_runner_name)
                out = runner(input_ids=input_ids, cache_position=cache_position)
            if self._is_xla:
                xla_runtime.sync()
            return out

        return _run

    def _run_session_step(
        self,
        session: dict[str, Any],
        step_name: str,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> torch.Tensor:
        handle = session["function_handles"][step_name]
        return self.worker.invoke_serving_step(
            session["id"], handle, input_ids, cache_position
        )

    def prefill_step(self, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        """Runs one prefill graph invocation on the currently bound session state."""
        with self._lock:
            if self._current is None:
                raise RuntimeError("prefill_step requires a bound session")
            return self._run_session_step(self._current, "prefill", input_ids, cache_position)

    def decode_step(self, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        """Runs one decode graph invocation on the currently bound session state."""
        with self._lock:
            if self._current is None:
                raise RuntimeError("decode_step requires a bound session")
            return self._run_session_step(self._current, "decode", input_ids, cache_position)

    def session_handles(self, session_id: str) -> dict[str, dict[str, int]]:
        """Returns live TensorWorker weight, KV-cache, and step function handles for session_id."""
        with self._lock:
            session = self._session(session_id)
            return {
                "weights": dict(session["weight_handles"]),
                "kv_cache": dict(session["kv_handles"]),
                "functions": dict(session["function_handles"]),
            }

    def describe_session_handles(
        self, session_id: str
    ) -> tuple[
        list[worker_pb2.NamedTensorMeta],
        list[worker_pb2.NamedTensorMeta],
        list[worker_pb2.FunctionInfo],
    ]:
        """Returns protobuf handle descriptors for session_id's weights, KV cache, and step functions."""
        with self._lock:
            session = self._session(session_id)
            return self.worker.describe_session_handles(
                session_id,
                session["weight_handles"],
                session["kv_handles"],
                session["function_handles"],
            )

    def _bind(self, state):
        """Make `state` the one the graphs read and write.

        With a resident state (the split decode, see _build) the graphs
        stay bound to it: the previous session's contents are copied out
        to its own tensors and this session's copied in, only when the
        active session changes. Otherwise the graphs' buffers are pointed
        at this session's tensors, as below."""
        if self._resident is not None and state is not self._resident:
            if self._resident_owner is state:
                return
            if self._resident_owner is not None:
                for fqn, tensor in self._resident.items():
                    self._resident_owner[fqn].copy_(tensor)
            for fqn, tensor in self._resident.items():
                tensor.copy_(state[fqn])
            self._resident_owner = state
            return
        self._bind_pointers(state)

    def _bind_pointers(self, state):
        """Point both graphs' state buffers at this session's tensors.

        A reference swap, O(number of buffers); the compiled decode
        re-reads its buffers on each call, so this triggers no recompile.
        """
        state = {**state, **{alias: state[canonical]
                             for alias, canonical in self.aliases.items()
                             if canonical in state}}
        modules = [m for m in (self._prefill, self._decode, self._draft, self._verify)
                   if m is not None]
        for module in modules:
            for fqn, tensor in state.items():
                parent, name = (fqn.rsplit(".", 1) if "." in fqn
                                else ("", fqn))
                try:
                    target = (module.get_submodule(parent) if parent
                              else module)
                except AttributeError:
                    continue
                if name in target._buffers:
                    target._buffers[name] = tensor
                elif isinstance(target.__dict__.get(name), torch.Tensor):
                    # A lifted constant (a cache tensor the model reaches
                    # through its cache object) is a plain attribute of
                    # the unlifted module, not a registered buffer.
                    setattr(target, name, tensor)

    def new_session(self) -> str:
        with self._lock:
            state = self._new_state()
            session_id, _ = self.worker.open_session(
                self.device, managed=True, engine_lock=self._lock
            )
            try:
                weight_handles: dict[str, int] = {}
                if self._shared_weight_sources:
                    shared_items = sorted(self._shared_weight_sources.items())
                    loaded = self.worker.load_shared_weights_local(
                        session_id,
                        [src for _, src in shared_items],
                        protect=True,
                    )
                    for (name, _), (handle, _) in zip(shared_items, loaded):
                        weight_handles[name] = handle
                for name, tensor in sorted(self.shared.items()):
                    if isinstance(tensor, torch.Tensor) and name not in weight_handles:
                        weight_handles[name] = self.worker.register_tensor(
                            session_id, tensor, read_only=True, protect=True
                        )
                # Per-session KV handles are read-only to external TensorWorker
                # ops so RunOp cannot mutate or reallocate captured static KV
                # buffers; Engine still updates them directly and invalidates
                # lineage via prepare_mutation_local. Shared paged KV pool
                # buffers are omitted to prevent cross-session KV reads.
                kv_handles: dict[str, int] = {}
                for fqn, tensor in sorted(state.items()):
                    kv_handles[fqn] = self.worker.register_tensor(
                        session_id, tensor, read_only=True, protect=True
                    )
                session: dict[str, Any] = {
                    "id": session_id,
                    "weight_handles": weight_handles,
                    "kv_handles": kv_handles,
                    "function_handles": {},
                    "state": state,
                    "pages": [],
                    "messages": [],
                    # Token ids whose KV entries are in the cache, kept in
                    # step with every prefill/decode so an interrupted
                    # stream never leaves it describing a cache that is not
                    # there.
                    "cached_ids": [],
                    "draft_session_id": (
                        self._drafter.new_session() if self._drafter is not None else None
                    ),
                }
                steps: list[tuple[str, str]] = [
                    ("prefill", "_prefill_run"),
                    ("decode", "_decode_run"),
                ]
                if self._verify_run is not None:
                    steps.append(("verify", "_verify_run"))
                for step_name, runner_attr in steps:
                    session["function_handles"][step_name] = self.worker.register_step_function(
                        session_id,
                        step_name,
                        self._make_step_callable(runner_attr, session),
                        protect=True,
                    )
                self.sessions[session_id] = session
            except Exception:
                self.worker.close_session_local(session_id)
                raise
        return session_id

    def chat(self, session_id, text, max_new_tokens=96, raw_prompt=False,
             telemetry=vxpu_pb2.TELEMETRY_NONE):
        """One templated (or raw) text turn; greedy, like the CLI expects.
        With ``telemetry=vxpu_pb2.TELEMETRY_SUMMARY``, the reply carries the turn's
        execution telemetry under ``"telemetry"``. ``telemetry=vxpu_pb2.TELEMETRY_TRACE``
        also records each decode step's expert selections, in order. Without
        either, nothing is recorded."""
        with self._lock:
            return self._chat_locked(session_id, text, max_new_tokens,
                                     raw_prompt, telemetry)

    def _prompt_ids(self, session, text, raw_prompt):
        """Token ids of the whole conversation so far plus this turn.

        Templated mode: the engine owns the transcript and renders it
        with the tokenizer's chat template. Raw mode: the client owns
        the transcript and sends the complete rendered prompt (e.g.
        with tools); it is tokenized verbatim, adding BOS only if the
        rendered text does not already start with it.
        """
        if self.tokenizer is None:
            raise ValueError("this model has no tokenizer; use Generate with token ids")
        if raw_prompt:
            bos = self.tokenizer.bos_token or ""
            add_special = not (bos and text.startswith(bos))
            return self.tokenizer(
                text, add_special_tokens=add_special,
                return_tensors="pt")["input_ids"][0].tolist()
        messages = session["messages"] + [{"role": "user", "content": text}]
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True,
            return_tensors="pt", return_dict=True)["input_ids"][0].tolist()

    def tokenize_chat(self, messages, add_generation_prompt=True, **kwargs):
        """Turns chat messages into prompt token ids using the model's chat template."""
        if self.tokenizer is None:
            raise ValueError("this model has no tokenizer; cannot tokenize chat")
        res = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt,
            tokenize=True, return_tensors=None, **kwargs)
        if hasattr(res, "get") and "input_ids" in res:
            res = res["input_ids"]
        if hasattr(res, "tolist"):
            res = res.tolist()
        if res and isinstance(res[0], (list, tuple)):
            res = res[0]
        return [int(x) for x in res]

    def get_vocab_pieces(self):
        """Reports the vocabulary pieces and special token ids for the model."""
        if self._vocab_cache is not None:
            return self._vocab_cache
        if self.tokenizer is None:
            raise ValueError("this model has no tokenizer; cannot get vocabulary")
        self._vocab_cache = export_vocab_pieces(self.tokenizer)
        return self._vocab_cache

    def _chat_locked(self, session_id, text, max_new_tokens, raw_prompt,
                     telemetry=vxpu_pb2.TELEMETRY_NONE):
        session = self._session(session_id)
        ids = self._prompt_ids(session, text, raw_prompt)
        token_ids, stats = [], None
        for chunk in self._generate_locked(
                session, ids, max_new_tokens, SamplingParams(do_sample=False), telemetry=telemetry):
            if chunk["token_ids"]:
                token_ids.extend(chunk["token_ids"])
            if chunk["done"]:
                stats = chunk

        # Text replies exclude the end-of-turn id itself. Raw clients
        # own the format and need the model's other control tokens
        # (e.g. Gemma's <|tool_call> ... <tool_call|> delimiters);
        # templated replies are plain text.
        if token_ids and token_ids[-1] in self.eos_ids:
            token_ids = token_ids[:-1]
        reply = self.tokenizer.decode(token_ids,
                                      skip_special_tokens=not raw_prompt)
        if not raw_prompt:
            session["messages"].append({"role": "user", "content": text})
            session["messages"].append(
                {"role": "assistant", "content": reply})
        return {
            "text": reply,
            "session_tokens": len(session["cached_ids"]),
            "new_prompt_tokens": stats["prefilled_tokens"],
            "generated": stats["generated"],
            "prefill_ms": stats["prefill_ms"],
            "ms_per_token": stats["ms_per_token"],
            "peak_gpu_bytes": stats.get("peak_gpu_bytes", 0),
            "finish_reason": stats["finish_reason"],
            **({"speculation": stats["speculation"]} if "speculation" in stats else {}),
            **({"telemetry": stats["telemetry"]} if "telemetry" in stats else {}),
        }

    def generate(self, session_id: str, input_ids: Sequence[int], max_new_tokens: int,
                 params: "SamplingParams",
                 extra_eos_ids: Sequence[int] = (), logits_sink: Callable[..., Any] | None = None,
                 telemetry: vxpu_pb2.Telemetry = vxpu_pb2.TELEMETRY_NONE,
                 ignore_eos: bool = False,
                 record_run: bool = False,
                 profile_decode_steps: int = 0) -> Iterator[dict[str, Any]]:
        """transformers' generate() loop, streamed.

        Yields dicts {"token_ids": [...], "done": bool, ...}; the last
        one has done=True and the statistics. The generation lock is
        held for the whole stream (one accelerator serves turns
        serially anyway). ``logits_sink(position, logits)``, if given,
        sees the next-token logits (a 1-D tensor) before each pick,
        position 0 being the first generated token; used to record
        test vectors. With ``telemetry=vxpu_pb2.TELEMETRY_SUMMARY``, the final
        event carries the call's execution telemetry under ``"telemetry"``.
        ``telemetry=vxpu_pb2.TELEMETRY_TRACE`` also records each decode step's expert
        selections, in order. Without either, nothing is recorded.
        When ``record_run`` is true, the final event carries the filled
        PlanFile run record under ``"run_record"``.
        When ``profile_decode_steps`` is positive, the final event carries
        a DecodeKernelProfile under ``"decode_profile"`` captured from the
        real decode execution path.
        """
        with self._lock:
            session = self._session(session_id)
            yield from self._generate_locked(
                session, list(input_ids), max_new_tokens, params,
                extra_eos_ids, logits_sink, telemetry,
                ignore_eos=ignore_eos, record_run=record_run,
                profile_decode_steps=profile_decode_steps)

    def _session(self, session_id):
        if session_id not in self.sessions:
            raise ValueError(f"unknown session_id: {session_id}")
        return self.sessions[session_id]

    def _generate_locked(self, session, ids, max_new_tokens, params,
                         extra_eos_ids=(), logits_sink=None,
                         telemetry=vxpu_pb2.TELEMETRY_NONE,
                         ignore_eos=False,
                         record_run=False,
                         profile_decode_steps: int = 0):
        if isinstance(telemetry, bool) or telemetry not in vxpu_pb2.Telemetry.values():
            raise ValueError(f"telemetry accepts only Telemetry enum values, got {telemetry!r}")
        if self.expert_mover is not None:  # generate and chat: the hot experts follow this request's selections too
            self.expert_mover.begin_request()
        active_split = (
            self._verify_split
            if self._speculation is not None and self._verify_split is not None
            else self._decode_split
        )
        recorder = None
        if telemetry != vxpu_pb2.TELEMETRY_NONE:
            recorder = Recorder(self.device, getattr(self, "_segment_info", None)
                                if active_split is not None else None,
                                trace=(telemetry == vxpu_pb2.TELEMETRY_TRACE))
            self.external.telemetry = recorder
            if active_split is not None:
                active_split.set_recorder(recorder)
        try:
            with self.external_scope():
                yield from self._generate_scoped(session, ids, max_new_tokens, params,
                                                 extra_eos_ids, logits_sink, recorder,
                                                 ignore_eos=ignore_eos,
                                                 record_run=record_run,
                                                 profile_decode_steps=profile_decode_steps)
        finally:
            if recorder is not None:
                self.external.telemetry = None
                if active_split is not None:
                    active_split.set_recorder(None)

    def build_run_record(
        self,
        token_ids: list[int],
        step_times: list[float],
        phase_k_start: int = 0,
        execution_record: segment_runner.ExecutionRecord | None = None,
        *,
        decode_steps: int | None = None,
        drafted_by_position: list[int] | None = None,
        accepted_by_position: list[int] | None = None,
        median_draft_ms: float | None = None,
        median_verify_ms: float | None = None,
    ) -> plan_pb2.PlanFile:
        """Builds a PlanFile run record carrying raw execution observations."""
        from . import plan

        if self._plan_file is not None and self._plan_hash is None:
            self._plan_hash = (
                self._plan_file.plan_hash
                or hashlib.sha256(self._plan_file.SerializeToString()).hexdigest()
            )
            if self._plan_file.tree_commit:
                self._tree_commit = self._plan_file.tree_commit
        if self._artifact_md5 is None:
            if self._plan_file is not None and self._plan_file.artifact_md5:
                self._artifact_md5 = self._plan_file.artifact_md5
            else:
                self._artifact_md5 = physplan.compute_artifact_md5(self._artifact_dir)

        median_step = (
            float(statistics.median(step_times)) if step_times else None
        )
        knobs = plan.effective_knobs()

        peaks = None
        if self.device.startswith("cuda"):
            if torch.cuda.is_available():
                dev = torch.device(self.device)
                idx = dev.index if dev.index is not None else 0
                allocated = int(torch.cuda.max_memory_allocated(idx))
                if allocated > 0:
                    peaks = [allocated]

        device_times = None
        if isinstance(self._decode_split, StepGraph):
            accounts = self._decode_split.phase_account(k_start=phase_k_start)
            if accounts:
                class_times = collections.defaultdict(list)
                for acc in accounts:
                    for k, v in acc.get("classes", {}).items():
                        # Phase stamps are recorded in nanoseconds; convert to milliseconds.
                        class_times[k].append(float(v) / 1e6)
                if class_times:
                    device_times = {
                        k: float(statistics.median(vs))
                        for k, vs in class_times.items()
                        if vs
                    }

        summary = execution_record.summary() if execution_record is not None else None
        # Report raw counts only; Go derives acceptance rates and tokens per step.
        return physplan.fill_run_record(
            plan=self._plan_file,
            plan_hash=self._plan_hash,
            tree_commit=self._tree_commit,
            artifact_md5=self._artifact_md5,
            knobs=knobs,
            median_step_ms=median_step,
            decode_steps=decode_steps,
            drafted_by_position=drafted_by_position,
            accepted_by_position=accepted_by_position,
            median_draft_ms=median_draft_ms,
            median_verify_ms=median_verify_ms,
            checks=self.checks,
            per_card_peak_memory=peaks,
            per_class_device_times=device_times,
            site_measurements=summary.site_measurements if summary is not None else None,
            site_executed_bodies=summary.site_executed_bodies if summary is not None else None,
            segment_measurements=summary.segment_measurements if summary is not None else None,
        )

    def write_run_record(
        self,
        token_ids: list[int],
        step_times: list[float],
        phase_k_start: int = 0,
        execution_record: segment_runner.ExecutionRecord | None = None,
        *,
        decode_steps: int | None = None,
        drafted_by_position: list[int] | None = None,
        accepted_by_position: list[int] | None = None,
        median_draft_ms: float | None = None,
        median_verify_ms: float | None = None,
    ) -> plan_pb2.PlanFile | None:
        """Fills and writes the plan execution record describing the last generate call.

        Replaces the run record file atomically so readers see the latest
        completed call.
        """
        if not self.run_record_file:
            return None

        record = self.build_run_record(
            token_ids,
            step_times,
            phase_k_start=phase_k_start,
            execution_record=execution_record,
            decode_steps=decode_steps,
            drafted_by_position=drafted_by_position,
            accepted_by_position=accepted_by_position,
            median_draft_ms=median_draft_ms,
            median_verify_ms=median_verify_ms,
        )
        physplan.write_plan_file(self.run_record_file, record)
        return record

    def write_step_plan(self, phase_k_start: int = 0) -> None:
        """Fills and writes the StepPlan with measured per-node device times.

        Replaces the step plan output file atomically so readers see the latest completed call.
        """
        if not self.step_plan_out_file or not isinstance(self._decode_split, StepGraph):
            return
        plan = self._decode_split.plan
        if plan is None:
            return
        from . import stepgraph

        for np in plan.nodes:
            np.ClearField("stats")

        if self._decode_split.stamping():
            k_end = self._decode_split.phase_step_count()
            raw_rows = self._decode_split.phase_table()
            call_rows = stepgraph.select_phase_rows(phase_k_start, k_end, raw_rows)
            if call_rows:
                node_durations = collections.defaultdict(list)
                for step_rows in call_rows:
                    for name, kind, layers, ops, start, end in step_rows:
                        if end >= start and (start > 0 or end > 0):
                            node_durations[name].append(float(end - start) / 1e6)
                for np in plan.nodes:
                    durations = node_durations.get(np.name)
                    if durations:
                        np.stats.device_time_ms = float(statistics.median(durations))
                        np.stats.sample_count = len(durations)

        try:
            stepgraph.write_step_plan(self.step_plan_out_file, plan)
        except OSError as e:
            import logging
            logging.getLogger("vxpu").warning("failed to write step plan to %s: %s", self.step_plan_out_file, e)

    def _generate_scoped(self, session, ids, max_new_tokens, params,
                         extra_eos_ids, logits_sink, recorder=None,
                         ignore_eos=False, record_run=False,
                         profile_decode_steps: int = 0):
        cuda_idx: int | None = None
        if self.device.startswith("cuda") and torch.cuda.is_available():
            dev = torch.device(self.device)
            cuda_idx = dev.index if dev.index is not None else 0
            torch.cuda.reset_peak_memory_stats(cuda_idx)
        self._bind_session(session)
        total_len = len(ids)
        if total_len == 0:
            raise ValueError("empty prompt")
        if total_len > self.max_cache_len:
            raise ValueError(
                f"prompt length ({total_len} tokens) exceeds maximum "
                f"cache capacity ({self.max_cache_len} tokens)")
        eos_ids = self.eos_ids | set(int(i) for i in extra_eos_ids)
        sampler = params.resolve(self.generation_config)

        # Reuse the cache only for the prefix that is really there:
        # re-rendering a transcript need not reproduce the generated
        # ids token-for-token, and a client may rewrite history.
        # Prefill from the first differing token: the caches are
        # position-addressed (explicit cache_position, causal masks), so
        # entries from that position on are simply overwritten and
        # nothing stale beyond it is ever attended.
        cached = session["cached_ids"]
        start = 0
        while (start < len(cached) and start < total_len
               and cached[start] == ids[start]):
            start += 1
        if start == total_len:
            # Everything is cached, including the last prompt token;
            # recompute its logits by re-prefilling just that token.
            start = total_len - 1
        if self.binding.get("prefill_from_zero") and (
                start < len(cached)
                or (start > 0 and total_len - start >= self.min_prefill_len)):
            # This model's prefill graph starts at position 0 (its ring
            # buffers and compressed caches are seeded by the prefill),
            # so it cannot extend a cached prefix: a rewritten prefix,
            # and a continuation of at least min_prefill_len tokens (the
            # next turn of a chat), mean a fresh state and a full prefill.
            # Fewer new tokens step through the decode graph below, which
            # takes a position.
            self._reset_state(session)
            start = 0

        if self._kv_pool is not None:
            self._kv_pool.trim(session["pages"], total_len)
            self._kv_pool.ensure_capacity(session["pages"], total_len)

        allowed_tokens = self.max_cache_len - total_len
        max_tokens_to_generate = max(0, min(max_new_tokens, allowed_tokens))
        new_ids = torch.tensor([ids[start:]], dtype=torch.long,
                               device=self.device)
        spec_cfg = (
            self._speculation
            if self._speculation is not None and not sampler.do_sample
            else None
        )
        spec_max_cache = (
            min(self.max_cache_len, spec_cfg.spec.draft_max_cache_len)
            if spec_cfg is not None and spec_cfg.spec.draft_max_cache_len > 0
            else self.max_cache_len
        )

        # The prefill overwrites cache positions from `start` on; until
        # it has finished only the shared prefix is known to be there.
        session["cached_ids"] = cached[:start]
        prefill_started = time.perf_counter()
        if new_ids.shape[1] < self.min_prefill_len:
            # The prefill graph's length starts at min_prefill_len. When fewer
            # tokens arrive, step the one-token decode graph once per token,
            # which produces the same cache state and logits.
            logits = None
            for i in range(new_ids.shape[1]):
                logits = self._run_session_step(
                    session,
                    "decode",
                    new_ids[:, i : i + 1],
                    torch.tensor([start + i], device=self.device),
                )
            assert logits is not None
        else:
            logits = self._run_session_step(
                session,
                "prefill",
                new_ids,
                torch.arange(start, total_len, device=self.device),
            )
        if (
            spec_cfg is not None
            and self._drafter is not None
            and max_tokens_to_generate > 1
            and total_len + spec_cfg.spec.step_span <= spec_max_cache
        ):
            draft_session_id = session.get("draft_session_id")
            if draft_session_id is not None:
                self._drafter.prefill_prefix(draft_session_id, ids, self.device)
        prefill_s = time.perf_counter() - prefill_started
        cached = session["cached_ids"] = list(ids)
        if recorder is not None:
            recorder.prefill_ms = prefill_s * 1e3
            recorder.prefill_tokens = total_len - start
            recorder.phase = "decode"

        # The returned sequence matches transformers: the end-of-turn
        # id that stops generation is included (and counted) but, as
        # with transformers, never fed through the model, so it is not
        # part of the cache.
        token_ids = []
        step_times = []
        decode_steps = 0
        finish_reason = (
            vxpu_pb2.FINISH_REASON_CACHE_LIMIT
            if max_new_tokens > allowed_tokens
            else vxpu_pb2.FINISH_REASON_LENGTH
        )
        if logits_sink is not None:
            logits_sink(0, logits[0, -1])
        next_id = sampler.pick(logits[0, -1], ids)
        need_record = bool(self.run_record_file) or bool(record_run)
        record_steps = recorder is not None or need_record
        phase_k_start = (
            self._decode_split.phase_step_count()
            if (need_record or self.step_plan_out_file) and isinstance(self._decode_split, StepGraph)
            else 0
        )
        if record_steps and self.device.startswith("cuda"):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)
        active_split = (
            self._verify_split
            if spec_cfg is not None and self._verify_split is not None
            else self._decode_split
        )
        execution_record: segment_runner.ExecutionRecord | None = None
        if need_record and isinstance(active_split, segment_runner.SegmentRunner):
            execution_record = segment_runner.ExecutionRecord(
                device=self.device,
                local_host_sites=active_split.local_host_sites(self.external.remote_nodes),
            )
            active_split.set_execution_record(execution_record)
        drafted_by_position: list[int] = [0] * spec_cfg.depth if spec_cfg is not None else []
        accepted_by_position: list[int] = [0] * spec_cfg.depth if spec_cfg is not None else []
        spec_timings: list[speculation.StepTiming] = []
        profile_steps_target = (
            max(0, int(profile_decode_steps)) if cuda_idx is not None else 0
        )
        profile_traces: list[vxpu_pb2.DecodeStepTrace] = []
        unprofiled_profile_ms: list[float] = []
        total_planned_decode_steps = max(0, max_tokens_to_generate - 1)
        profile_start_step = max(0, total_planned_decode_steps - profile_steps_target)
        eos_set = None if ignore_eos else frozenset(eos_ids)
        loop_started = time.perf_counter()
        def _verify_step(
            *,
            input_ids: torch.Tensor,
            cache_position: torch.Tensor,
        ) -> torch.Tensor:
            return self._run_session_step(session, "verify", input_ids, cache_position)

        try:
            while len(token_ids) < max_tokens_to_generate:
                token_ids.append(next_id)
                yield {"token_ids": [next_id], "done": False}
                if not ignore_eos and next_id in eos_ids:
                    finish_reason = vxpu_pb2.FINISH_REASON_EOS
                    break
                if len(cached) >= self.max_cache_len:
                    if len(token_ids) < max_new_tokens:
                        finish_reason = vxpu_pb2.FINISH_REASON_CACHE_LIMIT
                    break
                remaining = max_tokens_to_generate - len(token_ids)
                if spec_cfg is not None and remaining == 0:
                    break
                pos = len(cached)
                step_started = time.perf_counter() if record_steps else 0.0
                # Fall back to single-token decode when speculation is off, when
                # only one token remains, or when verify would pass the cache limit.
                if (
                    spec_cfg is not None
                    and remaining > 1
                    and pos + spec_cfg.spec.step_span <= spec_max_cache
                    and (
                        self._kv_pool is None
                        or self._kv_pool.can_allocate(session["pages"], pos + spec_cfg.spec.step_span)
                    )
                ):
                    if self._kv_pool is not None:
                        self._kv_pool.ensure_capacity(session["pages"], pos + spec_cfg.spec.step_span)
                    assert self._verify_run is not None
                    accepted_drafts, verified_next = speculation.step_fixed(
                        spec_cfg,
                        self._draft,
                        _verify_step,
                        next_id,
                        pos,
                        cached,
                        sampler,
                        self.device,
                        draft_runtime=self._drafter,
                        draft_session_id=session.get("draft_session_id"),
                        logits_sink=logits_sink,
                        logits_start_pos=len(token_ids),
                        max_emit=remaining,
                        eos_ids=eos_set,
                        timings=spec_timings,
                    )
                    eligible_positions = min(spec_cfg.depth, remaining - 1)
                    for j in range(eligible_positions):
                        drafted_by_position[j] += 1
                    for j in range(len(accepted_drafts)):
                        accepted_by_position[j] += 1
                    cached.append(next_id)
                    next_id = verified_next
                elif (
                    spec_cfg is not None
                    and self._verify_split is not None
                    and pos + spec_cfg.spec.verify_step_tokens <= self.max_cache_len
                    and (
                        self._kv_pool is None
                        or self._kv_pool.can_allocate(session["pages"], pos + spec_cfg.spec.verify_step_tokens)
                    )
                ):
                    # Speculative plans compile verify.pt2 and leave _decode_run
                    # eager. Reuse _verify_run for the final single token so
                    # decode never falls back to eager execution.
                    if self._kv_pool is not None:
                        self._kv_pool.ensure_capacity(session["pages"], pos + spec_cfg.spec.verify_step_tokens)
                    assert self._verify_run is not None
                    verify_logits = spec_cfg.adapter.verify_logits(
                        _verify_step,
                        next_id,
                        (),
                        pos,
                        spec_cfg.spec.verify_step_tokens,
                        self.device,
                    )
                    cached.append(next_id)
                    if logits_sink is not None:
                        logits_sink(len(token_ids), verify_logits[0, 0])
                    next_id = sampler.pick(verify_logits[0, 0], cached)
                    accepted_drafts = []
                else:
                    if self._kv_pool is not None:
                        if not self._kv_pool.can_allocate(session["pages"], pos + 1):
                            if len(token_ids) < max_new_tokens:
                                finish_reason = vxpu_pb2.FINISH_REASON_CACHE_LIMIT
                            break
                        self._kv_pool.ensure_capacity(session["pages"], pos + 1)
                    if (
                        profile_steps_target > 0
                        and decode_steps >= profile_start_step
                        and len(profile_traces) < profile_steps_target
                    ):
                        from . import decode_profile

                        step_input = torch.tensor([[next_id]], device=self.device)
                        step_pos = torch.tensor([pos], device=self.device)
                        runner = (
                            self._decode_split
                            if isinstance(self._decode_split, segment_runner.SegmentRunner)
                            else None
                        )
                        if runner is not None:
                            runner.set_trace_segments(True)
                        try:
                            logits, step_trace = decode_profile.profile_decode_step(
                                lambda: self._run_session_step(
                                    session, "decode", step_input, step_pos
                                ),
                                self.device,
                                len(profile_traces),
                            )
                        finally:
                            if runner is not None:
                                runner.set_trace_segments(False)
                        profile_traces.append(step_trace)
                    elif profile_steps_target > 0:
                        if cuda_idx is not None:
                            torch.cuda.synchronize(self.device)
                        unprof_started = time.perf_counter()
                        logits = self._run_session_step(
                            session,
                            "decode",
                            torch.tensor([[next_id]], device=self.device),
                            torch.tensor([pos], device=self.device),
                        )
                        if cuda_idx is not None:
                            torch.cuda.synchronize(self.device)
                        unprofiled_profile_ms.append((time.perf_counter() - unprof_started) * 1e3)
                    else:
                        logits = self._run_session_step(
                            session,
                            "decode",
                            torch.tensor([[next_id]], device=self.device),
                            torch.tensor([pos], device=self.device),
                        )
                    cached.append(next_id)
                    if logits_sink is not None:
                        logits_sink(len(token_ids), logits[0, -1])
                    next_id = sampler.pick(logits[0, -1], cached)
                    accepted_drafts = []
                decode_steps += 1
                if record_steps:
                    step_ms = (time.perf_counter() - step_started) * 1e3
                    step_times.append(step_ms)
                    if recorder is not None:
                        recorder.step_ms.append(step_ms)
                stopped = False
                for accepted_id in accepted_drafts:
                    token_ids.append(accepted_id)
                    yield {"token_ids": [accepted_id], "done": False}
                    if not ignore_eos and accepted_id in eos_ids:
                        finish_reason = vxpu_pb2.FINISH_REASON_EOS
                        stopped = True
                        break
                    cached.append(accepted_id)
                    if len(token_ids) >= max_tokens_to_generate:
                        stopped = True
                        break
                if stopped:
                    break
        finally:
            if execution_record is not None and isinstance(active_split, segment_runner.SegmentRunner):
                active_split.set_execution_record(None)
        loop_s = time.perf_counter() - loop_started
        peak_gpu_bytes = (
            int(torch.cuda.max_memory_allocated(cuda_idx))
            if cuda_idx is not None else 0
        )

        done = {
            "token_ids": [],
            "done": True,
            "finish_reason": finish_reason,
            "prompt_tokens": total_len,
            "prefilled_tokens": total_len - start,
            "generated": len(token_ids),
            "decode_steps": decode_steps,
            "prefill_ms": round(prefill_s * 1e3),
            "ms_per_token": round(
                loop_s / max(len(token_ids), 1) * 1e3, 3),
            "peak_gpu_bytes": peak_gpu_bytes,
        }
        median_draft_ms = (
            float(statistics.median(t.draft_ms for t in spec_timings))
            if spec_timings
            else None
        )
        median_verify_ms = (
            float(statistics.median(t.verify_ms for t in spec_timings))
            if spec_timings
            else None
        )
        if spec_cfg is not None:
            spec_stats = vxpu_pb2.SpeculationStats(
                depth=spec_cfg.depth,
                decode_steps=decode_steps,
                drafted_by_position=drafted_by_position,
                accepted_by_position=accepted_by_position,
            )
            if median_draft_ms is not None:
                spec_stats.median_draft_ms = median_draft_ms
            if median_verify_ms is not None:
                spec_stats.median_verify_ms = median_verify_ms
            done["speculation"] = spec_stats
        if recorder is not None:
            done["telemetry"] = recorder.result(plan_record(self.explain()))
        if need_record:
            run_record = self.build_run_record(
                token_ids,
                step_times,
                phase_k_start=phase_k_start,
                execution_record=execution_record,
                decode_steps=decode_steps,
                drafted_by_position=drafted_by_position or None,
                accepted_by_position=accepted_by_position or None,
                median_draft_ms=median_draft_ms,
                median_verify_ms=median_verify_ms,
            )
            if self.run_record_file:
                physplan.write_plan_file(self.run_record_file, run_record)
            if record_run:
                done["run_record"] = run_record
        if profile_traces and cuda_idx is not None:
            from . import decode_profile

            plan_hash = self._plan_hash or (
                self._plan_file.plan_hash if self._plan_file is not None else ""
            )
            profile = decode_profile.build_profile(
                plan_hash=plan_hash,
                device_name=torch.cuda.get_device_name(cuda_idx),
                steps=profile_traces,
                unprofiled_step_ms=unprofiled_profile_ms,
            )
            if profile is not None:
                done["decode_profile"] = profile
        if self.step_plan_out_file:
            self.write_step_plan(phase_k_start=phase_k_start)
        yield done


class SamplingParams:
    """Generation parameters as transformers' GenerationConfig names
    them. None means "use the model's generation_config default", so a
    bare request samples exactly as model.generate(input_ids) would."""

    FIELDS = ("do_sample", "temperature", "top_k", "top_p",
              "repetition_penalty")

    def __init__(self, do_sample=None, temperature=None, top_k=None,
                 top_p=None, repetition_penalty=None, seed=None):
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.seed = seed

    def resolve(self, generation_config):
        defaults = {"do_sample": False, "temperature": 1.0, "top_k": 50,
                    "top_p": 1.0, "repetition_penalty": 1.0}
        values = {}
        for name in self.FIELDS:
            value = getattr(self, name)
            if value is None:
                value = generation_config.get(name)
            if value is None:
                value = defaults[name]
            values[name] = value
        return Sampler(seed=self.seed, **values)


class Sampler:
    """The logits processors transformers applies for these settings,
    in its order: repetition penalty, temperature, top-k, top-p, then
    multinomial sampling (or argmax when do_sample is false)."""

    def __init__(self, do_sample, temperature, top_k, top_p,
                 repetition_penalty, seed=None):
        # The same bounds transformers' processors enforce.
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        if do_sample and temperature <= 0:
            raise ValueError("temperature must be > 0 when sampling")
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0 <= top_p <= 1:
            raise ValueError("top_p must be in [0, 1]")
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.top_k = int(top_k or 0)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(int(seed))

    def pick(self, logits, context_ids):
        logits = logits.detach().float().cpu()
        if self.repetition_penalty != 1.0 and context_ids:
            ids = torch.tensor(sorted(set(context_ids)), dtype=torch.long)
            scores = logits[ids]
            logits[ids] = torch.where(scores < 0,
                                      scores * self.repetition_penalty,
                                      scores / self.repetition_penalty)
        if not self.do_sample:
            return int(logits.argmax())
        if self.temperature != 1.0:
            logits = logits / self.temperature
        if 0 < self.top_k < logits.numel():
            cutoff = torch.topk(logits, self.top_k).values[-1]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        if self.top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=False)
            cumulative = sorted_logits.softmax(-1).cumsum(-1)
            remove = cumulative <= (1 - self.top_p)
            remove[-1] = False  # always keep the most likely token
            logits = logits.masked_fill(
                remove.scatter(0, sorted_idx, remove), float("-inf"))
        probs = logits.softmax(-1)
        return int(torch.multinomial(probs, 1, generator=self.generator))


class RangeChain(torch.nn.Module):
    """A head engine's step with the layers after its range on other
    engines (#387): its own slice, then each range in turn, each given the
    step's inputs and what the ranges before it made, for the session
    being generated."""

    def __init__(self, engine, local, phase, ranges):
        super().__init__()
        self.engine, self.local, self.phase, self.ranges = engine, local, phase, ranges

    def forward(self, **step):
        made = self.local(**step)
        session = self.engine._current["id"]
        for r in self.ranges:
            out = r.run(session, self.phase, {n: step[n] if n in step else made[n] for n in r.inputs(self.phase)})
            if not isinstance(out, dict):
                return out
            made.update(out)
        return made


class LocalRange:
    """Another engine in this process running a range of layers, as a
    range of a head engine's (Engine.attach_ranges): for tests, and the
    shape of a range on another machine."""

    def __init__(self, engine, device):
        self.engine, self.device = engine, device

    def inputs(self, phase):
        return self.engine.range_inputs(phase)

    def run(self, session_id, phase, values):
        out = self.engine.run_range(session_id, phase, values)
        if isinstance(out, dict):
            return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in out.items()}
        return out.to(self.device)

    def reset(self, session_id):
        self.engine.reset_range(session_id)


def export_vocab_pieces(tokenizer):
    """Reports what each token id contributes as bytes, and special token ids.

    The text of a reply is defined as what decoding adds after a prompt:
    decode(prompt + reply) minus decode(prompt). Special tokens and control
    tokens that produce no text contribute empty byte slices.
    """
    backend = getattr(tokenizer, "_tokenizer", None)
    vocab = tokenizer.get_vocab()
    max_id = max(vocab.values()) if vocab else 0
    pieces = [b""] * (max_id + 1)
    special_ids = set()

    p_ids = tokenizer.encode("X", add_special_tokens=False) or [0]
    p_text = tokenizer.decode(p_ids, skip_special_tokens=True)

    if backend is not None and hasattr(backend, "decode_batch"):
        pairs = [p_ids + [i] for i in range(max_id + 1)]
        paired = backend.decode_batch(pairs, skip_special_tokens=True)
    else:
        paired = [tokenizer.decode(p_ids + [i], skip_special_tokens=True) for i in range(max_id + 1)]

    from transformers.convert_slow_tokenizer import bytes_to_unicode
    u2b = {v: k for k, v in bytes_to_unicode().items()}

    for i in range(max_id + 1):
        contrib = paired[i][len(p_text):]
        if not contrib:
            special_ids.add(i)
            continue
        if "\ufffd" in contrib and backend is not None:
            token_str = backend.id_to_token(i)
            if token_str and token_str.startswith("<0x") and token_str.endswith(">") and len(token_str) == 6:
                try:
                    pieces[i] = bytes([int(token_str[3:5], 16)])
                    continue
                except ValueError:
                    pass
            elif token_str:
                try:
                    pieces[i] = bytes([u2b[c] for c in token_str])
                    continue
                except KeyError:
                    pass
        pieces[i] = contrib.encode("utf-8")

    return pieces, special_ids



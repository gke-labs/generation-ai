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

"""Lazy tensor-parallel process-group runtime for TensorWorker ranks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
import threading
from typing import Any, cast

import torch
import torch.distributed as dist

from . import plan

_LOG = logging.getLogger(__name__)
_SYMM_MEM_MAX_BYTES: int = 256 * 1024
_SYMM_MEM_ONE_SHOT_MAX_BYTES: int = 32 * 1024
# PyTorch's CUDA symmetric-memory all-reduce kernels dispatch only bfloat16 and float32.
_SYMM_MEM_DTYPES: frozenset[torch.dtype] = frozenset({torch.bfloat16, torch.float32})
_L2_PREFETCH_NUM_CTAS: int = 16

_lock = threading.Lock()
_config: TPConfig | None = None
_group_name: str | None = None
_owns_group: bool = False
_symm_mem_group: str | None = None
_symm_mem_buf: torch.Tensor | None = None
_symm_mem_handle: Any = None
_symm_mem_stream: torch.cuda.Stream | None = None
_symm_mem_unavailable: bool = False
_prefetch_streams: dict[torch.device, torch.cuda.Stream] = {}


@dataclass(frozen=True)
class TPConfig:
    """Process-group configuration for one tensor-parallel worker rank."""

    rank: int
    world_size: int
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    backend: str = ""

    def __post_init__(self) -> None:
        if self.world_size < 1 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid TP rank={self.rank} for world_size={self.world_size}")
        if self.world_size > 1 and (not self.master_addr.strip() or not (1 <= self.master_port <= 65535)):
            raise ValueError(f"invalid TP master {self.master_addr!r}:{self.master_port}")
        if self.backend not in ("", "gloo", "nccl"):
            raise ValueError(f"unsupported TP backend {self.backend!r}; expected 'gloo' or 'nccl'")


def _env_int(primary: str, fallback: str, default: int) -> int:
    raw, src = plan.env_text(primary, "")
    text = (raw if src != "default" else (plan.env_text(fallback, "")[0] if fallback else "")).strip()
    if not text:
        return default
    return int(text)


def _optional_env_int(name: str) -> int | None:
    raw, src = plan.env_text(name, "")
    text = raw.strip() if src != "default" else ""
    return int(text) if text else None


def _env_transport_config(rank: int, world_size: int) -> TPConfig:
    addr = plan.env_text("VXPU_TP_MASTER_ADDR", "")[0] or plan.env_text("MASTER_ADDR", "127.0.0.1")[0]
    return TPConfig(
        rank=rank,
        world_size=world_size,
        master_addr=addr,
        master_port=_env_int("VXPU_TP_MASTER_PORT", "MASTER_PORT", 29500),
        backend=plan.env_text("VXPU_TP_BACKEND", "")[0].strip().lower(),
    )


def config_from_env() -> TPConfig | None:
    """Reads TPConfig from VXPU_TP_* environment variables, or returns None for single-rank."""
    world_size = _env_int("VXPU_TP_WORLD_SIZE", "", 1)
    if world_size < 1:
        raise ValueError(f"VXPU_TP_WORLD_SIZE must be >= 1, got {world_size}")
    if world_size == 1:
        return None
    return _env_transport_config(_env_int("VXPU_TP_RANK", "RANK", 0), world_size)


def current_config() -> TPConfig | None:
    """Returns the currently registered TPConfig, or None when unconfigured."""
    with _lock:
        return _config


def configure(config: TPConfig | None) -> None:
    """Registers TPConfig for lazy process-group initialization on first collective."""
    global _config
    with _lock:
        if _group_name is not None and dist.is_initialized() and config is not None and config != _config:
            raise RuntimeError("cannot change TPConfig while a TP process group is active")
        _config = config


def configure_from_metadata(rank: int, world_size: int) -> TPConfig | None:
    """Validates CreateSession TP metadata and configures tp_runtime when world_size > 1."""
    global _config
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"invalid TP rank={rank} for world_size={world_size}")
    if world_size == 1:
        return None
    with _lock:
        if dist.is_initialized() and (dist.get_world_size() != world_size or dist.get_rank() != rank):
            raise RuntimeError(
                f"TP metadata rank={rank} world_size={world_size} conflicts with active "
                f"process group rank={dist.get_rank()} world_size={dist.get_world_size()}"
            )
        if _config is not None:
            if _config.rank != rank or _config.world_size != world_size:
                raise RuntimeError(
                    f"TP metadata rank={rank} world_size={world_size} conflicts with "
                    f"configured TP rank={_config.rank} world_size={_config.world_size}"
                )
            return _config
        try:
            env_ws = _optional_env_int("VXPU_TP_WORLD_SIZE")
            env_rank_name = "VXPU_TP_RANK"
            env_rank = _optional_env_int(env_rank_name)
            if env_rank is None and env_ws is not None:
                env_rank_name = "RANK"
                env_rank = _optional_env_int(env_rank_name)
            if env_ws is not None and env_ws != world_size:
                raise RuntimeError(
                    f"TP metadata world_size={world_size} conflicts with VXPU_TP_WORLD_SIZE={env_ws}"
                )
            if env_rank is not None and env_rank != rank:
                raise RuntimeError(
                    f"TP metadata rank={rank} conflicts with {env_rank_name}={env_rank}"
                )
            cfg = _env_transport_config(rank, world_size)
        except ValueError as exc:
            raise RuntimeError(f"invalid VXPU_TP environment configuration: {exc}") from exc
        _config = cfg
        return cfg


def _reset_symm_mem_locked() -> None:
    global _symm_mem_group, _symm_mem_buf, _symm_mem_handle, _symm_mem_stream, _symm_mem_unavailable
    _symm_mem_group = None
    _symm_mem_buf = None
    _symm_mem_handle = None
    _symm_mem_stream = None
    _symm_mem_unavailable = False
    _prefetch_streams.clear()


def _log_symm_mem_fallback(group_name: str, exc: Exception) -> None:
    _LOG.warning(
        "PyTorch symmetric-memory all-reduce failed for TP group %s: %s. "
        "Falling back to _c10d_functional.all_reduce. "
        "Symmetric memory requires distinct CUDA device indices per rank, such as "
        "--device=cuda:<rank> without per-process CUDA_VISIBLE_DEVICES masking.",
        group_name,
        exc,
    )


def _mark_symm_mem_unavailable(group_name: str) -> bool:
    global _symm_mem_group, _symm_mem_unavailable
    with _lock:
        if _symm_mem_group == group_name and _symm_mem_unavailable:
            return False
        if _symm_mem_group in (None, group_name):
            _reset_symm_mem_locked()
            _symm_mem_group = group_name
            _symm_mem_unavailable = True
            return True
    return False


def _is_cuda_tensor(x: torch.Tensor) -> bool:
    return x.is_cuda


def _is_capturing_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _c10d_all_reduce_sum(x: torch.Tensor, group_name: str) -> torch.Tensor:
    c10d: Any = getattr(torch.ops, "_c10d_functional")
    return cast(torch.Tensor, c10d.wait_tensor(c10d.all_reduce(x.contiguous(), "sum", group_name)))


def _symm_mem_one_shot_max_bytes() -> int:
    return max(0, _env_int("VXPU_TP_SYMM_MEM_ONE_SHOT_MAX_BYTES", "", _SYMM_MEM_ONE_SHOT_MAX_BYTES))


def _has_symm_mem_one_shot() -> bool:
    symm_ops: Any = getattr(torch.ops, "symm_mem", None)
    return symm_ops is not None and hasattr(symm_ops, "one_shot_all_reduce")


def _use_symm_mem_one_shot(nbytes: int) -> bool:
    max_bytes = _symm_mem_one_shot_max_bytes()
    return max_bytes > 0 and nbytes <= max_bytes and _has_symm_mem_one_shot()


def _symm_mem_one_shot_all_reduce(slot: torch.Tensor, group_name: str) -> torch.Tensor:
    symm_ops: Any = getattr(torch.ops, "symm_mem")
    return cast(torch.Tensor, symm_ops.one_shot_all_reduce(slot, "sum", group_name))


def _symm_mem_two_shot_all_reduce_(slot: torch.Tensor, group_name: str) -> None:
    symm_ops: Any = getattr(torch.ops, "symm_mem")
    symm_ops.two_shot_all_reduce_(slot, "sum", group_name)


def _record_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    tensor.record_stream(stream)


def _cached_symm_mem_buffer(
    device: torch.device, group_name: str
) -> tuple[bool, tuple[torch.Tensor, torch.cuda.Stream] | None]:
    if _symm_mem_group != group_name:
        return False, None
    if _symm_mem_unavailable:
        return True, None
    buf, stream = _symm_mem_buf, _symm_mem_stream
    if buf is not None and stream is not None:
        return True, ((buf, stream) if buf.device == device else None)
    return False, None


def _get_symm_mem_buffer(
    device: torch.device, group_name: str
) -> tuple[torch.Tensor, torch.cuda.Stream] | None:
    """Lazily allocates one symmetric uint8 scratch buffer and dedicated CUDA stream per TP group."""
    global _symm_mem_group, _symm_mem_buf, _symm_mem_handle, _symm_mem_stream, _symm_mem_unavailable
    hit, cached = _cached_symm_mem_buffer(device, group_name)
    if hit:
        return cached
    with _lock:
        hit, cached = _cached_symm_mem_buffer(device, group_name)
        if hit:
            return cached
        if _is_capturing_cuda():
            return None
        _reset_symm_mem_locked()
        _symm_mem_group = group_name
        try:
            symm_ops: Any = getattr(torch.ops, "symm_mem", None)
            if symm_ops is None or not hasattr(symm_ops, "two_shot_all_reduce_"):
                _symm_mem_unavailable = True
                return None
            from torch.distributed import _symmetric_memory as symm_mem

            buf = symm_mem.empty((_SYMM_MEM_MAX_BYTES,), dtype=torch.uint8, device=device)
            hdl: Any = symm_mem.rendezvous(buf, dist.GroupName(group_name))
            stream = torch.cuda.Stream(device=device)
        except Exception as exc:
            _symm_mem_unavailable = True
            _log_symm_mem_fallback(group_name, exc)
            return None
        _symm_mem_handle = hdl
        _symm_mem_stream = stream
        _symm_mem_buf = buf
        return buf, stream


def _get_prefetch_stream(device: torch.device) -> torch.cuda.Stream:
    """Returns a lazily cached per-device secondary CUDA stream for overlapped L2 prefetch.

    Kept separate from _triton_util's side stream so hc_post_pre_rmsnorm(wait_side_stream=True)
    does not serialize on in-flight L2 prefetches before consuming the reduced activation.
    """
    stream = _prefetch_streams.get(device)
    if stream is not None:
        return stream
    with _lock:
        stream = _prefetch_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _prefetch_streams[device] = stream
        return stream


def _launch_l2_prefetch(tensor: torch.Tensor) -> None:
    from . import ops

    ops.l2_prefetch(tensor, _L2_PREFETCH_NUM_CTAS)


def _run_symm_mem_all_reduce_sum(
    x: torch.Tensor,
    group_name: str,
    consume: Callable[[torch.Tensor, bool], tuple[torch.Tensor, ...]],
    prefetch_w0: torch.Tensor | None = None,
    prefetch_w1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Runs symmetric-memory all-reduce on the cached slot and invokes consume.

    Uses one_shot_all_reduce for payloads up to VXPU_TP_SYMM_MEM_ONE_SHOT_MAX_BYTES
    when the op is available, passing in_place=False because one_shot_all_reduce
    returns a fresh tensor. Falls back to in-place two_shot_all_reduce_ with
    in_place=True otherwise.
    """
    if (
        not _is_cuda_tensor(x)
        or x.dtype not in _SYMM_MEM_DTYPES
        or x.nbytes > _SYMM_MEM_MAX_BYTES
        or x.nbytes % 4 != 0
        or not plan.env_flag("VXPU_TP_SYMM_MEM", True)[0]
    ):
        return None
    cached = _get_symm_mem_buffer(x.device, group_name)
    if cached is None:
        return None
    buf, symm_stream = cached
    use_one_shot = _use_symm_mem_one_shot(x.nbytes)
    prefetch = tuple(
        w
        for w in (prefetch_w0, prefetch_w1)
        if w is not None and _is_cuda_tensor(w) and w.device == x.device and w.is_contiguous()
    )
    capturing = _is_capturing_cuda()
    reduced = False

    def _run() -> tuple[torch.Tensor, ...]:
        nonlocal reduced
        with torch.no_grad():
            slot = buf[: x.nbytes].view(x.dtype).view(x.shape)
            slot.copy_(x)
            main_stream: torch.cuda.Stream | None = None
            side_stream: torch.cuda.Stream | None = None
            if prefetch:
                main_stream = torch.cuda.current_stream(x.device)
                side_stream = _get_prefetch_stream(x.device)
                side_stream.wait_stream(main_stream)
            try:
                if use_one_shot:
                    out = _symm_mem_one_shot_all_reduce(slot, group_name)
                else:
                    _symm_mem_two_shot_all_reduce_(slot, group_name)
                    out = slot
                reduced = True
                if side_stream is not None:
                    with torch.cuda.stream(side_stream):
                        for w in prefetch:
                            _launch_l2_prefetch(w)
                return consume(out, not use_one_shot)
            finally:
                if side_stream is not None and main_stream is not None:
                    main_stream.wait_stream(side_stream)

    try:
        # CUDA graph capture already serializes work on the capture stream.
        # Running directly on that stream avoids extra cross-stream event nodes.
        if capturing:
            return _run()
        cur_stream = torch.cuda.current_stream(x.device)
        if cur_stream == symm_stream:
            return _run()
        symm_stream.wait_stream(cur_stream)
        try:
            with torch.cuda.stream(symm_stream):
                outs = _run()
        finally:
            cur_stream.wait_stream(symm_stream)
        for out in outs:
            _record_stream(out, cur_stream)
        return outs
    except Exception as exc:
        if capturing or reduced:
            raise
        if _mark_symm_mem_unavailable(group_name):
            _log_symm_mem_fallback(group_name, exc)
        return None


def _try_symm_mem_all_reduce_sum_into(
    x: torch.Tensor,
    group_name: str,
    consume: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
    prefetch_w0: torch.Tensor | None = None,
    prefetch_w1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Runs symmetric-memory all-reduce and passes the reduced tensor directly to consume."""
    return _run_symm_mem_all_reduce_sum(
        x,
        group_name,
        lambda reduced, _in_place: consume(reduced),
        prefetch_w0=prefetch_w0,
        prefetch_w1=prefetch_w1,
    )


def _try_symm_mem_all_reduce_sum(
    x: torch.Tensor,
    group_name: str,
    prefetch_w0: torch.Tensor | None = None,
    prefetch_w1: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Runs symmetric-memory all-reduce and returns an unaliased reduced tensor."""
    # one_shot_all_reduce returns a fresh tensor, whereas two_shot_all_reduce_ mutates the reused slot.
    outs = _run_symm_mem_all_reduce_sum(
        x,
        group_name,
        lambda reduced, in_place: (reduced.clone(),) if in_place else (reduced,),
        prefetch_w0=prefetch_w0,
        prefetch_w1=prefetch_w1,
    )
    return outs[0] if outs is not None else None


def ensure_initialized(device: torch.device) -> str | None:
    """Lazily initializes the TP process group for device and returns its group name, or None."""
    global _group_name, _owns_group
    if _group_name is not None and dist.is_initialized():
        return _group_name
    with _lock:
        if _group_name is not None and dist.is_initialized():
            return _group_name
        _group_name = None
        _owns_group = False
        _reset_symm_mem_locked()
        cfg = _config if _config is not None else config_from_env()
        if dist.is_initialized():
            if cfg is not None and cfg.world_size > 1 and (
                dist.get_world_size() != cfg.world_size or dist.get_rank() != cfg.rank
            ):
                raise RuntimeError("active process group conflicts with TPConfig")
            if dist.get_world_size() <= 1 or dist.group.WORLD is None:
                return None
            _group_name, _owns_group = dist.group.WORLD.group_name, False
            return _group_name
        if cfg is None or cfg.world_size <= 1:
            return None
        backend = cfg.backend or {"cuda": "nccl", "cpu": "gloo"}.get(device.type, "")
        if not backend:
            raise ValueError(f"unsupported TP device type {device.type!r}; expected cpu or cuda")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        host = cfg.master_addr.strip()
        host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        dist.init_process_group(
            backend=backend, init_method=f"tcp://{host}:{cfg.master_port}", rank=cfg.rank, world_size=cfg.world_size
        )
        assert dist.group.WORLD is not None
        _group_name, _owns_group = dist.group.WORLD.group_name, True
        return _group_name


def world_size() -> int:
    """Returns the active or configured TP world size, or 1 when single-rank."""
    if dist.is_initialized():
        return dist.get_world_size() if dist.group.WORLD is not None else 1
    with _lock:
        cfg = _config if _config is not None else config_from_env()
    return cfg.world_size if cfg is not None else 1


def _normalize_dim(ndim: int, dim: int) -> int:
    """Normalizes a gather dimension index or raises when out of bounds."""
    if ndim == 0:
        raise ValueError("all_gather requires a tensor with at least 1 dimension")
    if dim < -ndim or dim >= ndim:
        raise IndexError(f"Dimension out of range (expected [{-ndim}, {ndim - 1}], got {dim})")
    return dim + ndim if dim < 0 else dim


def all_gather_shape(x: torch.Tensor, dim: int = -1) -> tuple[int, ...]:
    """Returns the gathered output shape for x along dim using the active or configured world size."""
    norm_dim = _normalize_dim(x.ndim, dim)
    out_shape = list(x.shape)
    out_shape[norm_dim] *= world_size()
    return tuple(out_shape)


def all_reduce_sum(
    x: torch.Tensor,
    prefetch_w0: torch.Tensor | None = None,
    prefetch_w1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sums x across active TP ranks, using symmetric memory for small CUDA tensors."""
    if x.is_meta:
        return torch.empty_like(x)
    group_name = _group_name if (_group_name is not None and dist.is_initialized()) else ensure_initialized(x.device)
    if group_name is None or x.numel() == 0:
        return x.clone()
    out = _try_symm_mem_all_reduce_sum(x, group_name, prefetch_w0=prefetch_w0, prefetch_w1=prefetch_w1)
    if out is not None:
        return out
    return _c10d_all_reduce_sum(x, group_name)


def all_reduce_sum_into(
    x: torch.Tensor,
    consume: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
    prefetch_w0: torch.Tensor | None = None,
    prefetch_w1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Sums x across active TP ranks and passes the reduced tensor directly to consume.

    When symmetric-memory all-reduce is active on CUDA, passes the reduced tensor
    directly to consume without cloning it. Falls back to c10d all-reduce (or x
    directly when single-rank) when symmetric memory is unavailable.
    """
    if x.is_meta:
        return consume(x)
    group_name = _group_name if (_group_name is not None and dist.is_initialized()) else ensure_initialized(x.device)
    if group_name is None or x.numel() == 0:
        return consume(x)
    outs = _try_symm_mem_all_reduce_sum_into(
        x, group_name, consume, prefetch_w0=prefetch_w0, prefetch_w1=prefetch_w1
    )
    if outs is not None:
        return outs
    return consume(_c10d_all_reduce_sum(x, group_name))


def all_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Gathers x across active TP ranks along dim using functional c10d ops, or clones x for world_size == 1."""
    norm_dim = _normalize_dim(x.ndim, dim)
    if x.is_meta or x.numel() == 0:
        return x.new_empty(all_gather_shape(x, norm_dim))
    group_name = _group_name if (_group_name is not None and dist.is_initialized()) else ensure_initialized(x.device)
    if group_name is None:
        return x.clone()
    ws = dist.get_world_size()
    c10d: Any = getattr(torch.ops, "_c10d_functional")
    gathered = cast(
        torch.Tensor,
        c10d.wait_tensor(c10d.all_gather_into_tensor(x.contiguous(), ws, group_name)),
    )
    if norm_dim == 0:
        return gathered
    if math.prod(x.shape[:norm_dim]) == 1:
        out_shape = list(x.shape)
        out_shape[norm_dim] *= ws
        return gathered.reshape(out_shape)
    return torch.cat(torch.chunk(gathered, ws, dim=0), dim=norm_dim)


def destroy() -> None:
    """Destroys the TP process group owned by this runtime and resets configured state."""
    global _config, _group_name, _owns_group
    with _lock:
        owns = _owns_group
        _config = _group_name = None
        _owns_group = False
        _reset_symm_mem_locked()
        if owns and dist.is_initialized():
            dist.destroy_process_group()

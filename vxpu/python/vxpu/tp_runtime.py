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

from dataclasses import dataclass
import threading
from typing import Any, cast

import torch
import torch.distributed as dist

from . import plan

_lock = threading.Lock()
_config: TPConfig | None = None
_group_name: str | None = None
_owns_group: bool = False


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


def config_from_env() -> TPConfig | None:
    """Reads TPConfig from VXPU_TP_* environment variables, or returns None for single-rank."""
    world_size = _env_int("VXPU_TP_WORLD_SIZE", "", 1)
    if world_size < 1:
        raise ValueError(f"VXPU_TP_WORLD_SIZE must be >= 1, got {world_size}")
    if world_size == 1:
        return None
    addr = plan.env_text("VXPU_TP_MASTER_ADDR", "")[0] or plan.env_text("MASTER_ADDR", "127.0.0.1")[0]
    return TPConfig(
        rank=_env_int("VXPU_TP_RANK", "RANK", 0),
        world_size=world_size,
        master_addr=addr,
        master_port=_env_int("VXPU_TP_MASTER_PORT", "MASTER_PORT", 29500),
        backend=plan.env_text("VXPU_TP_BACKEND", "")[0].strip().lower(),
    )


def configure(config: TPConfig | None) -> None:
    """Registers TPConfig for lazy process-group initialization on first collective."""
    global _config
    with _lock:
        if _group_name is not None and dist.is_initialized() and config is not None and config != _config:
            raise RuntimeError("cannot change TPConfig while a TP process group is active")
        _config = config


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


def all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    """Sums x across active TP ranks using functional c10d ops, or clones x for world_size == 1."""
    if x.is_meta:
        return torch.empty_like(x)
    group_name = _group_name if (_group_name is not None and dist.is_initialized()) else ensure_initialized(x.device)
    if group_name is None or x.numel() == 0:
        return x.clone()
    c10d: Any = getattr(torch.ops, "_c10d_functional")
    return cast(torch.Tensor, c10d.wait_tensor(c10d.all_reduce(x.contiguous(), "sum", group_name)))


def destroy() -> None:
    """Destroys the TP process group owned by this runtime and resets configured state."""
    global _config, _group_name, _owns_group
    with _lock:
        owns = _owns_group
        _config = _group_name = None
        _owns_group = False
        if owns and dist.is_initialized():
            dist.destroy_process_group()

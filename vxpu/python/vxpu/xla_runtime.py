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

"""Lazy PyTorch/XLA runtime and SPMD helpers for Cloud TPU model serving.

All ``torch_xla`` imports happen on demand inside helper calls so CPU and CUDA
hosts incur zero XLA dependencies at module import or runtime.
"""

from collections.abc import Callable, Iterable
import dataclasses
import fnmatch
import importlib
import importlib.util
import sys
from typing import Any, Protocol, cast
import weakref

import torch

from . import plan_pb2


class _TorchXLA(Protocol):
    """Minimal protocol for the optional torch_xla module."""

    def device(self, index: int | None = None) -> torch.device: ...

    def sync(self, wait: bool = False) -> None: ...


class _TorchXLARuntime(Protocol):
    """Minimal protocol for torch_xla.runtime SPMD helpers."""

    def is_spmd(self) -> bool: ...

    def use_spmd(self) -> None: ...

    def global_runtime_device_count(self) -> int: ...


class _TorchXLASPMD(Protocol):
    """Minimal protocol for torch_xla.distributed.spmd helpers."""

    def Mesh(
        self,
        device_ids: Any,
        mesh_shape: tuple[int, ...],
        axis_names: tuple[str, ...],
    ) -> Any: ...

    def get_global_mesh(self) -> Any: ...

    def set_global_mesh(self, mesh: Any) -> None: ...

    def mark_sharding(
        self,
        tensor: torch.Tensor,
        mesh: Any,
        partition_spec: tuple[str | None, ...],
    ) -> Any: ...


def is_xla_device_name(device: str) -> bool:
    """Reports whether device targets an XLA or Cloud TPU backend."""
    prefix = device.strip().lower().split(":", 1)[0]
    return prefix in ("xla", "tpu")


def normalize_device_type(device: str) -> str:
    """Maps a device string to its canonical kernel catalog device target."""
    prefix = device.strip().lower().split(":", 1)[0]
    if not prefix:
        return "cpu"
    if prefix == "xla":
        return "tpu"
    return prefix


def is_torch_xla_available() -> bool:
    """Reports whether torch_xla is importable without initializing PJRT."""
    if "torch_xla" in sys.modules:
        return sys.modules.get("torch_xla") is not None
    return importlib.util.find_spec("torch_xla") is not None


def _import_xla_module(module_name: str, feature: str) -> Any:
    """Lazily imports an optional torch_xla module."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"{feature} requested but {module_name} is not installed"
        ) from exc


def _import_torch_xla() -> _TorchXLA:
    return cast(_TorchXLA, _import_xla_module("torch_xla", "XLA/TPU device"))


def _parse_xla_index(device_str: str) -> int | None:
    if ":" not in device_str:
        return None
    _, idx_str = device_str.split(":", 1)
    try:
        idx = int(idx_str)
    except ValueError as exc:
        raise ValueError(f"invalid device {device_str!r}: invalid index {idx_str!r}") from exc
    if idx < 0:
        raise ValueError(f"invalid device {device_str!r}: device index must be non-negative")
    return idx


def _resolve_xla_device(index: int | None) -> torch.device:
    xla = _import_torch_xla()
    try:
        return xla.device() if index is None else xla.device(index)
    except (IndexError, ValueError) as exc:
        raise ValueError(f"XLA device index {index} out of range: {exc}") from exc
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(f"XLA/TPU device unavailable: {exc}") from exc


def format_xla_device_name(device_str: str) -> str:
    """Normalizes an XLA/TPU device specifier to 'xla:N' without initializing PJRT."""
    spec = device_str.strip()
    if not spec:
        return "xla:0"
    idx = _parse_xla_index(spec)
    return f"xla:{0 if idx is None else idx}"


def resolve_device(device_str: str) -> torch.device:
    """Resolves a tpu/xla device specifier into a concrete PyTorch/XLA device."""
    spec = device_str.strip()
    if not is_xla_device_name(spec):
        return torch.device(spec or "cpu")
    return _resolve_xla_device(_parse_xla_index(spec))


def try_default_xla_device() -> torch.device | None:
    """Returns the default XLA device when torch_xla is installed and usable."""
    try:
        return _resolve_xla_device(None)
    except (RuntimeError, OSError, ValueError):
        return None


def sync(*, wait: bool = True) -> None:
    """Triggers a PyTorch/XLA step barrier to materialize queued TPU ops."""
    _import_torch_xla().sync(wait=wait)


def compile_module(module: torch.nn.Module) -> Callable[..., Any]:
    """Compiles module for TPU execution using PyTorch's openxla backend."""
    _import_torch_xla()
    return torch.compile(module, backend="openxla")


def has_sharding_plan(plan: plan_pb2.PlanFile | None) -> bool:
    """Reports whether plan specifies a multi-chip SPMD sharding plan."""
    if plan is None or not plan.HasField("sharding"):
        return False
    return plan.sharding.strategy != plan_pb2.SHARDING_STRATEGY_UNSPECIFIED


def check_sharding_plan(
    plan: plan_pb2.PlanFile | None,
    device: str,
) -> plan_pb2.ShardingPlan | None:
    """Checks that plan.sharding can execute on device without importing torch_xla.

    Returns the ShardingPlan when multi-chip sharding is active, or None when
    plan has no sharding plan. Go owns full sharding-plan validation; this
    checks only executor-side device compatibility and basic mesh bounds.
    """
    if not has_sharding_plan(plan):
        return None
    assert plan is not None
    sp = plan.sharding
    if sp.strategy != plan_pb2.SHARDING_STRATEGY_TENSOR_PARALLEL:
        raise ValueError(f"unsupported sharding strategy {sp.strategy}")
    if not is_xla_device_name(device):
        raise ValueError(
            f"multi-chip sharding plan requires an XLA/TPU device, got {device!r}"
        )
    if (
        sp.chip_count <= 1
        or len(sp.mesh_shape) == 0
        or len(sp.mesh_shape) != len(sp.mesh_axes)
    ):
        raise ValueError(
            f"invalid sharding mesh: chip_count={sp.chip_count}, "
            f"mesh_shape={list(sp.mesh_shape)}, mesh_axes={list(sp.mesh_axes)}"
        )
    return sp


def resolve_partition_spec(
    sharding: plan_pb2.ShardingPlan,
    name: str,
    ndim: int,
) -> tuple[str | None, ...]:
    """Resolves the explicit partition spec for a tensor from sharding.tensor_rules.

    Evaluates tensor_rules in order and applies the first fnmatch-style match.
    Replicates tensors that match no rule across every chip in the mesh.
    """
    for rule in sharding.tensor_rules:
        if fnmatch.fnmatchcase(name, rule.pattern):
            if len(rule.partition_spec) != ndim:
                raise ValueError(
                    f"sharding rule {rule.pattern!r} for {name!r} specifies "
                    f"{len(rule.partition_spec)} dimensions, but tensor has {ndim}"
                )
            return tuple(axis or None for axis in rule.partition_spec)
    return tuple(None for _ in range(ndim))


def _empty_sharded() -> dict[int, weakref.ref[torch.Tensor]]:
    return {}


@dataclasses.dataclass
class SPMDSharding:
    """Active PyTorch/XLA SPMD mesh and rule applier built from a Go ShardingPlan."""

    plan: plan_pb2.ShardingPlan
    mesh: Any
    mesh_shape: tuple[int, ...]
    mesh_axes: tuple[str, ...]
    _spmd: _TorchXLASPMD
    _sharded: dict[int, weakref.ref[torch.Tensor]] = dataclasses.field(
        default_factory=_empty_sharded, repr=False
    )

    def _drop_sharded(self, tid: int, ref: weakref.ref[torch.Tensor]) -> None:
        if self._sharded.get(tid) is ref:
            del self._sharded[tid]

    def describe(self) -> str:
        """Returns a compact description of the active multi-chip TPU mesh."""
        topo = f" ({self.plan.topology})" if self.plan.topology else ""
        return (
            f"{self.plan.chip_count} chips{topo}, "
            f"mesh={self.mesh_shape} axes={self.mesh_axes}, "
            f"tp={self.plan.tensor_parallel_degree}"
        )

    def shard_tensor(
        self,
        name: str,
        tensor: torch.Tensor,
    ) -> tuple[str | None, ...] | None:
        """Applies the planner's partition spec for name to tensor in place."""
        if tensor.ndim == 0 or tensor.numel() == 0:
            return None
        spec = resolve_partition_spec(self.plan, name, tensor.ndim)
        tid = id(tensor)
        existing = self._sharded.get(tid)
        if existing is not None and existing() is tensor:
            return spec
        self._spmd.mark_sharding(tensor, self.mesh, spec)
        self._sharded[tid] = weakref.ref(
            tensor, lambda ref, key=tid: self._drop_sharded(key, ref)
        )
        return spec

    def replicate_tensor(self, tensor: torch.Tensor) -> tuple[None, ...] | None:
        """Marks tensor as replicated across every chip in the mesh."""
        if tensor.ndim == 0 or tensor.numel() == 0:
            return None
        spec = tuple(None for _ in range(tensor.ndim))
        self._spmd.mark_sharding(tensor, self.mesh, spec)
        return spec


def activate_spmd(
    plan: plan_pb2.PlanFile | None,
    device: str,
) -> SPMDSharding | None:
    """Activates PyTorch/XLA SPMD mode and builds the planned device mesh.

    Call this before resolving the XLA device when plan carries a ShardingPlan
    so PJRT initializes in SPMD mode.
    """
    sp = check_sharding_plan(plan, device)
    if sp is None:
        return None
    xr = cast(
        _TorchXLARuntime,
        _import_xla_module("torch_xla.runtime", "XLA/TPU SPMD"),
    )
    if not xr.is_spmd():
        xr.use_spmd()
    num_devices = xr.global_runtime_device_count()
    if num_devices != sp.chip_count:
        raise RuntimeError(
            f"sharding plan requires {sp.chip_count} TPU chips, "
            f"but XLA runtime reports {num_devices} devices"
        )
    xs = cast(
        _TorchXLASPMD,
        _import_xla_module("torch_xla.distributed.spmd", "XLA/TPU SPMD"),
    )
    np_mod: Any = importlib.import_module("numpy")
    mesh_shape = tuple(int(d) for d in sp.mesh_shape)
    mesh_axes = tuple(sp.mesh_axes)
    mesh = xs.Mesh(np_mod.arange(sp.chip_count), mesh_shape, mesh_axes)
    xs.set_global_mesh(mesh)
    return SPMDSharding(
        plan=sp,
        mesh=mesh,
        mesh_shape=mesh_shape,
        mesh_axes=mesh_axes,
        _spmd=xs,
    )


def replicate_if_spmd(tensors: Iterable[torch.Tensor]) -> int:
    """Marks distinct tensors replicated on the active global mesh when XLA SPMD is enabled."""
    try:
        xr = cast(_TorchXLARuntime, importlib.import_module("torch_xla.runtime"))
        if not xr.is_spmd():
            return 0
        xs = cast(_TorchXLASPMD, importlib.import_module("torch_xla.distributed.spmd"))
    except ImportError:
        return 0
    mesh = xs.get_global_mesh()
    if mesh is None:
        return 0
    seen: set[int] = set()
    marked = 0
    for tensor in tensors:
        tid = id(tensor)
        if tid in seen or tensor.ndim == 0 or tensor.numel() == 0:
            continue
        seen.add(tid)
        xs.mark_sharding(tensor, mesh, tuple(None for _ in range(tensor.ndim)))
        marked += 1
    return marked

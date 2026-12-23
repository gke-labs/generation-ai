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

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import fnmatch
import importlib
import importlib.metadata
import importlib.util
import logging
import math
import os
import sys
import threading
from typing import Any, Protocol, cast
import weakref

import torch

from . import plan_pb2

_LOG = logging.getLogger(__name__)
_cache_lock = threading.Lock()
_cache_state: bool | None = None


class _TorchXLA(Protocol):
    """Minimal protocol for the optional torch_xla module."""

    def device(self, index: int | None = None) -> torch.device: ...

    def sync(self, wait: bool = False) -> None: ...


class _TorchXLARuntime(Protocol):
    """Minimal protocol for torch_xla.runtime helpers."""

    def is_spmd(self) -> bool: ...

    def use_spmd(self) -> None: ...

    def global_runtime_device_count(self) -> int: ...

    def initialize_cache(self, path: str, readonly: bool = False) -> None: ...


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

    def clear_sharding(self, tensor: torch.Tensor) -> None: ...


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


def parse_xla_device_index(device_str: str) -> int | None:
    """Parses and validates the optional numeric index of an xla/tpu device specifier."""
    spec = device_str.strip()
    if ":" not in spec:
        return None
    _, idx_str = spec.split(":", 1)
    try:
        idx = int(idx_str)
    except ValueError as exc:
        raise ValueError(f"invalid device {device_str!r}: invalid index {idx_str!r}") from exc
    if idx < 0:
        raise ValueError(f"invalid device {device_str!r}: device index must be non-negative")
    return idx


def validate_spmd_device(device: str, label: str = "SPMD mesh") -> None:
    """Validates that device targets XLA/TPU device 0 or unspecified without initializing PJRT."""
    if not is_xla_device_name(device):
        raise ValueError(f"{label} requires an XLA/TPU device, got {device!r}")
    idx = parse_xla_device_index(device)
    if idx is not None and idx != 0:
        raise ValueError(
            f"{label} requires XLA/TPU device 0 or unspecified, got {device!r}"
        )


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
    idx = parse_xla_device_index(spec)
    return f"xla:{0 if idx is None else idx}"


def resolve_device(device_str: str) -> torch.device:
    """Resolves a tpu/xla device specifier into a concrete PyTorch/XLA device."""
    spec = device_str.strip()
    if not is_xla_device_name(spec):
        return torch.device(spec or "cpu")
    return _resolve_xla_device(parse_xla_device_index(spec))


def try_default_xla_device() -> torch.device | None:
    """Returns the default XLA device when torch_xla is installed and usable."""
    try:
        return _resolve_xla_device(None)
    except (RuntimeError, OSError, ValueError):
        return None


def sync(*, wait: bool = True) -> None:
    """Triggers a PyTorch/XLA step barrier to materialize queued TPU ops."""
    _import_torch_xla().sync(wait=wait)


def initialize_cache(path: str, readonly: bool = False) -> bool:
    """Initializes PyTorch/XLA's persistent HLO compilation cache once per process.

    Creates path on demand when readonly is False. Logs a warning and returns
    False if path is unwritable or torch_xla.runtime.initialize_cache fails so
    execution continues without a persistent cache.
    """
    global _cache_state
    if not path:
        return False
    with _cache_lock:
        if _cache_state is not None:
            return _cache_state
        abs_path = os.path.abspath(path)
        try:
            if readonly:
                if not os.path.isdir(abs_path):
                    raise FileNotFoundError(f"directory {abs_path!r} does not exist")
            else:
                os.makedirs(abs_path, exist_ok=True)
                if not os.path.isdir(abs_path) or not os.access(abs_path, os.W_OK):
                    raise PermissionError(f"directory {abs_path!r} is not writable")
        except OSError as exc:
            _LOG.warning(
                "XLA persistent cache directory is not writable; continuing without persistent cache "
                "path=%s error=%s",
                abs_path,
                exc,
            )
            _cache_state = False
            return False
        try:
            xr = cast(
                _TorchXLARuntime,
                _import_xla_module("torch_xla.runtime", "XLA/TPU persistent cache"),
            )
            xr.initialize_cache(abs_path, readonly=readonly)
        except Exception as exc:
            _LOG.warning(
                "XLA persistent cache initialization failed; continuing without persistent cache "
                "path=%s error=%s",
                abs_path,
                exc,
            )
            _cache_state = False
            return False
        _cache_state = True
        return True


def compile_module(module: torch.nn.Module) -> Callable[..., Any]:
    """Compiles module for TPU execution using PyTorch's openxla backend."""
    _import_torch_xla()
    return torch.compile(module, backend="openxla")


def target_identity() -> str:
    """Returns a stable target description for OpenXLA persistent cache keys without eager imports."""
    from . import plan

    parts: list[str] = ["openxla"]
    xla_mod = sys.modules.get("torch_xla")
    xla_ver = getattr(xla_mod, "__version__", "") if xla_mod is not None else ""
    if not xla_ver:
        try:
            xla_ver = importlib.metadata.version("torch_xla")
        except Exception:
            xla_ver = ""
    if xla_ver:
        parts.append(f"torch_xla={xla_ver}")
    try:
        parts.append(f"libtpu={importlib.metadata.version('libtpu')}")
    except Exception:
        pass
    if xla_mod is not None:
        try:
            tpu_ver = getattr(getattr(xla_mod, "tpu", None), "version", None)
            if callable(tpu_ver) and (tv := tpu_ver()):
                parts.append(f"tpu={tv}")
        except Exception:
            pass
    xr = sys.modules.get("torch_xla.runtime")
    if xr is not None:
        try:
            for label, attr in (("device", "device_type"), ("chips", "global_runtime_device_count")):
                fn = getattr(xr, attr, None)
                if callable(fn) and (val := fn()):
                    parts.append(f"{label}={val}")
            spmd_fn = getattr(xr, "is_spmd", None)
            if callable(spmd_fn) and spmd_fn():
                xs = sys.modules.get("torch_xla.distributed.spmd")
                mesh = xs.get_global_mesh() if xs is not None and callable(getattr(xs, "get_global_mesh", None)) else None
                shape_obj: object = getattr(mesh, "mesh_shape", None)
                if isinstance(shape_obj, (tuple, list)) and shape_obj:
                    parts.append("spmd=" + "x".join(str(d) for d in cast(Sequence[object], shape_obj)))
                else:
                    parts.append("spmd=1")
        except Exception:
            pass
    for label, env_name in (("accel", "TPU_ACCELERATOR_TYPE"), ("pjrt", "PJRT_DEVICE")):
        if val := plan.env_text(env_name, "")[0]:
            parts.append(f"{label}={val}")
    return " ".join(parts)


def has_sharding_plan(plan: plan_pb2.PlanFile | None) -> bool:
    """Reports whether plan specifies a multi-chip SPMD sharding plan."""
    if plan is None or not plan.HasField("sharding"):
        return False
    return plan.sharding.strategy != plan_pb2.SHARDING_STRATEGY_UNSPECIFIED


def validate_mesh_spec(
    mesh_shape: Sequence[int],
    mesh_axes: Sequence[str],
) -> tuple[tuple[int, ...], tuple[str, ...], int]:
    """Validates a multi-chip SPMD mesh shape and axis names."""
    shape = tuple(int(d) for d in mesh_shape)
    axes = tuple(mesh_axes)
    if not shape or len(shape) != len(axes):
        raise ValueError(
            f"invalid mesh spec: shape={list(shape)} and axes={list(axes)} "
            "must be non-empty with equal length"
        )
    if any(d <= 0 for d in shape):
        raise ValueError(f"invalid mesh shape {list(shape)}: all dimensions must be positive")
    chip_count = math.prod(shape)
    if chip_count <= 1:
        raise ValueError(f"SPMD mesh requires more than 1 chip, got shape {list(shape)}")
    if any(not ax for ax in axes) or len(set(axes)) != len(axes):
        raise ValueError(f"invalid mesh axes {list(axes)}: axes must be non-empty and unique")
    return shape, axes, chip_count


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
    validate_spmd_device(device, "multi-chip sharding plan")
    _, _, product = validate_mesh_spec(sp.mesh_shape, sp.mesh_axes)
    if sp.chip_count != product:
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
class SPMDMesh:
    """Active PyTorch/XLA SPMD device mesh for marking tensor sharding."""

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

    def validate_partition_spec(
        self,
        partition_spec: Sequence[str | None],
        ndim: int,
    ) -> tuple[str | None, ...]:
        """Validates partition_spec against tensor rank and mesh axis names."""
        if len(partition_spec) != ndim:
            raise ValueError(
                f"partition_spec length {len(partition_spec)} does not match "
                f"tensor rank {ndim}"
            )
        axis_set = set(self.mesh_axes)
        used: set[str] = set()
        resolved: list[str | None] = []
        for entry in partition_spec:
            axis = entry or None
            if axis is not None:
                if axis not in axis_set:
                    raise ValueError(
                        f"unknown mesh axis {axis!r}; expected one of {list(self.mesh_axes)}"
                    )
                if axis in used:
                    raise ValueError(f"duplicate mesh axis {axis!r} in partition_spec")
                used.add(axis)
            resolved.append(axis)
        return tuple(resolved)

    def mark_sharding(
        self,
        tensor: torch.Tensor,
        partition_spec: Sequence[str | None],
        *,
        clear_existing: bool = True,
    ) -> tuple[str | None, ...]:
        """Applies partition_spec to tensor in place on this mesh."""
        spec = self.validate_partition_spec(partition_spec, tensor.ndim)
        if tensor.ndim == 0 or tensor.numel() == 0:
            return spec
        tid = id(tensor)
        existing = self._sharded.get(tid)
        already_sharded = existing is not None and existing() is tensor
        if already_sharded:
            if not clear_existing:
                return spec
            self._spmd.clear_sharding(tensor)
            self._sharded.pop(tid, None)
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


@dataclasses.dataclass
class SPMDSharding:
    """Active PyTorch/XLA SPMD mesh and rule applier built from a Go ShardingPlan."""

    plan: plan_pb2.ShardingPlan
    spmd_mesh: SPMDMesh

    @property
    def mesh(self) -> Any:
        return self.spmd_mesh.mesh

    @property
    def mesh_shape(self) -> tuple[int, ...]:
        return self.spmd_mesh.mesh_shape

    @property
    def mesh_axes(self) -> tuple[str, ...]:
        return self.spmd_mesh.mesh_axes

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
        return self.spmd_mesh.mark_sharding(tensor, spec, clear_existing=False)

    def replicate_tensor(self, tensor: torch.Tensor) -> tuple[None, ...] | None:
        """Marks tensor as replicated across every chip in the mesh."""
        return self.spmd_mesh.replicate_tensor(tensor)


def _activate_mesh(
    mesh_shape: tuple[int, ...],
    mesh_axes: tuple[str, ...],
    chip_count: int,
    label: str,
    on_spmd_enabled: Callable[[], None] | None = None,
) -> SPMDMesh:
    xr = cast(
        _TorchXLARuntime,
        _import_xla_module("torch_xla.runtime", "XLA/TPU SPMD"),
    )
    if not xr.is_spmd():
        xr.use_spmd()
    if on_spmd_enabled is not None:
        on_spmd_enabled()
    num_devices = xr.global_runtime_device_count()
    if num_devices != chip_count:
        raise RuntimeError(
            f"{label} requires {chip_count} TPU chips, "
            f"but XLA runtime reports {num_devices} devices"
        )
    xs = cast(
        _TorchXLASPMD,
        _import_xla_module("torch_xla.distributed.spmd", "XLA/TPU SPMD"),
    )
    np_mod: Any = importlib.import_module("numpy")
    mesh = xs.Mesh(np_mod.arange(chip_count), mesh_shape, mesh_axes)
    xs.set_global_mesh(mesh)
    return SPMDMesh(mesh=mesh, mesh_shape=mesh_shape, mesh_axes=mesh_axes, _spmd=xs)


def activate_spmd_mesh(
    mesh_shape: Sequence[int],
    mesh_axes: Sequence[str],
    *,
    on_spmd_enabled: Callable[[], None] | None = None,
) -> SPMDMesh:
    """Activates PyTorch/XLA SPMD mode and creates a logical multi-chip mesh.

    Call this before resolving the XLA device so PJRT initializes in SPMD mode.
    """
    shape, axes, chip_count = validate_mesh_spec(mesh_shape, mesh_axes)
    return _activate_mesh(
        shape, axes, chip_count, "SPMD mesh", on_spmd_enabled=on_spmd_enabled
    )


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
    shape = tuple(int(d) for d in sp.mesh_shape)
    axes = tuple(sp.mesh_axes)
    spmd_mesh = _activate_mesh(shape, axes, sp.chip_count, "sharding plan")
    return SPMDSharding(plan=sp, spmd_mesh=spmd_mesh)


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

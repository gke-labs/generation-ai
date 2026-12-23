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

"""The executor's physical plan: what it chose to run, and why.

The artifact is the logical plan (the model's computation, #316); how to
run it on a given machine is the executor's choice, as a database picks a
physical plan for a query. A Plan is built once per engine from the
hardware and the configuration, and it is the one place those choices are
made and recorded:

  hardware     what the engine runs on (device, GPU, CPU, SIMD, RAM)
  choices      global decisions (where the experts live, the bf16 weight
               cache, ...), each with its value, where the value came from
               (default, environment or hint) and the alternatives
  ops          for each logical op the graphs call (vxpu::fp8_linear,
               vxpu::moe_experts, ...), the registered implementations,
               when each applies, and its numerics class: bit-identical to
               the reference computation, or equal to rounding
  selections   which implementation each call site actually got, keyed by
               op, implementation and input shapes

Ops dispatch through Plan.select instead of deciding inline, so what runs
is what the plan says and what explain() reports. Selections are recorded
when Python dispatches an op: eager calls, tracing and CUDA-graph
recording. A replayed CUDA graph does not call Python, so the record says
which implementation a shape got, not how many times it ran.

`python -m vxpu.plan --artifact DIR [--device D]` explains the plan for an
artifact without loading its weights.
"""

import argparse
import collections
import contextlib
import contextvars
import dataclasses
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import threading
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence, TypeVar, overload

from google.protobuf import descriptor as _descriptor
from google.protobuf import json_format
from google.protobuf.message import DecodeError

from . import plan_pb2, xla_runtime
from .physplan import check_binary_path

# ---------------------------------------------------------------------------
# configuration: one parser for every switch (#320)

TRUE = ("1", "true", "on", "yes")
FALSE = ("0", "false", "off", "no")

# The switches the coordinator set for the engine being built
# (LoadModelRequest.plan): the same names and values as the environment's,
# read ahead of it, with source "coordinator" (#394).
_given = contextvars.ContextVar("vxpu_plan_given", default=None)

# The switches the coordinator may set: how the engine runs the model,
# where it holds the experts, and the node servers it wired them to
# (VXPU_REMOTE_NODES: other executors it asked to serve nodes; the router
# never forwards it from a client's plan). Not the ones naming the
# machine's own resources (directories, the weight bucket): those stay
# with whoever runs the executor. Nor the ones the kernels
# read for themselves at first use (VXPU_KERNELS, VXPU_KERNEL_THREADS),
# which a value from the coordinator would not reach.
COORDINATOR_SWITCHES = frozenset({
    "VXPU_FUSED_EXPERTS", "VXPU_DIRECT_HOST_OPS",
    "VXPU_EXPERT_MAILBOXES", "VXPU_REMOTE_NODES", "VXPU_DATAFLOW",
    "VXPU_STEP_GRAPH", "VXPU_LAYER_RANGE", "VXPU_REMOTE_RANGES",
    "VXPU_GPU_EXPERTS", "VXPU_GPU_EXPERTS_MOVES", "VXPU_GPU_EXPERTS_REQUEST_WEIGHT",
    "VXPU_BF16_WEIGHT_CACHE", "VXPU_BF16_CACHE_HEADROOM_GB", "VXPU_PLAN_TABLE",
    "VXPU_KV_POOL_PAGES",
})


class ConfigError(ValueError):
    """A switch with a value the parser does not understand."""


def _raw(name, env=None):
    """A switch's text and where it came from: the coordinator, else the
    environment."""
    if env is not None:
        return env.get(name), "env"
    given = _given.get()
    if given is not None and name in given:
        return given[name], "coordinator"
    return os.environ.get(name), "env"


def env_flag(name: str, default: bool, extra_false: tuple[str, ...] = (), env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """A boolean switch: 1/true/on/yes or 0/false/off/no, any case;
    anything else is an error rather than a guess. Returns (value, source)."""
    raw, src = _raw(name, env=env)
    if raw is None or raw == "":
        return default, "default"
    v = raw.strip().lower()
    if v in TRUE:
        return True, src
    if v in FALSE or v in extra_false:
        return False, src
    raise ConfigError(f"{name}={raw!r}: expected one of {', '.join(TRUE + FALSE + tuple(extra_false))}")


def env_number(name, default, kind=float, minimum=None):
    """A numeric switch; refuses what does not parse. Integers are plain
    ASCII digits (what C's atol reads the same way: the CPU kernels read
    VXPU_KERNEL_THREADS themselves); floats must be finite. Returns
    (value, source)."""
    raw, src = _raw(name)
    if raw is None or raw == "":
        return default, "default"
    text = raw.strip()
    try:
        if kind is int and not (text.isascii() and text.lstrip("+").isdigit()):
            raise ValueError(text)
        value = kind(text)
    except ValueError:
        raise ConfigError(f"{name}={raw!r}: expected {'an integer' if kind is int else 'a number'}") from None
    if kind is float and not math.isfinite(value):
        raise ConfigError(f"{name}={raw!r}: must be a finite number")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name}={raw!r}: must be at least {minimum}")
    return value, src


@overload
def env_text(name: str, default: str, env: Mapping[str, str] | None = None) -> tuple[str, str]: ...


@overload
def env_text(name: str, default: None, env: Mapping[str, str] | None = None) -> tuple[str | None, str]: ...


def env_text(
    name: str, default: str | None, env: Mapping[str, str] | None = None
) -> tuple[str | None, str]:
    raw, src = _raw(name, env=env)
    if raw is None or raw == "":
        return default, "default"
    return raw, src


@contextlib.contextmanager
def override_env(name: str, value: str) -> Iterator[None]:
    """Temporarily sets an environment variable and restores its prior state on exit."""
    prev = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


def set_env_if_unset(name: str, value: str) -> bool:
    """Sets environment variable name to value when unset or empty. Returns True if set."""
    if os.environ.get(name):
        return False
    os.environ[name] = value
    return True


def require_model_source() -> bool:
    """Whether tests and loaders must fail when the model source is absent,
    controlled by VXPU_REQUIRE_MODEL_SOURCE. Only CI sets this switch."""
    val, _ = env_flag("VXPU_REQUIRE_MODEL_SOURCE", False)
    return val


def parse_layer_range(text):
    """Parse START:END (END exclusive, or empty for the last layer) into (first, end)."""
    if not text:
        return None
    try:
        first, _, last = text.partition(":")
        rng = (int(first), int(last) if last else None)
        if rng[0] < 0 or (rng[1] is not None and rng[1] <= rng[0]):
            raise ValueError
        return rng
    except ValueError:
        raise ConfigError(f"VXPU_LAYER_RANGE={text!r}: START:END (END exclusive, or empty for the last layer)")


# ---------------------------------------------------------------------------
# hardware

def probe_hardware(device: str) -> dict[str, Any]:
    """What the engine runs on, without building or loading anything."""
    hw = {"device": str(device), "cpu": platform.processor() or platform.machine(),
          "cpu_threads": os.cpu_count(), "simd": _simd()}
    try:
        hw["ram_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    hw["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        if platform.system() == "Darwin":
            import subprocess
            try:
                hw["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                           text=True, timeout=2).stdout.strip() or hw["cpu"]
            except (OSError, subprocess.SubprocessError):
                pass
    if str(device).startswith("cuda"):
        import torch
        if torch.cuda.is_available():
            idx = torch.device(device).index or 0
            props = torch.cuda.get_device_properties(idx)
            hw.update(gpu=props.name, gpu_memory_bytes=props.total_memory,
                      gpu_capability=f"{props.major}.{props.minor}", gpu_count=torch.cuda.device_count())
    elif xla_runtime.is_xla_device_name(str(device)):
        hw["accelerator"] = "tpu"
    return hw


def _simd():
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "neon"
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((line for line in f if line.startswith("flags")), "")
        return "avx512" if " avx512f" in flags else ("avx2" if " avx2" in flags else "sse")
    except OSError:
        return "unknown"


# ---------------------------------------------------------------------------
# implementations

Numerics = Literal["bit-identical", "rounding"]
Applies = Callable[..., bool]
F = TypeVar("F", bound=Callable[..., Any])


@dataclasses.dataclass(frozen=True)
class Impl:
    """One physical implementation of a logical op."""
    op: str
    name: str
    fn: Any
    devices: tuple[str, ...]  # device types it runs on ("cpu", "cuda")
    numerics: Numerics        # "bit-identical" or "rounding", against the reference computation
    when: str                 # human description of when it applies
    applies: Applies | None = None  # applies(plan, **ctx) -> bool, beyond the device check
    site_applies: Callable[..., bool] | None = None  # site condition on shapes and tensors: site_applies(**ctx) -> bool
    reference: bool = False   # the reference computation: always applicable, on any device
    host: bool = False        # runs where its data lives on the host (the expert banks, the n-gram tables)
    lowerable: bool = False   # fn(..., tk=triton_ops.lowered) is traceable: the plan's lowering may inline it (lower.py)
    kind: int = plan_pb2.SITE_KIND_UNSPECIFIED
    condition: plan_pb2.KernelCondition | None = None

    def applies_at(self, **ctx: Any) -> bool:
        """Whether the body's condition on this site's shapes and tensors holds."""
        if self.reference:
            return True
        if self.site_applies is not None:
            return bool(self.site_applies(**ctx))
        return True


REGISTRY: dict[str, list[Impl]] = collections.defaultdict(list)  # op -> [Impl], in preference order

_CATALOG_CACHE: tuple[dict[tuple[str, str], tuple[int, plan_pb2.KernelBody]], dict[str, int], list[str]] | None = None


def _default_catalog_path() -> Path:
    """Returns the path to the canonical kernel catalog directory (packaged or in-tree)."""
    pkg_dir = Path(__file__).resolve().parent
    packaged = pkg_dir / "kernel_catalog"
    if packaged.is_dir():
        return packaged
    return pkg_dir.parent.parent / "pkg" / "kernelplan" / "catalog"


def read_catalog_dir(catalog_dir: Path) -> plan_pb2.KernelCatalog:
    """Reads and validates all per-op JSON catalog files from catalog_dir in sorted filename order."""
    files = sorted(p for p in catalog_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json")
    if not files:
        raise ValueError(f"no .json files found in kernel catalog directory {str(catalog_dir)!r}")
    cat = plan_pb2.KernelCatalog()
    seen: set[tuple[str, str]] = set()
    op_kinds: dict[str, int] = {}
    for file_path in files:
        part = plan_pb2.KernelCatalog()
        json_format.Parse(file_path.read_text(encoding="utf-8"), part)
        for body in part.bodies:
            if not body.op or not body.name:
                raise ValueError(f"kernel catalog body in {file_path.name!r} requires op and name")
            key = (body.op, body.name)
            if key in seen:
                raise ValueError(f"duplicate catalog body {key!r}")
            seen.add(key)
            if body.kind != plan_pb2.SITE_KIND_UNSPECIFIED:
                existing_kind = op_kinds.get(body.op)
                if existing_kind is not None and existing_kind != body.kind:
                    raise ValueError(f"conflicting SiteKind in kernel catalog for {body.op!r}")
                op_kinds[body.op] = body.kind
            cat.bodies.append(body)
    return cat


def _load_default_catalog() -> tuple[
    dict[tuple[str, str], tuple[int, plan_pb2.KernelBody]],
    dict[str, int],
    list[str],
]:
    """Loads and caches the canonical kernel catalog shared with Go."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        cat = read_catalog_dir(_default_catalog_path())
        bodies: dict[tuple[str, str], tuple[int, plan_pb2.KernelBody]] = {}
        op_kinds: dict[str, int] = {}
        op_order: list[str] = []
        for idx, body in enumerate(cat.bodies):
            bodies[(body.op, body.name)] = (idx, body)
            if body.op not in op_order:
                op_order.append(body.op)
            if body.kind != plan_pb2.SITE_KIND_UNSPECIFIED:
                op_kinds[body.op] = body.kind
        _CATALOG_CACHE = (bodies, op_kinds, op_order)
    return _CATALOG_CACHE


def _condition_predicate(cond: plan_pb2.KernelCondition) -> Callable[..., bool]:
    def predicate(*, rows: int | None = None, dtype: Any = None, hc_mult: int | None = None, **_: Any) -> bool:
        if cond.HasField("max_rows"):
            if rows is None or rows > cond.max_rows:
                return False
        if cond.HasField("exact_rows"):
            if rows is None or rows != cond.exact_rows:
                return False
        if cond.HasField("min_rows"):
            if rows is None or rows < cond.min_rows:
                return False
        if cond.HasField("dtype"):
            dname = getattr(dtype, "name", str(dtype).removeprefix("torch."))
            if dname != cond.dtype:
                return False
        if cond.HasField("require_sinkhorn_supported") and cond.require_sinkhorn_supported:
            if hc_mult is None:
                return False
            from . import triton_ops

            if not triton_ops.hc_split_sinkhorn_supported(hc_mult):
                return False
        return True

    return predicate


def implementation(
    op: str,
    name: str,
    devices: tuple[str, ...] | Sequence[str] | None = None,
    numerics: Numerics | None = None,
    when: str = "",
    applies: Applies | None = None,
    site_applies: Callable[..., bool] | None = None,
    reference: bool = False,
    host: bool | None = None,
    lowerable: bool | None = None,
    condition: plan_pb2.KernelCondition | dict[str, Any] | None = None,
    prefer: bool = False,
) -> Callable[[F], F]:
    """Binds fn as an implementation of op.

    When (op, name) is declared in the kernel catalog, devices, numerics,
    host, lowerable, kind, condition, and preference order are read directly
    from the catalog. Dynamic or test-only bodies absent from the catalog
    supply devices and numerics explicitly.
    """
    catalog_bodies, catalog_op_kinds, _ = _load_default_catalog()
    cat_entry = catalog_bodies.get((op, name))

    explicit_cond: plan_pb2.KernelCondition | None = None
    if isinstance(condition, dict):
        explicit_cond = plan_pb2.KernelCondition(**condition)
    elif isinstance(condition, plan_pb2.KernelCondition):
        explicit_cond = condition

    if cat_entry is not None:
        cat_idx, body = cat_entry
        resolved_devices = tuple(body.devices)
        resolved_numerics: Numerics = body.numerics  # type: ignore[assignment]
        resolved_host = bool(body.host)
        resolved_lowerable = bool(body.lowerable)
        kind = body.kind
        cond_msg = body.condition if body.HasField("condition") else None

        if devices is not None and tuple(devices) != resolved_devices:
            raise ValueError(f"{op}:{name}: devices {tuple(devices)!r} contradicts catalog {resolved_devices!r}")
        if numerics is not None and numerics != resolved_numerics:
            raise ValueError(f"{op}:{name}: numerics {numerics!r} contradicts catalog {resolved_numerics!r}")
        if host is not None and host != resolved_host:
            raise ValueError(f"{op}:{name}: host {host!r} contradicts catalog {resolved_host!r}")
        if lowerable is not None and lowerable != resolved_lowerable:
            raise ValueError(f"{op}:{name}: lowerable {lowerable!r} contradicts catalog {resolved_lowerable!r}")
        if explicit_cond is not None and explicit_cond != (cond_msg or plan_pb2.KernelCondition()):
            raise ValueError(f"{op}:{name}: condition contradicts kernel catalog")
    else:
        cat_idx = None
        if devices is None or numerics is None:
            raise ValueError(f"{op}:{name} is not in kernel catalog; devices and numerics are required")
        resolved_devices = tuple(devices)
        resolved_numerics = numerics
        resolved_host = bool(host) if host is not None else False
        resolved_lowerable = bool(lowerable) if lowerable is not None else False
        kind = catalog_op_kinds.get(op, plan_pb2.SITE_KIND_UNSPECIFIED)
        cond_msg = explicit_cond

    if cond_msg is not None and site_applies is None:
        site_applies = _condition_predicate(cond_msg)

    def register(fn: F) -> F:
        impl = Impl(
            op,
            name,
            fn,
            resolved_devices,
            resolved_numerics,
            when,
            applies,
            site_applies,
            reference,
            resolved_host,
            resolved_lowerable,
            kind,
            cond_msg,
        )
        entries = REGISTRY[op]
        if cat_idx is not None:
            insert_at = len(entries)
            for idx, existing in enumerate(entries):
                existing_entry = catalog_bodies.get((existing.op, existing.name))
                if existing_entry is None or existing_entry[0] > cat_idx:
                    insert_at = idx
                    break
            entries.insert(insert_at, impl)
        elif prefer and not reference:
            ref_idx = next((i for i, e in enumerate(entries) if e.reference), len(entries))
            entries.insert(ref_idx, impl)
        else:
            entries.append(impl)
        return fn

    return register


def reference_of(op: str) -> Impl | None:
    """The registered reference implementation of op, or None."""
    return next((i for i in REGISTRY[op] if i.reference), None)


def _available(impl, device_type):
    """Whether impl can run for an engine on device_type."""
    target = xla_runtime.normalize_device_type(str(device_type))
    return impl.reference or target in impl.devices or (impl.host and "cpu" in impl.devices)


@dataclasses.dataclass
class Choice:
    value: object
    source: str
    alternatives: tuple = ()
    doc: str = ""


# ---------------------------------------------------------------------------
# the kernel table: the planner's choices as data (hero run 8)
#
# The table is what the planner (pkg/kernelplan, Go) hands an engine: per
# call site (an op, the module that calls it, its input shapes) the
# implementation body to run, and the kernels' knobs (the numbers
# triton_ops sets by hand today). The planner writes tables; an engine
# given a table applies it exactly and measures nothing.

_KNOB_TYPES = {
    _descriptor.FieldDescriptor.TYPE_INT32: int,
    _descriptor.FieldDescriptor.TYPE_BOOL: bool,
}

KNOBS = {
    f.name: _KNOB_TYPES[f.type]
    for f in plan_pb2.Knobs.DESCRIPTOR.fields
}


def load_table(text: str) -> dict[str, Any]:
    """Loads and validates a kernel table from inline JSON or a file path.

    Returns the parsed table with an index for site, shapes, and op lookups.
    Refuses unknown ops, unregistered implementations, unknown knobs, and
    mistyped knob values."""
    source = text
    if not text.lstrip().startswith("{"):
        try:
            with open(os.path.expanduser(text)) as f:
                text = f.read()
        except OSError as e:
            raise ConfigError(f"VXPU_PLAN_TABLE={source!r}: cannot read it: {e}") from None
    try:
        raw = json.loads(text)
    except ValueError as e:
        raise ConfigError(f"VXPU_PLAN_TABLE: not JSON: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError("VXPU_PLAN_TABLE: expected a JSON object")
    if "knobs_by_rows" in raw and isinstance(raw["knobs_by_rows"], list):
        for i, entry in enumerate(raw["knobs_by_rows"]):
            if isinstance(entry, dict):
                if "rows_max" not in entry:
                    raise ConfigError(f"VXPU_PLAN_TABLE: knobs_by_rows[{i}] needs rows_max")
                rows_max = entry["rows_max"]
                if isinstance(rows_max, bool) or not isinstance(rows_max, int):
                    raise ConfigError(f"VXPU_PLAN_TABLE: knobs_by_rows[{i}].rows_max must be an integer, got {rows_max!r}")
                _check_knob_types(entry.get("knobs"))
    if "blocks" in raw:
        raise ConfigError("VXPU_PLAN_TABLE: blocks is not yet known (arrives with the GEMV template)")
    _check_knob_types(raw.get("knobs"))

    kt = plan_pb2.KernelTable()
    try:
        json_format.Parse(text, kt)
    except json_format.ParseError as e:
        raise ConfigError(f"VXPU_PLAN_TABLE: {e}") from e

    table = json_format.MessageToDict(kt, preserving_proto_field_name=True)

    index = {"site": {}, "shapes": {}, "op": {}}
    for i, entry in enumerate(table.get("sites") or []):
        if not isinstance(entry, dict) or "op" not in entry or "impl" not in entry:
            raise ConfigError(f"VXPU_PLAN_TABLE: sites[{i}] needs op and impl")
        op, impl = entry["op"], entry["impl"]
        if op not in REGISTRY:
            raise ConfigError(f"VXPU_PLAN_TABLE: sites[{i}]: unknown op {op!r}")
        if impl not in {im.name for im in REGISTRY[op]}:
            raise ConfigError(f"VXPU_PLAN_TABLE: sites[{i}]: {op} has no implementation {impl!r} "
                              f"(it has {', '.join(im.name for im in REGISTRY[op])})")
        if entry.get("site"):
            key, where = (op, entry["site"]), index["site"]
        elif entry.get("shapes"):
            key, where = (op, entry["shapes"]), index["shapes"]
        else:
            key, where = op, index["op"]
        if key in where and where[key]["impl"] != impl:
            raise ConfigError(f"VXPU_PLAN_TABLE: sites[{i}] names {impl} where an earlier entry named "
                              f"{where[key]['impl']} for the same {key}")
        where[key] = entry
    table["index"] = index
    return table


def _check_knob_types(knobs: Any) -> None:
    """Refuses a quoted integer for an int knob, which json_format.Parse
    would accept."""
    if isinstance(knobs, dict):
        for name, value in knobs.items():
            if KNOBS.get(name) is int and (isinstance(value, bool) or not isinstance(value, int)):
                raise ConfigError(f"VXPU_PLAN_TABLE: knob {name} must be an integer, got {value!r}")


def _table_from_program(program: plan_pb2.Program) -> dict[str, Any] | None:
    """Builds a kernel table from non-host Program site bodies for eager dispatch."""
    site_bodies = {s.id: s.body for s in program.sites if s.id and s.body}
    by_op: dict[str, set[str]] = {}
    for seg in program.segments:
        if seg.host:
            continue
        for cs in seg.call_sites:
            if not cs.op or cs.op not in REGISTRY:
                continue
            body = site_bodies.get(cs.node) or cs.body
            if body:
                by_op.setdefault(cs.op, set()).add(body)
    sites = [
        {"op": op, "impl": next(iter(bodies))}
        for op, bodies in sorted(by_op.items())
        if len(bodies) == 1
    ]
    if not sites:
        return None
    return load_table(json.dumps({"sites": sites}))


def table_entry(table, op, site=None, shapes=None):
    """Returns the table entry for a call.

    Matches first by site name, then by input shapes, and falls back to
    matching the op alone. Returns None when the table has no matching
    entry."""
    if not table:
        return None
    index = table["index"]
    if site is not None and (op, site) in index["site"]:
        return index["site"][(op, site)]
    if shapes is not None and (op, shapes) in index["shapes"]:
        return index["shapes"][(op, shapes)]
    return index["op"].get(op)


_KNOB_HOMES = {
    "SHARED_FFN_GEMM_MIN_ROWS": "ops",
}


def _knob_home(name: str, triton_ops: Any) -> Any:
    """Returns the module where a knob lives."""
    home = _KNOB_HOMES.get(name)
    if home == "ops":
        from . import ops
        return ops
    return triton_ops


def _override(name: str, kind: type) -> int | bool | None:
    if kind is bool:
        return env_flag(f"VXPU_{name}", None)[0]
    return env_number(f"VXPU_{name}", None, kind=int)[0]


_IMPORT_VALUES: dict[str, Any] = {}


def apply_knobs(knobs: dict[str, int | bool] | None) -> None:
    """Sets each knob on its home module: bools as '1'/'0' (the kernels' A/B
    switch form), FP4_KSPLIT, FP4_GU_KS and FP4_DN_KS as strings, the rest
    as ints. Restores a knob the table does not name to its import-time
    value. Leaves a knob alone when an environment variable or coordinator
    switch VXPU_<NAME> overrides it."""
    from . import triton_ops

    if not _IMPORT_VALUES:
        for name in KNOBS:
            home = _knob_home(name, triton_ops)
            _IMPORT_VALUES[name] = getattr(home, name, None)

    for name, kind in KNOBS.items():
        if _override(name, kind) is not None:
            continue
        home = _knob_home(name, triton_ops)
        if knobs is not None and name in knobs:
            value = knobs[name]
            if name in ("FP4_KSPLIT", "FP4_GU_KS", "FP4_DN_KS"):
                formatted: Any = str(value)
            elif kind is bool:
                formatted = "1" if value else "0"
            else:
                formatted = int(value)
            setattr(home, name, formatted)
        else:
            import_value = _IMPORT_VALUES.get(name)
            if import_value is None:
                if hasattr(home, name):
                    delattr(home, name)
            else:
                setattr(home, name, import_value)


def knobs_for_rows(table: dict[str, Any], rows: int) -> dict[str, int | bool]:
    """Returns the knobs for this row count from the table's knobs_by_rows.

    Finds the first entry whose rows_max covers rows (rows_max >= rows),
    in rows_max order, and returns its knobs dict. Returns an empty dict
    if no entry covers rows."""
    if not table:
        return {}
    entries = table.get("knobs_by_rows") or []
    for entry in sorted(entries, key=lambda e: e["rows_max"]):
        if entry["rows_max"] >= rows:
            return entry.get("knobs") or {}
    return {}


def effective_knobs() -> dict[str, int | bool | None]:
    """Returns every knob's value as typed, None where unset.

    An environment variable or coordinator switch VXPU_<NAME> overrides
    the value set on the module."""
    from . import triton_ops

    result: dict[str, int | bool | None] = {}
    for name, kind in KNOBS.items():
        override = _override(name, kind)
        if override is not None:
            result[name] = override
            continue
        home = _knob_home(name, triton_ops)
        raw = getattr(home, name, None)
        if raw is None:
            result[name] = None
        elif kind is bool:
            if isinstance(raw, bool):
                result[name] = raw
            elif isinstance(raw, (int, float)):
                result[name] = bool(raw)
            else:
                result[name] = raw == "1" or str(raw).strip() in TRUE
        else:
            result[name] = int(raw)
    return result


# ---------------------------------------------------------------------------
# the plan

# input shapes recorded per implementation; later shapes are counted
# together, so an engine serving many prompt lengths keeps a bounded record
MAX_SHAPES_RECORDED = 64


def _program_packages_dense_segments(program: plan_pb2.Program | None) -> bool:
    """Return True when program packages every dense (non-host) segment."""
    if program is None or not program.segments:
        return False
    dense = [s for s in program.segments if not s.host]
    if not dense:
        return False
    return all(
        s.run in (plan_pb2.SEGMENT_RUN_PACKAGE, plan_pb2.SEGMENT_RUN_CAPTURED)
        for s in dense
    )


class Plan:
    """The physical plan of one engine. See the module docstring."""

    def __init__(self, device, external_dir=None, triton_available=None, given=None,
                 program: plan_pb2.Program | None = None,
                 apply_process_knobs: bool = True,
                 aoti_cache_dir: str | None = None,
                 blob_dir: str | None = None):
        """given: the switches the coordinator set ({VXPU_NAME: value}),
        read ahead of the environment."""
        given = dict(given or {})
        refused = sorted(set(given) - COORDINATOR_SWITCHES)
        if refused:
            raise ConfigError(f"the coordinator may not set {', '.join(refused)} (it may set "
                              f"{', '.join(sorted(COORDINATOR_SWITCHES))})")
        empty = sorted(k for k, v in given.items() if not v.strip())
        if empty:
            raise ConfigError(f"the coordinator set {', '.join(empty)} to nothing: leave a switch out instead")
        for inline in ("VXPU_GPU_EXPERTS", "VXPU_PLAN_TABLE"):
            if inline in given:  # checked here, so a bad one fails the call, not the load
                try:
                    parsed = json.loads(given[inline])
                except (ValueError, RecursionError):  # nested past the interpreter's limit: refused too
                    parsed = None
                if not isinstance(parsed, dict):
                    raise ConfigError(f"the coordinator's {inline} must be a JSON object, not a path")
        token = _given.set(given)
        try:
            self._choose(device, external_dir, triton_available, program,
                         apply_process_knobs=apply_process_knobs,
                         aoti_cache_dir=aoti_cache_dir,
                         blob_dir=blob_dir)
        finally:
            _given.reset(token)

    def _choose(self, device, external_dir, triton_available,
                program: plan_pb2.Program | None = None,
                apply_process_knobs: bool = True,
                aoti_cache_dir: str | None = None,
                blob_dir: str | None = None):
        self.device = str(device)
        self.device_type = xla_runtime.normalize_device_type(self.device)
        self.hardware = probe_hardware(device)
        self.choices = {}
        self.notes = []
        self._selections = collections.Counter()
        self._shapes = collections.Counter()  # distinct input shapes recorded per (op, implementation)
        self._lock = threading.Lock()
        self.last_source = "registry"
        self.last_key = None
        cuda = self.device_type == "cuda"
        if triton_available is None:
            from . import triton_ops
            triton_available = triton_ops.available()
        self._set("triton", triton_available, "probe", (True, False),
                  "Triton importable with a GPU: the GPU kernels (activation quantization, fp8 GEMV, Sinkhorn, head)")

        # the CPU kernels (csrc/): built on first use; off means the aten paths
        on, src = env_flag("VXPU_KERNELS", True, extra_false=("aten",))
        self._set("kernels", on, src, (True, False), "the fused C++ CPU kernels (fp4 experts, fp8 linears)")
        on, src = env_flag("VXPU_FUSED_EXPERTS", True)
        self._set("fused_experts", on, src, (True, False),
                  "one C++ call per decode layer's experts, instead of three kernel calls with the module's SwiGLU between")
        threads, src = env_number("VXPU_KERNEL_THREADS", 0, int, minimum=0)
        self._set("kernel_threads", threads or "torch's thread count", src, (),
                  "threads for the CPU kernels (read by the extension; 0 means torch's count)")

        on, src = env_flag("VXPU_DIRECT_HOST_OPS", True)
        self._set("direct_host_ops", on, src, (True, False),
                  "eager host-op segments call the op's implementation directly, not through torch's dispatcher")
        on, src = env_flag("VXPU_EXPERT_MAILBOXES", False)
        self._set("expert_mailboxes", on, src, (True, False),
                  "decode's routed experts as mailboxes (mailboxes.py, #372): each (token, k) pair answered by its "
                  "expert's owner (the CPU, a GPU pool), the replies summed in k order whoever answered")
        nodes, src = env_text("VXPU_REMOTE_NODES", None)
        self._set("remote_nodes", nodes, src, (),
                  "host nodes node servers serve (name=tcp://host:port/index[,...]; nodeserver.py): their residents "
                  "are not loaded here, and their host ops send their inputs to the server's mailbox")
        rng, src = env_text("VXPU_LAYER_RANGE", None)
        if rng:
            rng = parse_layer_range(rng)
        self._set("layer_range", rng, src, (),
                  "run only layers START..END-1 of the step (START:END, END empty for the last layer): their slice of "
                  "decode and prefill, their experts and n-gram tables; other executors run the other ranges (#387)")
        ranges, src = env_text("VXPU_REMOTE_RANGES", None)
        self._set("remote_ranges", ranges, src, (),
                  "where other executors serve the ranges of layers after this engine's range, in order, as "
                  "START:END=tcp://host:port,... (an empty END means the last layer). This engine sends each step "
                  "on to them (rangeserver.py, #387)")
        on, src = env_flag("VXPU_DATAFLOW", False)
        self._set("dataflow", on, src, (True, False),
                  "build the step graph metadata (dataflow.Graph) for step-graph capture, step-graph description "
                  "output, and layer-range slicing; steps execute through SegmentRunner/run_segment or CUDA graph replay")
        if self["layer_range"] is not None and not on:  # a range is a slice of the dataflow graph
            raise ConfigError("VXPU_LAYER_RANGE requires VXPU_DATAFLOW=1")
        if self["remote_ranges"] and not on:
            raise ConfigError("VXPU_REMOTE_RANGES requires VXPU_DATAFLOW=1")
        file, src = env_text("VXPU_STEP_GRAPH_FILE", None)
        self._set("step_graph_file", file, src, (),
                  "path to write the StepGraphDescription binary protobuf document when building the dataflow graph")
        if self["step_graph_file"] and not on:
            raise ConfigError("VXPU_STEP_GRAPH_FILE requires VXPU_DATAFLOW=1")
        on, src = env_flag("VXPU_STEP_GRAPH", False)
        if on and not (cuda and self["dataflow"] and _program_packages_dense_segments(program) and self["kernels"]):
            on, src = False, "requires CUDA, dataflow, packaged dense segments and the CPU kernels (the step host)"
        self._set("step_graph", on, src, (True, False),
                  "capture the whole decode step in one CUDA graph: the AOTInductor segments, and the host ops as "
                  "mailboxes the GPU waits on, answered by a native thread (stepgraph.py, #372, #409)")
        file, src = env_text("VXPU_STEP_PLAN_FILE", None)
        self._set("step_plan_file", file, src, (),
                  "path to read the StepPlan binary protobuf document when capturing the step graph")
        if self["step_plan_file"] and not self["step_graph"]:
            raise ConfigError("VXPU_STEP_PLAN_FILE requires VXPU_STEP_GRAPH=1")
        out_file, out_src = env_text("VXPU_STEP_PLAN_OUT", None)
        self._set("step_plan_out_file", out_file, out_src, (),
                  "path to write the StepPlan binary protobuf document with measured node actuals")
        raw_phase, phase_src = env_text("VXPU_PHASE_TRACE", None)
        phase_on = raw_phase in ("1", "all", "true", "on", "yes") if raw_phase else False
        self._set("phase_trace", phase_on, phase_src if raw_phase else "default", (True, False),
                  "record in-graph device phase stamps at node start and end")
        # the kernel table: the planner's choice of body per call site and the kernels' knobs
        text, src = env_text("VXPU_PLAN_TABLE", None)
        if text:
            self.table = load_table(text)
        elif program is not None:
            self.table = _table_from_program(program)
            if self.table is not None:
                src = "plan_file"
        else:
            self.table = None
        if self.table is not None:
            wanted = self.table.get("gpu")
            if wanted and self.hardware.get("gpu") and wanted != self.hardware["gpu"]:
                raise ConfigError(f"VXPU_PLAN_TABLE: the table is for {wanted!r}, this engine runs on "
                                  f"{self.hardware['gpu']!r}")
            if apply_process_knobs:
                apply_knobs(self.table.get("knobs"))
        elif apply_process_knobs:
            apply_knobs(None)
        sites = len(self.table.get("sites") or []) if self.table else 0
        knobs = len(self.table.get("knobs") or {}) if self.table else 0
        self._set("plan_table", (f"{sites} entries, {knobs} knobs" if self.table else None),
                  src, (), "the kernel table (inline JSON or a file): which implementation body each call site runs "
                  "and the kernels' knobs; an engine given one applies it exactly and measures nothing "
                  "(plan.py: load_table; the planner writes it, pkg/kernelplan)")
        record_path, rsrc = env_text("VXPU_PLAN_RECORD", None)
        self._record_path = record_path
        self._set("plan_record", self._record_path, rsrc, (),
                  "the kernel record path: every call site the lowering saw, its bytes, and choices (KernelRecord proto)")
        self.sites: list[plan_pb2.SiteRecord] = []
        home = os.path.expanduser("~")
        base = os.path.join(home, ".cache") if home != "~" else tempfile.gettempdir()  # no HOME: not a relative "~"
        if aoti_cache_dir:
            cache, src = aoti_cache_dir, "argument"
        else:
            cache, src = env_text("VXPU_AOTI_CACHE_DIR", os.path.join(base, "vxpu", "aoti"))
        self._set("aoti_cache_dir", cache, src, (), "where AOTInductor segment packages are kept (the compiled plans)")
        pages, psrc = env_number("VXPU_KV_POOL_PAGES", 0, kind=int, minimum=0)
        self._set("kv_pool_pages", pages, psrc, (), "explicit physical KV page count for paged KV models (0 uses default)")

        # where the external tensors live
        if external_dir:  # an explicit argument wins over the environment, as it always has
            ext_dir, src = external_dir, "argument"
        else:
            ext_dir, src = env_text("VXPU_EXTERNAL_DIR", None)
        self._set("external_dir", ext_dir, src, (), "directory for memory-mapped external tensors")
        if blob_dir:
            resolved_blob_dir, src = blob_dir, "argument"
        else:
            resolved_blob_dir, src = env_text("VXPU_BLOB_DIR", None)
        self._set("blob_dir", resolved_blob_dir, src, (),
                  "this machine's local weight tier: checkpoint files by sha256, read instead of their sources (localblobs.py)")
        bucket, src = env_text("VXPU_BLOB_BUCKET", None)
        self._set("blob_bucket", bucket, src, (),
                  "the weight bucket (gs://BUCKET, modelstore's layout) that fills blob_dir with files it lacks")
        hot, src = env_text("VXPU_GPU_EXPERTS", None)
        if hot and not (cuda and self["triton"] and self["kernels"]):
            # the hot implementation needs all three: without one, holding
            # banks on the GPU would cost its memory and never run
            hot, src = None, "requires CUDA, Triton and the CPU kernels"
        self._set("gpu_experts", hot, src, (),
                  "a placement, inline JSON or a file (per GPU, {layer: [expert ids]}, from expert_stats --placement-gb): those experts "
                  "are held on the GPUs and computed there alongside the CPU's (experts_gpu.py)")
        moves, src = env_number("VXPU_GPU_EXPERTS_MOVES", 0, int, minimum=0)
        if moves and not hot:
            moves, src = 0, "needs gpu_experts"
        self._set("gpu_experts_moves", moves, src, (),
                  "experts moved between the host and the GPUs at once as the traffic's hot set drifts (0: the "
                  "placement stays as loaded; results then depend only on the placement, not on earlier traffic)")
        weight, src = env_number("VXPU_GPU_EXPERTS_REQUEST_WEIGHT", 0.25, float, minimum=0)
        if weight > 1:
            raise ValueError(f"VXPU_GPU_EXPERTS_REQUEST_WEIGHT={weight}: a share, at most 1")
        self._set("gpu_experts_request_weight", weight, src, (),
                  "with gpu_experts_moves: the current request's own selections' share of an expert's score, the "
                  "rest all the traffic's")

        # the GPU's bf16 copies of fp8 weights (prefill, and decode without Triton)
        on, src = env_flag("VXPU_BF16_WEIGHT_CACHE", True)
        self._set("bf16_weight_cache", on, src, (True, False),
                  "keep a bf16 copy of each dense fp8 weight on the GPU (faster prefill, twice the dense weights' memory)")
        gb, src = env_number("VXPU_BF16_CACHE_HEADROOM_GB", 4.0, float, minimum=0)
        self._set("bf16_cache_headroom_gb", gb, src, (), "device memory the bf16 copies must leave free")

    def _set(self, name, value, source, alternatives=(), doc=""):
        self.choices[name] = Choice(value, source, tuple(alternatives), doc)

    def __getitem__(self, name):
        return self.choices[name].value

    def note(self, text):
        """A runtime event worth reporting with the plan (once each)."""
        with self._lock:
            if text not in self.notes:
                self.notes.append(text)

    # ---- dispatch

    def candidates(self, op, device_type):
        return [impl for impl in REGISTRY[op] if _available(impl, device_type)]

    def table_choice(self, op, device_type, key=None, site=None, **ctx):
        """Returns the implementation that the kernel table names for this call.

        Returns None when the table does not match the call. If the named
        implementation cannot run on this device, graph lowering raises a
        ConfigError. Eager dispatch records a plan note and falls back to the
        registry choice, because eager execution encounters shapes that the
        planner did not measure."""
        entry = table_entry(self.table, op, site, key)
        if entry is None:
            return None
        target_device = xla_runtime.normalize_device_type(str(device_type))
        impl = next(i for i in REGISTRY[op] if i.name == entry["impl"])
        runs = impl.reference or (target_device in impl.devices and (impl.applies is None or impl.applies(self, **ctx)))
        if runs:
            return impl
        where = f"{op} at {site or key or 'every site'}"
        if ctx.get("lowering"):
            raise ConfigError(f"VXPU_PLAN_TABLE names {impl.name} for {where}, which cannot run here "
                              f"(device {target_device}, {impl.when})")
        self.note(f"the kernel table names {impl.name} for {where}; an eager call could not run it and took the "
                  f"registry's choice")
        return None

    def select(self, op, device_type, key=None, **ctx):
        """Returns the implementation to run for this call and records the choice.

        Selects the implementation named in the kernel table if present.
        Otherwise, selects the first registered candidate that runs on
        device_type and applies under this plan. Records the selection under
        the provided key."""
        target_device = xla_runtime.normalize_device_type(str(device_type))
        impl = self.table_choice(op, target_device, key, **ctx)
        if impl is not None:
            self.last_source = "table"
        else:
            self.last_source = "registry"
            for candidate in REGISTRY[op]:
                # the reference computation runs anywhere torch does
                if candidate.reference or (target_device in candidate.devices
                                           and (candidate.applies is None or candidate.applies(self, **ctx))):
                    impl = candidate
                    break
            else:
                raise RuntimeError(f"no implementation of {op} for {target_device} ({ctx})")
        self.last_key = key
        with self._lock:
            record = (op, impl.name, key)
            if record not in self._selections:
                if self._shapes[(op, impl.name)] >= MAX_SHAPES_RECORDED:
                    record = (op, impl.name, "(other shapes)")
                else:
                    self._shapes[(op, impl.name)] += 1
            self._selections[record] += 1
        return impl

    def record_site(
        self,
        op: str,
        node: str,
        bytes: plan_pb2.SiteBytes,
        site: str | None = None,
        shapes: str | None = None,
        layer: int | None = None,
        chosen: str = "",
        source: str = "",
        why: str | None = None,
        kernels: Sequence[str] | None = None,
    ) -> None:
        """Records physical execution choices and tensor bytes for a call site."""
        kwargs: dict[str, Any] = {
            "op": op,
            "node": node,
            "chosen": chosen,
            "source": source,
            "bytes": bytes,
        }
        if site is not None:
            kwargs["site"] = site
        if shapes is not None:
            kwargs["shapes"] = shapes
        if layer is not None:
            kwargs["layer"] = layer
        if why is not None:
            kwargs["why"] = why
        if kernels:
            kwargs["kernels"] = list(kernels)
        self.sites.append(plan_pb2.SiteRecord(**kwargs))

    def kernel_record(self) -> plan_pb2.KernelRecord:
        """Returns the KernelRecord protobuf message for this plan."""
        rec = plan_pb2.KernelRecord()
        eff = effective_knobs()
        for k, v in eff.items():
            if v is not None and hasattr(rec.knobs, k):
                setattr(rec.knobs, k, v)
        rec.device = self.device
        if self.hardware.get("gpu_capability"):
            rec.gpu_capability = str(self.hardware["gpu_capability"])
        rec.sites.extend(self.sites)
        return rec

    def write_record(self, path: str | os.PathLike[str] | None = None) -> None:
        """Writes the KernelRecord protobuf message as JSON to disk."""
        dest = path or self._record_path
        if not dest:
            return
        write_kernel_record(dest, self.kernel_record())

    # ---- explain

    def explain(self, ops=None):
        """The plan as JSON-able data. ops limits the op table to the ops an
        artifact calls (default: every registered op)."""
        names = sorted(ops) if ops is not None else sorted(REGISTRY)
        selections = collections.defaultdict(list)
        with self._lock:
            for (op, impl, key), n in sorted(self._selections.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
                selections[op].append({"impl": impl, "inputs": key, "dispatches": n})
        table = {}
        for op in names:
            table[op] = {
                "implementations": [
                    {"name": i.name, "devices": list(i.devices), "numerics": i.numerics, "when": i.when,
                     "on_this_device": _available(i, self.device_type), "lowerable": i.lowerable}
                    for i in REGISTRY[op]],
                "selected": selections.get(op, []),
            }
        return {
            "format": "vxpu-plan/1",
            "hardware": self.hardware,
            "choices": {k: {"value": c.value, "source": c.source, "alternatives": list(c.alternatives), "doc": c.doc}
                        for k, c in self.choices.items()},
            "ops": table,
            "notes": list(self.notes),
        }

    def summary(self, ops=None):
        """A compact, human-readable form of explain() for logs."""
        e = self.explain(ops)
        hw = e["hardware"]
        lines = [f"plan on {hw['device']}: {hw.get('gpu', hw['cpu'])}"
                 + (f", {hw['gpu_memory_bytes'] / 1e9:.0f} GB" if "gpu_memory_bytes" in hw else "")
                 + f", {hw.get('ram_bytes', 0) / 1e9:.0f} GB RAM, {hw['cpu_threads']} CPU threads, {hw['simd']}"]
        lines.append("  " + ", ".join(f"{k}={_brief(c['value'])}" + ("" if c["source"] in ("default", "probe") else f" ({c['source']})")
                                      for k, c in e["choices"].items()))
        for op, row in e["ops"].items():
            here = [i["name"] for i in row["implementations"] if i["on_this_device"]]
            got = sorted({s["impl"] for s in row["selected"]})
            lines.append(f"  {op}: {' > '.join(here) or '-'}" + (f"   selected: {', '.join(got)}" if got else ""))
        lines += [f"  note: {n}" for n in e["notes"]]
        return "\n".join(lines)


def _brief(value, limit=80):
    """A choice's value for a log line: an inline placement is long."""
    text = str(value)
    return text if len(text) <= limit else f"{text[:limit // 2]}... ({len(text)} chars)"


# choices whose values are paths on the executor's own disk: a record
# (which leaves the process, on the Generate stream) says only whether
# they are set
LOCAL_PATHS = ("external_dir", "aoti_cache_dir", "blob_dir", "blob_bucket", "gpu_experts", "plan_record")


def record(explained):
    """The compact form of an explain() a result keeps (vectors files,
    telemetry): each choice's value (for a local path, whether it is set),
    the implementations each op ran and their numerics classes, and the
    plan's notes (runtime events: the lowering's report, a bf16 cache that
    stopped), so a result says which plan produced it."""
    return {"choices": {k: (c["value"] is not None) if k in LOCAL_PATHS else c["value"]
                        for k, c in explained["choices"].items()},
            "selected": {op: sorted({s["impl"] for s in row["selected"]}) for op, row in explained["ops"].items()},
            "numerics": {op: sorted({i["numerics"] for i in row["implementations"]
                                     if i["name"] in {s["impl"] for s in row["selected"]}})
                         for op, row in explained["ops"].items()},
            "notes": list(explained["notes"])}


_default = {}


def default_plan(device_type):
    """The plan for op calls made outside any engine (direct calls in tests
    and tools): built from the environment once per device type."""
    key = xla_runtime.normalize_device_type(str(device_type))
    plan = _default.get(key)
    if plan is None:
        plan = _default[key] = Plan(key)
    return plan


def build_catalog() -> plan_pb2.KernelCatalog:
    """Builds a KernelCatalog reporting all registered kernel bodies for the build."""
    from . import kernels

    kernels.discover()
    _, _, catalog_op_order = _load_default_catalog()
    ordered_ops = [op for op in catalog_op_order if op in REGISTRY]
    ordered_ops.extend(op for op in REGISTRY if op not in catalog_op_order)
    cat = plan_pb2.KernelCatalog()
    for op in ordered_ops:
        for impl in REGISTRY[op]:
            b = plan_pb2.KernelBody(
                op=op,
                name=impl.name,
                devices=list(impl.devices),
                numerics=impl.numerics,
                lowerable=impl.lowerable,
                kind=impl.kind,
                host=impl.host,
            )
            if impl.condition is not None:
                b.condition.CopyFrom(impl.condition)
            cat.bodies.append(b)
    return cat


def write_catalog(
    path: str | os.PathLike[str],
    catalog: plan_pb2.KernelCatalog,
    as_json: bool = False,
) -> None:
    """Writes a KernelCatalog protobuf message to disk atomically.

    Writes binary protobuf by default, or formatted JSON when as_json is True.
    """
    str_path = os.fspath(path)
    if not as_json:
        str_path = check_binary_path(str_path)
    parent = os.path.dirname(str_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if as_json:
        data = json_format.MessageToJson(
            catalog, preserving_proto_field_name=True, indent=2
        ).encode("utf-8") + b"\n"
    else:
        data = catalog.SerializeToString()
    dir_name = parent or "."
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=dir_name, delete=False) as f:
            tmp_path = f.name
            f.write(data)
        os.replace(tmp_path, str_path)
    except BaseException:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def read_kernel_record(path: str | os.PathLike[str]) -> plan_pb2.KernelRecord:
    """Reads and parses a KernelRecord protobuf message from binary on disk."""
    str_path = check_binary_path(path)
    if not os.path.exists(str_path):
        raise FileNotFoundError(f"kernel record file not found: {str_path!r}")
    rec = plan_pb2.KernelRecord()
    with open(str_path, "rb") as f:
        data = f.read()
    try:
        rec.ParseFromString(data)
    except DecodeError as e:
        raise ValueError(f"invalid kernel record binary in {str_path!r}: {e}") from e
    return rec


def write_kernel_record(
    path: str | os.PathLike[str],
    record: plan_pb2.KernelRecord,
    as_json: bool = False,
) -> None:
    """Writes a KernelRecord protobuf message to disk atomically.

    Writes binary protobuf by default, or formatted JSON when as_json is True.
    """
    str_path = os.fspath(path)
    if not as_json:
        str_path = check_binary_path(str_path)
    parent = os.path.dirname(str_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if as_json:
        data = json_format.MessageToJson(
            record, preserving_proto_field_name=True, indent=2
        ).encode("utf-8") + b"\n"
    else:
        data = record.SerializeToString()
    dir_name = parent or "."
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=dir_name, delete=False) as f:
            tmp_path = f.name
            f.write(data)
        os.replace(tmp_path, str_path)
    except BaseException:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------
# EXPLAIN without loading weights

def artifact_ops(artifact_dir):
    """The vxpu ops an artifact's graphs call."""
    import torch
    from . import ops as _ops  # noqa: F401  (registers the ops the graphs reference)
    found = set()
    for name in ("prefill.pt2", "decode.pt2"):
        path = os.path.join(artifact_dir, name)
        if not os.path.exists(path):
            continue
        ep = torch.export.load(path)
        for node in ep.graph.nodes:
            target = str(node.target)
            if node.op == "call_function" and target.startswith("vxpu."):
                found.add("vxpu::" + target.split(".")[1])
    return found


def main(argv=None):
    p = argparse.ArgumentParser(description="Explain the physical plan for an artifact, without loading weights.")
    p.add_argument("--artifact", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", action="store_true", help="print the full explain() JSON")
    args = p.parse_args(argv)
    # run as `python -m vxpu.plan` this file is __main__, a second copy of
    # the module: the ops register into vxpu.plan's registry, so use that one
    from . import ops as _ops  # noqa: F401  (registers the implementations)
    from . import plan as registered
    plan = registered.Plan(args.device)
    used = registered.artifact_ops(args.artifact)
    print(json.dumps(plan.explain(used), indent=1) if args.json else plan.summary(used))


if __name__ == "__main__":
    main()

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

# pyright: strict

"""Worker-side PreTrainedModel.from_pretrained hydration via hub + safetensors hooks."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import functools
import gc
import inspect
import json
import logging
import os
import shutil
import struct
import tempfile
import threading
from typing import Any, Protocol, TypeGuard, cast

import grpc
import torch

from . import plan, rehydrate, torchtpu_runtime

_LOG = logging.getLogger(__name__)
_FALLBACK_CODES: frozenset[grpc.StatusCode] = frozenset({
    grpc.StatusCode.FAILED_PRECONDITION, grpc.StatusCode.UNIMPLEMENTED,
    grpc.StatusCode.NOT_FOUND, grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.UNAVAILABLE,
})
_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {dtype: tag for tag, dtype in rehydrate.DTYPES.items()}
_state_lock = threading.Lock()
_hydration_contexts: dict[int, list[_HydrationContext]] = {}


@dataclass
class _StubEntry:
    tensors: dict[str, torch.Tensor]
    on_consume: Callable[[str], None] | None = None


_stub_registry: dict[str, _StubEntry] = {}
HookSpec = tuple[object, str, Callable[[Any], Any]]
HookPatch = tuple[object, str, Any, Any, bool]
_hook_lock = threading.Lock()
_hook_sessions: dict[int, list[PretrainedSession]] = {}
_hook_patches: list[HookPatch] = []


class PretrainedSession(Protocol):
    """Minimal session interface required for worker-side from_pretrained hydration."""

    device: torch.device

    @property
    def closed(self) -> bool: ...
    def load_model_weights(self, artifact: str) -> Mapping[str, torch.Tensor]: ...
    def flush_frees(self) -> object: ...


class _RemoteSlice:
    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        on_consume: Callable[[], None] | None = None,
    ) -> None:
        self._tensor: torch.Tensor | None = tensor
        self._shape: list[int] = list(tensor.shape)
        self._dtype_str: str = _SAFETENSORS_DTYPE.get(tensor.dtype, "F32")
        self._device: torch.device = tensor.device
        self._on_consume = on_consume

    @property
    def device(self) -> torch.device:
        return self._device

    def get_shape(self) -> list[int]:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype_str

    def __getitem__(self, key: Any) -> torch.Tensor:
        tensor = self._tensor
        if tensor is None:
            raise RuntimeError("remote tensor slice has already been consumed")
        if key is Ellipsis or (isinstance(key, slice) and key == slice(None)):
            self._tensor = None
            on_consume = self._on_consume
            self._on_consume = None
            if on_consume is not None:
                on_consume()
            return tensor
        return tensor[key]


class _RemoteSafeOpen:
    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        on_consume: Callable[[str], None] | None = None,
    ) -> None:
        self._tensors = tensors
        self._on_consume = on_consume

    def __enter__(self) -> _RemoteSafeOpen:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def metadata(self) -> dict[str, str]:
        return {"format": "pt"}

    def _consume_key(self, key: str) -> None:
        self._tensors.pop(key, None)
        if self._on_consume is not None:
            self._on_consume(key)

    def get_tensor(self, key: str) -> torch.Tensor:
        tensor = self._tensors.pop(key)
        if self._on_consume is not None:
            self._on_consume(key)
        return tensor

    def get_slice(self, key: str) -> _RemoteSlice:
        return _RemoteSlice(
            self._tensors[key],
            on_consume=functools.partial(self._consume_key, key),
        )


def _norm_revision(revision: object) -> str:
    return str(revision) if isinstance(revision, str) and revision else "main"


class _HydrationContext:
    """Per-from_pretrained-call cache for worker weights and temporary stub files."""

    def __init__(self, session: PretrainedSession, repo_id: str, revision: str) -> None:
        self.session, self.repo_id, self.revision = session, repo_id, revision
        self.enabled, self.remainder_attached = True, False
        self.loaded: dict[str, torch.Tensor] | None = None
        self.shard_keys: dict[str, list[str]] = {}
        self.assigned_keys: set[str] = set()
        self.stub_paths: dict[str, str] = {}
        self.tmp_dir: str | None = None

    def matches(self, bound: Mapping[str, object], repo_param: str) -> bool:
        repo_id = bound.get(repo_param)
        return (
            self.enabled and not self.session.closed
            and isinstance(repo_id, str) and repo_id.strip() == self.repo_id
            and _norm_revision(bound.get("revision")) == self.revision
            and not bound.get("subfolder") and bound.get("repo_type") in (None, "model")
            and not bound.get("local_files_only") and not bound.get("force_download")
        )

    def record_index_file(self, index_path: str) -> None:
        try:
            with open(index_path, encoding="utf-8") as f:
                data: object = json.load(f)
        except (OSError, ValueError):
            return
        weight_map: object = cast(dict[str, object], data).get("weight_map") if isinstance(data, dict) else None
        if isinstance(weight_map, dict):
            by_shard: dict[str, list[str]] = {}
            for key, shard in cast(dict[object, object], weight_map).items():
                if isinstance(key, str) and isinstance(shard, str):
                    by_shard.setdefault(shard, []).append(key)
            self.shard_keys = by_shard

    def _ensure_loaded(self) -> dict[str, torch.Tensor] | None:
        if not self.enabled or self.loaded is not None:
            return self.loaded if self.enabled else None
        artifact = f"{self.repo_id}:{self.revision}"
        try:
            loaded = dict(self.session.load_model_weights(artifact))
        except grpc.RpcError as exc:
            if exc.code() in _FALLBACK_CODES:
                _LOG.warning("Falling back to stock hf_hub_download for %s: LoadModelWeights %s (%s)", artifact, exc.code().name, exc.details())
                self.enabled = False
                return None
            raise
        except ValueError as exc:
            _LOG.warning("Falling back to stock hf_hub_download for %s: %s", artifact, exc)
            self.enabled = False
            return None
        if not loaded:
            _LOG.warning("Falling back to stock hf_hub_download for %s: LoadModelWeights returned no weights", artifact)
            self.enabled = False
            return None
        self.loaded = loaded
        return loaded

    def stubs_for_files(self, filenames: Sequence[str]) -> list[str] | None:
        loaded = self._ensure_loaded()
        if loaded is None:
            return None
        if self.tmp_dir is None:
            self.tmp_dir = os.path.realpath(tempfile.mkdtemp(prefix="vxpu-pretrained-"))
        pending = [name for name in filenames if name not in self.stub_paths]
        if pending:
            indexed = {k for ks in self.shard_keys.values() for k in ks}
            new_maps: list[tuple[str, dict[str, torch.Tensor]]] = []
            for idx, name in enumerate(pending):
                if self.shard_keys:
                    shard_map = {k: loaded[k] for k in self.shard_keys.get(name, ()) if k in loaded and k not in self.assigned_keys}
                else:
                    shard_map = dict(loaded) if idx == 0 and not self.assigned_keys else {}
                self.assigned_keys.update(shard_map)
                new_maps.append((name, shard_map))
            if self.shard_keys and not self.remainder_attached:
                unindexed = {k: v for k, v in loaded.items() if k not in indexed and k not in self.assigned_keys}
                if unindexed:
                    new_maps[-1][1].update(unindexed)
                    self.assigned_keys.update(unindexed)
                self.remainder_attached = True
            for name, shard_map in new_maps:
                stub_path = os.path.join(self.tmp_dir, f"{len(self.stub_paths):04d}-{os.path.basename(name) or 'shard.safetensors'}")
                header: dict[str, object] = {"__metadata__": {"format": "pt"}}
                for key, tensor in shard_map.items():
                    header[key] = {"dtype": _SAFETENSORS_DTYPE.get(tensor.dtype, "F32"), "shape": list(tensor.shape), "data_offsets": [0, 0]}
                raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
                with open(stub_path, "wb") as f:
                    f.write(struct.pack("<Q", len(raw)) + raw)
                with _state_lock:
                    _stub_registry[stub_path] = _StubEntry(
                        tensors=shard_map,
                        on_consume=self._consume_key,
                    )
                self.stub_paths[name] = stub_path
        return [self.stub_paths[name] for name in filenames]

    def _consume_key(self, key: str) -> None:
        loaded = self.loaded
        if loaded is not None:
            loaded.pop(key, None)

    def close(self, had_error: bool) -> None:
        had_loaded = self.loaded is not None
        with _state_lock:
            for stub_path in self.stub_paths.values():
                _stub_registry.pop(stub_path, None)
        self.stub_paths.clear()
        if self.tmp_dir is not None:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            self.tmp_dir = None
        if self.loaded is not None:
            self.loaded.clear()
            self.loaded = None
        if had_loaded and not self.session.closed:
            if had_error:
                gc.collect()
                with contextlib.suppress(Exception):
                    self.session.flush_frees()
            else:
                self.session.flush_frees()


def _current_context() -> _HydrationContext | None:
    with _state_lock:
        stack = _hydration_contexts.get(threading.get_ident())
        return stack[-1] if stack else None


def _targets_remote_device(session: PretrainedSession, device_map: object) -> bool:
    if isinstance(device_map, Mapping):
        dm = cast(Mapping[object, object], device_map)
        if len(dm) != 1 or "" not in dm:
            return False
        device_map = dm[""]
    if device_map == "auto":
        # vxpu does not implement PrivateUse1 memory queries, so accelerate resolves
        # "auto" to CPU or local CUDA rather than vxpu:0.
        return session.device.type != "vxpu"
    if isinstance(device_map, bool):
        return False
    if isinstance(device_map, int):
        return session.device.type == "cuda" and device_map == 0
    if isinstance(device_map, str):
        try:
            if session.device.type == "xla" and torchtpu_runtime.is_tpu_device_name(device_map):
                return torchtpu_runtime.parse_tpu_device_index(device_map) in (None, 0)
            dev = torch.device(device_map)
        except (TypeError, ValueError, RuntimeError):
            return False
    elif isinstance(device_map, torch.device):
        dev = device_map
    else:
        return False
    return dev.type == session.device.type and dev.index in (None, 0)


def _is_remote_repo_id(value: object) -> TypeGuard[str]:
    if not isinstance(value, str):
        return False
    s = value.strip()
    return bool(s) and ":" not in s and not any(ch.isspace() for ch in s) and not s.startswith(("/", "./", "../", "~")) and not os.path.exists(s)


def _should_intercept_pretrained(session: PretrainedSession, path: object, kwargs: Mapping[str, object]) -> tuple[str, str] | None:
    if (
        not _is_remote_repo_id(path) or not _targets_remote_device(session, kwargs.get("device_map"))
        or kwargs.get("state_dict") is not None or kwargs.get("use_safetensors") is False
        or bool(kwargs.get("local_files_only")) or bool(kwargs.get("force_download"))
        or kwargs.get("variant") is not None or bool(kwargs.get("subfolder"))
        or kwargs.get("gguf_file") is not None or bool(kwargs.get("from_tf"))
        or bool(kwargs.get("from_flax")) or kwargs.get("disable_mmap") is True
    ):
        return None
    revision = kwargs.get("revision")
    return None if revision is not None and not isinstance(revision, str) else (path.strip(), _norm_revision(revision))


@contextlib.contextmanager
def _hydration_scope(session: PretrainedSession, repo_id: str, revision: str) -> Generator[None, None, None]:
    ctx, thread_id, had_error = _HydrationContext(session, repo_id, revision), threading.get_ident(), False
    with _state_lock:
        _hydration_contexts.setdefault(thread_id, []).append(ctx)
    try:
        yield
    except BaseException:
        had_error = True
        raise
    finally:
        with _state_lock:
            if (stack := _hydration_contexts.get(thread_id)) is not None:
                with contextlib.suppress(ValueError):
                    stack.remove(ctx)
                if not stack:
                    del _hydration_contexts[thread_id]
        ctx.close(had_error=had_error)


def _make_from_pretrained_wrapper(
    orig_func: Callable[..., Any],
    active_sessions_fn: Callable[[], Sequence[PretrainedSession]],
) -> Any:
    @functools.wraps(orig_func)
    def _wrapped(cls: type[Any], path: object, *model_args: object, **kwargs: object) -> Any:
        if plan.env_flag("VXPU_REMOTE_PRETRAINED", True)[0]:
            for session in active_sessions_fn():
                target = _should_intercept_pretrained(session, path, kwargs)
                if target is not None:
                    with _hydration_scope(session, target[0], target[1]):
                        return orig_func(cls, path, *model_args, **kwargs)
        return orig_func(cls, path, *model_args, **kwargs)

    return classmethod(_wrapped)


def _make_hub_wrapper(orig: Callable[..., Any], *, repo_param: str, files_param: str, multi: bool) -> Callable[..., Any]:
    sig = inspect.signature(orig)
    var_kw = next((p.name for p in sig.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD), None)

    @functools.wraps(orig)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        ctx = _current_context()
        if ctx is not None:
            try:
                bound: dict[str, object] | None = dict(sig.bind_partial(*args, **kwargs).arguments)
            except TypeError:
                bound = None
            if bound is not None:
                if var_kw is not None and isinstance(extra := bound.pop(var_kw, None), Mapping):
                    bound.update(cast(Mapping[str, object], extra))
                raw_files: object = bound.get(files_param)
                filenames: list[str] | None = None
                if multi and isinstance(raw_files, Sequence) and not isinstance(raw_files, (str, bytes)):
                    seq = cast(Sequence[object], raw_files)
                    if seq and all(isinstance(f, str) and f.endswith(".safetensors") for f in seq):
                        filenames = cast(list[str], list(seq))
                elif not multi and isinstance(raw_files, str) and raw_files.endswith(".safetensors"):
                    filenames = [raw_files]
                if filenames is not None and ctx.matches(bound, repo_param):
                    if (stubs := ctx.stubs_for_files(filenames)) is not None:
                        return stubs if multi else stubs[0]
        result: Any = orig(*args, **kwargs)
        if ctx is not None:
            for entry in (cast(list[object], result) if isinstance(result, list) else [result]):
                if isinstance(entry, str) and entry.endswith(".safetensors.index.json") and os.path.isfile(entry):
                    ctx.record_index_file(entry)
        return cast(Any, result)

    return _wrapped


def _make_stub_reader(orig: Callable[..., Any], *, as_dict: bool) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(filename: object, *args: Any, **kwargs: Any) -> Any:
        key: object = os.fspath(cast(os.PathLike[Any], filename)) if isinstance(filename, os.PathLike) else filename
        entry: _StubEntry | None = None
        if isinstance(key, str):
            with _state_lock:
                if _stub_registry:
                    entry = _stub_registry.get(key)
                    if entry is None:
                        entry = _stub_registry.get(os.path.realpath(key))
        if entry is not None:
            if as_dict:
                result = dict(entry.tensors)
                entry.tensors.clear()
                if entry.on_consume is not None:
                    for tensor_key in result:
                        entry.on_consume(tensor_key)
                return result
            return _RemoteSafeOpen(entry.tensors, on_consume=entry.on_consume)
        return orig(filename, *args, **kwargs)

    return _wrapped


def collect_hook_specs(
    active_sessions_fn: Callable[[], Sequence[PretrainedSession]],
) -> list[HookSpec] | None:
    """Imports hook target modules outside any lock and returns (owner, attr, wrap) specs."""
    try:
        from transformers import modeling_utils
        from transformers.utils import hub as tf_hub
    except ImportError:
        return None
    wrap_dl: Callable[[Any], Any] = functools.partial(_make_hub_wrapper, repo_param="repo_id", files_param="filename", multi=False)
    wrap_cf: Callable[[Any], Any] = functools.partial(_make_hub_wrapper, repo_param="path_or_repo_id", files_param="filenames", multi=True)
    wrap_open: Callable[[Any], Any] = functools.partial(_make_stub_reader, as_dict=False)
    wrap_load: Callable[[Any], Any] = functools.partial(_make_stub_reader, as_dict=True)
    specs: list[HookSpec] = [
        (modeling_utils.PreTrainedModel, "from_pretrained", lambda d: _make_from_pretrained_wrapper(d.__func__, active_sessions_fn)),
        (tf_hub, "cached_files", wrap_cf),
        (tf_hub, "hf_hub_download", wrap_dl),
        (modeling_utils, "safe_open", wrap_open),
    ]
    with contextlib.suppress(ImportError):
        import huggingface_hub as hf_hub_mod
        import huggingface_hub.file_download as hf_file_dl

        specs.extend(((hf_hub_mod, "hf_hub_download", wrap_dl), (hf_file_dl, "hf_hub_download", wrap_dl)))
    with contextlib.suppress(ImportError):
        import safetensors as st_pkg
        import safetensors.torch as st_torch_pkg

        specs.extend(((st_pkg, "safe_open", wrap_open), (st_torch_pkg, "load_file", wrap_load)))
    return specs


def install_hooks(specs: Sequence[HookSpec]) -> list[HookPatch]:
    """Installs hooks described by specs and returns restore records."""
    patches: list[HookPatch] = []
    for owner, attr, wrap in specs:
        raw_dict: object = getattr(owner, "__dict__", None)
        if not isinstance(raw_dict, Mapping):
            continue
        owner_dict = cast(Mapping[str, Any], raw_dict)
        in_dict = attr in owner_dict
        orig: Any = owner_dict[attr] if in_dict else getattr(owner, attr, None)
        if orig is not None:
            installed: Any = wrap(orig)
            setattr(owner, attr, installed)
            patches.append((owner, attr, orig, installed, in_dict))
    return patches


def restore_hooks(patches: Sequence[HookPatch]) -> None:
    """Restores hooks that are still installed on their target objects."""
    for owner, attr, orig, installed, in_dict in reversed(patches):
        raw_dict: object = getattr(owner, "__dict__", None)
        if isinstance(raw_dict, Mapping) and cast(Mapping[str, Any], raw_dict).get(attr) is installed:
            if in_dict:
                setattr(owner, attr, orig)
            else:
                delattr(owner, attr)


def _active_sessions_for_thread() -> list[PretrainedSession]:
    with _hook_lock:
        sessions = _hook_sessions.get(threading.get_ident())
        if not sessions:
            return []
        return [s for s in reversed(sessions) if not s.closed]


@contextlib.contextmanager
def session_hooks(session: PretrainedSession) -> Generator[None, None, None]:
    """Installs from_pretrained hydration hooks while session is active on this thread."""
    if not plan.env_flag("VXPU_REMOTE_PRETRAINED", True)[0]:
        yield
        return
    specs = collect_hook_specs(_active_sessions_for_thread)
    if specs is None:
        yield
        return
    thread_id = threading.get_ident()
    with _hook_lock:
        if not _hook_sessions:
            _hook_patches.extend(install_hooks(specs))
        _hook_sessions.setdefault(thread_id, []).append(session)
    try:
        yield
    finally:
        with _hook_lock:
            sessions = _hook_sessions.get(thread_id)
            if sessions is not None:
                with contextlib.suppress(ValueError):
                    sessions.remove(session)
                if not sessions:
                    del _hook_sessions[thread_id]
            if not _hook_sessions and _hook_patches:
                restore_hooks(_hook_patches)
                _hook_patches.clear()

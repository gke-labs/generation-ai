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

"""Shared Hugging Face safetensors and tensor-mapping weight loader utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
import os
from typing import Protocol, cast

from safetensors import safe_open
import torch
import torch.nn as nn

__all__ = [
    "DEFAULT_SCALE_ATTRS",
    "FileTensorSource",
    "HF_DTYPES",
    "MappingTensorSource",
    "TensorSource",
    "cast_weight",
    "load_direct_tensors",
    "open_tensor_source",
    "set_module_tensor",
    "verify_no_meta_tensors",
]

HF_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

DEFAULT_SCALE_ATTRS: frozenset[str] = frozenset({
    "weight_scale_inv",
    "weight_scale",
})


class _SafeSlice(Protocol):
    def get_shape(self) -> list[int]: ...


class _SafeOpenHandle(Protocol):
    def __enter__(self) -> _SafeOpenHandle: ...
    def __exit__(self, *args: object) -> None: ...
    def keys(self) -> Iterable[str]: ...
    def get_slice(self, key: str) -> _SafeSlice: ...
    def get_tensor(self, key: str) -> torch.Tensor: ...


class TensorSource(Protocol):
    """Streaming reader over checkpoint tensors keyed by normalized parameter name."""

    def keys(self) -> list[str]: ...
    def shape(self, key: str) -> tuple[int, ...]: ...
    def pop_tensor(self, key: str) -> torch.Tensor: ...
    def close(self) -> None: ...


class MappingTensorSource:
    """In-memory tensor reader releasing normalized references as keys are consumed."""

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        normalize_key: Callable[[str], str | None] | None = None,
    ) -> None:
        self._tensors: dict[str, torch.Tensor] = {}
        for raw_key, tensor in tensors.items():
            norm = normalize_key(raw_key) if normalize_key is not None else raw_key
            if norm is not None:
                self._tensors[norm] = tensor

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self._tensors[key].shape)

    def pop_tensor(self, key: str) -> torch.Tensor:
        return self._tensors.pop(key)

    def close(self) -> None:
        self._tensors.clear()


class FileTensorSource:
    """Streaming safetensors shard reader managing file handles via ExitStack."""

    def __init__(
        self,
        path: str,
        normalize_key: Callable[[str], str | None] | None = None,
    ) -> None:
        self._stack = ExitStack()
        self._file_map: dict[str, tuple[_SafeOpenHandle, str]] = {}
        files = (
            [os.path.join(path, fn) for fn in sorted(os.listdir(path)) if fn.endswith(".safetensors")]
            if os.path.isdir(path)
            else [path]
        )
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {path!r}")
        try:
            for fp in files:
                handle = self._stack.enter_context(cast(_SafeOpenHandle, safe_open(fp, framework="pt", device="cpu")))
                for raw_key in handle.keys():
                    norm = normalize_key(raw_key) if normalize_key is not None else raw_key
                    if norm is not None:
                        self._file_map[norm] = (handle, raw_key)
        except Exception:
            self.close()
            raise

    def keys(self) -> list[str]:
        return list(self._file_map.keys())

    def shape(self, key: str) -> tuple[int, ...]:
        handle, raw_key = self._file_map[key]
        return tuple(int(d) for d in handle.get_slice(raw_key).get_shape())

    def pop_tensor(self, key: str) -> torch.Tensor:
        handle, raw_key = self._file_map.pop(key)
        return handle.get_tensor(raw_key)

    def close(self) -> None:
        self._file_map.clear()
        self._stack.close()


def open_tensor_source(
    path_or_tensors: str | os.PathLike[str] | Mapping[str, torch.Tensor],
    normalize_key: Callable[[str], str | None] | None = None,
) -> TensorSource:
    """Opens a streaming TensorSource from a safetensors path or an in-memory mapping."""
    if isinstance(path_or_tensors, Mapping):
        return MappingTensorSource(path_or_tensors, normalize_key=normalize_key)
    return FileTensorSource(os.fspath(path_or_tensors), normalize_key=normalize_key)


def cast_weight(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None) -> torch.Tensor:
    """Moves tensor to device, casting non-FP8 floating-point weights to dtype when given."""
    if dtype is not None and tensor.is_floating_point() and tensor.element_size() > 1:
        return tensor.to(device=device, dtype=dtype)
    return tensor.to(device=device)


def set_module_tensor(
    model: nn.Module,
    key: str,
    tensor: torch.Tensor,
    *,
    optional_scale_attrs: frozenset[str] = DEFAULT_SCALE_ATTRS,
) -> None:
    """Assigns tensor onto model at dotted path key after validating target and shape."""
    parent_path, _, attr = key.rpartition(".")
    try:
        module = model.get_submodule(parent_path) if parent_path else model
    except AttributeError as exc:
        raise ValueError(f"Unexpected checkpoint key {key!r}: {exc}") from exc

    buffers = dict(module.named_buffers(recurse=False))
    if attr in buffers:
        expected_shape = tuple(buffers[attr].shape)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"Shape mismatch for buffer {key!r}: expected {expected_shape}, got {tuple(tensor.shape)}")
        module.register_buffer(attr, tensor)
        return

    params = dict(module.named_parameters(recurse=False))
    if attr in params:
        expected_shape = tuple(params[attr].shape)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Shape mismatch for parameter {key!r}: expected {expected_shape}, got {tuple(tensor.shape)}"
            )
        requires_grad = tensor.is_floating_point() and tensor.element_size() > 1
        setattr(module, attr, nn.Parameter(tensor, requires_grad=requires_grad))
        return

    if attr in optional_scale_attrs and attr in module.__dict__:
        setattr(module, attr, nn.Parameter(tensor, requires_grad=False))
        return

    raise ValueError(f"Unexpected checkpoint key {key!r}: {type(module).__name__} has no parameter or buffer {attr!r}")


def load_direct_tensors(
    model: nn.Module,
    source: TensorSource,
    keys: Iterable[str],
    device: torch.device,
    dtype: torch.dtype | None = None,
    *,
    optional_scale_attrs: frozenset[str] = DEFAULT_SCALE_ATTRS,
) -> set[str]:
    """Streams keys from source onto model and returns the set of loaded key names."""
    loaded: set[str] = set()
    for key in keys:
        target_dtype = None if key.endswith(("_scale_inv", "weight_scale")) else dtype
        raw = source.pop_tensor(key)
        set_module_tensor(
            model,
            key,
            cast_weight(raw, device, target_dtype),
            optional_scale_attrs=optional_scale_attrs,
        )
        del raw
        loaded.add(key)
    return loaded


def verify_no_meta_tensors(model: nn.Module) -> None:
    """Raises ValueError if any parameter or buffer on model remains on the meta device."""
    meta_names = [
        name
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
        if tensor.device.type == "meta"
    ]
    if meta_names:
        preview = ", ".join(meta_names[:5])
        extra = f" (+{len(meta_names) - 5} more)" if len(meta_names) > 5 else ""
        raise ValueError(f"Checkpoint is missing required weights: {preview}{extra}")

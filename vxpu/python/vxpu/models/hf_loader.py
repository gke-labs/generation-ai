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
from dataclasses import asdict, dataclass, is_dataclass
import importlib
import json
import os
import tempfile
from typing import Any, Literal, Protocol, cast

from safetensors import safe_open
import torch
import torch.nn as nn

__all__ = [
    "DEFAULT_SCALE_ATTRS",
    "EXPERT_SCALE_ATTRS",
    "FileTensorSource",
    "HF_DTYPES",
    "LoadedModel",
    "MappingTensorSource",
    "PretrainedSession",
    "SavedModel",
    "TensorSource",
    "TokenizerSaver",
    "cast_weight",
    "load_direct_tensors",
    "load_expert_groups",
    "load_pretrained",
    "open_tensor_source",
    "save_pretrained",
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

EXPERT_SCALE_ATTRS: frozenset[str] = DEFAULT_SCALE_ATTRS | frozenset({
    "gate_up_proj_scale_inv",
    "down_proj_scale_inv",
})

_MODELSTORE_FALLBACK_CODES: frozenset[str] = frozenset({
    "FAILED_PRECONDITION", "UNIMPLEMENTED", "NOT_FOUND", "INVALID_ARGUMENT", "UNAVAILABLE",
})
_DEEPSEEK_V2_SPEC = ("deepseek_v2", "DeepSeekV2Config", "load_deepseek_v2_from_hf")
_DEEPSEEK_V41_SPEC = ("deepseek_v41", "DeepSeekV41Config", "load_deepseek_v41_from_hf")
_GEMMA4_SPEC = ("gemma4", "Gemma4Config", "load_gemma4_from_hf")
_LLAMA_SPEC = ("llama", "LlamaConfig", "load_llama_from_hf")
_MUSE_GLIMMER_SPEC = ("muse_glimmer", "MuseGlimmerConfig", "load_muse_glimmer_from_hf")
_QWEN2_5_SPEC = ("qwen2_5", "Qwen2_5Config", "load_qwen2_5_from_hf")
_QWEN3_SPEC = ("qwen3", "Qwen3Config", "load_qwen3_from_hf")
_QWEN4_SPEC = ("qwen4", "Qwen4Config", "load_qwen4_from_hf")
_MODEL_DISPATCH: dict[str, tuple[str, str, str]] = {
    "deepseek_v2": _DEEPSEEK_V2_SPEC,
    "deepseek_v41": _DEEPSEEK_V41_SPEC, "deepseek_v41_text": _DEEPSEEK_V41_SPEC,
    "gemma4": _GEMMA4_SPEC, "gemma4_text": _GEMMA4_SPEC,
    "llama": _LLAMA_SPEC, "mistral": _LLAMA_SPEC,
    "muse_glimmer": _MUSE_GLIMMER_SPEC, "muse_glimmer_text": _MUSE_GLIMMER_SPEC,
    "qwen2": _QWEN2_5_SPEC, "qwen2_5": _QWEN2_5_SPEC,
    "qwen3": _QWEN3_SPEC, "qwen3_moe": _QWEN3_SPEC,
    "qwen4_moe": _QWEN4_SPEC, "qwen4_moe_text": _QWEN4_SPEC,
    "qwen4_exp": _QWEN4_SPEC, "qwen4_exp_text": _QWEN4_SPEC,
}
_CONFIG_MODEL_TYPES: dict[str, str] = {
    "DeepSeekV2Config": "deepseek_v2",
    "DeepSeekV41Config": "deepseek_v41_text",
    "Gemma4Config": "gemma4_text",
    "LlamaConfig": "llama",
    "MuseGlimmerConfig": "muse_glimmer_text",
    "Qwen2_5Config": "qwen2",
    "Qwen4Config": "qwen4_moe_text",
}


class _SavedArtifact(Protocol):
    @property
    def artifact(self) -> str: ...
    @property
    def digest(self) -> str: ...
    @property
    def commit(self) -> str: ...
    @property
    def tensor_count(self) -> int: ...
    @property
    def weights_bytes(self) -> int: ...


class PretrainedSession(Protocol):
    """Minimal remote session interface for modelstore weight loading and saving."""

    device: torch.device

    def load_model_weights(self, artifact: str) -> Mapping[str, torch.Tensor]: ...
    def save_model_weights(
        self, artifact: str, tensors: Mapping[str, torch.Tensor], *,
        weights_filename: str = "model.safetensors", files: Mapping[str, bytes] | None = None,
        safetensors_metadata: Mapping[str, str] | None = None,
        annotations: Mapping[str, str] | None = None, base_artifact: str = "",
    ) -> _SavedArtifact: ...


class TokenizerSaver(Protocol):
    """Minimal tokenizer interface supporting save_pretrained."""

    def save_pretrained(self, save_directory: str) -> object: ...


@dataclass(frozen=True)
class LoadedModel:
    """Loaded pure-PyTorch model with its checkpoint config, EOS token IDs, and load source."""

    model: nn.Module
    config: object
    raw_config: dict[str, Any]
    generation_config: dict[str, Any] | None
    model_type: str
    eos_token_ids: tuple[int, ...]
    load_source: Literal["modelstore", "safetensors"]
    config_files: dict[str, bytes]


@dataclass(frozen=True)
class SavedModel:
    """Metadata returned after publishing to modelstore or writing local safetensors."""

    target: str
    save_source: Literal["modelstore", "safetensors"]
    tensor_count: int
    artifact: str = ""
    commit: str = ""
    digest: str = ""
    weights_bytes: int = 0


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
        scale_attr = f"{attr}_scale_inv"
        supports_packed_fp4 = scale_attr in optional_scale_attrs and (scale_attr in module.__dict__ or scale_attr in params)
        packed_fp4_match = (
            supports_packed_fp4
            and tensor.dtype in (torch.int8, torch.uint8)
            and tensor.ndim >= 2
            and tuple(tensor.shape[:-1]) == expected_shape[:-1]
            and tensor.shape[-1] * 2 == expected_shape[-1]
        )
        if tuple(tensor.shape) != expected_shape and not packed_fp4_match:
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


def _validate_expert_indices(
    expert_map: Mapping[int, str], num_experts: int, prefix: str, proj: str, kind: str
) -> None:
    expected = set(range(num_experts))
    actual = set(expert_map.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"Invalid expert indices for {prefix}.{proj}.{kind}: missing={missing}, extra={extra}"
        )


def _pack_expert_bank(
    source: TensorSource,
    prefix: str,
    kind: str,
    num_experts: int,
    primary_proj: str,
    primary_map: Mapping[int, str],
    secondary_proj: str | None,
    secondary_map: Mapping[int, str] | None,
    device: torch.device,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    _validate_expert_indices(primary_map, num_experts, prefix, primary_proj, kind)
    if secondary_map is not None:
        assert secondary_proj is not None
        _validate_expert_indices(secondary_map, num_experts, prefix, secondary_proj, kind)

    first_a = cast_weight(source.pop_tensor(primary_map[0]), device, dtype)
    rows_a, cols = first_a.shape
    if secondary_map is None:
        packed = torch.empty((num_experts, rows_a, cols), dtype=first_a.dtype, device=device)
        packed[0].copy_(first_a)
        del first_a
        for i in range(1, num_experts):
            raw = source.pop_tensor(primary_map[i])
            packed[i].copy_(cast_weight(raw, device, dtype))
            del raw
        return packed

    first_b = cast_weight(source.pop_tensor(secondary_map[0]), device, dtype)
    packed = torch.empty((num_experts, rows_a + first_b.shape[0], cols), dtype=first_a.dtype, device=device)
    packed[0, :rows_a].copy_(first_a)
    packed[0, rows_a:].copy_(first_b)
    del first_a, first_b
    for i in range(1, num_experts):
        raw_a = source.pop_tensor(primary_map[i])
        packed[i, :rows_a].copy_(cast_weight(raw_a, device, dtype))
        del raw_a
        raw_b = source.pop_tensor(secondary_map[i])
        packed[i, rows_a:].copy_(cast_weight(raw_b, device, dtype))
        del raw_b
    return packed


def load_expert_groups(
    model: nn.Module,
    source: TensorSource,
    expert_groups: Mapping[tuple[str, str, str], Mapping[int, str]],
    num_experts: int,
    device: torch.device,
    dtype: torch.dtype | None = None,
    *,
    optional_scale_attrs: frozenset[str] = EXPERT_SCALE_ATTRS,
) -> None:
    """Packs per-expert gate/up/down checkpoint tensors into 3D expert banks on model."""
    for prefix in sorted({p for p, _, _ in expert_groups}):
        for kind in ("weight", "weight_scale_inv"):
            suffix = "" if kind == "weight" else "_scale_inv"
            target_dtype = None if kind == "weight_scale_inv" else dtype
            gate_map = expert_groups.get((prefix, "gate_proj", kind))
            up_map = expert_groups.get((prefix, "up_proj", kind))
            if (gate_map is None) != (up_map is None):
                present = "gate_proj" if gate_map is not None else "up_proj"
                missing = "up_proj" if gate_map is not None else "gate_proj"
                raise ValueError(f"Asymmetric expert {kind} for {prefix!r}: found {present} without {missing}")
            if gate_map is not None and up_map is not None:
                set_module_tensor(
                    model,
                    f"{prefix}.gate_up_proj{suffix}",
                    _pack_expert_bank(
                        source, prefix, kind, num_experts, "gate_proj", gate_map, "up_proj", up_map, device, target_dtype
                    ),
                    optional_scale_attrs=optional_scale_attrs,
                )
            if (down_map := expert_groups.get((prefix, "down_proj", kind))) is not None:
                set_module_tensor(
                    model,
                    f"{prefix}.down_proj{suffix}",
                    _pack_expert_bank(
                        source, prefix, kind, num_experts, "down_proj", down_map, None, None, device, target_dtype
                    ),
                    optional_scale_attrs=optional_scale_attrs,
                )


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


def _active_vxpu_session() -> PretrainedSession | None:
    try:
        fn = cast(Callable[[], PretrainedSession | None] | None, getattr(importlib.import_module("torch_vxpu"), "active_session", None))
        return fn() if fn is not None else None
    except ImportError:
        return None


def _is_modelstore_fallback_error(exc: BaseException) -> bool:
    try:
        grpc_mod = cast(Any, importlib.import_module("grpc"))
    except ImportError:
        return False
    code_fn = cast(Callable[[], Any] | None, getattr(exc, "code", None)) if isinstance(exc, grpc_mod.RpcError) else None
    return getattr(code_fn() if code_fn is not None else None, "name", None) in _MODELSTORE_FALLBACK_CODES


def _is_local_path(target: str | os.PathLike[str]) -> bool:
    return isinstance(target, os.PathLike) or target.startswith(("/", "./", "../", "~")) or os.path.isabs(target) or os.path.exists(os.path.expanduser(target))


def _validate_rel_path(rel_path: str) -> str:
    norm = os.path.normpath(rel_path)
    if not rel_path or os.path.isabs(norm) or norm in (".", "..") or norm.startswith(".." + os.sep):
        raise ValueError(f"Invalid relative checkpoint file path: {rel_path!r}")
    return norm.replace(os.sep, "/")


def _load_configs(
    ref: str, *, is_local: bool, repo_id: str, revision: str | None,
    raw_config: Mapping[str, Any] | None, generation_config: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], bytes, dict[str, Any] | None, bytes | None]:
    def _read_json(filename: str, *, required: bool) -> tuple[dict[str, Any] | None, bytes | None]:
        if is_local:
            path = os.path.join(ref, filename)
            if not os.path.isfile(path):
                if required:
                    raise FileNotFoundError(f"{filename} not found in {ref!r}")
                return None, None
        else:
            try:
                path = cast(str, cast(Any, importlib.import_module("huggingface_hub")).hf_hub_download(repo_id, filename, revision=revision))
            except Exception:
                if required:
                    raise
                return None, None
        with open(path, "rb") as f:
            raw = f.read()
        return cast(dict[str, Any], json.loads(raw.decode("utf-8"))), raw

    if raw_config is not None:
        cfg_dict, cfg_bytes = dict(raw_config), json.dumps(dict(raw_config), indent=2).encode("utf-8")
    else:
        loaded_cfg, loaded_bytes = _read_json("config.json", required=True)
        assert loaded_cfg is not None and loaded_bytes is not None
        cfg_dict, cfg_bytes = loaded_cfg, loaded_bytes
        if is_local and "text_config" not in cfg_dict and "hidden_size" not in cfg_dict and "dim" not in cfg_dict:
            args_dict, _ = _read_json("model_args.json", required=False)
            if args_dict is not None:
                merged = dict(args_dict)
                merged.update(cfg_dict)
                cfg_dict = merged
    if generation_config is not None:
        gen_dict: dict[str, Any] | None = dict(generation_config)
        gen_bytes: bytes | None = json.dumps(gen_dict, indent=2).encode("utf-8")
    else:
        gen_dict, gen_bytes = _read_json("generation_config.json", required=False) if (is_local or raw_config is None) else (None, None)
    return cfg_dict, cfg_bytes, gen_dict, gen_bytes


def _collect_eos_ids(raw_config: Mapping[str, Any], generation_config: Mapping[str, Any] | None) -> tuple[int, ...]:
    text_obj = raw_config.get("text_config")
    sources: tuple[object, ...] = (
        raw_config.get("eos_token_id"),
        cast(Mapping[str, Any], text_obj).get("eos_token_id") if isinstance(text_obj, Mapping) else None,
        generation_config.get("eos_token_id") if generation_config is not None else None,
    )
    eos: list[int] = []
    for src in sources:
        for item in (cast(list[object] | tuple[object, ...], src) if isinstance(src, (list, tuple)) else (src,)):
            if isinstance(item, int) and not isinstance(item, bool) and item not in eos:
                eos.append(item)
    return tuple(eos)


def _resolve_model_loader(cfg_dict: Mapping[str, Any]) -> tuple[str, object, Callable[..., nn.Module]]:
    text_obj = cfg_dict.get("text_config")
    mt_val = cfg_dict.get("model_type") or (cast(Mapping[str, Any], text_obj).get("model_type") if isinstance(text_obj, Mapping) else None)
    if not isinstance(mt_val, str) or not mt_val:
        raise ValueError("config.json is missing a string 'model_type'")
    spec = _MODEL_DISPATCH.get(mt_val)
    if spec is None:
        raise ValueError(f"Unsupported model_type {mt_val!r}. Supported types: {', '.join(sorted(_MODEL_DISPATCH))}")
    model_mod = cast(Any, importlib.import_module(f".{spec[0]}", __package__))
    return mt_val, getattr(model_mod, spec[1]).from_dict(cfg_dict), cast(Callable[..., nn.Module], getattr(model_mod, spec[2]))


def _collect_metadata_files(
    model: nn.Module, *, raw_config: Mapping[str, Any] | None, tokenizer: TokenizerSaver | None, files: Mapping[str, bytes] | None
) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    if raw_config is not None:
        out["config.json"] = json.dumps(dict(raw_config), indent=2).encode("utf-8")
    elif (cfg := getattr(model, "config", None)) is not None and is_dataclass(cfg) and not isinstance(cfg, type):
        raw = {k: (str(v).removeprefix("torch.") if isinstance(v, torch.dtype) else v) for k, v in asdict(cfg).items()}
        if "model_type" not in raw and (inferred := _CONFIG_MODEL_TYPES.get(type(cfg).__name__)) is not None:
            raw["model_type"] = inferred
        out["config.json"] = json.dumps(raw, indent=2).encode("utf-8")
    if tokenizer is not None:
        with tempfile.TemporaryDirectory(prefix="vxpu-tokenizer-") as tmp_tok:
            tokenizer.save_pretrained(tmp_tok)
            for root, _, filenames in os.walk(tmp_tok):
                for fname in sorted(filenames):
                    full = os.path.join(root, fname)
                    with open(full, "rb") as f:
                        out[os.path.relpath(full, tmp_tok).replace(os.sep, "/")] = f.read()
    if files is not None:
        out.update(files)
    return {_validate_rel_path(k): v for k, v in out.items()}


def _write_local_checkpoint(
    out_dir: str, tensors: Mapping[str, torch.Tensor], metadata_files: Mapping[str, bytes], weights_rel: str, st_meta: dict[str, str],
) -> SavedModel:
    os.makedirs(out_dir, exist_ok=True)
    for rel_path, content in metadata_files.items():
        dest = os.path.join(out_dir, rel_path)
        os.makedirs(os.path.dirname(dest) or out_dir, exist_ok=True)
        with open(dest, "wb") as f:
            f.write(content)
    weights_path = os.path.join(out_dir, weights_rel)
    os.makedirs(os.path.dirname(weights_path) or out_dir, exist_ok=True)
    cast(Callable[..., None], getattr(importlib.import_module("safetensors.torch"), "save_file"))(
        {name: t.cpu().contiguous() for name, t in tensors.items()}, weights_path, metadata=st_meta
    )
    return SavedModel(target=out_dir, save_source="safetensors", tensor_count=len(tensors), weights_bytes=os.path.getsize(weights_path))


def load_pretrained(
    model_id: str | os.PathLike[str], *, device: str | torch.device | None = None, dtype: torch.dtype | None = None,
    session: PretrainedSession | None = None, revision: str | None = None,
    raw_config: Mapping[str, Any] | None = None, generation_config: Mapping[str, Any] | None = None,
) -> LoadedModel:
    """Loads a pure-PyTorch model from a local directory, Hugging Face Hub repo, or modelstore artifact."""
    is_local = _is_local_path(model_id)
    raw_ref: str = os.fspath(model_id)
    ref = os.path.expanduser(raw_ref) if is_local else raw_ref
    if is_local and not os.path.isdir(ref):
        raise FileNotFoundError(f"Checkpoint directory not found: {ref!r}")
    repo_id, _, tag = ref.partition(":")
    if not is_local and tag and revision is not None and tag != revision:
        raise ValueError(f"Conflicting revisions in model_id {ref!r} and revision={revision!r}")
    hub_rev = revision or (tag or None)
    artifact = f"{ref}:{revision}" if (revision and not tag) else ref

    cfg_dict, cfg_bytes, gen_dict, gen_bytes = _load_configs(
        ref, is_local=is_local, repo_id=repo_id, revision=hub_rev, raw_config=raw_config, generation_config=generation_config
    )
    mt_val, typed_config, loader_fn = _resolve_model_loader(cfg_dict)
    active_session = session or (_active_vxpu_session() if device is not None and torch.device(device).type == "vxpu" else None)
    dev = torch.device(device) if device is not None else (torch.device(active_session.device) if active_session is not None else torch.device("cpu"))

    weight_box: list[Mapping[str, torch.Tensor]] = []
    if not is_local and active_session is not None and dev.type == torch.device(active_session.device).type:
        try:
            loaded_weights = active_session.load_model_weights(artifact)
            if loaded_weights:
                weight_box.append(loaded_weights)
            del loaded_weights
        except Exception as exc:
            if not _is_modelstore_fallback_error(exc):
                raise
    if weight_box:
        model = loader_fn(weight_box.pop(), config=typed_config, device=dev, dtype=dtype)
        load_source: Literal["modelstore", "safetensors"] = "modelstore"
    else:
        local_dir = ref if is_local else str(cast(Any, importlib.import_module("huggingface_hub")).snapshot_download(
            repo_id, revision=hub_rev, allow_patterns=["*.json", "*.safetensors"]
        ))
        model = loader_fn(local_dir, config=typed_config, device=dev, dtype=dtype)
        load_source = "safetensors"
    config_files: dict[str, bytes] = {"config.json": cfg_bytes}
    if gen_bytes is not None:
        config_files["generation_config.json"] = gen_bytes
    return LoadedModel(
        model=model, config=typed_config, raw_config=cfg_dict, generation_config=gen_dict,
        model_type=mt_val, eos_token_ids=_collect_eos_ids(cfg_dict, gen_dict), load_source=load_source, config_files=config_files,
    )


def save_pretrained(
    model: nn.Module, target: str | os.PathLike[str], *, session: PretrainedSession | None = None,
    local_fallback_dir: str | os.PathLike[str] | None = None, raw_config: Mapping[str, Any] | None = None,
    tokenizer: TokenizerSaver | None = None, files: Mapping[str, bytes] | None = None,
    safetensors_metadata: Mapping[str, str] | None = None, annotations: Mapping[str, str] | None = None,
    base_artifact: str = "", weights_filename: str = "model.safetensors",
) -> SavedModel:
    """Publishes a pure-PyTorch model to modelstore or writes local safetensors and metadata."""
    weights_rel = _validate_rel_path(weights_filename)
    metadata_files = _collect_metadata_files(model, raw_config=raw_config, tokenizer=tokenizer, files=files)
    raw_state = model.state_dict(keep_vars=True)
    export_tensors: dict[str, torch.Tensor] = {name: t.detach() for name, t in raw_state.items()}
    text_obj = raw_config.get("text_config") if raw_config is not None else None
    tied = (
        bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
        or bool(raw_config.get("tie_word_embeddings", False) if raw_config is not None else False)
        or (isinstance(text_obj, Mapping) and bool(cast(Mapping[str, Any], text_obj).get("tie_word_embeddings", False)))
        or ("lm_head.weight" in raw_state and raw_state["lm_head.weight"] is raw_state.get("model.embed_tokens.weight"))
    )
    if tied:
        export_tensors.pop("lm_head.weight", None)

    st_meta: dict[str, str] = {"format": "pt", **(dict(safetensors_metadata) if safetensors_metadata else {})}
    active_session = session or (_active_vxpu_session() if any(t.device.type == "vxpu" for t in export_tensors.values()) else None)
    target_str: str = os.fspath(target)
    if active_session is not None and not _is_local_path(target):
        try:
            saved = active_session.save_model_weights(
                target_str, export_tensors, weights_filename=weights_rel, files=metadata_files,
                safetensors_metadata=st_meta, annotations=annotations, base_artifact=base_artifact,
            )
            return SavedModel(
                target=saved.artifact, save_source="modelstore", tensor_count=saved.tensor_count,
                artifact=saved.artifact, commit=saved.commit, digest=saved.digest, weights_bytes=saved.weights_bytes,
            )
        except Exception as exc:
            if not _is_modelstore_fallback_error(exc):
                raise
        fallback_str: str = os.fspath(local_fallback_dir) if local_fallback_dir is not None else ""
        out_dir = os.path.expanduser(fallback_str) if fallback_str else tempfile.mkdtemp(prefix="vxpu-saved-model-")
    else:
        out_dir = os.path.expanduser(target_str)
    return _write_local_checkpoint(out_dir, export_tensors, metadata_files, weights_rel, st_meta)

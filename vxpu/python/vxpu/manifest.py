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

"""Content-addressed model manifests, built from Hub metadata only.

A manifest describes a model without containing it: the architecture
config plus a table binding every tensor to
(file_sha256, byte_offset, byte_length, dtype, shape). It is built from
kilobytes of metadata — per-file sha256 (computed at upload, served by
the Hub API) and range-fetched safetensors headers — never from weight
bytes. The sha256 of the manifest is the model's digest.
"""

import hashlib
import json
import os
import struct
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub import constants as hf_constants

MANIFEST_FORMAT = "vxpu-manifest/v1alpha1"


def _fetch_range(url, start, length):
    if url.startswith("file://"):
        with open(url[len("file://"):], "rb") as f:
            f.seek(start)
            content = f.read(length)
        if len(content) != length:
            raise RuntimeError(
                f"expected {length} bytes from {url}, got {len(content)} bytes")
        return content
    resp = requests.get(
        url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    resp.raise_for_status()
    if resp.status_code != 206:
        raise RuntimeError(
            f"expected HTTP 206 Partial Content, got {resp.status_code}")
    content = resp.content
    if len(content) != length:
        raise RuntimeError(
            f"expected {length} bytes from {url}, got {len(content)} bytes")
    return content


def _read_local_index(directory: str) -> dict[str, str] | None:
    """Return weight_map from model.safetensors.index.json if present, else None."""
    index_path = os.path.join(directory, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return None
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError(f"{index_path}: weight_map must be a non-empty object")
    weight_map: dict[str, str] = {}
    for tensor_name, shard_name in raw_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError(f"{index_path}: invalid tensor name {tensor_name!r}")
        if not isinstance(shard_name, str) or not shard_name:
            raise ValueError(f"{index_path}: invalid shard filename {shard_name!r}")
        weight_map[tensor_name] = shard_name
    root = os.path.abspath(directory)
    for shard_name in sorted(set(weight_map.values())):
        shard_path = os.path.abspath(os.path.join(root, shard_name))
        if os.path.commonpath([root, shard_path]) != root:
            raise ValueError(f"{index_path}: shard path escapes checkpoint directory: {shard_name!r}")
        if not os.path.isfile(shard_path):
            raise FileNotFoundError(f"{index_path}: referenced shard not found: {shard_path}")
    return weight_map


def _local_shards(directory: str, weight_map: dict[str, str] | None = None) -> list[tuple[str, int, str, str]]:
    """(sha256, size, name, file:// source) for each safetensors file in
    a local checkpoint directory (a save_pretrained output)."""
    names = (
        sorted(set(weight_map.values()))
        if weight_map is not None
        else [n for n in sorted(os.listdir(directory)) if n.endswith(".safetensors")]
    )
    shards = []
    for name in names:
        path = os.path.join(directory, name)
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        shards.append((digest.hexdigest(), os.path.getsize(path), name,
                       "file://" + os.path.abspath(path)))
    return shards


def is_commit(ref):
    """Whether ref is a Hub commit (40 hex digits), which names fixed bytes,
    rather than a ref such as "main" that moves."""
    return isinstance(ref, str) and len(ref) == 40 and all(c in "0123456789abcdef" for c in ref)


def _hub_source(repo_id, commit, filename, endpoint):
    """(recorded source, URL to read) for one of a Hub repository's files.
    The canonical Hub URL is recorded for a commit: a weight store fetches
    a blob it lacks from there, and only a commit names fixed bytes. When
    the endpoint names no commit (modelstore holding a model it did not
    import from the Hub answers with the ref it was asked for), the source
    is the endpoint that was read, not a Hub URL for bytes that may never
    have been on the Hub."""
    read = f"{endpoint}/{repo_id}/resolve/{commit}/{filename}"
    if is_commit(commit):
        return f"https://huggingface.co/{repo_id}/resolve/{commit}/{filename}", read
    return read, read


def build_manifest(repo_id: str, revision: str = "main") -> dict[str, Any]:
    """Build a manifest for a Hugging Face model repo, or for a local
    checkpoint directory (file:// sources; sha256 computed here).

    For a Hub repo this downloads no weight bytes: only file metadata
    and safetensors headers (a few KB per shard, via HTTP range
    requests).
    """
    weight_map = None
    if os.path.isdir(repo_id):
        directory = os.path.abspath(repo_id)
        with open(os.path.join(directory, "config.json")) as f:
            config = json.load(f)
        weight_map = _read_local_index(directory)
        shards = [(sha, size, name, source, source)
                  for sha, size, name, source in _local_shards(directory, weight_map)]
        commit_sha, revision = "local", "local"
        repo_id = directory
        pinned = False
    else:
        info = HfApi().model_info(repo_id, revision=revision,
                                  files_metadata=True)
        commit_sha = getattr(info, "sha", None) or revision
        with open(hf_hub_download(repo_id, "config.json",
                                  revision=commit_sha)) as f:
            config = json.load(f)
        # The headers are read through the configured endpoint
        # (HF_ENDPOINT), which in a cluster is modelstore's Hub-compatible
        # API; what is recorded as each file's source is _hub_source's.
        endpoint = hf_constants.ENDPOINT.rstrip("/")
        pinned = is_commit(commit_sha)
        shards = [(s.lfs.sha256, s.size, s.rfilename) + _hub_source(repo_id, commit_sha, s.rfilename, endpoint)
                  for s in info.siblings if s.rfilename.endswith(".safetensors")]

    files, tensors = {}, {}
    for sha, size, shard_name, source, read_url in shards:
        files[sha] = {"size": size, "name": shard_name, "source": source}
        (header_len,) = struct.unpack("<Q", _fetch_range(read_url, 0, 8))
        header = json.loads(_fetch_range(read_url, 8, header_len))
        data_start = 8 + header_len
        for tensor_name, meta in header.items():
            if tensor_name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            tensors[tensor_name] = {
                "file_sha256": sha,
                "offset": data_start + begin,
                "length": end - begin,
                "dtype": meta["dtype"],
                "shape": meta["shape"],
            }

    if weight_map is not None:
        for tensor_name, expected_shard in weight_map.items():
            ref = tensors.get(tensor_name)
            if ref is None:
                raise ValueError(
                    f"model.safetensors.index.json references {tensor_name!r} in {expected_shard!r}, "
                    f"but that tensor is missing from the shard"
                )
            actual_shard = files[ref["file_sha256"]]["name"]
            if actual_shard != expected_shard:
                raise ValueError(
                    f"model.safetensors.index.json maps {tensor_name!r} to {expected_shard!r}, "
                    f"but it was found in {actual_shard!r}"
                )

    return {
        "format": MANIFEST_FORMAT,
        "source": {"repo": repo_id, "revision": revision, "commit_sha": commit_sha, "commit_pinned": pinned},
        "config": config,
        "files": files,
        "tensors": tensors,
    }

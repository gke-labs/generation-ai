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


"""The part of modelstore's registry API that vxpu writes and checks.

modelstore (../../../modelstore) serves a subset of the OCI distribution
API. A model is a repository whose manifest has one layer per file (the
file's path in the layer's title annotation), the format `modelstore
upload` writes; modelstore's Hub-compatible routes then serve the files
by name (`/<repository>/resolve/<tag>/<path>`). vxpu stores what it
compiles the same way, under its own repository names.
"""

from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import threading
import time
from urllib.parse import quote
import zipfile
import zlib

import requests

_LOG = logging.getLogger(__name__)

MEDIA_TYPE_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
MEDIA_TYPE_FILE = "application/vnd.gke-labs.model.file.v1"
ARTIFACT_TYPE = "application/vnd.gke-labs.vxpu.artifact.v1+json"
EMPTY_CONFIG = {"mediaType": "application/vnd.oci.empty.v1+json",
                "digest": "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a", "size": 2}
ANNOTATION_TITLE = "org.opencontainers.image.title"
# the model an artifact was compiled from. Keys of vxpu's own: modelstore
# reads its Hub keys (vnd.gke-labs.huggingface.*) on a repository as that
# repository's own identity, and serves the commit as X-Repo-Commit
ANNOTATION_SOURCE_REPO = "vnd.gke-labs.vxpu.source.repo"
ANNOTATION_SOURCE_REVISION = "vnd.gke-labs.vxpu.source.revision"
ANNOTATION_SOURCE_COMMIT = "vnd.gke-labs.vxpu.source.commit"

DEFAULT_PULL_TIMEOUT_S: float = 10.0
DEFAULT_PUSH_TIMEOUT_S: float = 60.0
DEFAULT_MAX_PENDING_UPLOADS: int = 32
DEFAULT_MAX_CACHE_ENTRY_BYTES: int = 256 * 1024 * 1024
_MAX_RECORDED_UPLOADS: int = 4096

TAG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")  # with fullmatch: modelstore's tag grammar, whole string
_ETAG_SHA256_RE = re.compile(r'"([0-9a-fA-F]{64})"')


def _safe_unlink(path: str) -> None:
    """Removes path if present, ignoring OSError."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _resolve_bundle_path(root_real: str, name: str) -> tuple[str, str]:
    """Validates a relative archive member path and resolves it inside root_real."""
    rel = name.replace("\\", "/") if os.sep == "\\" else name
    if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        raise ValueError(f"invalid archive member path {name!r}")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"invalid archive member path {name!r}")
    dest_real = os.path.realpath(os.path.join(root_real, *parts))
    if dest_real == root_real or os.path.commonpath([root_real, dest_real]) != root_real:
        raise ValueError(f"archive member escapes root: {name!r}")
    return rel, dest_real


def _validate_artifact_ref(name: str, tag: str, remote_path: str) -> tuple[str, str]:
    """Validates repository, tag, and relative remote_path, rejecting traversal segments."""
    repo = name.strip("/")
    if not repo or any(part in ("", ".", "..") for part in repo.split("/")):
        raise ValueError(f"invalid repository {name!r}")
    if not TAG_RE.fullmatch(tag):
        raise ValueError(f"{tag!r} is not a valid tag")
    rel = remote_path.lstrip("/")
    if not rel or any(part in ("", ".", "..") for part in rel.split("/")):
        raise ValueError(f"invalid remote_path {remote_path!r}")
    return repo, rel


def artifact_repository(repo_id):
    """The repository vxpu keeps a model's compiled artifacts in."""
    return "vxpu-artifacts/" + repo_id.lower()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_blob(
    base_url: str,
    name: str,
    path: str,
    *,
    head_timeout: float = 60.0,
    upload_timeout: float = 3600.0,
) -> tuple[str, int]:
    """Uploads path as a content-addressed blob under repository name if absent and returns (digest, size)."""
    base = base_url.rstrip("/")
    digest = "sha256:" + _sha256(path)
    size = os.path.getsize(path)
    head = requests.head(f"{base}/v2/{name}/blobs/{digest}", timeout=head_timeout)
    if head.status_code == 200:
        return digest, size
    headers = {
        "Content-Type": "application/octet-stream",
        "Content-Length": str(size),
    }
    if size == 0:
        resp = requests.post(
            f"{base}/v2/{name}/blobs/uploads/",
            params={"digest": digest},
            data=b"",
            headers=headers,
            timeout=upload_timeout,
        )
    else:
        with open(path, "rb") as f:
            resp = requests.post(
                f"{base}/v2/{name}/blobs/uploads/",
                params={"digest": digest},
                data=f,
                headers=headers,
                timeout=upload_timeout,
            )
    if resp.status_code != 201:
        raise RuntimeError(f"uploading {os.path.basename(path)} to {name}: HTTP {resp.status_code} {resp.text[:200]}")
    return digest, size


def _put_manifest(
    base_url: str,
    name: str,
    tag: str,
    layers: list[dict[str, object]],
    annotations: Mapping[str, str] | None = None,
    artifact_type: str = ARTIFACT_TYPE,
    timeout: float = 300.0,
) -> str:
    """Writes an OCI manifest for name:tag and returns its content digest."""
    manifest = {
        "schemaVersion": 2,
        "mediaType": MEDIA_TYPE_MANIFEST,
        "artifactType": artifact_type,
        "config": EMPTY_CONFIG,
        "layers": layers,
        "annotations": dict(annotations or {}),
    }
    body = json.dumps(manifest, sort_keys=True).encode()
    resp = requests.put(
        f"{base_url.rstrip('/')}/v2/{name}/manifests/{tag}",
        data=body,
        headers={"Content-Type": MEDIA_TYPE_MANIFEST},
        timeout=timeout,
    )
    if resp.status_code != 201:
        raise RuntimeError(f"writing manifest {name}:{tag}: HTTP {resp.status_code} {resp.text[:200]}")
    return resp.headers.get("Docker-Content-Digest") or "sha256:" + hashlib.sha256(body).hexdigest()


def push_directory(
    base_url: str,
    name: str,
    tag: str,
    directory: str,
    annotations: Mapping[str, str] | None = None,
    artifact_type: str = ARTIFACT_TYPE,
) -> str:
    """Push every file under directory as a layer of repository name,
    tagged tag (blobs modelstore already holds are not sent again).
    Returns the manifest's digest."""
    if not TAG_RE.fullmatch(tag):
        raise ValueError(f"{tag!r} is not a valid tag")
    base = base_url.rstrip("/")
    keyed_layers: list[tuple[str, dict[str, object]]] = []
    for root, _, files in os.walk(directory):
        for filename in sorted(files):
            path = os.path.join(root, filename)
            rel = os.path.relpath(path, directory).replace(os.sep, "/")
            digest, size = upload_blob(base, name, path)
            keyed_layers.append((rel, {"mediaType": MEDIA_TYPE_FILE, "digest": digest, "size": size,
                                       "annotations": {ANNOTATION_TITLE: rel}}))
    keyed_layers.sort(key=lambda item: item[0])
    layers = [layer for _, layer in keyed_layers]
    return _put_manifest(base, name, tag, layers, annotations=annotations, artifact_type=artifact_type)


def push_file(
    base_url: str,
    name: str,
    tag: str,
    path: str,
    *,
    remote_path: str = "",
    annotations: Mapping[str, str] | None = None,
    artifact_type: str = ARTIFACT_TYPE,
    timeout: float = DEFAULT_PUSH_TIMEOUT_S,
) -> str:
    """Pushes a single local file as a one-layer OCI manifest under name:tag."""
    repo, rel = _validate_artifact_ref(name, tag, remote_path or os.path.basename(path))
    base = base_url.rstrip("/")
    digest, size = upload_blob(base, repo, path, head_timeout=timeout, upload_timeout=timeout)
    layer: dict[str, object] = {
        "mediaType": MEDIA_TYPE_FILE,
        "digest": digest,
        "size": size,
        "annotations": {ANNOTATION_TITLE: rel},
    }
    return _put_manifest(
        base, repo, tag, [layer], annotations=annotations, artifact_type=artifact_type, timeout=timeout
    )


def pull_file(
    base_url: str,
    name: str,
    tag: str,
    remote_path: str,
    dest_path: str,
    *,
    timeout: float = DEFAULT_PULL_TIMEOUT_S,
    max_bytes: int = 0,
) -> bool:
    """Downloads /<name>/resolve/<tag>/<remote_path> and atomically stages it at dest_path.

    Returns True when the file was downloaded and staged, or False on HTTP 404.
    """
    repo, rel = _validate_artifact_ref(name, tag, remote_path)
    url = f"{base_url.rstrip('/')}/{repo}/resolve/{tag}/{quote(rel, safe='/')}"
    dest_abs = os.path.abspath(dest_path)
    staging_path = f"{dest_abs}.{time.time_ns()}.{threading.get_ident()}.{os.getpid()}.tmp"
    with requests.get(
        url, stream=True, headers={"Accept-Encoding": "identity"}, timeout=timeout
    ) as resp:
        if resp.status_code == 404:
            return False
        if resp.status_code != 200:
            err_body = next(resp.iter_content(200), b"").decode("utf-8", "replace")
            raise RuntimeError(f"fetching {repo}:{tag}/{rel}: HTTP {resp.status_code} {err_body}")
        expected_len = resp.headers.get("Content-Length")
        if max_bytes > 0 and expected_len is not None and expected_len.isdigit() and int(expected_len) > max_bytes:
            raise ValueError(
                f"artifact {repo}:{tag}/{rel} exceeds size cap ({int(expected_len)} > {max_bytes} bytes)"
            )
        etag_match = _ETAG_SHA256_RE.fullmatch(resp.headers.get("ETag", "").strip())
        expected_sha = etag_match.group(1).lower() if etag_match is not None else ""
        os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
        written = 0
        hasher = hashlib.sha256() if expected_sha else None
        try:
            with open(staging_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        written += len(chunk)
                        if max_bytes > 0 and written > max_bytes:
                            raise ValueError(
                                f"artifact {repo}:{tag}/{rel} exceeds size cap ({written} > {max_bytes} bytes)"
                            )
                        f.write(chunk)
                        if hasher is not None:
                            hasher.update(chunk)
            if expected_len is not None and expected_len.isdigit() and written != int(expected_len):
                raise RuntimeError(
                    f"truncated download for {repo}:{tag}/{rel}: got {written} of {expected_len} bytes"
                )
            if hasher is not None and hasher.hexdigest() != expected_sha:
                raise RuntimeError(
                    f"digest mismatch for {repo}:{tag}/{rel}: got {hasher.hexdigest()}, expected {expected_sha}"
                )
            os.replace(staging_path, dest_abs)
        finally:
            _safe_unlink(staging_path)
    return True


PACKAGE_ARTIFACT_TYPE = "application/vnd.gke-labs.vxpu.package.v1"


def package_repository(repo_id: str) -> str:
    """The repository vxpu keeps a model's compiled packages in."""
    return "vxpu-packages/" + repo_id.lower()


class ArtifactCache:
    """Pulls and asynchronously publishes content-addressed artifact files via modelstore."""

    def __init__(
        self,
        base_url: str,
        repository: str,
        *,
        artifact_type: str = PACKAGE_ARTIFACT_TYPE,
        pull_timeout: float = DEFAULT_PULL_TIMEOUT_S,
        push_timeout: float = DEFAULT_PUSH_TIMEOUT_S,
        max_pending_uploads: int = DEFAULT_MAX_PENDING_UPLOADS,
        max_entry_bytes: int = DEFAULT_MAX_CACHE_ENTRY_BYTES,
    ) -> None:
        self._base_url: str = base_url.strip().rstrip("/")
        self._repository: str = repository.strip("/")
        self._artifact_type: str = artifact_type
        self._pull_timeout: float = pull_timeout
        self._push_timeout: float = push_timeout
        self._max_pending_uploads: int = max(1, max_pending_uploads)
        self._max_entry_bytes: int = max(0, max_entry_bytes)
        self._cond = threading.Condition()
        self._queue: deque[tuple[str, str, str, dict[str, str], bool]] = deque()
        self._queued_or_active: set[str] = set()
        self._uploaded: OrderedDict[str, None] = OrderedDict()
        self._synced_bundles: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._closed: bool = False
        self._worker: threading.Thread | None = None

    def _can_enqueue_locked(self, tag: str) -> bool:
        if self._closed or tag in self._queued_or_active or tag in self._uploaded:
            return False
        if len(self._queue) >= self._max_pending_uploads:
            _LOG.warning("modelstore artifact upload queue full; dropping upload repo=%s tag=%s", self._repository, tag)
            return False
        return True

    def _record_synced_bundle(self, tag: str, dir_real: str) -> None:
        key = (tag, dir_real)
        with self._cond:
            self._synced_bundles[key] = None
            self._synced_bundles.move_to_end(key)
            if len(self._synced_bundles) > _MAX_RECORDED_UPLOADS:
                self._synced_bundles.popitem(last=False)

    def pull(self, tag: str, remote_path: str, dest_path: str) -> bool:
        """Fetches remote_path for tag from modelstore and stages it atomically at dest_path.

        Returns True on a cache hit, or False on a miss or transient error.
        """
        try:
            hit = pull_file(
                self._base_url,
                self._repository,
                tag,
                remote_path,
                dest_path,
                timeout=self._pull_timeout,
                max_bytes=self._max_entry_bytes,
            )
        except (requests.RequestException, RuntimeError, OSError, ValueError) as exc:
            _LOG.warning(
                "modelstore artifact pull failed; falling back to local build repo=%s tag=%s path=%s error=%s",
                self._repository, tag, remote_path, exc,
            )
            return False
        if not hit:
            _LOG.debug("modelstore artifact miss repo=%s tag=%s path=%s", self._repository, tag, remote_path)
        return hit

    def pull_bundle(self, tag: str, target_dir: str, *, remote_path: str = "") -> bool:
        """Pulls a zipped cache bundle for tag and extracts missing regular files atomically."""
        rel = remote_path.lstrip("/") or f"{tag}.zip"
        bundle_tmp = ""
        staged: list[tuple[str, str]] = []
        try:
            target_real = os.path.realpath(target_dir)
            with self._cond:
                if (tag, target_real) in self._synced_bundles:
                    self._synced_bundles.move_to_end((tag, target_real))
                    return True
            os.makedirs(target_real, exist_ok=True)
            fd, bundle_tmp = tempfile.mkstemp(prefix=".vxpu-bundle-pull-", suffix=".tmp", dir=target_real)
            os.close(fd)
            if not self.pull(tag, rel, bundle_tmp):
                return False
            with zipfile.ZipFile(bundle_tmp, "r") as zf:
                members: list[tuple[zipfile.ZipInfo, str, str]] = []
                seen: set[str] = set()
                declared = 0
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    member_rel, dest_real = _resolve_bundle_path(target_real, info.filename)
                    if member_rel in seen or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG):
                        raise ValueError(f"invalid archive entry {member_rel!r}")
                    seen.add(member_rel)
                    declared += info.file_size
                    if self._max_entry_bytes > 0 and declared > self._max_entry_bytes:
                        raise ValueError(f"bundle {self._repository}:{tag} exceeds size cap ({declared} > {self._max_entry_bytes})")
                    members.append((info, member_rel, dest_real))
                if not members:
                    return False
                extracted = 0
                stamp = f"{time.time_ns()}.{threading.get_ident()}.{os.getpid()}.tmp"
                for info, member_rel, dest_real in members:
                    parent = os.path.dirname(dest_real)
                    os.makedirs(parent, exist_ok=True)
                    if os.path.commonpath([target_real, os.path.realpath(parent)]) != target_real:
                        raise ValueError(f"archive member parent escapes root: {member_rel!r}")
                    try:
                        st = os.lstat(dest_real)
                    except FileNotFoundError:
                        st = None
                    if st is not None:
                        if stat.S_ISREG(st.st_mode):
                            continue
                        raise ValueError(f"refusing to overwrite non-regular path {member_rel!r}")
                    file_tmp = f"{dest_real}.{stamp}"
                    staged.append((file_tmp, dest_real))
                    with zf.open(info, "r") as src, open(file_tmp, "wb") as dst:
                        while chunk := src.read(65536):
                            extracted += len(chunk)
                            if self._max_entry_bytes > 0 and extracted > self._max_entry_bytes:
                                raise ValueError(f"bundle {self._repository}:{tag} exceeds size cap ({extracted} > {self._max_entry_bytes})")
                            dst.write(chunk)
                    if perm := (info.external_attr >> 16) & 0o777:
                        os.chmod(file_tmp, 0o755 if (perm & 0o111) else 0o644)
            for file_tmp, dest_real in staged:
                os.replace(file_tmp, dest_real)
            staged.clear()
            self._record_synced_bundle(tag, target_real)
            return True
        except (zipfile.BadZipFile, zlib.error, EOFError, OSError, ValueError, RuntimeError, NotImplementedError) as exc:
            _LOG.warning("modelstore bundle pull failed; continuing cold repo=%s tag=%s error=%s", self._repository, tag, exc)
            return False
        finally:
            for file_tmp, _ in staged:
                _safe_unlink(file_tmp)
            if bundle_tmp:
                _safe_unlink(bundle_tmp)

    def enqueue_push(
        self,
        tag: str,
        path: str,
        *,
        remote_path: str = "",
        annotations: Mapping[str, str] | None = None,
        unlink_after: bool = False,
    ) -> bool:
        """Queues a local artifact file for deduplicated background upload to modelstore."""
        rel = remote_path.lstrip("/") or os.path.basename(path)
        queued = False
        try:
            if self._max_entry_bytes > 0:
                try:
                    size = os.path.getsize(path)
                except OSError as exc:
                    _LOG.warning("modelstore artifact unreadable; skipping upload repo=%s tag=%s error=%s", self._repository, tag, exc)
                    return False
                if size > self._max_entry_bytes:
                    _LOG.warning("modelstore artifact exceeds size cap; skipping upload repo=%s tag=%s size=%d max=%d", self._repository, tag, size, self._max_entry_bytes)
                    return False
            with self._cond:
                if not self._can_enqueue_locked(tag):
                    return False
                self._queued_or_active.add(tag)
                self._queue.append((tag, path, rel, dict(annotations or {}), unlink_after))
                if self._worker is None:
                    self._worker = threading.Thread(
                        target=self._run_uploads, name=f"vxpu-modelstore-push:{self._repository}", daemon=True
                    )
                    self._worker.start()
                self._cond.notify()
                queued = True
                return True
        finally:
            if unlink_after and not queued:
                _safe_unlink(path)

    def enqueue_push_files(
        self,
        tag: str,
        root_dir: str,
        rel_paths: Sequence[str],
        *,
        remote_path: str = "",
        annotations: Mapping[str, str] | None = None,
    ) -> bool:
        """Packs regular files under root_dir into a temporary zip bundle and queues async upload."""
        if not rel_paths:
            return False
        with self._cond:
            if not self._can_enqueue_locked(tag):
                return False
        root_real = os.path.realpath(root_dir)
        entries: list[tuple[str, str, int]] = []
        total_bytes = 0
        for raw_rel in sorted(set(rel_paths)):
            try:
                rel, full = _resolve_bundle_path(root_real, raw_rel.replace(os.sep, "/"))
            except ValueError as exc:
                _LOG.warning("modelstore cache bundle rejected invalid path repo=%s tag=%s error=%s", self._repository, tag, exc)
                return False
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            total_bytes += st.st_size
            if self._max_entry_bytes > 0 and total_bytes > self._max_entry_bytes:
                _LOG.warning("modelstore cache bundle exceeds size cap; skipping upload repo=%s tag=%s size=%d max=%d", self._repository, tag, total_bytes, self._max_entry_bytes)
                return False
            entries.append((rel, full, st.st_mode))
        if not entries:
            return False
        zip_tmp = ""
        try:
            fd, zip_tmp = tempfile.mkstemp(prefix=".vxpu-bundle-push-", suffix=".tmp", dir=root_real)
            os.close(fd)
            streamed = 0
            with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rel, full, st_mode in entries:
                    info = zipfile.ZipInfo(filename=rel, date_time=(2026, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = (st_mode & 0o777) << 16
                    with open(full, "rb") as src, zf.open(info, "w") as dst:
                        while chunk := src.read(65536):
                            streamed += len(chunk)
                            if self._max_entry_bytes > 0 and streamed > self._max_entry_bytes:
                                raise ValueError(f"bundle exceeds size cap ({streamed} > {self._max_entry_bytes})")
                            dst.write(chunk)
        except Exception as exc:
            if zip_tmp:
                _safe_unlink(zip_tmp)
            _LOG.warning("modelstore cache bundle packing failed repo=%s tag=%s error=%s", self._repository, tag, exc)
            return False
        queued = self.enqueue_push(tag, zip_tmp, remote_path=remote_path or f"{tag}.zip", annotations=annotations, unlink_after=True)
        if queued:
            self._record_synced_bundle(tag, root_real)
        return queued

    def _run_uploads(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue and self._closed:
                    return
                tag, path, rel, annotations, unlink_after = self._queue.popleft()
            succeeded = False
            try:
                push_file(
                    self._base_url, self._repository, tag, path,
                    remote_path=rel, annotations=annotations,
                    artifact_type=self._artifact_type, timeout=self._push_timeout,
                )
                succeeded = True
            except Exception as exc:
                _LOG.warning("modelstore artifact upload failed repo=%s tag=%s error=%s", self._repository, tag, exc)
            finally:
                if unlink_after:
                    _safe_unlink(path)
                with self._cond:
                    self._queued_or_active.discard(tag)
                    if succeeded:
                        self._uploaded[tag] = None
                        if len(self._uploaded) > _MAX_RECORDED_UPLOADS:
                            self._uploaded.popitem(last=False)
                    self._cond.notify_all()

    def close(self, timeout: float = 1.0) -> None:
        """Stops accepting new uploads and waits briefly for the background worker to exit."""
        to_unlink: list[str] = []
        with self._cond:
            self._closed = True
            while self._queue:
                tag, path, _, _, unlink_after = self._queue.popleft()
                self._queued_or_active.discard(tag)
                if unlink_after:
                    to_unlink.append(path)
            self._cond.notify_all()
            worker = self._worker
        for path in to_unlink:
            _safe_unlink(path)
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)


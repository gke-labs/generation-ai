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
from collections.abc import Mapping
import hashlib
import json
import logging
import os
import re
import threading
import time
from urllib.parse import quote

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
_MAX_RECORDED_UPLOADS: int = 4096

TAG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")  # with fullmatch: modelstore's tag grammar, whole string
_ETAG_SHA256_RE = re.compile(r'"([0-9a-fA-F]{64})"')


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
        etag_match = _ETAG_SHA256_RE.fullmatch(resp.headers.get("ETag", "").strip())
        expected_sha = etag_match.group(1).lower() if etag_match is not None else ""
        os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
        written = 0
        hasher = hashlib.sha256() if expected_sha else None
        try:
            with open(staging_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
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
            if os.path.exists(staging_path):
                try:
                    os.unlink(staging_path)
                except OSError:
                    pass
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
    ) -> None:
        self._base_url: str = base_url.strip().rstrip("/")
        self._repository: str = repository.strip("/")
        self._artifact_type: str = artifact_type
        self._pull_timeout: float = pull_timeout
        self._push_timeout: float = push_timeout
        self._max_pending_uploads: int = max(1, max_pending_uploads)
        self._cond = threading.Condition()
        self._queue: deque[tuple[str, str, str, dict[str, str]]] = deque()
        self._queued_or_active: set[str] = set()
        self._uploaded: OrderedDict[str, None] = OrderedDict()
        self._closed: bool = False
        self._worker: threading.Thread | None = None

    def pull(self, tag: str, remote_path: str, dest_path: str) -> bool:
        """Fetches remote_path for tag from modelstore and stages it atomically at dest_path.

        Returns True on a cache hit, or False on a miss or transient error.
        """
        try:
            hit = pull_file(
                self._base_url, self._repository, tag, remote_path, dest_path, timeout=self._pull_timeout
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

    def enqueue_push(
        self,
        tag: str,
        path: str,
        *,
        remote_path: str = "",
        annotations: Mapping[str, str] | None = None,
    ) -> bool:
        """Queues a local artifact file for deduplicated background upload to modelstore."""
        rel = remote_path.lstrip("/") or os.path.basename(path)
        with self._cond:
            if self._closed or tag in self._queued_or_active or tag in self._uploaded:
                return False
            if len(self._queue) >= self._max_pending_uploads:
                _LOG.warning("modelstore artifact upload queue full; dropping upload repo=%s tag=%s", self._repository, tag)
                return False
            self._queued_or_active.add(tag)
            self._queue.append((tag, path, rel, dict(annotations or {})))
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._run_uploads, name=f"vxpu-modelstore-push:{self._repository}", daemon=True
                )
                self._worker.start()
            self._cond.notify()
            return True

    def _run_uploads(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue and self._closed:
                    return
                tag, path, rel, annotations = self._queue.popleft()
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
                with self._cond:
                    self._queued_or_active.discard(tag)
                    if succeeded:
                        self._uploaded[tag] = None
                        if len(self._uploaded) > _MAX_RECORDED_UPLOADS:
                            self._uploaded.popitem(last=False)
                    self._cond.notify_all()

    def close(self, timeout: float = 1.0) -> None:
        """Stops accepting new uploads and waits briefly for the background worker to exit."""
        with self._cond:
            self._closed = True
            while self._queue:
                tag, _, _, _ = self._queue.popleft()
                self._queued_or_active.discard(tag)
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)


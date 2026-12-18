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

"""Rehydrate a vXPU artifact into runnable modules.

The executor fetches bound and stacked tensors with coalesced HTTP range
reads per URL and slices requested tensor ranges from each bounded span
buffer to keep host memory low. Warm reloads come from the server's
digest keep-alive. Derived tensors are recomputed from config using
transformers' own formula registry (exact RoPE for every rope_type,
including per-layer-type hybrids). State tensors are zero-initialized
per session.

The graphs were traced on the meta device; after placement they are
retargeted to the executor's device, and device-specific compat passes
are applied (e.g. histc(int) has no CPU kernel; for expert counting it
is exactly bincount).
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import email.utils
import fcntl
import hashlib
import math
import mmap
import os
import random
import tempfile
import threading
import time
import urllib.parse
import weakref
from typing import Any

import requests
import torch
from torch.export.passes import move_to_device_pass

from .localblobs import tensor_key
from .plan import env_text

DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
    "BF16": torch.bfloat16, "I64": torch.int64, "I32": torch.int32,
    "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "U16": torch.uint16, "U32": torch.uint32, "U64": torch.uint64,
    "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2, "F8_E8M0": torch.float8_e8m0fnu,
}


_local = threading.local()


def _session():
    """One keep-alive HTTP session per thread.

    A model is tens of thousands of range reads; a new connection per
    read exhausts the ephemeral ports (errno 99) on a fast node.
    """
    session = getattr(_local, "session", None)
    if session is None:
        session = _local.session = requests.Session()
        retries = requests.adapters.Retry(total=3, respect_retry_after_header=False)
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=retries)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
    return session


# A tensor larger than this is read as several concurrent ranges into
# one buffer (a 98 GB embedding table is one checkpoint tensor).
PART_BYTES = 1 << 30
PART_WORKERS = 8
CHUNK = 1 << 20

# Coalesced multi-tensor HTTP range read bounds.
COALESCE_MAX_SPAN = 128 << 20
COALESCE_MAX_GAP = 4 << 20

RETRY_STATUSES = {408, 425, 429, 499, 500, 502, 503, 504}
MAX_WAIT = 120.0
BACKOFF_BASE = 0.5
REQUEST_TIMEOUT = 60.0


def _range_headers(url: str, offset: int, end: int) -> dict[str, str]:
    """Builds HTTP Range headers, attaching HF auth for HTTPS huggingface.co URLs."""
    headers = {"Range": f"bytes={offset}-{end}"}
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            token, _ = env_text(name, None)
            if token and token.strip():
                headers["Authorization"] = f"Bearer {token.strip()}"
                break
    return headers


def _parse_retry_after(value):
    """Parse a Retry-After header into seconds to wait, or None."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


def _get_range(url: str, offset: int, end: int, stop_event: Any = None,
               log: Callable[[str], Any] = lambda msg: print(msg, flush=True),
               max_wait: float = MAX_WAIT, backoff_base: float = BACKOFF_BASE,
               timeout: float = REQUEST_TIMEOUT) -> requests.Response:
    """Fetch a byte range [offset, end] with retry on transient HTTP statuses.

    Returns the response object with status 206, or raises an exception.
    The caller is responsible for closing the returned response.
    """
    deadline = time.monotonic() + max_wait
    attempts = 0
    headers = _range_headers(url, offset, end)
    while True:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("load stopped")
        attempts += 1
        resp = _session().get(url, headers=headers, stream=True, timeout=timeout)
        if resp.status_code in RETRY_STATUSES:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            backoff = min(backoff_base * (2 ** (attempts - 1)), 30.0) * (0.5 + random.random() * 0.5)
            wait = max(retry_after, backoff) if retry_after is not None else backoff
            if time.monotonic() + wait > deadline:
                try:
                    resp.raise_for_status()
                except requests.exceptions.HTTPError as err:
                    raise type(err)(f"{err} (after {attempts} attempts)", response=err.response) from err
                finally:
                    resp.close()
            resp.close()
            log(f"[vxpu] retry HTTP {resp.status_code} for {url} offset {offset}: waiting {wait:.2f}s")
            if stop_event is not None and stop_event.wait(wait):
                raise RuntimeError("load stopped")
            elif stop_event is None:
                time.sleep(wait)
            continue
        try:
            resp.raise_for_status()
            if resp.status_code != 206:
                raise RuntimeError(f"expected HTTP 206 Partial Content, got {resp.status_code}")
            return resp
        except Exception:
            resp.close()
            raise


def _read_range(url, offset, length, into, stop_event=None, log=lambda msg: print(msg, flush=True),
                max_wait=None, backoff_base=None):
    """Stream bytes [offset, offset + length) of url into the memoryview
    `into`, in chunks, so nothing is held twice. Retries transient HTTP
    statuses (408, 425, 429, 499, 500, 502, 503, 504) with backoff and jitter."""
    end = offset + length - 1
    if url.startswith("file://"):  # a local checkpoint directory
        with open(url[len("file://"):], "rb") as f:
            f.seek(offset)
            got = f.readinto(into)
    else:
        max_wait = MAX_WAIT if max_wait is None else max_wait
        backoff_base = BACKOFF_BASE if backoff_base is None else backoff_base
        resp = _get_range(url, offset, end, stop_event=stop_event, log=log,
                          max_wait=max_wait, backoff_base=backoff_base)
        try:
            got = 0
            for chunk in resp.iter_content(CHUNK):
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("load stopped")
                n = len(chunk)
                if got + n > length:
                    raise RuntimeError(f"server sent more than {length} bytes")
                into[got:got + n] = chunk
                got += n
        finally:
            resp.close()
    if got != length:
        raise RuntimeError(f"expected {length} bytes, got {got} bytes")


def advise_random(tensor):
    """madvise(MADV_RANDOM) over a memory-mapped tensor's pages: a fault
    reads just its page, with no readahead. For tables read row by row at
    random (the n-gram tables, #364), readahead fetches up to 128 KiB per
    few-hundred-byte row and evicts other rows to hold it. Returns whether
    the advice was taken (not on platforms without madvise)."""
    import ctypes
    import mmap
    MADV_RANDOM = getattr(mmap, "MADV_RANDOM", None)  # the platform's value, where Python knows one
    if MADV_RANDOM is None:
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        madvise = libc.madvise
    except (OSError, AttributeError):
        return False
    storage = tensor.untyped_storage()
    addr, length = storage.data_ptr(), storage.nbytes()
    start = addr - addr % mmap.PAGESIZE
    madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    return madvise(start, length + (addr - start), MADV_RANDOM) == 0


def ranges_from_tensors(tensors) -> list[tuple[int, int]]:
    """Merged, page-aligned (start_page, end_page) address ranges covering tensors."""
    import mmap
    page_size = mmap.PAGESIZE
    ranges: list[tuple[int, int]] = []
    for t in tensors:
        if getattr(t, "device", None) and t.device.type != "cpu":
            continue
        addr = t.data_ptr()
        length = t.numel() * t.element_size()
        if not addr or length <= 0:
            continue
        s = addr - addr % page_size
        e = ((addr + length + page_size - 1) // page_size) * page_size
        if e > s:
            ranges.append((s, e))
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for s, e in ranges:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def resident_bytes_ranges(ranges: list[tuple[int, int]]) -> int | None:
    """Counts resident bytes across the given address ranges using mincore."""
    if not ranges:
        return 0
    import ctypes
    import mmap
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
        mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8))
    except (OSError, AttributeError):
        return None
    page_size = mmap.PAGESIZE
    total = 0
    for s, e in ranges:
        span = e - s
        if span <= 0:
            continue
        num_pages = span // page_size
        vec = (ctypes.c_uint8 * num_pages)()
        if mincore(ctypes.c_void_p(s), span, vec) != 0:
            return None
        total += sum(b & 1 for b in bytes(vec)) * page_size
    return total


def release_ranges(ranges: list[tuple[int, int]]) -> tuple[bool, int]:
    """Advises the kernel to drop clean pages across the given address ranges.

    Returns (success, last_errno).
    """
    if not ranges:
        return True, 0
    import ctypes
    import mmap
    import sys
    MADV_PAGEOUT = getattr(mmap, "MADV_PAGEOUT", 21 if sys.platform.startswith("linux") else None)
    if MADV_PAGEOUT is None:
        return False, 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        madvise = libc.madvise
        madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    except (OSError, AttributeError):
        return False, 0

    for s, e in ranges:
        span = e - s
        if span <= 0:
            continue
        if madvise(ctypes.c_void_p(s), span, MADV_PAGEOUT) != 0:
            return False, ctypes.get_errno()
    return True, 0


def release_mapping(tensor) -> bool:
    """Advises the kernel to drop clean pages of a memory-mapped tensor.

    Calls madvise with MADV_PAGEOUT over the pages covering the tensor's byte
    range. The kernel unmaps clean pages from this process's page table and frees
    them from the page cache. Returns True if the kernel accepted the advice, or
    False on platforms without MADV_PAGEOUT or when the tensor has no host storage.
    """
    if getattr(tensor, "device", None) and tensor.device.type != "cpu":
        return False
    ranges = ranges_from_tensors([tensor])
    if not ranges:
        return False
    ok, _ = release_ranges(ranges)
    return ok


def resident_bytes(tensor) -> int | None:
    """Counts resident bytes of a tensor's storage using mincore.

    Counts resident bytes across the pages covering the tensor's byte range.
    Returns the number of resident bytes across that range, or None on platforms
    where mincore is unavailable or fails, or when the tensor has no host storage.
    """
    if getattr(tensor, "device", None) and tensor.device.type != "cpu":
        return None
    ranges = ranges_from_tensors([tensor])
    if not ranges:
        return None
    return resident_bytes_ranges(ranges)


def is_file_backed(tensor) -> bool:
    """Checks whether a tensor is backed by a file mapping on the host.

    Returns True if the tensor's host storage is confirmed to be backed by a
    file on disk (e.g. via /proc/self/maps on Linux). Returns False if it is
    anonymous memory or if the backing cannot be determined (e.g. off Linux).
    """
    try:
        if getattr(tensor, "device", None) and tensor.device.type != "cpu":
            return False
        addr = tensor.data_ptr()
        length = tensor.numel() * tensor.element_size()
    except (RuntimeError, AttributeError):
        return False
    if not addr or length <= 0:
        return False
    if os.path.exists("/proc/self/maps"):
        try:
            with open("/proc/self/maps") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        start, end = (int(x, 16) for x in parts[0].split("-"))
                        if start <= addr < end:
                            return parts[4] != "0" and len(parts) >= 6 and not parts[5].startswith("[")
        except OSError:
            pass
    return False


def _clean_strays(dirname, basename):
    """Remove unlocked temporary files left behind by interrupted loads."""
    try:
        entries = os.listdir(dirname)
    except OSError:
        return
    prefix = basename + ".partial."
    for name in entries:
        if name.startswith(prefix):
            file_path = os.path.join(dirname, name)
            try:
                sfd = os.open(file_path, os.O_RDWR)
                try:
                    fcntl.flock(sfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os.remove(file_path)
                except (BlockingIOError, OSError):
                    pass
                finally:
                    os.close(sfd)
            except OSError:
                pass


def file_backed(path, length):
    """A uint8 tensor of `length` bytes whose storage is the file at
    `path`, memory-mapped shared: writes land in the page cache and reach
    the file, reads come from the page cache or the disk. A tensor placed
    this way costs no committed memory; the kernel keeps the hot pages
    resident and evicts the rest, which is the RAM-over-SSD tier of
    hierarchical placement. A complete file of the right size is reused.

    Returns (tensor, fresh, commit). If a complete file of the right size
    already exists at path, file_backed maps it and returns fresh=False.
    Otherwise it creates a temporary file next to path, locked so that no
    other process deletes it, and returns fresh=True. Fill the tensor,
    then call commit(), which flushes the data and renames the temporary
    file to path.
    """
    dirname = os.path.dirname(path) or "."
    basename = os.path.basename(path)
    os.makedirs(dirname, exist_ok=True)
    fresh = not (os.path.exists(path) and os.path.getsize(path) == length)
    if not fresh:
        _clean_strays(dirname, basename)
        return torch.from_file(path, shared=True, size=length, dtype=torch.uint8), False, lambda: None

    _clean_strays(dirname, basename)
    fd, tmp = tempfile.mkstemp(dir=dirname, prefix=basename + ".partial.")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.ftruncate(fd, length)
    tensor = torch.from_file(tmp, shared=True, size=length, dtype=torch.uint8)
    fin = weakref.finalize(tensor, os.close, fd)

    def commit():
        os.fsync(fd)
        try:
            os.replace(tmp, path)
        finally:
            fin()
        _clean_strays(dirname, basename)

    return tensor, True, commit


def _read_cas(path: str, length: int, buf: torch.Tensor | None = None) -> torch.Tensor:
    """Reads raw tensor bytes from a CAS entry and verifies the exact byte length."""
    if buf is None:
        buf = torch.empty(length, dtype=torch.uint8)
    with open(path, "rb") as f:
        if f.readinto(memoryview(buf.numpy())) != length:
            raise RuntimeError(f"cache entry {path} is short")
    return buf


def _write_cas(path: str | None, view: memoryview) -> None:
    """Writes raw tensor bytes atomically to a CAS entry when path is set."""
    if path is None:
        return
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=os.path.dirname(path) or ".", prefix=".cas.tmp.", delete=False
        ) as f:
            tmp_path = f.name
            f.write(view)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _decode_raw_tensor(buf: torch.Tensor, ref: Mapping[str, Any]) -> torch.Tensor:
    """Views a uint8 byte buffer as the tensor described by ref, repacking if tagged."""
    tensor = buf.view(DTYPES[ref["dtype"]]).view(ref["shape"])
    repack = ref.get("repack")
    if repack:
        tensor = repack_int4(tensor, repack)
    return tensor


def fetch_tensor(ref, files, cas_dir=None, mmap_dir=None, stop_event=None):
    """One tensor, read by range into a buffer allocated once.

    Large tensors are read as several concurrent ranges of the same
    buffer. With cas_dir set, bytes are also kept on disk under a
    content-derived key (for persistent volumes); warm reloads otherwise
    come from the engine keep-alive (digest reuse). With mmap_dir set,
    the buffer itself is a file there (see file_backed): the tensor is
    memory-mapped rather than held, and a file already complete from an
    earlier load is used without fetching.

    Returns (tensor, bytes_downloaded); 0 when served from the cache.
    """
    url = files[ref["file_sha256"]]["source"]
    length = ref["length"]
    key = tensor_key(ref)
    path = os.path.join(cas_dir, key) if cas_dir else None
    commit = lambda: None
    if mmap_dir:
        buf, fresh, commit = file_backed(os.path.join(mmap_dir, key), length)
        if not fresh:
            return buf.view(DTYPES[ref["dtype"]]).view(ref["shape"]), 0
    else:
        buf = torch.empty(length, dtype=torch.uint8)
    view = memoryview(buf.numpy())
    downloaded = 0
    if path is not None and os.path.exists(path):
        _read_cas(path, length, buf)
    else:
        parts = max(1, min(PART_WORKERS, -(-length // PART_BYTES)))
        if parts == 1:
            _read_range(url, ref["offset"], length, view, stop_event=stop_event)
        else:
            step = -(-length // parts)
            with ThreadPoolExecutor(max_workers=parts) as pool:
                futures = [pool.submit(_read_range, url, ref["offset"] + i * step,
                                       min(step, length - i * step), view[i * step:min(length, (i + 1) * step)],
                                       stop_event=stop_event)
                           for i in range(parts) if i * step < length]
                for f in futures:
                    f.result()
        downloaded = length
        _write_cas(path, view)
    commit()
    return _decode_raw_tensor(buf, ref), downloaded


def _coalesce_spans(
    ranges: Sequence[tuple[int, int, int]],
    max_span_bytes: int = COALESCE_MAX_SPAN,
    max_gap_bytes: int = COALESCE_MAX_GAP,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Sorts (start, end, idx) byte ranges and merges adjacent, nearby, or overlapping spans."""
    spans: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    for start, end, idx in sorted(ranges):
        if spans:
            span_start, span_end, parts = spans[-1]
            merged_end = max(span_end, end)
            if start - span_end <= max_gap_bytes and merged_end - span_start <= max_span_bytes:
                parts.append((start, end, idx))
                spans[-1] = (span_start, merged_end, parts)
                continue
        spans.append((start, end, [(start, end, idx)]))
    return spans


def fetch_tensors(
    refs: Sequence[Mapping[str, Any]],
    files: Mapping[str, Mapping[str, Any]],
    cas_dir: str | None = None,
    stop_event: Any = None,
    max_span: int = COALESCE_MAX_SPAN,
    max_gap: int = COALESCE_MAX_GAP,
) -> Iterator[tuple[int, torch.Tensor, int]]:
    """Fetches refs with coalesced per-URL range reads and yields (idx, tensor, bytes_downloaded)."""
    by_url: dict[str, list[tuple[int, int, int]]] = {}
    for idx, ref in enumerate(refs):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("load stopped")
        length = int(ref["length"])
        if length == 0:
            yield idx, torch.empty(ref["shape"], dtype=DTYPES[ref["dtype"]]), 0
            continue
        cas_path = os.path.join(cas_dir, tensor_key(ref)) if cas_dir else None
        if cas_path is not None and os.path.exists(cas_path):
            yield idx, _decode_raw_tensor(_read_cas(cas_path, length), ref), 0
            continue
        if length > PART_BYTES:
            yield (idx, *fetch_tensor(ref, files, cas_dir, stop_event=stop_event))
            continue
        url = str(files[ref["file_sha256"]]["source"])
        offset = int(ref["offset"])
        by_url.setdefault(url, []).append((offset, offset + length, idx))

    for url in sorted(by_url):
        for span_start, span_end, parts in _coalesce_spans(by_url[url], max_span, max_gap):
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("load stopped")
            span_len = span_end - span_start
            span_buf = torch.empty(span_len, dtype=torch.uint8)
            _read_range(url, span_start, span_len, memoryview(span_buf.numpy()), stop_event=stop_event)
            single = len(parts) == 1 and parts[0][0] == span_start and parts[0][1] == span_end
            if single:
                start, end, idx = parts[0]
                if cas_dir is not None:
                    _write_cas(os.path.join(cas_dir, tensor_key(refs[idx])), memoryview(span_buf.numpy()))
                # Pop from a 1-element list so the generator holds no reference across yield.
                holder = [span_buf]
                del span_buf
                yield idx, _decode_raw_tensor(holder.pop(), refs[idx]), end - start
                continue
            for start, end, idx in parts:
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("load stopped")
                length = end - start
                rel = start - span_start
                buf = span_buf[rel : rel + length].clone()
                if cas_dir is not None:
                    _write_cas(os.path.join(cas_dir, tensor_key(refs[idx])), memoryview(buf.numpy()))
                holder = [buf]
                del buf
                yield idx, _decode_raw_tensor(holder.pop(), refs[idx]), length
            del span_buf


def repack_int4(tensor: torch.Tensor, kind: str) -> torch.Tensor:
    """Converts AWQ or GPTQ v1 packed int32 weights or zero points into the canonical
    vxpu::int4_linear layout (little-endian nibbles along K for qweight and along N
    for qzeros, with raw unsigned zero points).
    """
    if kind == "gptq_v1_qzeros":
        # GPTQ v1 stores zero_point - 1 in each 4-bit nibble; add 1 to each nibble without
        # carry across nibbles, refusing values that would overflow 4 bits.
        lo_sum = (tensor & 0x0F0F0F0F) + 0x01010101
        hi_sum = ((tensor >> 4) & 0x0F0F0F0F) + 0x01010101
        if bool((((lo_sum | hi_sum) & 0x10101010) != 0).any().item()):
            raise ValueError("repack_int4: GPTQ v1 qzeros nibble 15 overflows 4-bit unsigned zero point")
        return (lo_sum | (hi_sum << 4)).contiguous()

    shifts = torch.arange(0, 32, 4, device=tensor.device, dtype=torch.int32)
    even = torch.arange(0, 16, 4, device=tensor.device, dtype=torch.int32)
    odd = torch.arange(16, 32, 4, device=tensor.device, dtype=torch.int32)
    awq_shifts = torch.stack((even, odd), dim=1).reshape(8)
    prefix = tensor.shape[:-2]

    if kind == "awq_qweight":
        k_dim = int(tensor.shape[-2])
        n_pack = int(tensor.shape[-1])
        if k_dim % 8 != 0:
            raise ValueError(f"repack_int4: awq_qweight K ({k_dim}) must be divisible by 8")
        if tensor.ndim > 2:
            # Repack leading slices individually so pre-stacked 3D expert banks avoid an 8x RAM spike.
            out = torch.empty((*prefix, k_dim // 8, n_pack * 8), dtype=torch.int32, device=tensor.device)
            for idx in range(int(tensor.shape[0])):
                out[idx].copy_(repack_int4(tensor[idx], kind))
            return out
        w_q = ((tensor.unsqueeze(-1) >> awq_shifts) & 0xF).reshape(k_dim // 8, 8, n_pack * 8)
        return torch.sum(w_q << shifts.view(8, 1), dim=-2, dtype=torch.int32).contiguous()

    if kind == "awq_qzeros":
        n_groups = int(tensor.shape[-2])
        n_pack = int(tensor.shape[-1])
        if tensor.ndim > 2:
            out = torch.empty((*prefix, n_groups, n_pack), dtype=torch.int32, device=tensor.device)
            for idx in range(int(tensor.shape[0])):
                out[idx].copy_(repack_int4(tensor[idx], kind))
            return out
        z_q = ((tensor.unsqueeze(-1) >> awq_shifts) & 0xF).reshape(n_groups, n_pack, 8)
        return torch.sum(z_q << shifts, dim=-1, dtype=torch.int32).contiguous()

    raise ValueError(f"repack_int4: unknown repack kind {kind!r}")


def _repacked_shape(shape: list[int], repack: str | None) -> list[int]:
    """Returns the tensor shape after applying repack_int4."""
    if repack == "awq_qweight":
        out = list(shape)
        out[-2] = out[-2] // 8
        out[-1] = out[-1] * 8
        return out
    return list(shape)


def fetch_stacked(
    spec: Mapping[str, Any],
    manifest_tensors: Mapping[str, Mapping[str, Any]],
    files: Mapping[str, Mapping[str, Any]],
    cas_dir: str | None = None,
    stop_event: Any = None,
    max_span: int = COALESCE_MAX_SPAN,
    max_gap: int = COALESCE_MAX_GAP,
) -> tuple[torch.Tensor, int]:
    """Assembles one parameter from several checkpoint tensors using coalesced range reads."""
    _fqn, tensor, downloaded = next(
        fetch_stacked_batch({"": spec}, manifest_tensors, files, cas_dir, stop_event, max_span, max_gap)
    )
    return tensor, downloaded


def fetch_stacked_batch(
    specs: Mapping[str, Mapping[str, Any]],
    manifest_tensors: Mapping[str, Mapping[str, Any]],
    files: Mapping[str, Mapping[str, Any]],
    cas_dir: str | None = None,
    stop_event: Any = None,
    max_span: int = COALESCE_MAX_SPAN,
    max_gap: int = COALESCE_MAX_GAP,
) -> Iterator[tuple[str, torch.Tensor, int]]:
    """Assembles stacked parameters in one coalesced pass, yielding each as soon as its parts arrive."""
    refs: list[Mapping[str, Any]] = []
    placements: list[tuple[int, int, int]] = []
    meta: list[tuple[str, list[int], torch.dtype, int, bool, str | None]] = []
    outs: list[torch.Tensor | None] = []
    remaining: list[int] = []
    downloaded: list[int] = []

    for spec_idx, (fqn, spec) in enumerate(specs.items()):
        rows, cat_dim = spec["parts"], int(spec["cat_dim"])
        stack, repack = bool(spec.get("stack", True)), spec.get("repack")
        first = manifest_tensors[rows[0][0]]
        row_shape = _repacked_shape(list(first["shape"]), repack)
        row_shape[cat_dim] = sum(
            _repacked_shape(list(manifest_tensors[n]["shape"]), repack)[cat_dim] for n in rows[0]
        )
        meta.append((fqn, ([len(rows)] if stack else []) + row_shape, DTYPES[first["dtype"]], cat_dim, stack, repack))
        outs.append(None)
        downloaded.append(0)
        count = 0
        for r, row in enumerate(rows):
            offset = 0
            for name in row:
                ref = manifest_tensors[name]
                refs.append(ref)
                placements.append((spec_idx, r, offset))
                count += 1
                offset += _repacked_shape(list(ref["shape"]), repack)[cat_dim]
        remaining.append(count)

    for idx, part, n in fetch_tensors(
        refs, files, cas_dir=cas_dir, stop_event=stop_event, max_span=max_span, max_gap=max_gap
    ):
        spec_idx, r, offset = placements[idx]
        fqn, out_shape, dtype, cat_dim, stack, repack = meta[spec_idx]
        out = outs[spec_idx]
        if out is None:
            out = outs[spec_idx] = torch.empty(out_shape, dtype=dtype)
        if repack:
            part = repack_int4(part, repack)
        (out[r] if stack else out).narrow(cat_dim, offset, part.shape[cat_dim]).copy_(part)
        downloaded[spec_idx] += n
        remaining[spec_idx] -= 1
        if remaining[spec_idx] == 0:
            outs[spec_idx] = None
            yield fqn, out, downloaded[spec_idx]


def derived_tensor(fqn, meta, config):
    """Recompute a config-derived tensor to the shape the graph expects.

    RoPE tables use transformers' own ROPE_INIT_FUNCTIONS registry,
    keyed by rope_type and (for hybrid-attention models) layer type —
    exact by construction. Embedding scales are sqrt(hidden).
    """
    text_config = (config.get_text_config()
                   if hasattr(config, "get_text_config") else config)
    shape = tuple(meta.shape)
    dtype = (meta.dtype if meta.dtype.is_floating_point
             else torch.float32)

    if "embed_scale" in fqn:
        hidden = text_config.hidden_size
        if "per_layer" in fqn and getattr(
                text_config, "hidden_size_per_layer_input", 0):
            hidden = text_config.hidden_size_per_layer_input
        return torch.full(shape or (1,), math.sqrt(hidden),
                          dtype=dtype).reshape(shape)

    # Mirror transformers' own rope init (modeling_rope_utils + the
    # per-model rotary modules): select the layer's rope_type, call the
    # registered init fn, and pass the exact kwargs transformers passes
    # (e.g. head_dim_key="global_head_dim" for Gemma 4 proportional
    # full-attention RoPE). Reproducing this rather than re-deriving
    # formulas keeps hybrid/partial-rotary models exact.
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    layer_type = None
    for candidate in ("sliding_attention", "full_attention"):
        if candidate in fqn:
            layer_type = candidate
    rope_params = getattr(text_config, "rope_parameters", None) or {}
    if layer_type and isinstance(rope_params.get(layer_type), dict):
        params = rope_params[layer_type]
    else:
        params = rope_params if isinstance(rope_params, dict) else {}
    rope_type = params.get("rope_type", "default")

    kwargs = {}
    if layer_type:
        kwargs["layer_type"] = layer_type
        if layer_type == "full_attention" and rope_type == "proportional":
            kwargs["head_dim_key"] = "global_head_dim"
    init_fn = ROPE_INIT_FUNCTIONS.get(rope_type)
    if init_fn is not None:
        inv_freq, _ = init_fn(text_config, **kwargs)
        want = shape[-1] if shape else inv_freq.numel()
        if inv_freq.numel() == want:
            return inv_freq.to(dtype).reshape(shape)
    # Fallback: plain geometric series over the dims the graph expects.
    length = shape[-1] if shape else 32
    theta = params.get("rope_theta",
                       getattr(text_config, "rope_theta", 10000.0))
    exponent = torch.arange(0, length, dtype=torch.float32) / max(length, 1)
    return (1.0 / (theta ** exponent)).to(dtype).reshape(shape)


def cpu_compat(exported):
    """Rewrite ops whose CPU kernels lack integer support.

    histc(int) has no CPU kernel; for integer inputs counted over
    [0, bins) it is exactly bincount (sliced to bins, cast back).
    Graphs from the forked transformers count in float off the GPU and
    need no rewrite; this remains for artifacts exported before that.
    """
    graph = exported.graph_module.graph
    replaced = 0
    for node in list(graph.nodes):
        if (node.op == "call_function"
                and str(node.target) == "aten.histc.default"):
            x, bins = node.args[0], node.args[1]
            val = x.meta.get("val") if hasattr(x, "meta") else None
            if val is not None and val.is_floating_point():
                continue  # float histc has a CPU kernel; leave the graph alone
            with graph.inserting_before(node):
                flat = graph.call_function(
                    torch.ops.aten.reshape.default, (x, [-1]))
                cast = graph.call_function(
                    torch.ops.aten._to_copy.default, (flat,),
                    {"dtype": torch.int64})
                counts = graph.call_function(
                    torch.ops.aten.bincount.default, (cast,),
                    {"minlength": bins})
                sliced = graph.call_function(
                    torch.ops.aten.slice.Tensor, (counts, 0, 0, bins))
                out = graph.call_function(
                    torch.ops.aten._to_copy.default, (sliced,),
                    {"dtype": torch.int32})
            node.replace_all_uses_with(out)
            graph.erase_node(node)
            replaced += 1
    exported.graph_module.recompile()
    return replaced


def strip_asserts(module: torch.nn.Module) -> int:
    """Remove _assert_tensor_metadata guard nodes.

    They are eager-mode sanity checks Dynamo cannot re-trace when
    compiling on CUDA, and ep.module() regenerates some in submodules —
    strip every graph in the tree.
    """
    removed = 0
    for _, sub in module.named_modules():
        if not hasattr(sub, "graph"):
            continue
        for node in list(sub.graph.nodes):
            if (node.op == "call_function"
                    and "_assert_tensor_metadata" in str(node.target)):
                sub.graph.erase_node(node)
                removed += 1
        sub.recompile()
    return removed


def move_exported_program(
    ep: torch.export.ExportedProgram,
    device: torch.device,
) -> torch.export.ExportedProgram:
    """Moves an ExportedProgram onto device without moving unused example inputs."""
    ep._example_inputs = None
    return move_to_device_pass(ep, device)


def load_program(graph_path, tensors, device, sharding=None):
    """Load an exported program or reuse an existing one. Place real tensors into it, and retarget them to the device."""
    if isinstance(graph_path, torch.export.ExportedProgram):
        exported = graph_path
    else:
        exported = torch.export.load(graph_path)

    def place(fqn, tensor):
        # The checkpoint's dtype may differ from the graph's parameter
        # dtype (Qwen stores fp8 block scales as bf16; transformers'
        # fp8 modules declare float32). Cast as from_pretrained would.
        expected = exported.state_dict.get(fqn, exported.constants.get(fqn))
        bytes_like = (torch.int8, torch.uint8)
        replaced = False
        if (isinstance(expected, torch.Tensor) and expected.dtype != tensor.dtype
                and expected.dtype in bytes_like and tensor.dtype in bytes_like):
            # Packed fp4 weights: the checkpoint says int8, the graph
            # keeps them as uint8 bytes. Same bytes, no cast.
            tensor = tensor.view(expected.dtype)
            replaced = True
        elif (isinstance(expected, torch.Tensor)
                and expected.dtype != tensor.dtype
                and expected.is_floating_point()
                and tensor.is_floating_point()):
            tensor = tensor.to(expected.dtype)
            replaced = True
        if replaced and sharding is not None:
            sharding.shard_tensor(fqn, tensor)
        if fqn in exported.state_dict:
            exported.state_dict[fqn] = torch.nn.Parameter(
                tensor, requires_grad=False)
        elif fqn in exported.constants:
            exported.constants[fqn] = tensor
        # A graph need not lift every artifact tensor (prefill vs
        # decode differ slightly); extras are simply unused here.

    for fqn, tensor in tensors.items():
        place(fqn, tensor)

    # Example inputs were recorded on meta; materialize placeholders so
    # the device pass can walk them.
    ex_args, ex_kwargs = exported.example_inputs
    fix = lambda t: (torch.zeros(t.shape, dtype=t.dtype)  # noqa: E731
                     if isinstance(t, torch.Tensor) and t.is_meta else t)
    exported._example_inputs = (
        tuple(fix(t) for t in ex_args),
        {k: fix(v) for k, v in ex_kwargs.items()})

    exported = move_to_device_pass(exported, device)
    if sharding is not None:
        placed_fqns = set(tensors)
        for table in (exported.state_dict, exported.constants):
            for fqn, val in table.items():
                if fqn not in placed_fqns and isinstance(val, torch.Tensor):
                    sharding.shard_tensor(fqn, val)
    if device == "cpu":
        cpu_compat(exported)
    return exported


def share_state(src_module, dst_module, state_fqns):
    """Alias state buffers so prefill and decode share one cache.

    move_to_device_pass copies tensors per program; re-point the decode
    module's state buffers at the prefill module's tensors.
    """
    src = dict(src_module.named_buffers())
    shared = 0
    for fqn in state_fqns:
        if fqn in src:
            parent, name = (fqn.rsplit(".", 1)
                            if "." in fqn else ("", fqn))
            dst_parent = (dst_module.get_submodule(parent)
                          if parent else dst_module)
            if name in dst_parent._buffers:
                dst_parent._buffers[name] = src[fqn]
                shared += 1
    return shared

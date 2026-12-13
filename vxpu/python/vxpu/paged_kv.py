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

"""Physical KV page pool and per-session block-table manager."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch

from . import rehydrate

DEFAULT_PAGE_SIZE: int = 16
DEFAULT_KV_POOL_TOKENS: int = 8192
MIN_POOL_PAGES: int = 2

_TORCH_TO_DTYPE_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
}


class KVPoolExhaustedError(RuntimeError):
    """Raised when the physical KV page pool lacks free pages for a request."""


def dtype_name_for(dtype: torch.dtype) -> str:
    """Returns the canonical binding.json dtype name for a torch floating dtype."""
    name = _TORCH_TO_DTYPE_NAME.get(dtype)
    if name is None:
        raise ValueError(f"paged_kv: unsupported KV dtype {dtype}")
    return name


def _require_pos_int(mapping: Mapping[str, Any], key: str) -> int:
    val = mapping.get(key)
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        raise ValueError(f"paged_kv: {key} must be a positive int, got {val!r}")
    return val


@dataclass(frozen=True, slots=True)
class PagedKVGeometry:
    """Model-level paged KV geometry recorded in binding.json."""

    page_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    dtype_name: str
    max_blocks: int
    max_position_embeddings: int

    @classmethod
    def from_model(
        cls,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        max_position_embeddings: int,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> "PagedKVGeometry":
        """Constructs validated paged KV geometry from model configuration values."""
        if page_size <= 0:
            raise ValueError(f"paged_kv: page_size must be positive, got {page_size}")
        if max_position_embeddings <= 0:
            raise ValueError(
                f"paged_kv: max_position_embeddings must be positive, got {max_position_embeddings}"
            )
        max_blocks = (max_position_embeddings + page_size - 1) // page_size
        return cls(
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            dtype_name=dtype_name_for(dtype),
            max_blocks=max_blocks,
            max_position_embeddings=max_position_embeddings,
        )

    @classmethod
    def from_binding(cls, binding: Mapping[str, Any]) -> "PagedKVGeometry":
        """Parses paged KV geometry from binding.json."""
        raw_obj = binding.get("paged_kv")
        if not isinstance(raw_obj, Mapping):
            raise ValueError("paged_kv: binding.json is missing paged_kv geometry")
        raw = cast(Mapping[str, Any], raw_obj)
        page_size = _require_pos_int(raw, "page_size")
        num_layers = _require_pos_int(raw, "num_layers")
        num_kv_heads = _require_pos_int(raw, "num_kv_heads")
        head_dim = _require_pos_int(raw, "head_dim")
        max_blocks = _require_pos_int(raw, "max_blocks")
        max_pos = _require_pos_int(binding, "max_position_embeddings")
        dtype_raw = raw.get("dtype")
        if not isinstance(dtype_raw, str) or dtype_raw not in rehydrate.DTYPES:
            raise ValueError(f"paged_kv: unsupported dtype {dtype_raw!r} in binding.json")
        expected_blocks = (max_pos + page_size - 1) // page_size
        if max_blocks != expected_blocks:
            raise ValueError(
                f"paged_kv: max_blocks ({max_blocks}) does not match "
                f"ceil({max_pos}/{page_size}) ({expected_blocks})"
            )
        return cls(
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=rehydrate.DTYPES[dtype_raw],
            dtype_name=dtype_raw,
            max_blocks=max_blocks,
            max_position_embeddings=max_pos,
        )

    def to_binding(self) -> dict[str, Any]:
        """Serializes the paged_kv section for binding.json."""
        return {
            "page_size": self.page_size,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "dtype": self.dtype_name,
            "max_blocks": self.max_blocks,
        }

    def bytes_per_page(self) -> int:
        """Returns the exact byte cost of one physical page (K and V across all layers)."""
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.page_size
            * self.head_dim
            * self.dtype.itemsize
        )

    def default_num_pages(self) -> int:
        """Returns a simple fallback pool size when no explicit page count is supplied."""
        fallback_blocks = (DEFAULT_KV_POOL_TOKENS + self.page_size - 1) // self.page_size
        return max(MIN_POOL_PAGES, min(self.max_blocks, fallback_blocks))


@dataclass(slots=True)
class SessionPages:
    """Per-session physical page list and fixed-shape device block table."""

    block_table: torch.Tensor
    pages: list[int]


class PagedKVPool:
    """Fixed-shape physical KV page pool shared across sessions on one device."""

    def __init__(
        self,
        geom: PagedKVGeometry,
        num_pages: int,
        device: str | torch.device,
    ) -> None:
        if num_pages < MIN_POOL_PAGES:
            raise ValueError(
                f"paged_kv: kv_pool_pages must be at least {MIN_POOL_PAGES}, got {num_pages}"
            )
        self.geom: PagedKVGeometry = geom
        self.num_pages: int = num_pages
        self.device: torch.device = torch.device(device)
        pool_shape = (
            geom.num_layers,
            num_pages,
            geom.num_kv_heads,
            geom.page_size,
            geom.head_dim,
        )
        self.k_pool: torch.Tensor = torch.zeros(pool_shape, dtype=geom.dtype, device=self.device)
        self.v_pool: torch.Tensor = torch.zeros(pool_shape, dtype=geom.dtype, device=self.device)
        if self.device.type == "cuda":
            dynamo: Any = getattr(torch, "_dynamo")
            dynamo.mark_static_address(self.k_pool)
            dynamo.mark_static_address(self.v_pool)
        self._free_pages: list[int] = list(range(num_pages - 1, -1, -1))

    @property
    def free_pages(self) -> int:
        """Number of unallocated physical pages currently available."""
        return len(self._free_pages)

    @property
    def allocated_pages(self) -> int:
        """Number of physical pages currently held by active sessions."""
        return self.num_pages - len(self._free_pages)

    @property
    def max_capacity_tokens(self) -> int:
        """Maximum tokens a single session can hold in this pool."""
        return min(self.geom.max_position_embeddings, self.num_pages * self.geom.page_size)

    def blocks_for_tokens(self, num_tokens: int) -> int:
        """Returns the number of logical pages required to store num_tokens."""
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.geom.page_size - 1) // self.geom.page_size

    def new_session(self) -> SessionPages:
        """Creates an empty session block table without allocating physical pages."""
        block_table = torch.full(
            (1, self.geom.max_blocks),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        return SessionPages(block_table=block_table, pages=[])

    def try_ensure_tokens(self, session: SessionPages, num_tokens: int) -> bool:
        """Allocates pages on demand for num_tokens and updates session.block_table in place."""
        if num_tokens <= 0:
            return True
        if num_tokens > self.geom.max_position_embeddings:
            return False
        needed = self.blocks_for_tokens(num_tokens)
        have = len(session.pages)
        if needed <= have:
            return True
        extra = needed - have
        if extra > len(self._free_pages):
            return False
        new_pages = [self._free_pages.pop() for _ in range(extra)]
        session.pages.extend(new_pages)
        src = torch.tensor(new_pages, dtype=torch.int32, device=self.device)
        session.block_table[0, have:needed].copy_(src)
        return True

    def ensure_tokens(self, session: SessionPages, num_tokens: int) -> None:
        """Allocates pages for num_tokens or raises KVPoolExhaustedError."""
        if not self.try_ensure_tokens(session, num_tokens):
            needed = self.blocks_for_tokens(num_tokens)
            extra = max(0, needed - len(session.pages))
            raise KVPoolExhaustedError(
                f"KV page pool exhausted: need {extra} more page(s) for {num_tokens} tokens "
                f"(free={len(self._free_pages)}, total={self.num_pages}, "
                f"page_size={self.geom.page_size})"
            )

    def prepare_prefill(self, session: SessionPages, total_len: int) -> None:
        """Transactionally adjusts session page allocation for a prefill of total_len tokens."""
        if total_len > self.geom.max_position_embeddings:
            raise KVPoolExhaustedError(
                f"prompt length ({total_len} tokens) exceeds model max_position_embeddings "
                f"({self.geom.max_position_embeddings} tokens)"
            )
        needed = self.blocks_for_tokens(total_len)
        have = len(session.pages)
        if needed > have and (needed - have) > len(self._free_pages):
            raise KVPoolExhaustedError(
                f"KV page pool exhausted: prompt of {total_len} tokens needs {needed - have} "
                f"more page(s), only {len(self._free_pages)} of {self.num_pages} free"
            )
        if needed < have:
            self.release_excess(session, total_len)
        self.ensure_tokens(session, total_len)

    def release_excess(self, session: SessionPages, num_tokens: int) -> None:
        """Releases any physical pages beyond the blocks required for num_tokens."""
        keep = self.blocks_for_tokens(max(0, num_tokens))
        if keep >= len(session.pages):
            return
        freed = session.pages[keep:]
        del session.pages[keep:]
        session.block_table[0, keep:].fill_(-1)
        self._free_pages.extend(reversed(freed))

    def release_all(self, session: SessionPages) -> None:
        """Returns all physical pages held by session back to the free pool."""
        self.release_excess(session, 0)

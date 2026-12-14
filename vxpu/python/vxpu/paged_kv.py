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

"""Physical GPU KV page pool and per-session block-table management."""

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict, cast

import torch

from . import plan_pb2

DEFAULT_PAGE_SIZE: int = 16
MIN_POOL_PAGES: int = 2
DEFAULT_FALLBACK_MAX_PAGES: int = 512

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class PagedKVSpec(TypedDict):
    """Paged KV cache geometry recorded in binding.json."""

    page_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    max_blocks: int


class KVPoolExhaustedError(RuntimeError):
    """Raised when the physical KV page pool cannot satisfy a page allocation."""


def _require_positive_int(raw: Mapping[str, Any], key: str) -> int:
    val = raw.get(key)
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        raise ValueError(f"paged_kv.{key} must be a positive integer, got {val!r}")
    return val


def parse_paged_kv_spec(raw: Mapping[str, Any]) -> PagedKVSpec:
    """Validates and normalizes a binding.json paged_kv geometry entry."""
    dtype = raw.get("dtype")
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError(f"paged_kv.dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
    return PagedKVSpec(
        page_size=_require_positive_int(raw, "page_size"),
        num_layers=_require_positive_int(raw, "num_layers"),
        num_kv_heads=_require_positive_int(raw, "num_kv_heads"),
        head_dim=_require_positive_int(raw, "head_dim"),
        dtype=dtype,
        max_blocks=_require_positive_int(raw, "max_blocks"),
    )


def resolve_pool_pages(
    spec: PagedKVSpec,
    requested: int | None,
    plan_pool: plan_pb2.KVPagePoolPlan | None = None,
) -> int:
    """Resolves the physical KV page count from PlanFile, an explicit override, or a fallback."""
    if plan_pool is not None:
        if plan_pool.num_pages < MIN_POOL_PAGES:
            raise ValueError(
                f"PlanFile kv_page_pool.num_pages must be at least {MIN_POOL_PAGES}, "
                f"got {plan_pool.num_pages}"
            )
        if plan_pool.page_size > 0 and plan_pool.page_size != spec["page_size"]:
            raise ValueError(
                f"PlanFile kv_page_pool.page_size ({plan_pool.page_size}) does not match "
                f"artifact paged_kv.page_size ({spec['page_size']})"
            )
        if requested is not None and requested != plan_pool.num_pages:
            raise ValueError(
                f"PlanFile kv_page_pool.num_pages ({plan_pool.num_pages}) conflicts with "
                f"VXPU_KV_POOL_PAGES ({requested})"
            )
        return int(plan_pool.num_pages)
    if requested is not None:
        if requested < MIN_POOL_PAGES:
            raise ValueError(
                f"kv_pool_pages must be at least {MIN_POOL_PAGES}, got {requested}"
            )
        return requested
    return max(MIN_POOL_PAGES, min(spec["max_blocks"], DEFAULT_FALLBACK_MAX_PAGES))


def resolve_plan_kv_pool(
    plan_file: plan_pb2.PlanFile | None,
    binding: Mapping[str, Any],
    requested: int | None,
) -> tuple[PagedKVSpec | None, int | None]:
    """Validates PlanFile.kv_page_pool against binding.json and returns (spec, num_pages)."""
    paged_raw = binding.get("paged_kv")
    plan_pool: plan_pb2.KVPagePoolPlan | None = None
    if plan_file is not None and plan_file.HasField("kv_page_pool"):
        plan_pool = plan_file.kv_page_pool
    if not isinstance(paged_raw, Mapping):
        if plan_pool is not None:
            raise ValueError(
                "PlanFile specifies kv_page_pool, but the artifact does not use paged KV cache"
            )
        return None, None
    spec = parse_paged_kv_spec(cast(Mapping[str, Any], paged_raw))
    num_pages = resolve_pool_pages(spec, requested, plan_pool=plan_pool)
    return spec, num_pages


class KVPagePool:
    """Manages fixed-address physical KV page tensors and in-place block_table updates."""

    def __init__(self, spec: PagedKVSpec, num_pages: int, device: str) -> None:
        if num_pages < MIN_POOL_PAGES:
            raise ValueError(
                f"KVPagePool requires at least {MIN_POOL_PAGES} pages, got {num_pages}"
            )
        self.spec: PagedKVSpec = spec
        self.num_pages: int = num_pages
        self.page_size: int = spec["page_size"]
        self.max_blocks: int = spec["max_blocks"]
        self.device: str = device
        dtype = _DTYPES[spec["dtype"]]

        pool_shape = (
            spec["num_layers"],
            num_pages,
            spec["num_kv_heads"],
            self.page_size,
            spec["head_dim"],
        )
        self.k_pool: torch.Tensor = torch.zeros(pool_shape, dtype=dtype, device=device)
        self.v_pool: torch.Tensor = torch.zeros(pool_shape, dtype=dtype, device=device)
        self.block_table: torch.Tensor = torch.full(
            (1, self.max_blocks), -1, dtype=torch.int32, device=device
        )
        if str(device).startswith("cuda"):
            torch._dynamo.mark_static_address(self.k_pool)  # pyright: ignore[reportPrivateUsage]
            torch._dynamo.mark_static_address(self.v_pool)  # pyright: ignore[reportPrivateUsage]
            torch._dynamo.mark_static_address(self.block_table)  # pyright: ignore[reportPrivateUsage]
        self._free_pages: list[int] = list(range(num_pages - 1, -1, -1))

    @property
    def free_pages(self) -> int:
        """Returns the number of currently unallocated physical pages."""
        return len(self._free_pages)

    def blocks_needed(self, num_tokens: int) -> int:
        """Returns the number of logical KV pages required to hold num_tokens positions."""
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.page_size - 1) // self.page_size

    def can_allocate(self, session_pages: Sequence[int], num_tokens: int) -> bool:
        """Reports whether the pool can grow session_pages to cover num_tokens positions."""
        needed = self.blocks_needed(num_tokens)
        if needed > self.max_blocks:
            return False
        missing = needed - len(session_pages)
        return missing <= 0 or missing <= len(self._free_pages)

    def bind(self, session_pages: Sequence[int]) -> None:
        """Copies session_pages into block_table in place without changing tensor addresses."""
        host = torch.full((self.max_blocks,), -1, dtype=torch.int32)
        if session_pages:
            host[: len(session_pages)] = torch.tensor(session_pages, dtype=torch.int32)
        self.block_table[0].copy_(host)

    def ensure_capacity(self, session_pages: list[int], num_tokens: int) -> None:
        """Allocates physical pages on demand for num_tokens and updates block_table in place."""
        needed = self.blocks_needed(num_tokens)
        if needed > self.max_blocks:
            raise ValueError(
                f"requested {num_tokens} tokens ({needed} pages) exceeds block_table capacity "
                f"({self.max_blocks} pages)"
            )
        have = len(session_pages)
        missing = needed - have
        if missing <= 0:
            return
        if missing > len(self._free_pages):
            raise KVPoolExhaustedError(
                f"KV page pool exhausted: need {missing} more page(s) for {num_tokens} tokens, "
                f"only {len(self._free_pages)} of {self.num_pages} page(s) free"
            )
        allocated = [self._free_pages.pop() for _ in range(missing)]
        session_pages.extend(allocated)
        if missing == 1:
            self.block_table[0, have] = allocated[0]
        else:
            self.block_table[0, have:needed].copy_(
                torch.tensor(allocated, dtype=torch.int32)
            )

    def trim(self, session_pages: list[int], keep_tokens: int) -> None:
        """Releases trailing pages beyond keep_tokens back to the pool."""
        keep_blocks = self.blocks_needed(keep_tokens)
        have = len(session_pages)
        if keep_blocks >= have:
            return
        released = session_pages[keep_blocks:]
        del session_pages[keep_blocks:]
        self._free_pages.extend(reversed(released))
        self.block_table[0, keep_blocks:have].fill_(-1)

    def release(self, session_pages: list[int], *, active: bool) -> None:
        """Returns all pages owned by a session back to the free pool."""
        if session_pages:
            self._free_pages.extend(reversed(session_pages))
            session_pages.clear()
        if active:
            self.block_table.fill_(-1)

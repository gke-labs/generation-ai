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

"""Decorators for marking and gating GPU/CUDA/Triton unit tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar
import unittest

import torch

from . import triton_ops

GPU_TEST_ATTR = "_vxpu_requires_gpu"

_FT = TypeVar("_FT", bound=Callable[..., Any])


def _mark_gpu(target: _FT) -> _FT:
    setattr(target, GPU_TEST_ATTR, True)
    return target


def gpu_test(target: _FT) -> _FT:
    """Marks a dual-mode TestCase class or method so GPU CI runs its CUDA path."""
    return _mark_gpu(target)


def requires_cuda(target: _FT) -> _FT:
    """Marks a TestCase class or method as GPU-only and skips it when CUDA is unavailable."""
    wrapped = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")(target)
    return _mark_gpu(wrapped)


def requires_cuda_triton(target: _FT) -> _FT:
    """Marks a TestCase class or method as GPU-only and skips it without CUDA and Triton."""
    triton_mod: Any = triton_ops
    available = torch.cuda.is_available() and bool(triton_mod.available())
    wrapped = unittest.skipUnless(available, "needs CUDA and Triton")(target)
    return _mark_gpu(wrapped)

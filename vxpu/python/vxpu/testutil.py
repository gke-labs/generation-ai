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

"""Decorators that mark GPU-exercising unittest classes and methods.

The CI test runner inspects `GPU_TEST_ATTR` to select only GPU-exercising tests
on GPU runners with `--gpu-only`. On CPU runners, `--require-skipped-gpu`
verifies that every test skipped for CUDA, GPU, or Triton carries this marker.
"""

from collections.abc import Callable
from typing import Any, TypeVar
import unittest

GPU_TEST_ATTR: str = "_vxpu_gpu_test"

T = TypeVar("T", bound=Callable[..., Any])


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _triton_available() -> bool:
    try:
        from . import triton_ops
    except ImportError:
        return False
    return bool(triton_ops.available())


def gpu_test(target: T) -> T:
    """Marks a TestCase class or test method to run under `test_runner.py --gpu-only`.

    Use this decorator directly for dual-mode tests that exercise a CPU path on
    CPU and a CUDA path when CUDA is available.
    """
    setattr(target, GPU_TEST_ATTR, True)
    return target


def requires_cuda(target: T) -> T:
    """Marks a TestCase class or test method as a GPU test and skips it without CUDA."""
    decorated = unittest.skipUnless(_cuda_available(), "requires CUDA")(target)
    setattr(decorated, GPU_TEST_ATTR, True)
    return decorated


def requires_cuda_triton(target: T) -> T:
    """Marks a TestCase class or test method as a GPU test and skips it without CUDA and Triton."""
    decorated = unittest.skipUnless(
        _cuda_available() and _triton_available(),
        "requires CUDA and Triton",
    )(target)
    setattr(decorated, GPU_TEST_ATTR, True)
    return decorated

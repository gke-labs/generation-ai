#!/usr/bin/env python3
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

"""Test runner that prints each test as it starts, filters GPU tests, and checks skips."""

import sys
from typing import TYPE_CHECKING, Any
import unittest

GPU_TEST_ATTR: str = "_vxpu_gpu_test"
_GPU_SKIP_KEYWORDS: tuple[str, ...] = ("cuda", "gpu", "triton")

if TYPE_CHECKING:
    _BaseResult = unittest.TextTestResult[Any]
else:
    _BaseResult = unittest.TextTestResult


def is_gpu_skip_reason(reason: str) -> bool:
    """Returns True when a skip reason indicates a GPU, CUDA, or Triton requirement."""
    lower = reason.lower()
    return any(keyword in lower for keyword in _GPU_SKIP_KEYWORDS)


def is_load_failure(test: unittest.case.TestCase) -> bool:
    """Returns True when unittest wrapped a discovery or import failure."""
    return type(test).__module__ == "unittest.loader"


def is_gpu_test(test: unittest.case.TestCase) -> bool:
    """Returns True when a TestCase class or test method is marked as a GPU test."""
    test_cls = type(test)
    if bool(getattr(test_cls, GPU_TEST_ATTR, False)):
        return True
    method_name = getattr(test, "_testMethodName", None)
    if isinstance(method_name, str):
        method = getattr(test_cls, method_name, None)
        if bool(getattr(method, GPU_TEST_ATTR, False)):
            return True
    return False


def filter_gpu_suite(suite: unittest.TestSuite) -> tuple[unittest.TestSuite, int, int]:
    """Filters a TestSuite to GPU-marked tests and load failures.

    Returns a tuple of (filtered_suite, selected_count, total_count).
    """
    filtered = unittest.TestSuite()
    selected = 0
    total = 0
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            sub_filtered, sub_selected, sub_total = filter_gpu_suite(item)
            total += sub_total
            if sub_selected > 0:
                filtered.addTest(sub_filtered)
                selected += sub_selected
        else:
            total += 1
            if is_load_failure(item) or is_gpu_test(item):
                filtered.addTest(item)
                selected += 1
    return filtered, selected, total


class SummaryTextTestResult(_BaseResult):
    """Test result class that flushes test starts and reports skipped tests."""

    def startTest(self, test: unittest.case.TestCase) -> None:
        super().startTest(test)
        self.stream.flush()
        sys.stdout.flush()
        sys.stderr.flush()

    def printErrors(self) -> None:
        super().printErrors()
        if self.skipped:
            self.stream.writeln()
            self.stream.writeln("=" * 70)
            self.stream.writeln(f"Summary of skipped tests ({len(self.skipped)}):")
            self.stream.writeln("=" * 70)
            for test, reason in self.skipped:
                self.stream.writeln(f"  {test.id()}: {reason}")
            self.stream.writeln()
            self.stream.flush()


class SummaryTextTestRunner(unittest.TextTestRunner):
    """Text test runner that uses SummaryTextTestResult and optionally filters GPU tests."""

    resultclass = SummaryTextTestResult
    gpu_only: bool = False

    def run(self, test: unittest.TestSuite | unittest.case.TestCase) -> _BaseResult:
        if self.gpu_only:
            suite = test if isinstance(test, unittest.TestSuite) else unittest.TestSuite([test])
            test, selected, total = filter_gpu_suite(suite)
            self.stream.writeln(
                f"Selected {selected} GPU test(s) out of {total} discovered test(s) "
                f"(excluded {total - selected} CPU-only test(s))."
            )
            self.stream.flush()
        return super().run(test)


class GPUOnlyTextTestRunner(SummaryTextTestRunner):
    """Text test runner that executes only GPU-marked tests and load failures."""

    gpu_only: bool = True


def main(argv: list[str] | None = None) -> None:
    """Discovers and runs tests, applying optional GPU filtering and skip checks."""
    if argv is None:
        argv = sys.argv[1:]

    gpu_only = False
    fail_on_skip = False
    require_skipped_gpu = False
    unittest_argv: list[str] = []
    for arg in argv:
        if arg == "--gpu-only":
            gpu_only = True
        elif arg == "--fail-on-skip":
            fail_on_skip = True
        elif arg == "--require-skipped-gpu":
            require_skipped_gpu = True
        else:
            unittest_argv.append(arg)

    args: list[str]
    if not unittest_argv:
        args = ["discover", "-s", "vxpu/python", "-p", "*_test.py", "-v"]
    elif unittest_argv[0] not in ("discover", "-h", "--help") and any(
        a in ("-s", "-p", "-t") for a in unittest_argv
    ):
        args = ["discover", "-s", "vxpu/python"] + unittest_argv
    else:
        args = unittest_argv

    runner_cls: type[unittest.TextTestRunner] = (
        GPUOnlyTextTestRunner if gpu_only else SummaryTextTestRunner
    )
    prog = unittest.TestProgram(
        module=None,
        argv=[sys.argv[0]] + args,
        testRunner=runner_cls,
        exit=False,
    )
    ok = prog.result.wasSuccessful()
    if gpu_only and prog.result.testsRun == 0 and not prog.result.skipped:
        sys.stderr.write("Error: --gpu-only selected 0 tests.\n")
        ok = False
    if fail_on_skip and prog.result.skipped:
        sys.stderr.write(
            f"Error: {len(prog.result.skipped)} test(s) skipped under --fail-on-skip:\n"
        )
        for test, reason in prog.result.skipped:
            sys.stderr.write(f"  {test.id()}: {reason}\n")
        ok = False
    if require_skipped_gpu and prog.result.skipped:
        unmarked = [
            (test, reason)
            for test, reason in prog.result.skipped
            if is_gpu_skip_reason(reason) and not is_gpu_test(test)
        ]
        if unmarked:
            sys.stderr.write(
                "Error: GPU-related skipped test(s) are not marked as GPU tests and would not run in test-vxpu-gpu:\n"
            )
            for test, reason in unmarked:
                sys.stderr.write(f"  {test.id()}: {reason}\n")
            sys.stderr.write(
                "Mark GPU-requiring tests with @requires_cuda, @requires_cuda_triton, "
                "or @gpu_test from vxpu.testutil.\n"
            )
            ok = False
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

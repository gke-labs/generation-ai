#!/usr/bin/env python3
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

"""Test runner with GPU test filtering and skip-policy enforcement."""

from __future__ import annotations

import argparse
import re
import sys
from typing import TYPE_CHECKING, Any
import unittest

if TYPE_CHECKING:
    _BaseResult = unittest.TextTestResult[Any]
else:
    _BaseResult = unittest.TextTestResult

GPU_TEST_ATTR = "_vxpu_requires_gpu"
_GPU_SKIP_REASON_RE = re.compile(r"(?<![a-z0-9])(cuda|gpu|triton)(?![a-z0-9])", re.IGNORECASE)


def _failed_test_type() -> type[unittest.TestCase] | None:
    cls: object = getattr(unittest.loader, "_FailedTest", None)
    return cls if isinstance(cls, type) and issubclass(cls, unittest.TestCase) else None


_FAILED_TEST_TYPE = _failed_test_type()


def is_load_failure(test: unittest.TestCase) -> bool:
    """Returns True if test represents a unittest discovery or import failure."""
    return _FAILED_TEST_TYPE is not None and isinstance(test, _FAILED_TEST_TYPE)


def is_gpu_skip_reason(reason: str) -> bool:
    """Returns True if a unittest skip reason names CUDA, GPU, or Triton."""
    return _GPU_SKIP_REASON_RE.search(reason) is not None


def _resolve_setup_class(test: unittest.TestCase) -> type[object] | None:
    desc = test.id()
    if not (desc.startswith("setUpClass (") and desc.endswith(")")):
        return None
    parts = desc[len("setUpClass (") : -1].split(".")
    for i in range(len(parts) - 1, 0, -1):
        obj: object = sys.modules.get(".".join(parts[:i]))
        for attr in parts[i:]:
            obj = getattr(obj, attr, None) if obj is not None else None
        if isinstance(obj, type):
            return obj
    return None


def is_gpu_test(test: unittest.TestCase) -> bool:
    """Returns True if test or its TestCase class carries the GPU test marker."""
    if is_load_failure(test):
        return False
    setup_cls = _resolve_setup_class(test)
    if setup_cls is not None:
        return any(bool(getattr(c, GPU_TEST_ATTR, False)) for c in setup_cls.__mro__)
    method_name = str(getattr(test, "_testMethodName", ""))
    method_obj: object = getattr(type(test), method_name, None) if method_name else None
    if bool(getattr(method_obj, GPU_TEST_ATTR, False)):
        return True
    return any(bool(getattr(c, GPU_TEST_ATTR, False)) for c in type(test).__mro__)


def test_module_name(test: unittest.TestCase) -> str:
    """Returns the dotted Python module name that defines test."""
    setup_cls = _resolve_setup_class(test)
    if setup_cls is not None:
        return setup_cls.__module__
    return type(test).__module__


def _parse_module_list(values: list[str] | None) -> frozenset[str]:
    if not values:
        return frozenset()
    modules = frozenset(m.strip() for v in values for m in v.split(",") if m.strip())
    if not modules:
        raise ValueError("module filter must name at least one module")
    return modules


def iter_tests(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    """Flattens a unittest.TestSuite into its leaf TestCase instances in order."""
    out: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            out.extend(iter_tests(item))
        else:
            out.append(item)
    return out


class SummaryTextTestResult(_BaseResult):
    """Test result that flushes test starts, summarizes skips, and enforces skip policies."""

    fail_on_skip: bool = False
    require_skipped_gpu: bool = False

    def __init__(self, stream: Any, descriptions: bool, verbosity: int) -> None:
        super().__init__(stream, descriptions, verbosity)
        self.policy_errors: list[str] = []

    def startTest(self, test: unittest.case.TestCase) -> None:
        super().startTest(test)
        self.stream.flush()
        sys.stdout.flush()
        sys.stderr.flush()

    def stopTestRun(self) -> None:
        super().stopTestRun()
        if self.fail_on_skip and self.skipped:
            details = "\n".join(f"  {test.id()}: {reason}" for test, reason in self.skipped)
            self.policy_errors.append(f"--fail-on-skip rejected {len(self.skipped)} skipped test(s):\n{details}")
        if self.require_skipped_gpu and self.skipped:
            unmarked = [
                f"  {test.id()}: {reason}"
                for test, reason in self.skipped
                if is_gpu_skip_reason(reason) and not is_gpu_test(test)
            ]
            if unmarked:
                details = "\n".join(unmarked)
                self.policy_errors.append(
                    f"--require-skipped-gpu found unmarked CUDA/GPU/Triton skipped test(s):\n{details}"
                )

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
        if self.policy_errors:
            self.stream.writeln()
            self.stream.writeln("=" * 70)
            self.stream.writeln("Test runner policy violations:")
            self.stream.writeln("=" * 70)
            for err in self.policy_errors:
                self.stream.writeln(err)
            self.stream.writeln()
        self.stream.flush()

    def wasSuccessful(self) -> bool:
        return super().wasSuccessful() and not self.policy_errors


class SummaryTextTestRunner(unittest.TextTestRunner):
    """Text test runner with optional module/GPU filtering and skip enforcement."""

    resultclass = SummaryTextTestResult
    gpu_only: bool = False
    fail_on_skip: bool = False
    require_skipped_gpu: bool = False
    include_modules: frozenset[str] = frozenset()
    exclude_modules: frozenset[str] = frozenset()

    def _makeResult(self) -> SummaryTextTestResult:
        result = SummaryTextTestResult(self.stream, self.descriptions, self.verbosity)
        result.fail_on_skip = self.fail_on_skip
        result.require_skipped_gpu = self.require_skipped_gpu
        return result

    def run(self, test: unittest.TestSuite | unittest.TestCase) -> _BaseResult:
        if not self.gpu_only and not self.include_modules and not self.exclude_modules:
            return super().run(test)

        suite = test if isinstance(test, unittest.TestSuite) else unittest.TestSuite([test])
        kept: list[unittest.TestCase] = []
        selected = 0
        excluded = 0
        load_failures = 0
        seen_modules: set[str] = set()
        for case in iter_tests(suite):
            if is_load_failure(case):
                kept.append(case)
                load_failures += 1
                continue
            mod = test_module_name(case)
            seen_modules.add(mod)
            if self.include_modules and mod not in self.include_modules:
                excluded += 1
                continue
            if self.exclude_modules and mod in self.exclude_modules:
                excluded += 1
                continue
            if self.gpu_only and not is_gpu_test(case):
                excluded += 1
                continue
            kept.append(case)
            selected += 1

        total = selected + excluded
        extra = f", {load_failures} load failure(s) retained" if load_failures else ""
        if self.gpu_only:
            self.stream.writeln(
                f"GPU test filter: selected {selected} of {total} discovered tests "
                f"({excluded} CPU-only excluded{extra})"
            )
        else:
            self.stream.writeln(
                f"Module test filter: selected {selected} of {total} discovered tests ({excluded} excluded{extra})"
            )
        self.stream.flush()

        if load_failures == 0:
            policy_errors: list[str] = []
            missing_include = sorted(self.include_modules - seen_modules)
            if missing_include:
                policy_errors.append(
                    f"--include-modules matched no discovered tests for: {', '.join(missing_include)}"
                )
            missing_exclude = sorted(self.exclude_modules - seen_modules)
            if missing_exclude:
                policy_errors.append(
                    f"--exclude-modules matched no discovered tests for: {', '.join(missing_exclude)}"
                )
            if selected == 0:
                if self.gpu_only:
                    policy_errors.append(f"--gpu-only selected 0 GPU tests out of {total} discovered tests")
                else:
                    policy_errors.append(f"module filter selected 0 tests out of {total} discovered tests")
            if policy_errors:
                result = self._makeResult()
                result.policy_errors.extend(policy_errors)
                result.printErrors()
                self.stream.writeln(f"FAILED (policy violations={len(policy_errors)})")
                self.stream.flush()
                return result

        return super().run(unittest.TestSuite(kept))


def main(argv: list[str] | None = None) -> None:
    """Discovers and runs tests, printing a summary of skipped tests at the end."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu-only", action="store_true", help="Run only GPU-marked tests.")
    parser.add_argument("--fail-on-skip", action="store_true", help="Fail if any executed test skips.")
    parser.add_argument(
        "--require-skipped-gpu",
        action="store_true",
        help="Fail if any test skips for CUDA, GPU, or Triton without a GPU test decorator.",
    )
    parser.add_argument(
        "--include-modules",
        action="append",
        help="Comma-separated dotted module names to include.",
    )
    parser.add_argument(
        "--exclude-modules",
        action="append",
        help="Comma-separated dotted module names to exclude.",
    )
    opts, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    try:
        parsed_include = _parse_module_list(opts.include_modules)
        parsed_exclude = _parse_module_list(opts.exclude_modules)
    except ValueError as exc:
        parser.error(str(exc))
    if parsed_include and parsed_exclude:
        parser.error("--include-modules and --exclude-modules cannot be used together")

    if not remaining:
        args = ["discover", "-s", "vxpu/python", "-p", "*_test.py", "-v"]
    elif remaining[0] not in ("discover", "-h", "--help") and any(a in ("-s", "-p", "-t") for a in remaining):
        args = ["discover", "-s", "vxpu/python"] + list(remaining)
    else:
        args = list(remaining)

    class _ConfiguredRunner(SummaryTextTestRunner):
        gpu_only = bool(opts.gpu_only)
        fail_on_skip = bool(opts.fail_on_skip)
        require_skipped_gpu = bool(opts.require_skipped_gpu)
        include_modules = parsed_include
        exclude_modules = parsed_exclude

    prog = unittest.TestProgram(
        module=None,
        argv=[sys.argv[0]] + args,
        testRunner=_ConfiguredRunner,
        exit=False,
    )
    if not prog.result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()

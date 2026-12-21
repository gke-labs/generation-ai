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

"""Focused tests for GPU test coverage union and test_runner.py failure policies."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

from . import testutil

_GPU_SKIP_REASON_RE = re.compile(r"(?<![a-z0-9])(cuda|gpu|triton)(?![a-z0-9])", re.IGNORECASE)


def _iter_tests(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    out: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            out.extend(_iter_tests(item))
        else:
            out.append(item)
    return out


def _is_marked_gpu(test: unittest.TestCase) -> bool:
    method_name = str(getattr(test, "_testMethodName", ""))
    method_obj: object = getattr(type(test), method_name, None) if method_name else None
    if bool(getattr(method_obj, testutil.GPU_TEST_ATTR, False)):
        return True
    return any(bool(getattr(cls, testutil.GPU_TEST_ATTR, False)) for cls in type(test).__mro__)


def _static_skip_why(test: unittest.TestCase) -> str:
    method_name = str(getattr(test, "_testMethodName", ""))
    method_obj: object = getattr(type(test), method_name, None) if method_name else None
    reasons = [
        why
        for obj in (method_obj, type(test))
        if isinstance((why := getattr(obj, "__unittest_skip_why__", "")), str) and why
    ]
    return "; ".join(reasons)


class TestutilTest(unittest.TestCase):
    """Verifies GPU test coverage completeness and negative runner policy paths."""

    def test_discovered_suite_has_no_gpu_coverage_gap(self) -> None:
        """Verifies the CPU Python presubmits and test-vxpu-gpu cover 100% of discovered tests."""
        python_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        suite = unittest.TestLoader().discover(start_dir=python_root, pattern="*_test.py", top_level_dir=python_root)
        failed_cls: object = getattr(unittest.loader, "_FailedTest", None)
        all_tests = _iter_tests(suite)

        load_failures = [
            t.id()
            for t in all_tests
            if isinstance(failed_cls, type) and issubclass(failed_cls, unittest.TestCase) and isinstance(t, failed_cls)
        ]
        self.assertEqual(load_failures, [], "discovered suite must not have test import failures")

        gpu_ids = {t.id() for t in all_tests if _is_marked_gpu(t)}
        cpu_ids = {t.id() for t in all_tests if not _is_marked_gpu(t)}
        self.assertGreater(len(gpu_ids), 0)
        self.assertGreater(len(cpu_ids), 0)
        self.assertEqual(gpu_ids & cpu_ids, set())
        self.assertEqual(gpu_ids | cpu_ids, {t.id() for t in all_tests})

        for test in all_tests:
            if not _is_marked_gpu(test):
                why = _static_skip_why(test)
                self.assertIsNone(
                    _GPU_SKIP_REASON_RE.search(why),
                    f"{test.id()} skips with GPU reason {why!r} without a GPU test decorator",
                )

        gqa_cuda_ids = [t.id() for t in all_tests if ".GQAAttentionCUDATest." in t.id()]
        self.assertGreater(len(gqa_cuda_ids), 0)
        self.assertTrue(set(gqa_cuda_ids).issubset(gpu_ids))
        self.assertIn(self.id(), cpu_ids)

    def test_runner_policies_and_load_failure_retention(self) -> None:
        """Verifies --fail-on-skip, --require-skipped-gpu, empty --gpu-only, and _FailedTest retention."""
        repo_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
        runner = os.path.join(repo_root, "dev", "ci", "test_runner.py")
        if not os.path.isfile(runner):
            self.skipTest(f"test runner not found at {runner}")

        def run_case(case_dir: str, *flags: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, runner, *flags, "discover", "-s", case_dir, "-p", "*_test.py"],
                capture_output=True,
                text=True,
            )

        with tempfile.TemporaryDirectory(prefix="vxpu-runner-policy-") as tmp:
            cpu_dir = os.path.join(tmp, "cpu")
            os.makedirs(cpu_dir)
            with open(os.path.join(cpu_dir, "plain_test.py"), "w", encoding="utf-8") as f:
                f.write(textwrap.dedent("""
                    import unittest
                    class PlainTest(unittest.TestCase):
                        def test_ok(self) -> None:
                            self.assertTrue(True)
                """))
            empty = run_case(cpu_dir, "--gpu-only")
            self.assertNotEqual(empty.returncode, 0, empty.stdout + empty.stderr)
            self.assertIn("selected 0 GPU tests", empty.stdout + empty.stderr)

            skip_dir = os.path.join(tmp, "skip")
            os.makedirs(skip_dir)
            with open(os.path.join(skip_dir, "skip_test.py"), "w", encoding="utf-8") as f:
                f.write(textwrap.dedent("""
                    import unittest
                    class SkipTest(unittest.TestCase):
                        def test_non_gpu_skip(self) -> None:
                            self.skipTest("optional local file missing")
                """))
            self.assertNotEqual(run_case(skip_dir, "--fail-on-skip").returncode, 0)
            self.assertEqual(run_case(skip_dir, "--require-skipped-gpu").returncode, 0)

            unmarked_dir = os.path.join(tmp, "unmarked")
            os.makedirs(unmarked_dir)
            with open(os.path.join(unmarked_dir, "unmarked_test.py"), "w", encoding="utf-8") as f:
                f.write(textwrap.dedent("""
                    import unittest
                    class UnmarkedGpuTest(unittest.TestCase):
                        def test_unmarked_cuda_skip(self) -> None:
                            self.skipTest("CUDA not available")
                """))
            unmarked = run_case(unmarked_dir, "--require-skipped-gpu")
            self.assertNotEqual(unmarked.returncode, 0, unmarked.stdout + unmarked.stderr)
            self.assertIn("unmarked CUDA/GPU/Triton skipped test(s)", unmarked.stdout + unmarked.stderr)

            broken_dir = os.path.join(tmp, "broken")
            os.makedirs(broken_dir)
            with open(os.path.join(broken_dir, "broken_test.py"), "w", encoding="utf-8") as f:
                f.write("import nonexistent_vxpu_test_module_xyz")
            broken = run_case(broken_dir, "--gpu-only")
            self.assertNotEqual(broken.returncode, 0, broken.stdout + broken.stderr)
            self.assertIn("load failure(s) retained", broken.stdout + broken.stderr)
            broken_mod = run_case(broken_dir, "--include-modules", "other_test")
            self.assertNotEqual(broken_mod.returncode, 0, broken_mod.stdout + broken_mod.stderr)
            self.assertIn("load failure(s) retained", broken_mod.stdout + broken_mod.stderr)

            part_dir = os.path.join(tmp, "part")
            os.makedirs(part_dir)
            with open(os.path.join(part_dir, "alpha_test.py"), "w", encoding="utf-8") as f:
                f.write(textwrap.dedent("""
                    import unittest
                    class AlphaTest(unittest.TestCase):
                        def test_alpha(self) -> None:
                            self.assertTrue(True)
                """))
            with open(os.path.join(part_dir, "beta_test.py"), "w", encoding="utf-8") as f:
                f.write(textwrap.dedent("""
                    import unittest
                    class BetaTest(unittest.TestCase):
                        def test_beta(self) -> None:
                            self.assertTrue(True)
                """))
            inc = run_case(part_dir, "--include-modules", "alpha_test")
            self.assertEqual(inc.returncode, 0, inc.stdout + inc.stderr)
            self.assertIn("selected 1 of 2 discovered tests", inc.stdout + inc.stderr)
            exc = run_case(part_dir, "--exclude-modules", "alpha_test")
            self.assertEqual(exc.returncode, 0, exc.stdout + exc.stderr)
            self.assertIn("selected 1 of 2 discovered tests", exc.stdout + exc.stderr)
            missing_inc = run_case(part_dir, "--include-modules", "missing_test")
            self.assertNotEqual(missing_inc.returncode, 0, missing_inc.stdout + missing_inc.stderr)
            self.assertIn("matched no discovered tests", missing_inc.stdout + missing_inc.stderr)
            missing_exc = run_case(part_dir, "--exclude-modules", "missing_test")
            self.assertNotEqual(missing_exc.returncode, 0, missing_exc.stdout + missing_exc.stderr)
            self.assertIn("matched no discovered tests", missing_exc.stdout + missing_exc.stderr)
            both = run_case(part_dir, "--include-modules", "alpha_test", "--exclude-modules", "beta_test")
            self.assertNotEqual(both.returncode, 0, both.stdout + both.stderr)
            self.assertIn("cannot be used together", both.stdout + both.stderr)


if __name__ == "__main__":
    unittest.main()

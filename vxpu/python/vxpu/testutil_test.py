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

"""Unit tests for GPU test decorators and dev/ci/test_runner.py filtering."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType
import unittest
from unittest import mock

from . import testutil


def _load_test_runner() -> ModuleType:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    runner_path = os.path.join(repo_root, "dev", "ci", "test_runner.py")
    spec = importlib.util.spec_from_file_location("vxpu_ci_test_runner", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestUtilAndRunnerTest(unittest.TestCase):
    """Verifies GPU test decorators and test_runner.py filtering and skip enforcement."""

    def test_decorators_mark_classes_and_methods(self) -> None:
        """All three decorators set GPU_TEST_ATTR on classes and methods regardless of CUDA availability."""
        runner = _load_test_runner()

        for cuda_avail in (False, True):
            with (
                mock.patch.object(testutil, "_cuda_available", return_value=cuda_avail),
                mock.patch.object(testutil, "_triton_available", return_value=cuda_avail),
            ):

                @testutil.requires_cuda
                class _CudaClass(unittest.TestCase):
                    def test_a(self) -> None:
                        pass

                @testutil.requires_cuda_triton
                class _TritonClass(unittest.TestCase):
                    def test_b(self) -> None:
                        pass

                class _MixedClass(unittest.TestCase):
                    def test_cpu(self) -> None:
                        pass

                    @testutil.gpu_test
                    def test_dual(self) -> None:
                        pass

                    @testutil.requires_cuda
                    def test_cuda_method(self) -> None:
                        pass

                    @testutil.requires_cuda_triton
                    def test_triton_method(self) -> None:
                        pass

                self.assertTrue(runner.is_gpu_test(_CudaClass("test_a")))
                self.assertTrue(runner.is_gpu_test(_TritonClass("test_b")))
                self.assertFalse(runner.is_gpu_test(_MixedClass("test_cpu")))
                self.assertTrue(runner.is_gpu_test(_MixedClass("test_dual")))
                self.assertTrue(runner.is_gpu_test(_MixedClass("test_cuda_method")))
                self.assertTrue(runner.is_gpu_test(_MixedClass("test_triton_method")))

    def test_filter_gpu_suite_preserves_gpu_tests_and_load_failures(self) -> None:
        """filter_gpu_suite drops CPU-only tests while retaining GPU tests and discovery errors."""
        runner = _load_test_runner()

        class _Sample(unittest.TestCase):
            def test_cpu_only(self) -> None:
                pass

            @testutil.gpu_test
            def test_gpu_marked(self) -> None:
                pass

        loader = unittest.TestLoader()
        suite = loader.loadTestsFromTestCase(_Sample)
        # Add a synthetic _FailedTest from unittest.loader to verify import errors are kept.
        failed_cls = getattr(unittest.loader, "_FailedTest")
        failed_case = failed_cls("broken_module", ImportError("boom"))
        outer = unittest.TestSuite([suite, unittest.TestSuite([failed_case])])

        filtered, selected, total = runner.filter_gpu_suite(outer)
        self.assertEqual(total, 3)
        self.assertEqual(selected, 2)
        kept = [case.id() for sub in filtered for case in sub]
        self.assertEqual(len(kept), 2)
        self.assertTrue(any("test_gpu_marked" in name for name in kept))
        self.assertTrue(any("broken_module" in name for name in kept))
        self.assertFalse(any("test_cpu_only" in name for name in kept))

    def test_runner_cli_flags_enforce_gpu_only_and_skip_rules(self) -> None:
        """Exercises --gpu-only, --fail-on-skip, and --require-skipped-gpu end to end."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        runner_path = os.path.join(repo_root, "dev", "ci", "test_runner.py")
        py_path = os.path.join(repo_root, "vxpu", "python")
        env = dict(os.environ, PYTHONPATH=py_path)

        with tempfile.TemporaryDirectory() as td:
            sample_test = os.path.join(td, "sample_test.py")
            with open(sample_test, "w", encoding="utf-8") as f:
                f.write(
                    textwrap.dedent("""
                        import unittest
                        from vxpu.testutil import gpu_test

                        class SampleTest(unittest.TestCase):
                            def test_cpu_pass(self):
                                pass

                            @gpu_test
                            def test_gpu_pass(self):
                                pass

                            @gpu_test
                            @unittest.skip('requires CUDA')
                            def test_gpu_skip(self):
                                pass

                            @unittest.skip('optional local file not present')
                            def test_local_optional_skip(self):
                                pass
                    """)
                )

            # --require-skipped-gpu passes when GPU skips are marked and non-GPU skips are optional.
            res_cpu_ok = subprocess.run(
                [sys.executable, runner_path, "--require-skipped-gpu", "discover", "-s", td, "-p", "*_test.py"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_cpu_ok.returncode, 0, res_cpu_ok.stderr)

            # --gpu-only --fail-on-skip fails when a GPU test skips.
            res_gpu_skip = subprocess.run(
                [sys.executable, runner_path, "--gpu-only", "--fail-on-skip", "discover", "-s", td, "-p", "*_test.py"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_gpu_skip.returncode, 0)
            self.assertIn("Selected 2 GPU test(s) out of 4 discovered test(s)", res_gpu_skip.stderr)
            self.assertIn("--fail-on-skip", res_gpu_skip.stderr)

            # Adding an unmarked CUDA-skipped test causes --require-skipped-gpu to fail.
            with open(sample_test, "a", encoding="utf-8") as f:
                f.write(
                    textwrap.indent(
                        textwrap.dedent("""
                            @unittest.skip('CUDA not available')
                            def test_unmarked_skip(self):
                                pass
                        """),
                        "    ",
                    )
                )
            res_unmarked = subprocess.run(
                [sys.executable, runner_path, "--require-skipped-gpu", "discover", "-s", td, "-p", "*_test.py"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_unmarked.returncode, 0)
            self.assertIn("test_unmarked_skip", res_unmarked.stderr)


if __name__ == "__main__":
    unittest.main()

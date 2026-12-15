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

"""Unit tests for AOTInductor package extraction and cache stray cleanup in aoti.py."""

import os
import subprocess
import tempfile
from typing import Any
import unittest
from unittest import mock
import zipfile

import torch
import torch._inductor.config as inductor_config

from . import aoti


class AOTIExtractionTest(unittest.TestCase):
    """Verifies stray temporary sweeping and keyed archive extraction in aoti.py."""

    def test_clean_cache_strays(self) -> None:
        """clean_cache_strays removes dead-PID temporaries and preserves live, overflow, and non-PID entries."""
        clean_fn: Any = getattr(aoti, "clean_cache_strays")
        with tempfile.TemporaryDirectory(prefix="vxpu-aoti-strays-") as cache_dir:
            process = subprocess.Popen(["true"])
            process.wait()
            dead_pid = process.pid

            dead_tmp_dir = os.path.join(cache_dir, f"segment_stray.d.{dead_pid}.tmp")
            dead_tmp_file = os.path.join(cache_dir, f"segment_stray.{dead_pid}.tmp.pt2")
            alive_tmp_dir = os.path.join(cache_dir, f"segment_stray.d.{os.getpid()}.tmp")
            alive_tmp_file = os.path.join(cache_dir, f"segment_stray.{os.getpid()}.tmp.pt2")
            overflow_tmp_dir = os.path.join(cache_dir, "segment_stray.d.1762000000000.tmp")
            non_pid_tmp_file = os.path.join(cache_dir, "segment_stray.other.tmp.pt2")

            os.makedirs(dead_tmp_dir, exist_ok=True)
            os.makedirs(alive_tmp_dir, exist_ok=True)
            os.makedirs(overflow_tmp_dir, exist_ok=True)
            for path, content in (
                (dead_tmp_file, "dead"),
                (alive_tmp_file, "alive"),
                (non_pid_tmp_file, "other"),
            ):
                with open(path, "w") as f:
                    f.write(content)

            clean_fn(cache_dir)

            self.assertFalse(os.path.exists(dead_tmp_dir))
            self.assertFalse(os.path.exists(dead_tmp_file))
            self.assertTrue(os.path.exists(alive_tmp_dir))
            self.assertTrue(os.path.exists(alive_tmp_file))
            self.assertTrue(os.path.exists(overflow_tmp_dir))
            self.assertTrue(os.path.exists(non_pid_tmp_file))

    def test_extract_creates_reuses_and_propagates_rename_error(self) -> None:
        """extract unpacks once into a keyed directory, reuses it on repeat calls, and raises on rename errors."""
        extract_fn: Any = getattr(aoti, "extract")
        with tempfile.TemporaryDirectory(prefix="vxpu-aoti-extract-") as cache_dir:
            fake_pt2 = os.path.join(cache_dir, "segment_test_key.pt2")
            payload = b"fake binary for testing aoti extraction path arithmetic"
            with zipfile.ZipFile(fake_pt2, "w") as archive:
                archive.writestr("model.so", payload)
                archive.writestr("_metadata.json", b"{}")

            want_package_dir = os.path.join(cache_dir, "segment_test_key.d")
            got_dir1, bytes1 = extract_fn(fake_pt2)
            self.assertEqual(got_dir1, want_package_dir)
            self.assertTrue(os.path.isdir(got_dir1))
            self.assertGreaterEqual(bytes1, len(payload))
            with open(os.path.join(got_dir1, "model.so"), "rb") as f:
                self.assertEqual(f.read(), payload)

            # Second call reuses the existing directory and reports 0 extracted bytes.
            got_dir2, bytes2 = extract_fn(fake_pt2)
            self.assertEqual(got_dir2, want_package_dir)
            self.assertEqual(bytes2, 0)

            # Failed rename propagates OSError.
            broken_pt2 = os.path.join(cache_dir, "broken.pt2")
            with zipfile.ZipFile(broken_pt2, "w") as archive:
                archive.writestr("model.so", b"data")
            with mock.patch("os.replace", side_effect=OSError("simulated rename failure")):
                with self.assertRaises(OSError):
                    extract_fn(broken_pt2)


class CgroupCompileThreadsTest(unittest.TestCase):
    """Verifies cgroup-aware CPU quota detection and Inductor compile_threads capping."""

    def test_cgroup_v2_cpu_max_parsing(self) -> None:
        """Parses cgroup v2 cpu.max including fractional, unlimited, nested, and malformed files."""
        with tempfile.TemporaryDirectory(prefix="vxpu-cgroup-v2-") as root:
            proc_cgroup = os.path.join(root, "proc_cgroup")
            cg_root = os.path.join(root, "sys_fs_cgroup")
            os.makedirs(cg_root)
            with open(proc_cgroup, "w", encoding="utf-8") as f:
                f.write("0::/\n")

            cpu_max = os.path.join(cg_root, "cpu.max")
            for text, want in (
                ("400000 100000\n", 4),
                ("250000 100000\n", 2),
                ("50000 100000\n", 1),
                ("max 100000\n", None),
                ("not-a-number 100000\n", None),
                ("400000 0\n", None),
            ):
                with open(cpu_max, "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(
                    aoti.cgroup_cpu_limit(cgroup_root=cg_root, proc_cgroup=proc_cgroup),
                    want,
                    msg=f"cpu.max={text!r}",
                )

            # Nested cgroup path picks the tightest ancestor limit.
            nested = os.path.join(cg_root, "kubepods", "burstable", "pod1")
            os.makedirs(nested)
            with open(proc_cgroup, "w", encoding="utf-8") as f:
                f.write("0::/kubepods/burstable/pod1\n")
            with open(cpu_max, "w", encoding="utf-8") as f:
                f.write("600000 100000\n")
            with open(os.path.join(cg_root, "kubepods", "cpu.max"), "w", encoding="utf-8") as f:
                f.write("300000 100000\n")
            with open(os.path.join(nested, "cpu.max"), "w", encoding="utf-8") as f:
                f.write("max 100000\n")
            self.assertEqual(
                aoti.cgroup_cpu_limit(cgroup_root=cg_root, proc_cgroup=proc_cgroup),
                3,
            )

    def test_cgroup_v1_cpu_quota_parsing(self) -> None:
        """Parses cgroup v1 cpu.cfs_quota_us and cpu.cfs_period_us, including unlimited (-1)."""
        with tempfile.TemporaryDirectory(prefix="vxpu-cgroup-v1-") as root:
            proc_cgroup = os.path.join(root, "proc_cgroup")
            cg_root = os.path.join(root, "sys_fs_cgroup")
            cpu_dir = os.path.join(cg_root, "cpu,cpuacct")
            os.makedirs(cpu_dir)
            with open(proc_cgroup, "w", encoding="utf-8") as f:
                f.write("2:cpu,cpuacct:/\n")

            for quota, period, want in (
                ("400000\n", "100000\n", 4),
                ("50000\n", "100000\n", 1),
                ("-1\n", "100000\n", None),
                ("400000\n", "0\n", None),
            ):
                with open(os.path.join(cpu_dir, "cpu.cfs_quota_us"), "w", encoding="utf-8") as f:
                    f.write(quota)
                with open(os.path.join(cpu_dir, "cpu.cfs_period_us"), "w", encoding="utf-8") as f:
                    f.write(period)
                self.assertEqual(
                    aoti.cgroup_cpu_limit(cgroup_root=cg_root, proc_cgroup=proc_cgroup),
                    want,
                    msg=f"quota={quota!r}, period={period!r}",
                )

    def test_available_cpus_combines_affinity_and_cgroup(self) -> None:
        """available_cpus takes the minimum of sched_getaffinity and cgroup CPU quota."""
        with tempfile.TemporaryDirectory(prefix="vxpu-avail-cpus-") as root:
            proc_cgroup = os.path.join(root, "proc_cgroup")
            cg_root = os.path.join(root, "sys_fs_cgroup")
            os.makedirs(cg_root)
            with open(proc_cgroup, "w", encoding="utf-8") as f:
                f.write("0::/\n")
            with open(os.path.join(cg_root, "cpu.max"), "w", encoding="utf-8") as f:
                f.write("400000 100000\n")

            with mock.patch("os.sched_getaffinity", return_value=set(range(8)), create=True):
                self.assertEqual(
                    aoti.available_cpus(cgroup_root=cg_root, proc_cgroup=proc_cgroup),
                    4,
                )
            with mock.patch("os.sched_getaffinity", return_value={0, 1}, create=True):
                self.assertEqual(
                    aoti.available_cpus(cgroup_root=cg_root, proc_cgroup=proc_cgroup),
                    2,
                )
            with mock.patch("os.sched_getaffinity", side_effect=OSError("unsupported"), create=True):
                with mock.patch("os.cpu_count", return_value=8):
                    self.assertEqual(
                        aoti.available_cpus(cgroup_root=cg_root, proc_cgroup=proc_cgroup),
                        4,
                    )

    def test_compile_package_caps_inductor_threads_and_respects_overrides(self) -> None:
        """compile_package caps Inductor compile_threads to quota unless explicitly overridden."""
        inductor_mod: Any = getattr(torch, "_inductor")
        patch_cfg: Any = getattr(inductor_config, "patch")
        observed: list[int | None] = []

        def fake_aoti_compile(ep: Any, package_path: str) -> str:
            observed.append(inductor_config.compile_threads)
            with open(package_path, "wb") as f:
                f.write(b"fake-pt2")
            return package_path

        with tempfile.TemporaryDirectory(prefix="vxpu-compile-threads-") as td:
            pt2_path = os.path.join(td, "seg.pt2")
            fake_ep = mock.Mock(spec=torch.export.ExportedProgram)
            env_without_override = {
                k: v for k, v in os.environ.items() if k != "TORCHINDUCTOR_COMPILE_THREADS"
            }

            # 1. Default compile_threads (8) gets capped to cgroup quota (3) and restored after.
            with (
                mock.patch.dict(os.environ, env_without_override, clear=True),
                mock.patch.object(aoti, "_default_inductor_compile_threads", return_value=8),
                mock.patch.object(aoti, "available_cpus", return_value=3),
                mock.patch.object(aoti, "_mutated_user_input_indices", return_value=()),
                mock.patch.object(inductor_mod, "aoti_compile_and_package", side_effect=fake_aoti_compile),
                patch_cfg(compile_threads=8),
            ):
                observed.clear()
                aoti.compile_package(fake_ep, pt2_path)
                self.assertEqual(observed, [3])
                self.assertEqual(inductor_config.compile_threads, 8)

            # 2. Explicit TORCHINDUCTOR_COMPILE_THREADS env var is respected.
            with (
                mock.patch.dict(os.environ, {**env_without_override, "TORCHINDUCTOR_COMPILE_THREADS": "6"}, clear=True),
                mock.patch.object(aoti, "_default_inductor_compile_threads", return_value=6),
                mock.patch.object(aoti, "available_cpus", return_value=2),
                mock.patch.object(aoti, "_mutated_user_input_indices", return_value=()),
                mock.patch.object(inductor_mod, "aoti_compile_and_package", side_effect=fake_aoti_compile),
                patch_cfg(compile_threads=6),
            ):
                observed.clear()
                aoti.compile_package(fake_ep, pt2_path)
                self.assertEqual(observed, [6])

            # 3. Explicit programmatic inductor_config.compile_threads override is respected.
            with (
                mock.patch.dict(os.environ, env_without_override, clear=True),
                mock.patch.object(aoti, "_default_inductor_compile_threads", return_value=8),
                mock.patch.object(aoti, "available_cpus", return_value=2),
                mock.patch.object(aoti, "_mutated_user_input_indices", return_value=()),
                mock.patch.object(inductor_mod, "aoti_compile_and_package", side_effect=fake_aoti_compile),
                patch_cfg(compile_threads=5),
            ):
                observed.clear()
                aoti.compile_package(fake_ep, pt2_path)
                self.assertEqual(observed, [5])

            # 4. Explicit max_compile_threads (per-worker budget) further caps default threads.
            with (
                mock.patch.dict(os.environ, env_without_override, clear=True),
                mock.patch.object(aoti, "_default_inductor_compile_threads", return_value=8),
                mock.patch.object(aoti, "available_cpus", return_value=4),
                mock.patch.object(aoti, "_mutated_user_input_indices", return_value=()),
                mock.patch.object(inductor_mod, "aoti_compile_and_package", side_effect=fake_aoti_compile),
                patch_cfg(compile_threads=8),
            ):
                observed.clear()
                aoti.compile_package(fake_ep, pt2_path, max_compile_threads=2)
                self.assertEqual(observed, [2])


if __name__ == "__main__":
    unittest.main()

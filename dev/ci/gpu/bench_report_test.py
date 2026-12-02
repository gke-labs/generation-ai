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

"""Unit tests for dev/ci/gpu/bench_report.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from typing import Any

_GPU_DIR = os.path.dirname(os.path.abspath(__file__))
if _GPU_DIR not in sys.path:
    sys.path.insert(0, _GPU_DIR)

import bench_report  # noqa: E402


def _write_json(path: str, payload: dict[str, Any]) -> str:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def _make_fixture_dir(td: str) -> tuple[str, str]:
    art_dir = os.path.join(td, "artifact")
    os.makedirs(art_dir, exist_ok=True)
    _write_json(
        os.path.join(art_dir, "manifest.json"),
        {
            "config": {"num_experts": 8, "num_experts_per_tok": 2},
            "tensors": {},
        },
    )
    _write_json(
        os.path.join(art_dir, "binding.json"),
        {
            "bound": {
                "model.layers.0.self_attn.q_proj.weight": {
                    "length": 300_000_000,
                    "shape": [1024, 1024],
                    "dtype": "BF16",
                }
            },
            "stacked": {},
        },
    )
    explain_path = _write_json(
        os.path.join(td, "explain.json"),
        {
            "segments": [{"name": "submod_0", "run": "SEGMENT_RUN_PACKAGE"}],
            "total_call_sites": 12,
            "planned_call_sites": 12,
        },
    )
    return art_dir, explain_path


class BenchReportTest(unittest.TestCase):
    def test_baseline_and_optimized_without_speculative(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art_dir, explain_path = _make_fixture_dir(td)
            base_path = _write_json(
                os.path.join(td, "baseline.json"),
                {
                    "token_ids": [10, 20, 30, 40],
                    "ms_per_token": 10.0,
                    "tok_per_sec": 100.0,
                    "peak_gpu_bytes": 1024 * 1024 * 1000,
                },
            )
            opt_path = _write_json(
                os.path.join(td, "optimized.json"),
                {
                    "token_ids": [10, 20, 30, 40, 50, 60],
                    "ms_per_token": 5.0,
                    "tok_per_sec": 200.0,
                    "peak_gpu_bytes": 1024 * 1024 * 1100,
                },
            )
            out_dir = os.path.join(td, "out")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = bench_report.main(
                    [
                        "--artifact",
                        art_dir,
                        "--baseline",
                        base_path,
                        "--optimized",
                        opt_path,
                        "--explain",
                        explain_path,
                        "--model",
                        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
                        "--machine-kind",
                        "gpu:nvidia l4",
                        "--bandwidth-gbs",
                        "300",
                        "--output-dir",
                        out_dir,
                    ]
                )
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "bench-report.json"), encoding="utf-8") as f:
                report: dict[str, Any] = json.load(f)
            self.assertTrue(report["tokens_match"])
            self.assertAlmostEqual(report["speedup"], 2.0)
            self.assertNotIn("speculative", report)
            self.assertNotIn("Speculative", stdout.getvalue())

    def test_speculative_matching_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art_dir, explain_path = _make_fixture_dir(td)
            base_path = _write_json(
                os.path.join(td, "baseline.json"),
                {
                    "token_ids": [10, 20, 30, 40],
                    "ms_per_token": 10.0,
                    "tok_per_sec": 100.0,
                    "peak_gpu_bytes": 1024 * 1024 * 1000,
                },
            )
            opt_path = _write_json(
                os.path.join(td, "optimized.json"),
                {
                    "token_ids": [10, 20, 30, 40, 50, 60],
                    "ms_per_token": 5.0,
                    "tok_per_sec": 200.0,
                    "peak_gpu_bytes": 1024 * 1024 * 1100,
                },
            )
            spec_path = _write_json(
                os.path.join(td, "speculative.json"),
                {
                    "token_ids": [10, 20, 30, 40, 50, 60],
                    "ms_per_token": 2.5,
                    "tok_per_sec": 400.0,
                    "peak_gpu_bytes": 1024 * 1024 * 1400,
                },
            )
            out_dir = os.path.join(td, "out")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = bench_report.main(
                    [
                        "--artifact",
                        art_dir,
                        "--baseline",
                        base_path,
                        "--optimized",
                        opt_path,
                        "--speculative",
                        spec_path,
                        "--draft-model",
                        "Qwen/Qwen3-0.6B",
                        "--explain",
                        explain_path,
                        "--model",
                        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
                        "--machine-kind",
                        "gpu:nvidia l4",
                        "--bandwidth-gbs",
                        "300",
                        "--output-dir",
                        out_dir,
                    ]
                )
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "bench-report.json"), encoding="utf-8") as f:
                report: dict[str, Any] = json.load(f)
            self.assertTrue(report["tokens_match"])
            self.assertTrue(report["speculative_tokens_match"])
            self.assertEqual(report["draft_model"], "Qwen/Qwen3-0.6B")
            self.assertAlmostEqual(report["speculative_speedup"], 4.0)
            self.assertAlmostEqual(report["speculative"]["percent_of_floor"], 40.0)
            self.assertAlmostEqual(report["speculative"]["peak_gpu_mib"], 1400.0)

            md = stdout.getvalue()
            self.assertIn("Speculative (`--goal=speed` + `Qwen/Qwen3-0.6B`)", md)
            self.assertIn("400.00", md)
            self.assertIn("4.00x", md)
            self.assertIn("40.0%", md)
            self.assertIn("1400.0", md)

    def test_shorter_and_empty_candidates_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art_dir, explain_path = _make_fixture_dir(td)
            base_path = _write_json(
                os.path.join(td, "baseline.json"),
                {"token_ids": [1, 2, 3, 4], "ms_per_token": 10.0, "tok_per_sec": 100.0},
            )
            opt_path = _write_json(
                os.path.join(td, "optimized.json"),
                {"token_ids": [1, 2, 3, 4], "ms_per_token": 5.0, "tok_per_sec": 200.0},
            )
            short_spec_path = _write_json(
                os.path.join(td, "spec_short.json"),
                {"token_ids": [1, 2], "ms_per_token": 4.0, "tok_per_sec": 250.0},
            )
            out_dir = os.path.join(td, "out_short_spec")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = bench_report.main(
                    [
                        "--artifact",
                        art_dir,
                        "--baseline",
                        base_path,
                        "--optimized",
                        opt_path,
                        "--speculative",
                        short_spec_path,
                        "--draft-model",
                        "tiny/qwen3-draft",
                        "--explain",
                        explain_path,
                        "--model",
                        "test-model",
                        "--machine-kind",
                        "cpu:generic:avx2",
                        "--bandwidth-gbs",
                        "300",
                        "--output-dir",
                        out_dir,
                    ]
                )
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "bench-report.json"), encoding="utf-8") as f:
                report: dict[str, Any] = json.load(f)
            self.assertFalse(report["tokens_match"])
            self.assertFalse(report["speculative_tokens_match"])
            self.assertIn("base=[1, 2, 3, 4] spec=[1, 2]", stderr.getvalue())

            short_opt_path = _write_json(
                os.path.join(td, "opt_short.json"),
                {"token_ids": [1], "ms_per_token": 5.0, "tok_per_sec": 200.0},
            )
            short_opt_report = bench_report.build_report(
                artifact_dir=art_dir,
                baseline_path=base_path,
                optimized_path=short_opt_path,
                explain_path=explain_path,
                model="test-model",
                machine_kind="cpu:generic:avx2",
                bandwidth_gbs=300.0,
            )
            self.assertFalse(short_opt_report["tokens_match"])

            empty_spec_path = _write_json(
                os.path.join(td, "spec_empty.json"),
                {"token_ids": [], "ms_per_token": 4.0, "tok_per_sec": 250.0},
            )
            empty_report = bench_report.build_report(
                artifact_dir=art_dir,
                baseline_path=base_path,
                optimized_path=opt_path,
                explain_path=explain_path,
                model="test-model",
                machine_kind="cpu:generic:avx2",
                bandwidth_gbs=300.0,
                speculative_path=empty_spec_path,
                draft_model="tiny/qwen3-draft",
            )
            self.assertFalse(empty_report["tokens_match"])
            self.assertFalse(empty_report.get("speculative_tokens_match"))

    def test_speculative_mismatched_tokens_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art_dir, explain_path = _make_fixture_dir(td)
            base_path = _write_json(
                os.path.join(td, "baseline.json"),
                {"token_ids": [10, 20, 30, 40], "ms_per_token": 10.0, "tok_per_sec": 100.0},
            )
            opt_path = _write_json(
                os.path.join(td, "optimized.json"),
                {"token_ids": [10, 20, 30, 40, 50], "ms_per_token": 5.0, "tok_per_sec": 200.0},
            )
            spec_path = _write_json(
                os.path.join(td, "speculative.json"),
                {"token_ids": [10, 20, 99, 40, 50], "ms_per_token": 3.0, "tok_per_sec": 333.3},
            )
            out_dir = os.path.join(td, "out")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = bench_report.main(
                    [
                        "--artifact",
                        art_dir,
                        "--baseline",
                        base_path,
                        "--optimized",
                        opt_path,
                        "--speculative",
                        spec_path,
                        "--draft-model",
                        "Qwen/Qwen3-0.6B",
                        "--explain",
                        explain_path,
                        "--model",
                        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
                        "--machine-kind",
                        "gpu:nvidia l4",
                        "--bandwidth-gbs",
                        "300",
                        "--output-dir",
                        out_dir,
                    ]
                )
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "bench-report.json"), encoding="utf-8") as f:
                report: dict[str, Any] = json.load(f)
            self.assertFalse(report["tokens_match"])
            self.assertFalse(report["speculative_tokens_match"])
            self.assertIn("greedy token mismatch (speculative)", stderr.getvalue())
            self.assertIn("- **Greedy Token Identity**: FAIL", stdout.getvalue())

    def test_optimized_mismatched_tokens_with_speculative_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art_dir, explain_path = _make_fixture_dir(td)
            base_path = _write_json(
                os.path.join(td, "baseline.json"),
                {"token_ids": [10, 20, 30, 40], "ms_per_token": 10.0, "tok_per_sec": 100.0},
            )
            opt_path = _write_json(
                os.path.join(td, "optimized.json"),
                {"token_ids": [10, 99, 30, 40], "ms_per_token": 5.0, "tok_per_sec": 200.0},
            )
            spec_path = _write_json(
                os.path.join(td, "speculative.json"),
                {"token_ids": [10, 20, 30, 40, 50], "ms_per_token": 3.0, "tok_per_sec": 333.3},
            )
            out_dir = os.path.join(td, "out")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = bench_report.main(
                    [
                        "--artifact",
                        art_dir,
                        "--baseline",
                        base_path,
                        "--optimized",
                        opt_path,
                        "--speculative",
                        spec_path,
                        "--draft-model",
                        "Qwen/Qwen3-0.6B",
                        "--explain",
                        explain_path,
                        "--model",
                        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
                        "--machine-kind",
                        "gpu:nvidia l4",
                        "--bandwidth-gbs",
                        "300",
                        "--output-dir",
                        out_dir,
                    ]
                )
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "bench-report.json"), encoding="utf-8") as f:
                report: dict[str, Any] = json.load(f)
            self.assertFalse(report["tokens_match"])
            self.assertTrue(report["speculative_tokens_match"])
            self.assertIn("greedy token mismatch (optimized)", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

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

"""CPU unit tests for the multi-model roofline and BADPLAN matrix runner."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
from typing import cast
import unittest
from unittest import mock

import torch

from vxpu import remote
from vxpu.models import benchmark, hf_loader, matrix, qwen2_5


class MatrixTest(unittest.TestCase):
    def test_synthetic_matrix_all_families_and_markdown_json(self) -> None:
        expected_types = {
            "qwen3": "qwen3",
            "qwen3_moe": "qwen3_moe",
            "deepseek_v41": "deepseek_v41_text",
            "llama": "llama",
        }
        for name in expected_types:
            self.assertIn(name, matrix.SYNTHETIC_MODEL_NAMES)
        report = matrix.run_matrix(
            models=matrix.SYNTHETIC_MODEL_NAMES, device=torch.device("cpu"), dtype_name="float32",
            prompt_len=4, warmup_steps=1, decode_steps=2, hbm_gbps=1e-6, badplan_min_roofline_pct=40.0,
        )
        self.assertEqual(report["schema_version"], matrix.SCHEMA_VERSION)
        self.assertTrue(report["passed"])
        self.assertEqual([r["name"] for r in report["results"]], list(matrix.SYNTHETIC_MODEL_NAMES))
        by_name = {r["name"]: r for r in report["results"]}
        for name, expected_type in expected_types.items():
            self.assertEqual(by_name[name]["model_type"], expected_type)
            self.assertEqual(by_name[name]["source"], "synthetic")
        for item in report["results"]:
            perf = item["perf"]
            self.assertGreater(perf["warm_decode_ms_per_step"], 0.0)
            self.assertGreater(perf["decode_tok_per_s"], 0.0)
            self.assertGreater(perf["active_weight_bytes"], 0)
            self.assertIsNotNone(perf["roofline_utilization_pct"])
            self.assertIsNone(item["badplan"])

        table = matrix.format_markdown_table(report)
        self.assertIn("| Model | Type | Device | Warm ms/tok | tok/s | Active MiB | Roofline % | Status |", table)
        for name in matrix.SYNTHETIC_MODEL_NAMES:
            self.assertIn(f"| {name} |", table)
        json.dumps(report, allow_nan=False)

    def test_badplan_flagging_on_eager_fallback_and_low_roofline(self) -> None:
        fb_stats = remote.SessionStats(
            session_id="private-sid", device="tpu:0", live_tensors=2, live_functions=1, tiers=(),
            functions=(remote.FunctionStats(
                handle=1, name="decode_step", call_count=4, total_ms=16.0, mean_ms=4.0, last_ms=4.0, freed=False,
                compile_status="eager_fallback", compile_backend="tpu", compile_error="failed on 10.0.0.5:50051",
            ),),
        )
        report = matrix.run_matrix(
            models=("qwen2_5", "gemma4"), device=torch.device("cpu"), dtype_name="float32",
            prompt_len=4, warmup_steps=1, decode_steps=2, hbm_gbps=1e6, badplan_min_roofline_pct=40.0,
            session_stats_by_model={"qwen2_5": fb_stats},
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["badplan_models"], ["qwen2_5", "gemma4"])
        qwen_bp, gemma_bp = report["results"][0]["badplan"], report["results"][1]["badplan"]
        assert qwen_bp is not None and gemma_bp is not None
        self.assertEqual(qwen_bp["reasons"], ["eager_fallback", "low_roofline_utilization"])
        self.assertEqual(gemma_bp["reasons"], ["low_roofline_utilization"])
        table = matrix.format_markdown_table(report)
        self.assertIn("BADPLAN (eager_fallback, low_roofline_utilization)", table)
        self.assertIn("<redacted>", table)
        self.assertNotIn("10.0.0.5", table)
        self.assertNotIn("private-sid", table)

    def test_cli_output_json_model_dir_and_fail_on_badplan(self) -> None:
        _, tiny = matrix.build_synthetic_model("qwen2_5", device=torch.device("cpu"), dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = os.path.join(tmp, "tiny_qwen2_5")
            out_json = os.path.join(tmp, "matrix.json")
            hf_loader.save_pretrained(cast(torch.nn.Module, tiny), ckpt_dir)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ok = matrix.main([
                    "--model-dir", ckpt_dir, "--device", "cpu", "--dtype", "float32",
                    "--prompt-len", "4", "--warmup-steps", "1", "--decode-steps", "2",
                    "--hbm-gbps", "1e-6", "--output-json", out_json, "--fail-on-badplan",
                ])
            self.assertEqual(rc_ok, 0)
            self.assertIn("| tiny_qwen2_5 | qwen2 |", buf.getvalue())
            with open(out_json, encoding="utf-8") as f:
                saved = cast(matrix.MatrixReport, json.load(f))
            self.assertTrue(saved["passed"])
            self.assertEqual(saved["results"][0]["source"], ckpt_dir)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_fail = matrix.main([
                    "--models", "qwen2_5", "--device", "cpu", "--dtype", "float32",
                    "--prompt-len", "4", "--warmup-steps", "1", "--decode-steps", "2",
                    "--hbm-gbps", "1e6", "--badplan-min-roofline-pct", "40", "--fail-on-badplan",
                ])
            self.assertEqual(rc_fail, 1)
            self.assertIn("BADPLAN (low_roofline_utilization)", buf.getvalue())

    def test_delta_stats_keeps_new_zero_call_and_reset_outside_prefill_timing(self) -> None:
        prior = remote.FunctionStats(handle=1, name="old_fn", call_count=3, total_ms=3.0, mean_ms=1.0, last_ms=1.0, freed=False)
        reused = remote.FunctionStats(handle=2, name="reused_fn", call_count=1, total_ms=1.0, mean_ms=1.0, last_ms=1.0, freed=False)
        reused_after = remote.FunctionStats(handle=2, name="reused_fn", call_count=2, total_ms=2.0, mean_ms=1.0, last_ms=1.0, freed=False)
        failed_compile = remote.FunctionStats(handle=3, name="bad_fn", call_count=0, total_ms=0.0, mean_ms=0.0, last_ms=0.0, freed=False, compile_status="eager_fallback")
        before = remote.SessionStats(session_id="s", device="cuda:0", live_tensors=0, live_functions=2, tiers=(), functions=(prior, reused))
        after = remote.SessionStats(session_id="s", device="cuda:0", live_tensors=0, live_functions=3, tiers=(), functions=(prior, reused_after, failed_compile))
        delta = matrix.delta_session_stats(before, after)
        assert delta is not None
        self.assertEqual([fn.handle for fn in delta.functions], [2, 3])

        _, tiny = matrix.build_synthetic_model("qwen2_5", device=torch.device("cpu"), dtype=torch.float32)
        events: list[str] = []
        orig_reset = qwen2_5.Qwen2_5Cache.reset

        def tracked_reset(self_cache: qwen2_5.Qwen2_5Cache) -> None:
            events.append("reset")
            orig_reset(self_cache)

        def tracked_sync(_device: torch.device) -> None:
            events.append("sync")

        with (
            mock.patch.object(qwen2_5.Qwen2_5Cache, "reset", autospec=True, side_effect=tracked_reset),
            mock.patch.object(benchmark, "sync_device", side_effect=tracked_sync),
        ):
            matrix.benchmark_model(tiny, name="qwen2_5", source="synthetic", model_type="qwen2", dtype_name="float32", device=torch.device("cpu"), prompt_len=4, warmup_steps=1, decode_steps=1)
        self.assertEqual(events[:6], ["reset", "sync", "sync", "reset", "sync", "sync"])

    def test_duplicate_model_dir_names_and_input_validation(self) -> None:
        _, tiny = matrix.build_synthetic_model("qwen2_5", device=torch.device("cpu"), dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_a = os.path.join(tmp, "exp1", "checkpoint")
            ckpt_b = os.path.join(tmp, "exp2", "checkpoint")
            out_json = os.path.join(tmp, "existing.json")
            hf_loader.save_pretrained(cast(torch.nn.Module, tiny), ckpt_a)
            hf_loader.save_pretrained(cast(torch.nn.Module, tiny), ckpt_b)
            with open(out_json, "w", encoding="utf-8") as f:
                f.write('{"keep": true}\n')

            fb_stats = remote.SessionStats(
                session_id="s", device="cuda:0", live_tensors=1, live_functions=1, tiers=(),
                functions=(remote.FunctionStats(handle=1, name="decode", call_count=1, total_ms=1.0, mean_ms=1.0, last_ms=1.0, freed=False, compile_status="eager_fallback"),),
            )
            report = matrix.run_matrix(
                model_dirs=(ckpt_a, ckpt_b), device=torch.device("cpu"), dtype_name="float32",
                prompt_len=4, warmup_steps=1, decode_steps=1, hbm_gbps=1e-6, session_stats_by_model={ckpt_a: fb_stats},
            )
            self.assertEqual([r["name"] for r in report["results"]], [ckpt_a, ckpt_b])
            self.assertEqual(report["badplan_models"], [ckpt_a])

            for bad_args in (
                ["--models", ","],
                ["--models", " , , "],
                ["--models", "qwen2_5", "--hbm-gbps", "inf", "--output-json", out_json],
                ["--models", "qwen2_5", "--hbm-gbps", "nan", "--output-json", out_json],
                ["--models", "qwen2_5", "--hbm-gbps", "0"],
                ["--models", "qwen2_5", "--badplan-min-roofline-pct", "-1"],
            ):
                with self.assertRaises(ValueError):
                    matrix.main(bad_args)
            with open(out_json, encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"keep": true}\n')
            with self.assertRaises(ValueError):
                matrix.run_matrix(models=(), model_dirs=(), device=torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()

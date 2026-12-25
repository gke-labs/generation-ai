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

"""CPU unit tests for the teacher-forced golden correctness and roofline benchmark runner."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import contextlib
import dataclasses
import io
import json
import os
import tempfile
from typing import Any, cast
import unittest
from unittest import mock

import safetensors.torch as safetensors_torch
import torch
import torch.nn as nn

from vxpu.models import benchmark, hf_loader, qwen2_5, qwen4


def _save_safetensors(tensors: dict[str, torch.Tensor], path: str) -> None:
    cast(Callable[[dict[str, torch.Tensor], str], None], getattr(safetensors_torch, "save_file"))(tensors, path)


def _tiny_config() -> qwen4.Qwen4Config:
    return qwen4.Qwen4Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=2,
        ple_layer_ids=(1,),
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=16,
        hc_count=2,
        hc_lowrank=8,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        eos_token_id=2,
        pad_token_id=0,
        dtype=torch.float32,
    )


def _build_tiny_model(seed: int = 0) -> qwen4.Qwen4ForCausalLM:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = qwen4.Qwen4ForCausalLM(_tiny_config())
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "A_log" in name:
                param.fill_(-1.0)
            elif param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)
            else:
                param.zero_()
    model.eval()
    return model


def _write_checkpoint(model: qwen4.Qwen4ForCausalLM, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    raw_cfg: dict[str, Any] = {
        **dataclasses.asdict(model.config),
        "model_type": "qwen4_moe_text",
        "dtype": "float32",
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(raw_cfg, f)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    _save_safetensors(tensors, os.path.join(out_dir, "model.safetensors"))


class _PerturbedModel:
    """Wraps a CausalLM and injects controlled per-step logit changes to test diagnostics."""

    def __init__(
        self, base: qwen4.Qwen4ForCausalLM, prompt_len: int, perturb: Callable[[torch.Tensor, int], None]
    ) -> None:
        self._base = base
        self._prompt_len = prompt_len
        self._perturb = perturb
        self.config = base.config

    def allocate_cache(
        self, batch_size: int, max_cache_len: int, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> qwen4.Qwen4Cache:
        return self._base.allocate_cache(batch_size, max_cache_len, device=device, dtype=dtype)

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterable[tuple[str, nn.Parameter]]:
        return self._base.named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate)

    def __call__(
        self, input_ids: torch.Tensor, cache: Any = None, cache_position: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        logits = self._base(input_ids, cache=cache, cache_position=cache_position, attention_mask=attention_mask).clone()
        assert cache_position is not None
        step = 0 if input_ids.shape[1] > 1 else int(cache_position[0].item()) - self._prompt_len + 1
        self._perturb(logits, step)
        return logits


class BenchmarkTest(unittest.TestCase):
    def test_record_save_load_and_exact_replay(self) -> None:
        self.addCleanup(torch.compiler.reset)
        model = _build_tiny_model(seed=7)
        prompt = torch.tensor([[3, 11, 27, 5, 19, 42]], dtype=torch.long)
        cpu = torch.device("cpu")

        trace = benchmark.record_golden(model, prompt, num_steps=12, device=cpu, top_k=5, model_id="tiny-qwen4")
        self.assertEqual(trace["schema_version"], benchmark.SCHEMA_VERSION)
        self.assertEqual(trace["dtype"], "float32")
        self.assertEqual(trace["top_k"], 5)
        self.assertEqual(len(trace["golden_tokens"][0]), 12)
        self.assertEqual(len(trace["topk_ids"][0][0]), 5)
        for t in range(12):
            self.assertEqual(trace["golden_tokens"][0][t], trace["topk_ids"][0][t][0])
            vals = trace["topk_vals"][0][t]
            self.assertEqual(vals, sorted(vals, reverse=True))

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "golden.json.gz")
            benchmark.save_trace(trace, trace_path)
            self.assertEqual(benchmark.load_trace(trace_path), trace)

        for compile_model in (False, True):
            report = benchmark.replay_benchmark(
                model,
                trace,
                device=cpu,
                compile_model=compile_model,
                warmup_steps=2,
                num_buckets=4,
                hbm_gbps=300.0,
                thresholds=benchmark.Thresholds(
                    min_exact_pct=100.0, min_top2_pct=100.0, min_top5_pct=100.0, max_bucket_drop_pct=0.0
                ),
            )
            self.assertEqual(report["schema_version"], benchmark.SCHEMA_VERSION)
            self.assertTrue(report["passed"], f"Unexpected failures: {report['failures']}")
            acc = report["accuracy"]
            self.assertEqual(acc["total_tokens"], 12)
            self.assertEqual(acc["mismatches"], 0)
            self.assertEqual(acc["exact_match_pct"], 100.0)
            self.assertEqual(acc["top2_match_pct"], 100.0)
            self.assertEqual(acc["top5_match_pct"], 100.0)
            self.assertEqual(acc["max_bucket_drop_pct"], 0.0)
            self.assertEqual(len(acc["buckets"]), 4)
            self.assertEqual(sum(acc["logit_gap_histogram"].values()), 0)
            self.assertEqual(acc["worst_mismatches"], [])

            perf = report["perf"]
            self.assertEqual(perf["compiled"], compile_model)
            self.assertGreater(perf["cold_prefill_ms"], 0.0)
            self.assertGreater(perf["warm_prefill_ms"], 0.0)
            self.assertGreater(perf["cold_decode_ms"], 0.0)
            self.assertGreater(perf["warm_decode_ms_per_step"], 0.0)
            self.assertGreater(perf["decode_tok_per_s"], 0.0)
            self.assertGreater(perf["active_weight_bytes"], 0)
            self.assertEqual(perf["measured_hbm_gbps"], 300.0)
            assert perf["achieved_gbps"] is not None and perf["roofline_utilization_pct"] is not None
            self.assertGreater(perf["achieved_gbps"], 0.0)
            self.assertGreater(perf["roofline_utilization_pct"], 0.0)

    def test_batched_padded_prompt_replay(self) -> None:
        model = _build_tiny_model(seed=13)
        prompt = torch.tensor([[0, 0, 9, 14, 21], [4, 8, 12, 16, 20]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
        cpu = torch.device("cpu")

        trace = benchmark.record_golden(model, prompt, attention_mask=mask, num_steps=6, device=cpu, top_k=5)
        self.assertEqual(trace["attention_mask"], [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        report = benchmark.replay_benchmark(model, trace, device=cpu, warmup_steps=1, num_buckets=2)
        self.assertEqual(report["accuracy"]["total_tokens"], 12)
        self.assertEqual(report["accuracy"]["exact_match_pct"], 100.0)
        self.assertEqual(report["perf"]["batch_size"], 2)

    def test_perturbed_model_mismatch_rank_histogram_and_bucket_drift(self) -> None:
        base = _build_tiny_model(seed=3)
        prompt = torch.tensor([[2, 6, 10, 14, 18]], dtype=torch.long)
        cpu = torch.device("cpu")
        trace = benchmark.record_golden(base, prompt, num_steps=12, device=cpu, top_k=5)

        def perturb(logits: torch.Tensor, step: int) -> None:
            topk = trace["topk_ids"][0][step]
            gold_val = float(logits[0, -1, topk[0]].item())
            if step in (4, 5):
                logits[0, -1, topk[1]] = gold_val + 0.03
            elif step in (6, 7):
                logits[0, -1, topk[3]] = gold_val + 0.40
            elif step >= 8:
                outside = next(i for i in range(logits.shape[-1]) if i not in topk)
                logits[0, -1, outside] = gold_val + 3.0

        report = benchmark.replay_benchmark(
            _PerturbedModel(base, prompt.shape[1], perturb),
            trace,
            device=cpu,
            warmup_steps=1,
            num_buckets=3,
            max_worst_mismatches=5,
            thresholds=benchmark.Thresholds(min_top5_pct=90.0, max_bucket_drop_pct=20.0),
        )
        self.assertFalse(report["passed"])
        self.assertTrue(any("top5_match_pct" in f for f in report["failures"]))
        self.assertTrue(any("max_bucket_drop_pct" in f for f in report["failures"]))

        acc = report["accuracy"]
        self.assertEqual(acc["mismatches"], 8)
        self.assertAlmostEqual(acc["exact_match_pct"], 100.0 * 4 / 12, places=4)
        self.assertAlmostEqual(acc["top2_match_pct"], 100.0 * 6 / 12, places=4)
        self.assertAlmostEqual(acc["top5_match_pct"], 100.0 * 8 / 12, places=4)
        self.assertEqual(acc["buckets"][0]["exact_match_pct"], 100.0)
        self.assertEqual(acc["buckets"][1]["exact_match_pct"], 0.0)
        self.assertEqual(acc["buckets"][2]["exact_match_pct"], 0.0)
        self.assertEqual(acc["max_bucket_drop_pct"], 100.0)

        hist = acc["logit_gap_histogram"]
        self.assertEqual(sum(hist.values()), 8)
        self.assertEqual(hist["0.01-0.05"], 2)
        self.assertEqual(hist["0.25-0.5"], 2)
        self.assertEqual(hist[">=2.0"], 4)
        self.assertEqual(hist["non_finite"], 0)

        worst = acc["worst_mismatches"]
        self.assertEqual(len(worst), 5)
        assert worst[0]["logit_gap"] is not None
        self.assertGreaterEqual(worst[0]["logit_gap"], 2.9)
        self.assertIsNone(worst[0]["golden_rank"])
        self.assertEqual(worst[4]["golden_rank"], 3)

    def test_nan_and_inf_logits_reported_as_non_finite_mismatches(self) -> None:
        base = _build_tiny_model(seed=5)
        prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        cpu = torch.device("cpu")
        trace = benchmark.record_golden(base, prompt, num_steps=4, device=cpu, top_k=5)
        # Force step 1 golden token to 0 so an all-NaN row's argmax (0) equals gold_id.
        trace["golden_tokens"][0][1] = 0
        trace["topk_ids"][0][1][0] = 0

        def inject_non_finite(logits: torch.Tensor, step: int) -> None:
            if step == 1:
                logits[0, -1, :] = float("nan")
            elif step == 2:
                logits[0, -1, :] = float("inf")
            elif step == 3:
                topk = trace["topk_ids"][0][step]
                logits[0, -1, topk[1]] = float(logits[0, -1, topk[0]].item()) + 1.5

        report = benchmark.replay_benchmark(
            _PerturbedModel(base, prompt.shape[1], inject_non_finite),
            trace,
            device=cpu,
            warmup_steps=0,
            num_buckets=2,
            thresholds=benchmark.Thresholds(min_top5_pct=90.0),
        )
        self.assertFalse(report["passed"])
        acc = report["accuracy"]
        # Step 0 exact, steps 1 & 2 non-finite mismatches, step 3 finite rank-1 mismatch.
        self.assertEqual(acc["mismatches"], 3)
        self.assertEqual(acc["exact_match_pct"], 25.0)
        self.assertEqual(acc["top2_match_pct"], 50.0)
        self.assertEqual(acc["top5_match_pct"], 50.0)
        self.assertEqual(acc["logit_gap_histogram"]["non_finite"], 2)
        self.assertEqual(acc["logit_gap_histogram"]["<0.01"], 0)
        self.assertEqual(acc["logit_gap_histogram"]["1.0-2.0"], 1)

        worst = acc["worst_mismatches"]
        self.assertEqual([m["step"] for m in worst], [1, 2, 3])
        self.assertIsNone(worst[0]["logit_gap"])
        self.assertIsNone(worst[0]["golden_rank"])
        self.assertIsNone(worst[1]["logit_gap"])
        self.assertIsNone(worst[1]["golden_rank"])
        self.assertIsNotNone(worst[2]["logit_gap"])
        # Strict RFC 8259 JSON serialization must succeed with no NaN/Infinity tokens.
        json.dumps(report, allow_nan=False)

    def test_active_weight_bytes_scales_moe_and_skips_embeddings(self) -> None:
        model = _build_tiny_model(seed=1)
        b1 = benchmark.estimate_active_weight_bytes(model, batch_size=1)
        b2 = benchmark.estimate_active_weight_bytes(model, batch_size=2)
        total_all = sum(p.numel() * p.element_size() for p in model.parameters())
        self.assertGreater(b1, 0)
        self.assertGreater(b2, b1)
        self.assertLess(b2, total_all)

        # Verify 2D per-expert parameters under `.experts.` are scaled as well as 3D stacked experts.
        class _TwoDExpertModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = qwen4.Qwen4Config(num_experts=4, num_experts_per_tok=1)
                self.layer = nn.Module()
                self.layer.experts = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(4)])

            def allocate_cache(
                self, batch_size: int, max_cache_len: int, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None
            ) -> benchmark.StaticCache:
                raise NotImplementedError

            def forward(
                self, input_ids: torch.Tensor, cache: Any = None, cache_position: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None
            ) -> torch.Tensor:
                raise NotImplementedError

        two_d = _TwoDExpertModel()
        # 4 experts * (4*4*4 bytes) = 256 bytes total; 1/4 active at batch_size=1 => 64 bytes.
        self.assertEqual(benchmark.estimate_active_weight_bytes(two_d, batch_size=1), 64)
        self.assertEqual(benchmark.estimate_active_weight_bytes(two_d, batch_size=2), 128)

    def test_cli_validates_args_and_trace_before_loading_model(self) -> None:
        missing_model = "/nonexistent/qwen4/checkpoint"
        with self.assertRaises(SystemExit):
            benchmark.main(["record", "--model-dir", missing_model, "--output", "/tmp/x.json.gz"])
        with self.assertRaises(ValueError):
            benchmark.main(["record", "--model-dir", missing_model, "--output", "/tmp/x.json.gz", "--prompt-ids", "1,2;3"])
        with self.assertRaises(FileNotFoundError) as ctx:
            benchmark.main(["replay", "--model-dir", missing_model, "--trace", "/nonexistent/trace.json.gz"])
        self.assertIn("trace.json.gz", str(ctx.exception))
        with self.assertRaises(RuntimeError):
            benchmark.main(["replay", "--model-dir", missing_model, "--trace", "/nonexistent/trace.json.gz", "--device", "vxpu_foo"])
        with self.assertRaises(ValueError):
            benchmark.main(["replay", "--model-dir", missing_model, "--trace", "/nonexistent/trace.json.gz", "--device", "vxpu:abc"])
        for bad_timeout in ("0", "-5", "nan", "inf"):
            with self.assertRaises(ValueError):
                benchmark.main([
                    "replay", "--model-dir", missing_model, "--trace", "/nonexistent/trace.json.gz",
                    "--device", "vxpu", "--vxpu-timeout", bad_timeout,
                ])

    def test_cli_vxpu_timeout_default_and_override(self) -> None:
        class _StopAfterConnect(Exception):
            pass

        calls: list[tuple[str | None, str, float]] = []

        def fake_connect(router: str | None = None, *, device: str = "cpu", timeout: float = 30.0) -> Any:
            calls.append((router, device, timeout))
            raise _StopAfterConnect()

        model = _build_tiny_model(seed=1)
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        trace = benchmark.record_golden(model, prompt, num_steps=2, device=torch.device("cpu"))

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.json.gz")
            benchmark.save_trace(trace, trace_path)
            with mock.patch("torch_vxpu.connect", side_effect=fake_connect):
                with self.assertRaises(_StopAfterConnect):
                    benchmark.main([
                        "replay", "--model-dir", tmp, "--trace", trace_path, "--device", "vxpu", "--compile",
                    ])
                with self.assertRaises(_StopAfterConnect):
                    benchmark.main([
                        "replay", "--model-dir", tmp, "--trace", trace_path, "--device", "vxpu",
                        "--vxpu-router", "localhost:50051", "--vxpu-remote-device", "cpu", "--vxpu-timeout", "123.5",
                    ])
                with self.assertRaises(_StopAfterConnect):
                    benchmark.main([
                        "record", "--model-dir", tmp, "--output", os.path.join(tmp, "out.json.gz"),
                        "--prompt-ids", "1,2,3", "--device", "vxpu", "--vxpu-timeout", "90",
                    ])

        self.assertGreaterEqual(benchmark.DEFAULT_VXPU_TIMEOUT_S, 600.0)
        self.assertEqual(
            calls,
            [
                (None, "cuda", benchmark.DEFAULT_VXPU_TIMEOUT_S),
                ("localhost:50051", "cpu", 123.5),
                (None, "cuda", 90.0),
            ],
        )

    def test_cli_record_replay_and_nonzero_exit_on_regression(self) -> None:
        ref_model = _build_tiny_model(seed=11)
        bad_model = _build_tiny_model(seed=99)
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir, bad_dir = os.path.join(tmp, "ref"), os.path.join(tmp, "bad")
            trace_path, out_json = os.path.join(tmp, "trace.json.gz"), os.path.join(tmp, "report.json")
            _write_checkpoint(ref_model, ref_dir)
            _write_checkpoint(bad_model, bad_dir)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_rec = benchmark.main([
                    "record", "--model-dir", ref_dir, "--output", trace_path,
                    "--prompt-ids", "5,12,23,34", "--steps", "8", "--device", "cpu", "--dtype", "float32",
                ])
            self.assertEqual(rc_rec, 0)
            self.assertTrue(os.path.exists(trace_path))

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_pass = benchmark.main([
                    "replay", "--model-dir", ref_dir, "--trace", trace_path, "--device", "cpu", "--dtype", "float32",
                    "--warmup-steps", "1", "--buckets", "2", "--hbm-gbps", "300",
                    "--min-exact-pct", "100", "--min-top5-pct", "100", "--max-bucket-drop-pct", "0",
                    "--output-json", out_json,
                ])
            self.assertEqual(rc_pass, 0)
            with open(out_json, encoding="utf-8") as f:
                passed_report = cast(dict[str, Any], json.load(f))
            self.assertTrue(passed_report["passed"])
            self.assertEqual(passed_report["accuracy"]["exact_match_pct"], 100.0)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_fail = benchmark.main([
                    "replay", "--model-dir", bad_dir, "--trace", trace_path, "--device", "cpu", "--dtype", "float32",
                    "--warmup-steps", "1", "--min-top5-pct", "99.0",
                ])
            self.assertEqual(rc_fail, 1)
            failed_report = cast(dict[str, Any], json.loads(buf.getvalue()))
            self.assertFalse(failed_report["passed"])
            self.assertTrue(any("top5_match_pct" in msg for msg in failed_report["failures"]))

    def test_cli_record_and_replay_qwen2_5(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(23)
        cfg = qwen2_5.Qwen2_5Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
            dtype=torch.float32,
        )
        model = qwen2_5.Qwen2_5ForCausalLM(cfg).eval()
        with torch.no_grad():
            for param in model.parameters():
                if param.ndim >= 2:
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = os.path.join(tmp, "qwen2_5")
            trace_path = os.path.join(tmp, "trace.json.gz")
            hf_loader.save_pretrained(model, ckpt_dir)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_rec = benchmark.main([
                    "record", "--model-dir", ckpt_dir, "--output", trace_path,
                    "--prompt-ids", "3,11,27", "--steps", "6", "--device", "cpu", "--dtype", "float32",
                ])
            self.assertEqual(rc_rec, 0)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_rep = benchmark.main([
                    "replay", "--model-dir", ckpt_dir, "--trace", trace_path,
                    "--device", "cpu", "--dtype", "float32", "--warmup-steps", "1",
                    "--min-exact-pct", "100", "--min-top5-pct", "100", "--max-bucket-drop-pct", "0",
                ])
            self.assertEqual(rc_rep, 0)
            report = cast(dict[str, Any], json.loads(buf.getvalue()))
            self.assertTrue(report["passed"])
            self.assertEqual(report["accuracy"]["exact_match_pct"], 100.0)

    def test_badplan_report_on_eager_fallback_and_low_roofline(self) -> None:
        from vxpu import remote

        def make_stats(device: str, fn: remote.FunctionStats) -> remote.SessionStats:
            return remote.SessionStats(session_id="private-sid", device=device, live_tensors=4, live_functions=1, tiers=(), functions=(fn,))

        model = _build_tiny_model(seed=17)
        prompt = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
        cpu = torch.device("cpu")
        trace = benchmark.record_golden(model, prompt, num_steps=4, device=cpu, top_k=5)

        healthy_stats = make_stats(
            "cuda:0",
            remote.FunctionStats(handle=1, name="decode_step", call_count=8, total_ms=32.0, mean_ms=4.0, last_ms=4.0, freed=False, compile_ms=12.0, warm_call_count=6, warm_mean_ms=4.0, compile_status="compiled", compile_backend="inductor"),
        )
        healthy = benchmark.replay_benchmark(model, trace, device=cpu, warmup_steps=1, hbm_gbps=1e-6, session_stats=healthy_stats)
        self.assertIsNone(healthy["badplan"])
        self.assertEqual(healthy["perf"]["worker_functions"][0]["compile_status"], "compiled")

        secret_err = "compile failed on secret-pod.default.svc.cluster.local 10.128.0.4:50052 projects/private-proj gke_private-cluster"
        fb_stats = make_stats(
            "tpu:0",
            remote.FunctionStats(handle=2, name="decode_step", call_count=8, total_ms=64.0, mean_ms=8.0, last_ms=8.0, freed=False, compile_status="eager_fallback", compile_backend="tpu", compile_error=secret_err),
        )
        bp = benchmark.replay_benchmark(model, trace, device=cpu, warmup_steps=1, hbm_gbps=1e-6, session_stats=fb_stats)["badplan"]
        assert bp is not None
        self.assertEqual(bp["reasons"], ["eager_fallback"])
        self.assertEqual(bp["eager_fallback_functions"], ["decode_step"])
        self.assertIn("## BADPLAN Diagnostic", bp["markdown"])
        self.assertIn("`decode_step` (`tpu`)", bp["markdown"])
        self.assertIn("<redacted>", bp["markdown"])
        for secret in ("private-sid", "secret-pod", "cluster.local", "10.128.0.4", "private-proj", "gke_private-cluster"):
            self.assertNotIn(secret, bp["markdown"])

        low_report = benchmark.replay_benchmark(model, trace, device=cpu, warmup_steps=1, hbm_gbps=10000.0, session_stats=healthy_stats, badplan_min_roofline_pct=40.0)
        low_bp = low_report["badplan"]
        assert low_bp is not None and low_bp["roofline_utilization_pct"] is not None
        self.assertEqual(low_bp["reasons"], ["low_roofline_utilization"])
        self.assertLess(low_bp["roofline_utilization_pct"], 40.0)
        self.assertIn("Roofline:", low_bp["markdown"])
        json.dumps(low_report, allow_nan=False)

        suppressed = benchmark.replay_benchmark(model, trace, device=cpu, warmup_steps=1, hbm_gbps=10000.0, session_stats=healthy_stats, badplan_min_roofline_pct=0.0)
        self.assertIsNone(suppressed["badplan"])


if __name__ == "__main__":
    unittest.main()

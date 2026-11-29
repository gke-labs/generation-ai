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

"""Tests for PlanFile-driven fixed-depth speculative decoding execution."""

import importlib.util
import os
import shutil
import tempfile
import unittest
from typing import Any, cast

from . import plan_pb2

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _fixed_plan(depth: int) -> plan_pb2.PlanFile:
    return plan_pb2.PlanFile(
        speculation=plan_pb2.SpeculationPlan(
            policy=plan_pb2.SPECULATION_POLICY_FIXED,
            depth=depth,
        )
    )


def _write_tiny_model(out_dir: str, *, drafter: bool) -> str:
    """Write a tiny DeepSeek checkpoint, skipping when the fork is absent unless CI requires it."""
    from . import plan as plan_mod

    try:
        from .fixtures import tiny_deepseek_v41

        return tiny_deepseek_v41.write(out_dir, drafter=drafter)
    except (ImportError, ModuleNotFoundError, FileNotFoundError) as e:
        if plan_mod.require_model_source():
            raise
        raise unittest.SkipTest(f"tiny_deepseek_v41 unavailable: {e}") from e


def _generate_with_stats(
    eng: Any,
    session_id: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    extra_eos_ids: list[int] | None = None,
    logits_sink: Any = None,
) -> tuple[list[int], dict[str, Any]]:
    from . import engine as engine_mod

    tokens: list[int] = []
    done_chunk: dict[str, Any] = {}
    for chunk in eng.generate(
        session_id,
        prompt_ids,
        max_new_tokens,
        engine_mod.SamplingParams(),
        extra_eos_ids=extra_eos_ids or (),
        logits_sink=logits_sink,
    ):
        if chunk["done"]:
            done_chunk = cast(dict[str, Any], chunk)
        else:
            tokens.extend(cast(list[int], chunk["token_ids"]))
    return tokens, done_chunk


def _build_consistent_drafter_artifact(
    base_model_dir: str,
    out_model_dir: str,
    out_art_dir: str,
    trajectory: list[int],
    max_cache_len: int,
) -> None:
    """Clones a tiny DeepSeek checkpoint and tunes only the drafter markov head.

    The backbone weights remain byte-identical so the target model generates the
    exact same sequence, while the drafter's markov head predicts selected
    transitions along `trajectory` to exercise full, partial, and zero-draft
    acceptance in a single run.
    """
    import safetensors.torch
    import torch

    from . import export as export_mod

    shutil.copytree(base_model_dir, out_model_dir)
    st_path = os.path.join(out_model_dir, "model.safetensors")
    load_file_fn: Any = getattr(safetensors.torch, "load_file")
    save_file_fn: Any = getattr(safetensors.torch, "save_file")
    weights = cast(dict[str, torch.Tensor], load_file_fn(st_path))

    embed_key = "mtp.1.markov_head.embed.weight"
    head_key = "mtp.1.markov_head.head.weight"
    embed_w = torch.zeros_like(weights[embed_key])
    head_w = torch.zeros_like(weights[head_key])
    rank = int(embed_w.shape[1])

    # Teach transitions covering full accept (0->1->2->3), partial accept
    # (4->5->6 and 7->8), while leaving 3->4, 6->7, 8->9, 9->10 unmapped.
    planned_indices = [0, 1, 2, 4, 5, 7]
    mapped: dict[int, int] = {}
    slot = 0
    for idx in planned_indices:
        if idx + 1 >= len(trajectory) or slot >= rank:
            break
        src = trajectory[idx]
        dst = trajectory[idx + 1]
        if src in mapped:
            continue
        mapped[src] = dst
        embed_w[src, slot] = 10.0
        head_w[dst, slot] = 10.0
        slot += 1

    weights[embed_key] = embed_w
    weights[head_key] = head_w
    save_file_fn(weights, st_path)
    _ = export_mod.export_artifact(
        out_model_dir,
        out_art_dir,
        max_cache_len=max_cache_len,
        draft=True,
    )


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class SpeculationValidationTest(unittest.TestCase):
    """Plan validation and refusal checks without loading model weights."""

    def test_validate_plan_modes(self) -> None:
        from . import speculation

        self.assertEqual(speculation.validate_plan(None), 0)
        self.assertEqual(speculation.validate_plan(plan_pb2.PlanFile()), 0)
        self.assertEqual(
            speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_UNSPECIFIED,
                        depth=0,
                    )
                )
            ),
            0,
        )
        self.assertEqual(speculation.validate_plan(_fixed_plan(3)), 3)

        with self.assertRaisesRegex(ValueError, "unspecified policy"):
            _ = speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_UNSPECIFIED,
                        depth=2,
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "unspecified policy"):
            _ = speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_UNSPECIFIED,
                        draft_artifact="/tmp/draft",
                    )
                )
            )
        for bad_depth in (0, -1):
            with self.assertRaisesRegex(ValueError, "depth > 0"):
                _ = speculation.validate_plan(_fixed_plan(bad_depth))

    def test_refuses_unsupported_model_or_missing_drafter(self) -> None:
        from . import speculation

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "no drafter adapter"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(1), td, {"model_type": "gemma4"}
                )
            with self.assertRaisesRegex(ValueError, "no drafter adapter"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(1), td, {"model_type": "llama"}
                )
            with self.assertRaisesRegex(ValueError, "draft_artifact"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(1), td, {"model_type": "qwen3_moe"}
                )
            with self.assertRaisesRegex(ValueError, "does not export a drafter"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(1), td, {"model_type": "deepseek_v41"}
                )

            # Present metadata but missing program files must be refused.
            with self.assertRaisesRegex(ValueError, "missing draft.pt2"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(1),
                    td,
                    {
                        "model_type": "deepseek_v41",
                        "draft": {"block": 3},
                        "step_tokens": 4,
                    },
                )

            open(os.path.join(td, "draft.pt2"), "wb").close()
            with self.assertRaisesRegex(ValueError, "missing verify.pt2"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(1),
                    td,
                    {
                        "model_type": "deepseek_v41",
                        "draft": {"block": 3},
                        "step_tokens": 4,
                    },
                )

            open(os.path.join(td, "verify.pt2"), "wb").close()
            # Valid within artifact bounds:
            resolved = speculation.resolve_speculation(
                _fixed_plan(3),
                td,
                {
                    "model_type": "deepseek_v41",
                    "draft": {"block": 3},
                    "step_tokens": 4,
                },
            )
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertEqual(resolved.depth, 3)

            # Depth exceeding artifact drafter block size must be refused.
            with self.assertRaisesRegex(ValueError, "exceeds artifact drafter block size"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(4),
                    td,
                    {
                        "model_type": "deepseek_v41",
                        "draft": {"block": 3},
                        "step_tokens": 5,
                    },
                )

            # Depth exceeding artifact verify step_tokens - 1 must be refused.
            with self.assertRaisesRegex(ValueError, "exceeds artifact step_tokens"):
                _ = speculation.resolve_speculation(
                    _fixed_plan(3),
                    td,
                    {
                        "model_type": "deepseek_v41",
                        "draft": {"block": 3},
                        "step_tokens": 3,
                    },
                )

    def test_accept_prefix_matches_up_to_first_mismatch(self) -> None:
        from . import speculation

        self.assertEqual(speculation.accept_prefix([1, 2, 3], [1, 2, 3]), 3)
        self.assertEqual(speculation.accept_prefix([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(speculation.accept_prefix([1, 2, 3], [9, 2, 3]), 0)
        self.assertEqual(speculation.accept_prefix([], []), 0)

    def test_check_plan_compatibility_refuses_incompatible_modes(self) -> None:
        from . import speculation

        clean_switches: dict[str, object] = {
            "dataflow": False,
            "step_graph": False,
            "step_graph_file": None,
            "step_plan_file": None,
            "layer_range": None,
            "remote_ranges": None,
        }
        speculation.check_plan_compatibility(_fixed_plan(2), clean_switches)

        with_segments = _fixed_plan(2)
        with_segments.segments.add(
            name="submod_0", run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH
        )
        with self.assertRaisesRegex(ValueError, "PlanFile.segments"):
            speculation.check_plan_compatibility(with_segments, clean_switches)

        with_dataflow = dict(clean_switches, dataflow=True)
        with self.assertRaisesRegex(ValueError, "dataflow"):
            speculation.check_plan_compatibility(_fixed_plan(2), with_dataflow)

        with_step_graph_switch = dict(clean_switches, step_graph=True)
        with self.assertRaisesRegex(ValueError, "step_graph"):
            speculation.check_plan_compatibility(_fixed_plan(2), with_step_graph_switch)

        with_layer_range = dict(clean_switches, layer_range=(0, 2))
        with self.assertRaisesRegex(ValueError, "layer_range"):
            speculation.check_plan_compatibility(_fixed_plan(2), with_layer_range)

        with_remote_ranges = dict(clean_switches, remote_ranges="2:=127.0.0.1:9")
        with self.assertRaisesRegex(ValueError, "remote_ranges"):
            speculation.check_plan_compatibility(_fixed_plan(2), with_remote_ranges)

    def test_server_load_model_refuses_speculation_synchronously_without_eviction(self) -> None:
        import hashlib
        import json
        import grpc
        from . import server as server_mod, vxpu_pb2

        class _FakeContext:
            def __init__(self) -> None:
                self.code: Any = None
                self.details: str = ""

            def set_code(self, code: Any) -> None:
                self.code = code

            def set_details(self, details: str) -> None:
                self.details = details

        deepseek_binding = json.dumps(
            {
                "model_type": "deepseek_v41",
                "draft": {"block": 3},
                "step_tokens": 4,
            }
        )
        unsupported_binding = json.dumps({"model_type": "gemma4"})
        qwen_binding = json.dumps({"model_type": "qwen3_moe", "step_tokens": 4})
        target_manifest = json.dumps({"config": {"vocab_size": 256}})

        with tempfile.TemporaryDirectory() as td:
            bad_vocab_draft = os.path.join(td, "bad_vocab_draft")
            os.makedirs(bad_vocab_draft)
            with open(os.path.join(bad_vocab_draft, "manifest.json"), "w") as f:
                json.dump({"config": {"model_type": "qwen3", "vocab_size": 128}}, f)
            with open(os.path.join(bad_vocab_draft, "binding.json"), "w") as f:
                json.dump({"max_cache_len": 64}, f)
            open(os.path.join(bad_vocab_draft, "prefill.pt2"), "wb").close()
            open(os.path.join(bad_vocab_draft, "decode.pt2"), "wb").close()

            servicer: Any = server_mod.ExecutorServicer(device="cpu", work_dir=td)
            sentinel = object()
            servicer.engine = sentinel
            servicer.digest = "resident-digest"

            cases: list[tuple[str, plan_pb2.PlanFile, str, str, bytes, dict[str, str], str]] = [
                (
                    "missing draft.pt2 in gRPC LoadModel",
                    _fixed_plan(2),
                    "{}",
                    deepseek_binding,
                    b"",
                    {},
                    "missing draft.pt2",
                ),
                (
                    "model without drafter adapter",
                    _fixed_plan(1),
                    "{}",
                    unsupported_binding,
                    b"",
                    {},
                    "no drafter adapter",
                ),
                (
                    "qwen3_moe without draft_artifact",
                    _fixed_plan(2),
                    target_manifest,
                    qwen_binding,
                    b"v",
                    {},
                    "draft_artifact",
                ),
                (
                    "qwen3_moe missing verify.pt2",
                    plan_pb2.PlanFile(
                        speculation=plan_pb2.SpeculationPlan(
                            policy=plan_pb2.SPECULATION_POLICY_FIXED,
                            depth=2,
                            draft_artifact=bad_vocab_draft,
                        )
                    ),
                    target_manifest,
                    qwen_binding,
                    b"",
                    {},
                    "missing verify.pt2",
                ),
                (
                    "qwen3_moe draft vocab mismatch",
                    plan_pb2.PlanFile(
                        speculation=plan_pb2.SpeculationPlan(
                            policy=plan_pb2.SPECULATION_POLICY_FIXED,
                            depth=2,
                            draft_artifact=bad_vocab_draft,
                        )
                    ),
                    target_manifest,
                    qwen_binding,
                    b"v",
                    {},
                    "vocab_size",
                ),
                (
                    "speculation combined with PlanFile.segments",
                    plan_pb2.PlanFile(
                        speculation=plan_pb2.SpeculationPlan(
                            policy=plan_pb2.SPECULATION_POLICY_FIXED,
                            depth=2,
                        ),
                        segments=[
                            plan_pb2.Segment(
                                name="submod_0",
                                run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH,
                            )
                        ],
                    ),
                    "{}",
                    deepseek_binding,
                    b"",
                    {},
                    "PlanFile.segments",
                ),
                (
                    "speculation combined with dataflow switch",
                    _fixed_plan(2),
                    "{}",
                    deepseek_binding,
                    b"",
                    {"VXPU_DATAFLOW": "1"},
                    "dataflow",
                ),
                (
                    "speculation combined with layer_range switch",
                    _fixed_plan(2),
                    "{}",
                    deepseek_binding,
                    b"",
                    {"VXPU_DATAFLOW": "1", "VXPU_LAYER_RANGE": "0:2"},
                    "dataflow|layer_range",
                ),
            ]

            for (
                label,
                plan_msg,
                manifest_json,
                binding_json,
                verify_graph,
                plan_switches,
                expected_re,
            ) in cases:
                with self.subTest(label=label):
                    ctx = _FakeContext()
                    req = vxpu_pb2.LoadModelRequest(
                        manifest_json=manifest_json,
                        binding_json=binding_json,
                        prefill_graph=b"p",
                        decode_graph=b"d",
                        verify_graph=verify_graph,
                        plan=plan_switches,
                        plan_file=plan_msg,
                    )
                    resp = cast(vxpu_pb2.LoadModelResponse, servicer.LoadModel(req, ctx))
                    self.assertFalse(resp.success)
                    self.assertEqual(ctx.code, grpc.StatusCode.INVALID_ARGUMENT)
                    self.assertRegex(ctx.details, expected_re)
                    self.assertIs(servicer.engine, sentinel)
                    self.assertEqual(servicer.digest, "resident-digest")
                    self.assertIsNone(servicer.loading)

            # Even when draft.pt2 and verify.pt2 exist on disk, depth > draft.block
            # must be refused synchronously before evicting the resident engine.
            art_digest = hashlib.sha256(
                b"{}" + deepseek_binding.encode() + b"p" + b"d"
            ).hexdigest()
            art_dir = os.path.join(td, art_digest[:16])
            os.makedirs(art_dir, exist_ok=True)
            open(os.path.join(art_dir, "draft.pt2"), "wb").close()
            open(os.path.join(art_dir, "verify.pt2"), "wb").close()
            ctx = _FakeContext()
            req = vxpu_pb2.LoadModelRequest(
                manifest_json="{}",
                binding_json=deepseek_binding,
                prefill_graph=b"p",
                decode_graph=b"d",
                plan={},
                plan_file=_fixed_plan(4),
            )
            resp = cast(vxpu_pb2.LoadModelResponse, servicer.LoadModel(req, ctx))
            self.assertFalse(resp.success)
            self.assertEqual(ctx.code, grpc.StatusCode.INVALID_ARGUMENT)
            self.assertRegex(ctx.details, "exceeds artifact drafter block size")
            self.assertIs(servicer.engine, sentinel)
            self.assertEqual(servicer.digest, "resident-digest")
            self.assertIsNone(servicer.loading)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_separate_draft_preserves_target_process_knobs(self) -> None:
        import json

        import grpc

        from . import engine as engine_mod
        from . import export as export_mod
        from . import plan as plan_mod
        from . import server as server_mod
        from . import vxpu_pb2
        from .fixtures import tiny_qwen3_moe

        class _FakeContext:
            def __init__(self) -> None:
                self.code: object = None
                self.details: str = ""

            def set_code(self, code: object) -> None:
                self.code = code

            def set_details(self, details: str) -> None:
                self.details = details

        table_json = json.dumps(
            {
                "knobs": {
                    "GEMV_ROWS_MAX": 32,
                    "SHARED_FFN_GEMM_MIN_ROWS": 17,
                }
            }
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                target_model = tiny_qwen3_moe.write(
                    os.path.join(td, "target_model"), quant_method="gptq"
                )
                target_art = os.path.join(td, "target_art")
                _ = export_mod.export_artifact(
                    target_model, target_art, max_cache_len=64, step_tokens=4
                )
                draft_model = tiny_qwen3_moe.write_draft(os.path.join(td, "draft_model"))
                draft_art = os.path.join(td, "draft_art")
                _ = export_mod.export_artifact(draft_model, draft_art, max_cache_len=64)

                spec_plan = plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_FIXED,
                        depth=3,
                        draft_artifact=draft_art,
                    )
                )
                eng: Any = engine_mod.Engine(
                    target_art,
                    device="cpu",
                    plan=spec_plan,
                    plan_given={"VXPU_PLAN_TABLE": table_json},
                )
                self.assertIsNotNone(eng._drafter)

                knobs = cast(dict[str, object], plan_mod.effective_knobs())
                self.assertEqual(knobs["GEMV_ROWS_MAX"], 32)
                self.assertEqual(knobs["SHARED_FFN_GEMM_MIN_ROWS"], 17)

                # A refused LoadModel request must also leave resident knobs intact.
                servicer: Any = server_mod.ExecutorServicer(device="cpu", work_dir=td)
                servicer.engine = eng
                servicer.digest = "resident-digest"
                ctx = _FakeContext()
                bad_req = vxpu_pb2.LoadModelRequest(
                    manifest_json=json.dumps({"config": {"vocab_size": 256}}),
                    binding_json=json.dumps({"model_type": "qwen3_moe", "step_tokens": 4}),
                    prefill_graph=b"p",
                    decode_graph=b"d",
                    verify_graph=b"",
                    plan_file=spec_plan,
                )
                resp = cast(vxpu_pb2.LoadModelResponse, servicer.LoadModel(bad_req, ctx))
                self.assertFalse(resp.success)
                self.assertEqual(ctx.code, grpc.StatusCode.INVALID_ARGUMENT)

                knobs_after_refusal = cast(dict[str, object], plan_mod.effective_knobs())
                self.assertEqual(knobs_after_refusal["GEMV_ROWS_MAX"], 32)
                self.assertEqual(knobs_after_refusal["SHARED_FFN_GEMM_MIN_ROWS"], 17)
        finally:
            plan_mod.apply_knobs(None)


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class SpeculationEngineCPUTest(unittest.TestCase):
    """End-to-end fixed-depth speculative decoding tests on tiny DeepSeek CPU."""

    _td: tempfile.TemporaryDirectory[str] | None = None
    _model_dir: str = ""
    _drafter_art_dir: str = ""
    _nodraft_art_dir: str = ""
    _consistent_art_dir: str = ""
    _base_eng: Any = None
    _baseline_tokens: list[int] = []
    _baseline_logits: dict[int, Any] = {}
    _baseline_prompt: list[int] = [5, 12, 19, 26]

    @classmethod
    def setUpClass(cls) -> None:
        import torch
        from . import engine as engine_mod, export as export_mod

        cls._td = tempfile.TemporaryDirectory(prefix="vxpu-spec-test-")
        try:
            cls._model_dir = _write_tiny_model(
                os.path.join(cls._td.name, "model"), drafter=True
            )
            cls._drafter_art_dir = os.path.join(cls._td.name, "art_drafter")
            cls._nodraft_art_dir = os.path.join(cls._td.name, "art_nodraft")
            cls._consistent_art_dir = os.path.join(cls._td.name, "art_consistent")
            consistent_model_dir = os.path.join(cls._td.name, "model_consistent")

            _ = export_mod.export_artifact(
                cls._model_dir, cls._drafter_art_dir, max_cache_len=64, draft=True
            )
            _ = export_mod.export_artifact(
                cls._model_dir, cls._nodraft_art_dir, max_cache_len=64, draft=False
            )

            # Compute undrafted baseline trajectory and logits on the unmodified tiny model.
            cls._base_eng = engine_mod.Engine(
                cls._drafter_art_dir, device="cpu", plan=plan_pb2.PlanFile()
            )
            cls._baseline_logits = {}

            def record_base(pos: int, row: torch.Tensor) -> None:
                cls._baseline_logits[pos] = row.detach().clone()

            cls._baseline_tokens, _ = _generate_with_stats(
                cls._base_eng,
                cls._base_eng.new_session(),
                cls._baseline_prompt,
                max_new_tokens=12,
                logits_sink=record_base,
            )

            _build_consistent_drafter_artifact(
                cls._model_dir,
                consistent_model_dir,
                cls._consistent_art_dir,
                cls._baseline_tokens,
                max_cache_len=64,
            )
        except BaseException:
            cls._td.cleanup()
            cls._td = None
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        cls._base_eng = None
        if cls._td is not None:
            cls._td.cleanup()

    def test_no_speculation_plan_matches_default_and_skips_drafter_load(self) -> None:
        self.assertIsNone(getattr(self._base_eng, "_draft"))
        self.assertIsNone(getattr(self._base_eng, "_verify"))
        self.assertEqual(len(self._baseline_tokens), 12)

    def test_engine_refuses_unsupported_depth_and_artifact_without_drafter(self) -> None:
        from . import engine as engine_mod

        with self.assertRaisesRegex(ValueError, "exceeds artifact drafter block size"):
            _ = engine_mod.Engine(
                self._drafter_art_dir, device="cpu", plan=_fixed_plan(4)
            )
        with self.assertRaisesRegex(ValueError, "does not export a drafter"):
            _ = engine_mod.Engine(
                self._nodraft_art_dir, device="cpu", plan=_fixed_plan(1)
            )
        with self.assertRaisesRegex(ValueError, "depth > 0"):
            _ = engine_mod.Engine(
                self._drafter_art_dir, device="cpu", plan=_fixed_plan(0)
            )
        with_segments = _fixed_plan(2)
        with_segments.segments.add(
            name="submod_0", run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH
        )
        with self.assertRaisesRegex(ValueError, "PlanFile.segments"):
            _ = engine_mod.Engine(
                self._drafter_art_dir, device="cpu", plan=with_segments
            )
        with self.assertRaisesRegex(ValueError, "dataflow"):
            _ = engine_mod.Engine(
                self._drafter_art_dir,
                device="cpu",
                plan=_fixed_plan(2),
                plan_given={"VXPU_DATAFLOW": "1"},
            )

    def test_fixed_depth_matches_undrafted_across_depths_turns_and_cache_end(self) -> None:
        import torch
        from . import engine as engine_mod

        base_eng = self._base_eng
        s_base = base_eng.new_session()
        base_t1, _ = _generate_with_stats(
            base_eng, s_base, self._baseline_prompt, max_new_tokens=10
        )
        turn2_prompt = self._baseline_prompt + base_t1 + [31, 42]
        base_t2, _ = _generate_with_stats(
            base_eng, s_base, turn2_prompt, max_new_tokens=6
        )

        # Short prompt (< min_prefill_len=4) and near-max_cache_len prompt (56/64).
        short_prompt = [7, 14]
        base_short, _ = _generate_with_stats(
            base_eng, base_eng.new_session(), short_prompt, max_new_tokens=6
        )
        near_end_prompt = self._baseline_prompt * 14  # length 56 of 64
        base_near_end, _ = _generate_with_stats(
            base_eng, base_eng.new_session(), near_end_prompt, max_new_tokens=8
        )

        for depth in (2, 3):
            eng = engine_mod.Engine(
                self._drafter_art_dir, device="cpu", plan=_fixed_plan(depth)
            )
            spec_logits: dict[int, torch.Tensor] = {}

            def record_spec(pos: int, row: torch.Tensor) -> None:
                spec_logits[pos] = row.detach().clone()

            s_spec = eng.new_session()
            t1, _ = _generate_with_stats(
                eng,
                s_spec,
                self._baseline_prompt,
                max_new_tokens=10,
                logits_sink=record_spec,
            )
            self.assertEqual(t1, base_t1, f"depth={depth} turn 1 mismatch")
            for pos in range(len(base_t1)):
                self.assertIn(pos, spec_logits, f"missing logits at pos={pos}")
                self.assertEqual(
                    int(spec_logits[pos].argmax().item()),
                    int(self._baseline_logits[pos].argmax().item()),
                    f"depth={depth} logits argmax mismatch at pos={pos}",
                )

            t2, _ = _generate_with_stats(eng, s_spec, turn2_prompt, max_new_tokens=6)
            self.assertEqual(t2, base_t2, f"depth={depth} turn 2 mismatch")

            short_t, _ = _generate_with_stats(
                eng, eng.new_session(), short_prompt, max_new_tokens=6
            )
            self.assertEqual(short_t, base_short, f"depth={depth} short prompt mismatch")

            near_end_t, _ = _generate_with_stats(
                eng, eng.new_session(), near_end_prompt, max_new_tokens=8
            )
            self.assertEqual(
                near_end_t, base_near_end, f"depth={depth} near-cache-end mismatch"
            )

    def test_consistent_drafter_yields_more_than_one_token_per_step_identically(self) -> None:
        from . import engine as engine_mod, physplan

        undrafted = engine_mod.Engine(self._consistent_art_dir, device="cpu")
        with tempfile.TemporaryDirectory(prefix="vxpu-spec-rec-") as rec_dir:
            undrafted_rec_path = os.path.join(rec_dir, "undrafted.pb")
            spec_rec_path = os.path.join(rec_dir, "spec.pb")
            undrafted.run_record_file = undrafted_rec_path
            undrafted_tokens, _ = _generate_with_stats(
                undrafted,
                undrafted.new_session(),
                self._baseline_prompt,
                max_new_tokens=12,
            )
            # Backbone weights are unchanged from the base fixture.
            self.assertEqual(undrafted_tokens, self._baseline_tokens)
            undrafted_rec = physplan.read_plan_file(undrafted_rec_path)
            self.assertAlmostEqual(undrafted_rec.stats.tokens_a_stream_a_step, 1.0)
            self.assertFalse(undrafted_rec.stats.HasField("accepted_drafts_a_step"))

            spec_eng = engine_mod.Engine(
                self._consistent_art_dir, device="cpu", plan=_fixed_plan(3)
            )
            spec_eng.run_record_file = spec_rec_path
            spec_tokens, stats = _generate_with_stats(
                spec_eng,
                spec_eng.new_session(),
                self._baseline_prompt,
                max_new_tokens=12,
            )
            self.assertEqual(spec_tokens, undrafted_tokens)

            decode_steps = int(stats["decode_steps"])
            self.assertGreater(decode_steps, 0)
            # Token 0 comes from prefill; the remaining tokens come from decode_steps.
            avg_tokens_per_step = (len(spec_tokens) - 1) / decode_steps
            expected_accepted_per_step = (
                len(spec_tokens) - 1 - decode_steps
            ) / decode_steps
            self.assertGreater(
                avg_tokens_per_step,
                1.0,
                f"expected average tokens/step > 1.0, got {avg_tokens_per_step:.2f} "
                f"(generated={len(spec_tokens)}, decode_steps={decode_steps})",
            )

            spec_rec = physplan.read_plan_file(spec_rec_path)
            self.assertTrue(spec_rec.stats.HasField("median_step_ms"))
            self.assertTrue(spec_rec.stats.HasField("tokens_a_stream_a_step"))
            self.assertTrue(spec_rec.stats.HasField("accepted_drafts_a_step"))
            self.assertAlmostEqual(
                spec_rec.stats.tokens_a_stream_a_step, avg_tokens_per_step
            )
            self.assertAlmostEqual(
                spec_rec.stats.accepted_drafts_a_step, expected_accepted_per_step
            )
            undrafted.run_record_file = None
            spec_eng.run_record_file = None

        # Stopping on EOS mid-accepted-prefix matches undrafted decode.
        eos_target = undrafted_tokens[2]
        eos_undrafted, eos_u_stats = _generate_with_stats(
            undrafted,
            undrafted.new_session(),
            self._baseline_prompt,
            max_new_tokens=12,
            extra_eos_ids=[eos_target],
        )
        eos_spec, eos_s_stats = _generate_with_stats(
            spec_eng,
            spec_eng.new_session(),
            self._baseline_prompt,
            max_new_tokens=12,
            extra_eos_ids=[eos_target],
        )
        self.assertEqual(eos_spec, eos_undrafted)
        self.assertEqual(eos_s_stats["finish_reason"], eos_u_stats["finish_reason"])

        # Stopping on max_new_tokens mid-accepted-prefix matches undrafted decode.
        short_spec, _ = _generate_with_stats(
            spec_eng, spec_eng.new_session(), self._baseline_prompt, max_new_tokens=3
        )
        self.assertEqual(short_spec, undrafted_tokens[:3])


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class SpeculationEngineCUDATest(unittest.TestCase):
    """CUDA verification of fixed-depth speculative decoding on tiny DeepSeek."""

    def test_fixed_depth_cuda_matches_undrafted_with_acceptance(self) -> None:
        import torch
        from . import engine as engine_mod, export as export_mod

        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        prompt = [5, 12, 19, 26]
        with tempfile.TemporaryDirectory(prefix="vxpu-spec-cuda-") as td:
            model_dir = _write_tiny_model(os.path.join(td, "model"), drafter=True)
            consistent_model_dir = os.path.join(td, "model_consistent")
            art_dir = os.path.join(td, "art")
            consistent_art_dir = os.path.join(td, "art_consistent")

            _ = export_mod.export_artifact(
                model_dir, art_dir, max_cache_len=64, draft=True
            )

            base_eng = engine_mod.Engine(art_dir, device="cuda")
            base_tokens, _ = _generate_with_stats(
                base_eng, base_eng.new_session(), prompt, max_new_tokens=12
            )

            _build_consistent_drafter_artifact(
                model_dir,
                consistent_model_dir,
                consistent_art_dir,
                base_tokens,
                max_cache_len=64,
            )

            undrafted = engine_mod.Engine(consistent_art_dir, device="cuda")
            u_tokens, _ = _generate_with_stats(
                undrafted, undrafted.new_session(), prompt, max_new_tokens=12
            )
            spec_eng = engine_mod.Engine(
                consistent_art_dir, device="cuda", plan=_fixed_plan(3)
            )
            s_tokens, stats = _generate_with_stats(
                spec_eng, spec_eng.new_session(), prompt, max_new_tokens=12
            )

            self.assertEqual(s_tokens, u_tokens)
            decode_steps = int(stats["decode_steps"])
            self.assertGreater(decode_steps, 0)
            avg_tokens_per_step = (len(s_tokens) - 1) / decode_steps
            self.assertGreater(avg_tokens_per_step, 1.0)
            print(
                f"CUDA fixed-depth speculation (depth=3): tokens={s_tokens}, "
                f"generated={len(s_tokens)}, decode_steps={decode_steps}, "
                f"avg_tokens_per_step={avg_tokens_per_step:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()

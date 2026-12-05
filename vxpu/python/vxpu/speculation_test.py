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

"""Tests for PlanFile-driven fixed-depth speculative decoding invariants."""

import importlib.util
import json
import os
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


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class SpeculationValidationTest(unittest.TestCase):
    """Plan validation, refusal, and executor knob-isolation checks."""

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
                        verify_program="verify",
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "unspecified policy"):
            _ = speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_UNSPECIFIED,
                        draft_program="draft",
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "no program 'draft'"):
            _ = speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_FIXED,
                        depth=2,
                        draft_program="draft",
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "empty artifact"):
            _ = speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_FIXED,
                        depth=2,
                        draft_program="draft",
                    ),
                    programs=[plan_pb2.Program(name="draft", graph="decode.pt2")],
                )
            )
        self.assertEqual(
            speculation.validate_plan(
                plan_pb2.PlanFile(
                    speculation=plan_pb2.SpeculationPlan(
                        policy=plan_pb2.SPECULATION_POLICY_FIXED,
                        depth=2,
                        verify_program="verify",
                        draft_program="draft",
                    ),
                    programs=[
                        plan_pb2.Program(name="verify", graph="verify.pt2"),
                        plan_pb2.Program(
                            name="draft", graph="decode.pt2", artifact="/tmp/draft"
                        ),
                    ],
                )
            ),
            2,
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
            with self.assertRaisesRegex(ValueError, "draft program"):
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
        with_segments.programs.add(
            name="verify",
            graph="verify.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0", run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH
                )
            ],
        )
        speculation.check_plan_compatibility(with_segments, clean_switches)

        bad_draft_program = plan_pb2.PlanFile(
            speculation=plan_pb2.SpeculationPlan(draft_program="draft")
        )
        with self.assertRaisesRegex(ValueError, "draft_program"):
            _ = speculation.validate_plan(bad_draft_program)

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

    def test_separate_draft_preserves_target_process_knobs(self) -> None:
        from . import engine as engine_mod
        from . import export as export_mod
        from . import plan as plan_mod
        from .fixtures import tiny_qwen3_moe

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
                        verify_program="verify",
                        draft_program="draft",
                    ),
                    programs=[
                        plan_pb2.Program(name="verify", graph="verify.pt2"),
                        plan_pb2.Program(
                            name="draft",
                            graph="decode.pt2",
                            artifact=draft_art,
                        ),
                    ],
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
        finally:
            plan_mod.apply_knobs(None)

    def test_separate_model_drafter_wraps_program_in_plan_without_duplicate_apply(self) -> None:
        from unittest import mock

        from . import engine as engine_mod
        from . import physplan, speculation

        draft_prog = plan_pb2.Program(
            name="draft",
            graph="decode.pt2",
            artifact="/tmp/draft_art",
            artifact_md5="draft_md5",
            sites=[
                plan_pb2.PlanSite(
                    id="layers.0.experts",
                    kind=plan_pb2.SITE_KIND_EXPERT_OP,
                    strategy="fused",
                )
            ],
        )
        with (
            mock.patch.object(engine_mod, "Engine") as mock_engine,
            mock.patch.object(
                physplan, "apply_program_env", wraps=physplan.apply_program_env
            ) as spy_apply,
        ):
            _ = speculation.SeparateModelDrafter(
                "/tmp/draft_art", device="cpu", program=draft_prog
            )
            spy_apply.assert_not_called()
            mock_engine.assert_called_once()
            _, kwargs = mock_engine.call_args
            self.assertIsNone(kwargs["plan_given"])
            self.assertNotIn("program", kwargs)
            self.assertFalse(kwargs["apply_process_knobs"])
            draft_plan = kwargs["plan"]
            self.assertIsInstance(draft_plan, plan_pb2.PlanFile)
            self.assertEqual(draft_plan.artifact_md5, "draft_md5")
            self.assertEqual(len(draft_plan.programs), 1)
            self.assertEqual(draft_plan.programs[0].name, "draft")

    def test_separate_model_drafter_avoids_reset_and_prefill_during_decode(self) -> None:
        from contextlib import nullcontext
        from unittest import mock

        import torch

        from . import engine as engine_mod
        from . import speculation

        class _FakeDraftEngine:
            def __init__(self, *, prefill_from_zero: bool) -> None:
                self.binding: dict[str, object] = (
                    {"prefill_from_zero": True} if prefill_from_zero else {}
                )
                self.min_prefill_len: int = 2
                self.resets: int = 0
                self.prefill_calls: list[tuple[list[int], list[int]]] = []
                self.decode_calls: list[tuple[int, int]] = []
                self._vocab: int = 64

            def new_session(self) -> str:
                return "s0"

            def external_scope(self) -> Any:
                return nullcontext()

            def reset_session(self, session_id: str) -> None:
                del session_id
                self.resets += 1

            def bind_session(self, session_id: str) -> None:
                del session_id

            def prefill_step(
                self, input_ids: torch.Tensor, cache_position: torch.Tensor
            ) -> torch.Tensor:
                self.prefill_calls.append(
                    (
                        [int(input_ids[0, i].item()) for i in range(input_ids.shape[1])],
                        [int(cache_position[i].item()) for i in range(cache_position.shape[0])],
                    )
                )
                return torch.zeros((1, input_ids.shape[1], self._vocab))

            def decode_step(
                self, input_ids: torch.Tensor, cache_position: torch.Tensor
            ) -> torch.Tensor:
                # GraphedSegment checks exact contiguous shapes and strides.
                if tuple(input_ids.shape) != (1, 1) or input_ids.stride() != (1, 1):
                    raise AssertionError(
                        f"bad input_ids shape/stride: {input_ids.shape} {input_ids.stride()}"
                    )
                if tuple(cache_position.shape) != (1,) or cache_position.stride() != (1,):
                    raise AssertionError(
                        f"bad cache_position shape/stride: {cache_position.shape} {cache_position.stride()}"
                    )
                tok = int(input_ids[0, 0].item())
                pos = int(cache_position[0].item())
                self.decode_calls.append((tok, pos))
                logits = torch.zeros((1, 1, self._vocab))
                logits[0, 0, (tok + 1) % self._vocab] = 10.0
                return logits

        captured_prog = plan_pb2.Program(
            name="draft",
            graph="decode.pt2",
            artifact="/tmp/draft_art",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    run=plan_pb2.SEGMENT_RUN_CAPTURED,
                    package_key="a" * 32,
                )
            ],
        )

        # Case 1: Compiled draft model prefills an 18-token prompt through decode_step
        # during prefill_prefix, then never calls reset_session or prefill_step across
        # full-accept, partial-accept, and zero-accept rollbacks in draft_tokens.
        fake = _FakeDraftEngine(prefill_from_zero=False)
        with mock.patch.object(engine_mod, "Engine", return_value=fake):
            drafter = speculation.SeparateModelDrafter(
                "/tmp/draft_art", device="cpu", program=captured_prog
            )
        sid = drafter.new_session()
        prompt18 = list(range(1, 19))
        drafter.prefill_prefix(sid, prompt18, "cpu")
        self.assertEqual(fake.resets, 0)
        self.assertEqual(fake.prefill_calls, [])
        self.assertEqual(fake.decode_calls, [(tok, i) for i, tok in enumerate(prompt18)])

        fake.decode_calls.clear()
        proposals = drafter.draft_tokens(sid, prompt18, 20, 18, 3, "cpu")
        self.assertEqual(proposals, [21, 22, 23])
        self.assertEqual(fake.resets, 0)
        self.assertEqual(fake.prefill_calls, [])
        self.assertEqual(fake.decode_calls, [(20, 18), (21, 19), (22, 20)])

        # Partial accept (1 draft accepted) + rollback to position 20: next step needs
        # zero prefix catch-up, zero reset, and zero prefill_step.
        drafter.rollback(sid, 20)
        fake.decode_calls.clear()
        prefix_after_partial = prompt18 + [20, 21]
        proposals = drafter.draft_tokens(sid, prefix_after_partial, 30, 20, 3, "cpu")
        self.assertEqual(proposals, [31, 32, 33])
        self.assertEqual(fake.resets, 0)
        self.assertEqual(fake.prefill_calls, [])
        self.assertEqual(fake.decode_calls, [(30, 20), (31, 21), (32, 22)])

        # Full accept (all 3 drafts accepted): draft KV missed only the 3rd draft (33),
        # so next step feeds that single delta token via decode_step, never prefill_step.
        drafter.rollback(sid, 24)
        fake.decode_calls.clear()
        prefix_after_full = prefix_after_partial + [30, 31, 32, 33]
        proposals = drafter.draft_tokens(sid, prefix_after_full, 40, 24, 3, "cpu")
        self.assertEqual(proposals, [41, 42, 43])
        self.assertEqual(fake.resets, 0)
        self.assertEqual(fake.prefill_calls, [])
        self.assertEqual(fake.decode_calls, [(33, 23), (40, 24), (41, 25), (42, 26)])

        # Case 2: Even if prefill_from_zero is set and an incremental multi-token delta
        # arrives during draft_tokens, decode feeds delta via decode_step without reset.
        fake_pfz = _FakeDraftEngine(prefill_from_zero=True)
        with mock.patch.object(engine_mod, "Engine", return_value=fake_pfz):
            drafter_pfz = speculation.SeparateModelDrafter(
                "/tmp/draft_art", device="cpu", program=None
            )
        sid_pfz = drafter_pfz.new_session()
        drafter_pfz.prefill_prefix(sid_pfz, prompt18, "cpu")
        self.assertEqual(fake_pfz.resets, 0)
        self.assertEqual(len(fake_pfz.prefill_calls), 1)
        fake_pfz.prefill_calls.clear()
        fake_pfz.decode_calls.clear()
        extended = prompt18 + [20, 21, 22]
        proposals = drafter_pfz.draft_tokens(sid_pfz, extended, 23, 21, 2, "cpu")
        self.assertEqual(proposals, [24, 25])
        self.assertEqual(fake_pfz.resets, 0)
        self.assertEqual(fake_pfz.prefill_calls, [])
        self.assertEqual(
            fake_pfz.decode_calls, [(20, 18), (21, 19), (22, 20), (23, 21), (24, 22)]
        )

    def test_engine_prefills_separate_draft_and_avoids_eager_decode_on_last_token(
        self,
    ) -> None:
        from unittest import mock

        from . import engine as engine_mod
        from . import export as export_mod
        from .fixtures import tiny_qwen3_moe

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

            base_eng: Any = engine_mod.Engine(target_art, device="cpu")
            prompt18 = [57, 146, 242, 100, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143, 154]
            base_sid = base_eng.new_session()
            base_tokens: list[int] = []
            for ev in base_eng.generate(
                base_sid, prompt18, 12, engine_mod.SamplingParams(do_sample=False)
            ):
                base_tokens.extend(ev.get("token_ids", []))

            spec_plan = plan_pb2.PlanFile(
                speculation=plan_pb2.SpeculationPlan(
                    policy=plan_pb2.SPECULATION_POLICY_FIXED,
                    depth=3,
                    verify_program="verify",
                    draft_program="draft",
                ),
                programs=[
                    plan_pb2.Program(name="verify", graph="verify.pt2"),
                    plan_pb2.Program(
                        name="draft",
                        graph="decode.pt2",
                        artifact=draft_art,
                    ),
                ],
            )
            spec_eng: Any = engine_mod.Engine(target_art, device="cpu", plan=spec_plan)
            # Mark _verify_split non-None to exercise the packaged verify path when
            # remaining == 1 without invoking eager _decode_run.
            spec_eng._verify_split = spec_eng._verify_run
            drafter = spec_eng._drafter
            assert drafter is not None

            with (
                mock.patch.object(
                    drafter, "prefill_prefix", wraps=drafter.prefill_prefix
                ) as spy_prefill_prefix,
                mock.patch.object(
                    drafter._engine, "reset_session", wraps=drafter._engine.reset_session
                ) as spy_draft_reset,
                mock.patch.object(
                    spec_eng, "_decode_run", side_effect=AssertionError("unexpected eager _decode_run")
                ),
            ):
                # Use max_new_tokens=2 so remaining==1 is hit immediately on step 0,
                # and max_new_tokens=12 so multiple draft/verify/rollback steps run.
                for max_new in (2, 12):
                    sid = spec_eng.new_session()
                    spec_tokens: list[int] = []
                    for ev in spec_eng.generate(
                        sid, prompt18, max_new, engine_mod.SamplingParams(do_sample=False)
                    ):
                        spec_tokens.extend(ev.get("token_ids", []))
                    self.assertEqual(spec_tokens, base_tokens[:max_new])
                self.assertEqual(spy_prefill_prefix.call_count, 2)
                self.assertEqual(spy_draft_reset.call_count, 0)


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

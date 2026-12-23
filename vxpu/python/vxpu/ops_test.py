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

"""Unit tests for kernel package self-registration on vxpu.ops."""

from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import ops, plan


class OpsSelfRegistrationTest(unittest.TestCase):
    """Verifies self-registration of ops, contexts, and attribute lookup on vxpu.ops."""

    def test_fp8_block_grouped_mm_self_registered(self) -> None:
        """Verifies fp8_block_grouped_mm is exposed on vxpu.ops and SELECTION via discovery."""
        self.assertIn("fp8_block_grouped_mm", dir(ops))
        self.assertIn("vxpu::fp8_block_grouped_mm", ops.SELECTION)
        self.assertIsNotNone(plan.reference_of("vxpu::fp8_block_grouped_mm"))
        self.assertTrue(callable(ops.fp8_block_grouped_mm))

        with self.assertRaises(AttributeError):
            _ = getattr(ops, "nonexistent_self_registered_op")

    def test_register_op_and_context_validation(self) -> None:
        """Verifies register_op, register_fake, and register_context reject invalid names and collisions."""
        def _noop(*_args: Any) -> None:
            return None

        def _dummy_ctx(*_args: Any) -> tuple[str, str, dict[str, Any]]:
            return "cpu", "", {}

        for bad_name in ("no_namespace", "vxpu::", "vxpu::bad-name", "vxpu::a::b", "vxpu::class", "vxpu::def"):
            with self.assertRaises(ValueError):
                ops.register_op(bad_name)
            with self.assertRaises(ValueError):
                ops.register_fake(bad_name)
            with self.assertRaises(ValueError):
                ops.register_context(bad_name)

        original_grouped_mm = ops.fp8_block_grouped_mm
        with self.assertRaises(ValueError):
            ops.register_op("vxpu::fp8_block_grouped_mm")(_noop)
        self.assertIs(ops.fp8_block_grouped_mm, original_grouped_mm)

        with self.assertRaises(ValueError):
            ops.register_op("vxpu::fp8_linear")(_noop)
        with self.assertRaises(ValueError):
            ops.register_context("vxpu::fp8_block_grouped_mm")(_dummy_ctx)

    def test_dynamic_self_registered_op_end_to_end(self) -> None:
        """Verifies a dynamically registered op works through ops.<op>, torch.ops, fake mode, context, and select."""
        op_name = "vxpu::test_self_reg_scale"
        short_name = "test_self_reg_scale"
        ops_mod: Any = ops
        fake_calls = 0

        def _cleanup() -> None:
            ops_mod._OPS.pop(short_name, None)
            ops_mod.SELECTION.pop(op_name, None)
            plan.REGISTRY.pop(op_name, None)

        self.addCleanup(_cleanup)

        @ops.register_op(op_name, mutates_args=())
        def _test_self_reg_scale(x: torch.Tensor, factor: float) -> torch.Tensor:
            if x.is_meta:
                return torch.empty_like(x)
            return cast(torch.Tensor, ops.select(op_name, x, factor).fn(x, factor))

        @ops.register_fake(op_name)
        def _test_self_reg_scale_fake(x: torch.Tensor, factor: float) -> torch.Tensor:
            nonlocal fake_calls
            fake_calls += 1
            return torch.empty_like(x)

        @ops.register_context(op_name)
        def _ctx(x: torch.Tensor, factor: float) -> tuple[str, str, dict[str, Any]]:
            return x.device.type, f"n={x.numel()} f={factor}", {"rows": x.numel()}

        @plan.implementation(
            op_name,
            "reference",
            devices=("cpu",),
            numerics="bit-identical",
            when="multiplies input tensor by factor",
            reference=True,
        )
        def _ref(x: torch.Tensor, factor: float) -> torch.Tensor:
            return x * factor

        x = torch.tensor([1.0, 2.0, 3.0])
        self.assertEqual(ops.context(op_name, x, 2.5), ("cpu", "n=3 f=2.5", {"rows": 3}))
        self.assertEqual(ops.select(op_name, x, 2.5).name, "reference")
        torch.testing.assert_close(cast(torch.Tensor, ops.test_self_reg_scale(x, 2.5)), x * 2.5)
        ops_ns: Any = getattr(torch.ops, "vxpu")
        torch.testing.assert_close(cast(torch.Tensor, ops_ns.test_self_reg_scale.default(x, 2.5)), x * 2.5)

        with FakeTensorMode():
            fake_x = torch.empty((4,), dtype=torch.float32)
            fake_out = cast(torch.Tensor, ops.test_self_reg_scale(fake_x, 2.5))
            self.assertEqual(fake_out.shape, fake_x.shape)
            self.assertEqual(fake_out.dtype, fake_x.dtype)
            fake_out_ns = cast(torch.Tensor, ops_ns.test_self_reg_scale.default(fake_x, 2.5))
            self.assertEqual(fake_out_ns.shape, fake_x.shape)
        self.assertEqual(fake_calls, 2)

        def _replacement(x: torch.Tensor, factor: float) -> torch.Tensor:
            return x * 0.0

        with self.assertRaises(ValueError):
            ops.register_op(op_name, mutates_args=())(_replacement)
        torch.testing.assert_close(cast(torch.Tensor, ops.test_self_reg_scale(x, 2.5)), x * 2.5)
        torch.testing.assert_close(cast(torch.Tensor, ops_ns.test_self_reg_scale.default(x, 2.5)), x * 2.5)


if __name__ == "__main__":
    unittest.main()

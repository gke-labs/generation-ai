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

"""Unit tests for graph lowering and kernel digest computation."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from google.protobuf import json_format
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import kernels, lower, plan, plan_pb2, triton_ops


class LowerTest(unittest.TestCase):

    def setUp(self):
        self.old_gemv = getattr(triton_ops, "GEMV_ROWS_MAX", None)
        self.old_fp4_direct_max = getattr(triton_ops, "FP4_DIRECT_MAX", None)
        self.old_allreduce_block = getattr(triton_ops, "ALLREDUCE_BLOCK", None)
        self.old_base_cache_dir = lower._base_cache_dir
        self.old_memo_digest = lower._memo_digest
        self.old_keyed_cache_dir = lower._keyed_cache_dir
        self.old_cache_env = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        lower._base_cache_dir = None
        lower._memo_digest = None
        lower._keyed_cache_dir = None

    def tearDown(self):
        lower._base_cache_dir = self.old_base_cache_dir
        lower._memo_digest = self.old_memo_digest
        lower._keyed_cache_dir = self.old_keyed_cache_dir
        if self.old_cache_env is None:
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = self.old_cache_env

        if self.old_gemv is None:
            if hasattr(triton_ops, "GEMV_ROWS_MAX"):
                delattr(triton_ops, "GEMV_ROWS_MAX")
        else:
            triton_ops.GEMV_ROWS_MAX = self.old_gemv

        if self.old_fp4_direct_max is None:
            if hasattr(triton_ops, "FP4_DIRECT_MAX"):
                delattr(triton_ops, "FP4_DIRECT_MAX")
        else:
            triton_ops.FP4_DIRECT_MAX = self.old_fp4_direct_max

        if self.old_allreduce_block is None:
            if hasattr(triton_ops, "ALLREDUCE_BLOCK"):
                delattr(triton_ops, "ALLREDUCE_BLOCK")
        else:
            triton_ops.ALLREDUCE_BLOCK = self.old_allreduce_block

    def test_kernel_digest_and_key_cache_dir(self):
        triton_ops.GEMV_ROWS_MAX = 8
        d1 = lower.kernel_digest()
        self.assertEqual(len(d1), 16)
        cache_dir_1 = lower.key_cache_dir()
        self.assertTrue(cache_dir_1.endswith(f"vxpu-kernels-{d1}"))
        self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), cache_dir_1)

        # Recomputing with a new knob updates the cache directory and environment variable.
        triton_ops.GEMV_ROWS_MAX = 16
        d2 = lower.kernel_digest()
        self.assertEqual(len(d2), 16)
        self.assertNotEqual(d1, d2)

        cache_dir_2 = lower.key_cache_dir()
        self.assertTrue(cache_dir_2.endswith(f"vxpu-kernels-{d2}"))
        self.assertNotEqual(cache_dir_1, cache_dir_2)
        self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), cache_dir_2)
        # Verify base directory was not nested.
        self.assertNotIn("vxpu-kernels-", os.path.dirname(cache_dir_2))

        # Idempotent when digest does not change.
        self.assertEqual(lower.key_cache_dir(), cache_dir_2)

        # kernel_digest does not change when FP4_DIRECT_MAX changes.
        triton_ops.FP4_DIRECT_MAX = 10
        d3 = lower.kernel_digest()
        self.assertEqual(d3, d2)
        self.assertEqual(lower.key_cache_dir(), cache_dir_2)

        # kernel_digest does not change when ALLREDUCE_BLOCK changes.
        triton_ops.ALLREDUCE_BLOCK = 1024
        d4 = lower.kernel_digest()
        self.assertEqual(d4, d2)
        self.assertEqual(lower.key_cache_dir(), cache_dir_2)

        # An inherited keyed directory in TORCHINDUCTOR_CACHE_DIR strips to its parent.
        lower._base_cache_dir = None
        lower._memo_digest = None
        lower._keyed_cache_dir = None
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/ti/vxpu-kernels-0123456789abcdef"
        cache_dir_inherited = lower.key_cache_dir()
        self.assertEqual(os.path.dirname(cache_dir_inherited), "/tmp/ti")
        self.assertTrue(cache_dir_inherited.startswith("/tmp/ti/vxpu-kernels-"))

    def test_kernel_digest_tiny_model_preserved(self) -> None:
        """Verifies kernel_digest determinism, format, knob sensitivity, and source sensitivity."""
        saved = {
            "GEMV_ROWS_MAX": getattr(triton_ops, "GEMV_ROWS_MAX", None),
            "FP4_NATIVE": getattr(triton_ops, "FP4_NATIVE", None),
            "ALLREDUCE_BLOCK": getattr(triton_ops, "ALLREDUCE_BLOCK", None),
            "FP4_DIRECT_MAX": getattr(triton_ops, "FP4_DIRECT_MAX", None),
            "FP4_GU_BN": getattr(triton_ops, "FP4_GU_BN", None),
        }
        try:
            triton_ops.GEMV_ROWS_MAX = 16
            triton_ops.FP4_NATIVE = False
            digest = lower.kernel_digest()
            self.assertRegex(digest, r"^[0-9a-f]{16}$")
            self.assertEqual(lower.kernel_digest(), digest)

            # Outside-segment knobs preserve the kernel digest.
            triton_ops.ALLREDUCE_BLOCK = 1024
            triton_ops.FP4_DIRECT_MAX = 10
            triton_ops.FP4_GU_BN = 64
            self.assertEqual(lower.kernel_digest(), digest)

            # Covered knobs invalidate the kernel digest.
            triton_ops.GEMV_ROWS_MAX = 32
            self.assertNotEqual(lower.kernel_digest(), digest)
            triton_ops.GEMV_ROWS_MAX = 16

            triton_ops.FP4_NATIVE = True
            self.assertNotEqual(lower.kernel_digest(), digest)
            triton_ops.FP4_NATIVE = False

            # Mutating a covered kernel module's source content invalidates the digest.
            sources = lower._lowerable_kernel_sources()
            self.assertTrue(sources)
            first_name, first_src = sources[0]
            mutated = [(first_name, first_src + b"\n# edit\n"), *sources[1:]]
            with mock.patch.object(lower, "_lowerable_kernel_sources", return_value=mutated):
                self.assertNotEqual(lower.kernel_digest(), digest)
        finally:
            for k, v in saved.items():
                if v is None:
                    if hasattr(triton_ops, k):
                        delattr(triton_ops, k)
                else:
                    setattr(triton_ops, k, v)

    def test_kernel_digest_covers_lowerable_int4_modules(self) -> None:
        """Verifies kernel_digest covers every lowerable kernel module discovered under vxpu.kernels."""
        catalog = plan_pb2.KernelCatalog()
        json_format.Parse(plan._default_catalog_path().read_text(encoding="utf-8"), catalog)
        lowerable_bodies = {(body.op, body.name) for body in catalog.bodies if body.lowerable}

        kernels_dir = os.path.join(os.path.dirname(__file__), "kernels")
        expected: set[str] = set()
        for mod_name in kernels.discover():
            parts = mod_name.split(".")
            if len(parts) != 4:
                continue
            op_dir, variant_name = parts[2], parts[3]
            if (f"vxpu::{op_dir}", variant_name) not in lowerable_bodies:
                continue
            expected.add(mod_name)
            if os.path.isfile(os.path.join(kernels_dir, op_dir, "_triton_kernel.py")):
                expected.add(f"vxpu.kernels.{op_dir}._triton_kernel")

        self.assertTrue(expected, "expected at least one lowerable module under vxpu.kernels")
        expected.add("vxpu.kernels._triton_util")

        sources = lower._lowerable_kernel_sources()
        names = [name for name, _ in sources]
        self.assertEqual(names, sorted(names))
        self.assertIn("vxpu.kernels._triton_util", names)
        self.assertEqual(names, sorted(expected))
        for name, src in sources:
            self.assertTrue(src, f"{name} has empty source bytes")

        base_digest = lower.kernel_digest()
        for target in names:
            mutated = [(n, src + b"\n# edit\n" if n == target else src) for n, src in sources]
            with mock.patch.object(lower, "_lowerable_kernel_sources", return_value=mutated):
                self.assertNotEqual(
                    lower.kernel_digest(),
                    base_digest,
                    f"editing {target} did not invalidate kernel_digest()",
                )

    def test_is_compiled_in_knob_unknown_refused(self):
        with self.assertRaises(KeyError):
            lower.is_compiled_in_knob("UNKNOWN_KNOB")

    def test_package_cache_key_includes_kernel_digest(self):
        from . import aoti

        g = torch.fx.Graph()
        x = g.placeholder("x")
        g.output(x)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        args = [torch.empty((1, 8), dtype=torch.bfloat16)]

        triton_ops.GEMV_ROWS_MAX = 8
        k1 = aoti.cache_key(gm, args)

        # In-segment knob change updates aoti.cache_key (#490).
        triton_ops.GEMV_ROWS_MAX = 16
        k2 = aoti.cache_key(gm, args)
        self.assertNotEqual(k1, k2)

        # Outside-segment knob does not change aoti.cache_key.
        triton_ops.FP4_DIRECT_MAX = 10
        k3 = aoti.cache_key(gm, args)
        self.assertEqual(k3, k2)

    def test_site_bytes(self):
        with FakeTensorMode():
            g = torch.fx.Graph()
            x = g.placeholder("x")
            x.meta["val"] = torch.empty((1, 16), dtype=torch.bfloat16)

            p_model_w = g.placeholder("p_model_w")
            p_model_w.meta["val"] = torch.empty((16, 8), dtype=torch.float8_e4m3fn)

            b_model_cache = g.placeholder("b_model_cache")
            b_model_cache.meta["val"] = torch.empty((64, 8), dtype=torch.bfloat16)

            perm = g.call_function(torch.ops.aten.permute.default, (p_model_w, [1, 0]))
            perm.meta["val"] = torch.empty((8, 16), dtype=torch.float8_e4m3fn)

            mm = g.call_function(torch.ops.aten.mm.default, (x, perm))
            mm.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)

            add = g.call_function(torch.ops.aten.add.Tensor, (b_model_cache, mm))
            add.meta["val"] = torch.empty((64, 8), dtype=torch.bfloat16)

            buf = g.get_attr("model_buf")

            buf_op = g.call_function(torch.ops.aten.add.Tensor, (mm, buf))
            buf_op.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)

            class Mod(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model_buf = torch.empty((1, 8), dtype=torch.bfloat16)

            gm = torch.fx.GraphModule(Mod(), g)

            # mm site reads: weights: 128 (16x8 fp8), activations: 48 (1x16 bf16 input [32] + 1x8 bf16 output [16]), state: 0
            sb_mm = lower.site_bytes(gm, mm)
            self.assertEqual(sb_mm.weights, 128)
            self.assertEqual(sb_mm.activations, 48)
            self.assertEqual(sb_mm.state, 0)

            # add site reads: weights: 0, activations: 1040 (1x8 bf16 input [16] + 64x8 bf16 output [1024]), state: 1024 (64x8 bf16)
            sb_add = lower.site_bytes(gm, add)
            self.assertEqual(sb_add.weights, 0)
            self.assertEqual(sb_add.activations, 1040)
            self.assertEqual(sb_add.state, 1024)

            # a get_attr buffer counts as a parameter (weights: 16 bytes for 1x8 bf16)
            sb_buf = lower.site_bytes(gm, buf_op)
            self.assertEqual(sb_buf.weights, 16)
            self.assertEqual(sb_buf.activations, 32)
            self.assertEqual(sb_buf.state, 0)

            # an intermediate call_function result counts as activation, never weights or state
            cond = g.placeholder("cond")
            cond.meta["val"] = torch.empty((1, 8), dtype=torch.bool)
            where_node = g.call_function(torch.ops.aten.where.self, (cond, mm, buf_op))
            where_node.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)

            consumer = g.call_function(torch.ops.aten.add.Tensor, (where_node, mm))
            consumer.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)

            sb_consumer = lower.site_bytes(gm, consumer)
            self.assertEqual(sb_consumer.weights, 0)
            self.assertEqual(sb_consumer.activations, 48)
            self.assertEqual(sb_consumer.state, 0)

    def test_throwaway_variant_appears_in_candidates(self):
        import importlib
        from . import plan

        kernels_dir = os.path.join(os.path.dirname(__file__), "kernels", "fp8_linear")
        var_file = os.path.join(kernels_dir, "throwaway_test_cand.py")
        code = '''from .. import variant
import torch

@variant(
    devices=("cpu",),
    numerics="rounding",
    when="throwaway candidate for testing",
)
def throwaway_test_cand(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x
'''
        with FakeTensorMode():
            g = torch.fx.Graph()
            x = g.placeholder("x")
            x.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)
            w = g.placeholder("p_w")
            w.meta["val"] = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
            s = g.placeholder("p_s")
            s.meta["val"] = torch.empty((1,), dtype=torch.float32)
            node = g.call_function(torch.ops.vxpu.fp8_linear.default, (x, w, s))
            node.meta["val"] = torch.empty((1, 16), dtype=torch.bfloat16)

            class Mod(torch.nn.Module):
                pass

            gm = torch.fx.GraphModule(Mod(), g)

            try:
                with open(var_file, "w", encoding="utf-8") as f:
                    f.write(code)
                importlib.invalidate_caches()

                cat = plan.build_catalog()
                cand = next((b for b in cat.bodies if b.name == "throwaway_test_cand"), None)
                self.assertIsNotNone(cand, "new kernel variant under kernels/fp8_linear/ must appear in catalog")
                assert cand is not None
                self.assertEqual(cand.name, "throwaway_test_cand")
                self.assertEqual(list(cand.devices), ["cpu"])
                self.assertEqual(cand.numerics, "rounding")
                self.assertFalse(cand.lowerable)
            finally:
                if os.path.exists(var_file):
                    os.remove(var_file)
                plan.REGISTRY["vxpu::fp8_linear"] = [
                    impl for impl in plan.REGISTRY["vxpu::fp8_linear"] if impl.name != "throwaway_test_cand"
                ]
                import sys
                sys.modules.pop("vxpu.kernels.fp8_linear.throwaway_test_cand", None)

    def test_tiny_deepseek_go_plan_segments_matches_python_split(self):
        """Go vxpu plan segments finds the same segments and call sites as split_at_host_ops."""
        if not shutil.which("vxpu") and not shutil.which("go"):
            raise unittest.SkipTest("neither vxpu nor go is available on PATH")

        try:
            from .fixtures import tiny_deepseek_v41
        except ImportError as e:
            raise unittest.SkipTest(f"tiny_deepseek_v41 fixture unavailable: {e}") from e

        try:
            artifact = tiny_deepseek_v41.get_artifact_dir(max_cache_len=64)
        except (ImportError, ModuleNotFoundError) as e:
            raise unittest.SkipTest(f"tiny_deepseek_v41 dependencies unavailable: {e}") from e

        from . import ops, segments
        ep = torch.export.load(os.path.join(artifact, "decode.pt2"))
        gm = ep.module()
        split, host_names = segments.split_at_host_ops(gm)

        # Extract Python submodules and call sites with their original graph node names
        py_segments: list[dict[str, object]] = []
        for name, sub in segments.segments_of(split):
            cs = lower.call_sites(sub)
            sites: list[tuple[str, str, str]] = []
            for node, rec, _, _ in cs:
                from_node = node.meta.get("from_node")
                node_name = from_node[0].name if from_node else node.name
                sites.append((rec.op, node_name, rec.site))
            py_segments.append({
                "name": name,
                "host": name in host_names,
                "sites": sites,
            })

        # Run Go vxpu plan segments
        cwd = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        cmd_prefix = ["vxpu"] if shutil.which("vxpu") else ["go", "run", "./cmd/vxpu"]
        env = os.environ.copy()
        env["GOTOOLCHAIN"] = "auto"

        # Verify that Go's HostOps and Python's HOST_OPS agree
        res_host = subprocess.run(cmd_prefix + ["plan", "segments", "--host-ops", "--json"], cwd=cwd, capture_output=True, text=True, check=True, env=env)
        go_host_ops = set(json.loads(res_host.stdout))
        py_host_ops = {"vxpu::" + op.split(".")[1] for op in segments.HOST_OPS}
        self.assertEqual(go_host_ops, py_host_ops, "Go HostOps and Python segments.HOST_OPS must agree")

        # Run Go vxpu plan segments --artifact <artifact> --json
        cmd = cmd_prefix + ["plan", "segments", "--artifact", artifact, "--json"]
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True, env=env)
        go_segments = json.loads(res.stdout)

        self.assertEqual(len(go_segments), len(py_segments))
        for go_seg, py_seg in zip(go_segments, py_segments):
            self.assertEqual(go_seg["name"], py_seg["name"])
            self.assertEqual(go_seg.get("host", False), py_seg["host"])
            go_sites = [(s["op"], s["node"], s.get("site", "")) for s in go_seg.get("call_sites", [])]
            self.assertEqual(go_sites, py_seg["sites"])

    def test_checked_in_kernel_catalog_fixture(self):
        from . import plan
        from google.protobuf import json_format

        fixture_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", "pkg", "kernelplan", "catalog", "kernel_catalog.json")
        )
        if not os.path.exists(fixture_path):
            self.skipTest(f"kernel catalog fixture not found at {fixture_path}")

        with open(fixture_path, "r", encoding="utf-8") as f:
            expected = plan_pb2.KernelCatalog()
            json_format.Parse(f.read(), expected)

        current = plan.build_catalog()
        self.assertEqual(
            json_format.MessageToDict(current),
            json_format.MessageToDict(expected),
            "registered Python implementations do not match vxpu/pkg/kernelplan/catalog/kernel_catalog.json; "
            "ensure every catalog entry has a bound Python implementation and vice versa",
        )

    def test_tiny_deepseek_plan_sites_agree_with_lowering(self):
        """Verifies that the bodies chosen by today's Python lowering agree with the planner's plan."""
        fixture_dir = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", "pkg", "kernelplan", "testdata")
        )
        plan_path = os.path.join(fixture_dir, "golden_call_sites_plan.json")
        table_path = os.path.join(fixture_dir, "kernel_table.json")
        if not os.path.exists(plan_path) or not os.path.exists(table_path):
            self.skipTest("fixtures not found")

        try:
            from vxpu.fixtures import tiny_deepseek_v41
            from vxpu.export import export_artifact
        except ImportError as e:
            self.skipTest(f"tiny_deepseek_v41 dependencies unavailable: {e}")

        from . import physplan, plan

        golden_plan = plan_pb2.PlanFile()
        with open(plan_path, "r", encoding="utf-8") as f:
            json_format.Parse(f.read(), golden_plan)
        golden_prog = physplan.select_program(golden_plan)
        assert golden_prog is not None
        plan_bodies = {s.id: s.body for s in golden_prog.sites}

        with open(table_path) as f:
            table_dict = json.load(f)

        with tempfile.TemporaryDirectory() as td:
            try:
                artifact = tiny_deepseek_v41.get_artifact_dir(max_cache_len=64)
            except (ImportError, ModuleNotFoundError) as e:
                self.skipTest(f"tiny_deepseek_v41 fork unavailable: {e}")

            # 1. Lowering with kernel_table.json (silent for rotary, sinkhorn, grouped_linear, head_linear)
            ep = torch.export.load(os.path.join(artifact, "decode.pt2"))
            p = plan.Plan("cpu", given={"VXPU_PLAN_TABLE": json.dumps(table_dict)})
            lower.lower(ep.module(), p)

            lowered_sites = [s for s in p.sites if s.chosen]
            self.assertEqual(len(lowered_sites), 62)
            for s in lowered_sites:
                self.assertIn(s.node, plan_bodies)
                self.assertEqual(
                    s.chosen,
                    plan_bodies[s.node],
                    f"site {s.node} ({s.op}): lowering chose {s.chosen!r}, plan named {plan_bodies[s.node]!r}",
                )

            # 2. Lowering with no table on CPU (planner and lowering both select default preference order)
            ep_notable = torch.export.load(os.path.join(artifact, "decode.pt2"))
            p_notable = plan.Plan("cpu")
            lower.lower(ep_notable.module(), p_notable)
            notable_sites = [s for s in p_notable.sites if s.chosen]
            self.assertEqual(len(notable_sites), 62)
            for s in notable_sites:
                expected_choice = "f32-copy" if s.op == "vxpu::head_linear" else "reference"
                self.assertEqual(
                    s.chosen,
                    expected_choice,
                    f"no-table site {s.node} ({s.op}): lowering chose {s.chosen!r}, want {expected_choice!r}",
                )

    def test_lowering_does_not_latch_kernels_error_when_disabled(self):
        from . import kernels, plan

        saved_error = kernels._error
        try:
            kernels._error = None
            with FakeTensorMode():
                g = torch.fx.Graph()
                x = g.placeholder("x")
                x.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)
                w = g.placeholder("p_w")
                w.meta["val"] = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
                s = g.placeholder("p_s")
                s.meta["val"] = torch.empty((1,), dtype=torch.float32)
                node = g.call_function(torch.ops.vxpu.fp8_linear.default, (x, w, s))
                node.meta["val"] = torch.empty((1, 16), dtype=torch.bfloat16)

                class Mod(torch.nn.Module):
                    pass

                gm = torch.fx.GraphModule(Mod(), g)

                with unittest.mock.patch.dict(os.environ, {"VXPU_KERNELS": "0"}):
                    p = plan.Plan("cpu")
                    lower.lower(gm, p)
                self.assertIsNone(kernels._error, "lowering with VXPU_KERNELS=0 must not call kernels.load() or latch _error")
        finally:
            kernels._error = saved_error

    def test_decode_segments_accumulates_sites_and_writes_record_once(self):
        from . import plan, segments

        def build_multi_segment_gm() -> torch.fx.GraphModule:
            with FakeTensorMode():
                g = torch.fx.Graph()
                x = g.placeholder("x")
                x.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)
                w1 = g.placeholder("w1")
                w1.meta["val"] = torch.empty((8, 8), dtype=torch.float8_e4m3fn)
                s1 = g.placeholder("s1")
                s1.meta["val"] = torch.empty((1,), dtype=torch.float32)
                ew = g.placeholder("ew")
                ew.meta["val"] = torch.empty((1, 2), dtype=torch.float32)
                ei = g.placeholder("ei")
                ei.meta["val"] = torch.empty((1, 2), dtype=torch.int64)
                w2 = g.placeholder("w2")
                w2.meta["val"] = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
                s2 = g.placeholder("s2")
                s2.meta["val"] = torch.empty((1,), dtype=torch.float32)

                n0 = g.call_function(torch.ops.vxpu.fp8_linear.default, (x, w1, s1))
                n0.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)
                n_host = g.call_function(torch.ops.vxpu.moe_experts.default, (n0, ew, ei, 0))
                n_host.meta["val"] = torch.empty((1, 8), dtype=torch.bfloat16)
                n1 = g.call_function(torch.ops.vxpu.fp8_linear.default, (n_host, w2, s2))
                n1.meta["val"] = torch.empty((1, 16), dtype=torch.bfloat16)
                g.output(n1)

                class Mod(torch.nn.Module):
                    pass

                return torch.fx.GraphModule(Mod(), g)

        with tempfile.TemporaryDirectory() as td:
            record_path = os.path.join(td, "record.pb")
            with unittest.mock.patch.dict(os.environ, {"VXPU_PLAN_RECORD": record_path, "VXPU_KERNELS": "0"}):
                p = plan.Plan("cpu", triton_available=False)
                orig_write = p.write_record
                with unittest.mock.patch.object(p, "write_record", side_effect=orig_write) as mock_write:
                    split, host = segments.decode_segments(build_multi_segment_gm(), p, device="cpu")
                    self.assertEqual(len(host), 1)
                    dense_segs = [name for name, _ in segments.segments_of(split) if name not in set(host)]
                    self.assertEqual(len(dense_segs), 2)
                    self.assertEqual(mock_write.call_count, 1)

                self.assertEqual(len(p.sites), 2)
                self.assertEqual([s.shapes for s in p.sites], ["1x8->8", "1x8->16"])

                disk_rec = plan.read_kernel_record(record_path)
                self.assertEqual(len(disk_rec.sites), 2)
                self.assertEqual([s.shapes for s in disk_rec.sites], ["1x8->8", "1x8->16"])

                # A second call clears earlier sites rather than duplicating them.
                segments.decode_segments(build_multi_segment_gm(), p, device="cpu")
                self.assertEqual(len(p.sites), 2)


if __name__ == "__main__":
    unittest.main()

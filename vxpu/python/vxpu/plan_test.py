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

"""Unit tests for vxpu kernel tables and plan selection."""

import json
import os
import tempfile
import unittest

from google.protobuf import json_format
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from . import lower, ops, plan, plan_pb2, triton_ops
from .plan import ConfigError, Plan, load_table, table_entry


class PlanTableTest(unittest.TestCase):

    def setUp(self):
        self.old_kernels = os.environ.get("VXPU_KERNELS")
        os.environ["VXPU_KERNELS"] = "0"
        self.old_gemv = getattr(triton_ops, "GEMV_ROWS_MAX", None)
        self.old_native = getattr(triton_ops, "FP4_NATIVE", None)
        self.good_table = {
            "knobs": {"GEMV_ROWS_MAX": 16, "FP4_NATIVE": False},
            "sites": [
                {"op": "vxpu::fp8_linear", "site": "model.layers.1.engram.wkv", "impl": "reference"},
                {"op": "vxpu::fp8_linear", "shapes": "1x8->16", "impl": "reference"},
                {"op": "vxpu::rotary", "impl": "reference"},
            ],
        }

    def tearDown(self):
        if self.old_kernels is None:
            os.environ.pop("VXPU_KERNELS", None)
        else:
            os.environ["VXPU_KERNELS"] = self.old_kernels
        if self.old_gemv is None:
            if hasattr(triton_ops, "GEMV_ROWS_MAX"):
                delattr(triton_ops, "GEMV_ROWS_MAX")
        else:
            triton_ops.GEMV_ROWS_MAX = self.old_gemv
        if self.old_native is None:
            if hasattr(triton_ops, "FP4_NATIVE"):
                delattr(triton_ops, "FP4_NATIVE")
        else:
            triton_ops.FP4_NATIVE = self.old_native

    def test_refusals(self):
        bad_cases = [
            {**self.good_table, "sites": [{"op": "vxpu::no_such", "impl": "x"}]},
            {**self.good_table, "sites": [{"op": "vxpu::fp8_linear", "impl": "no-such-body"}]},
            {**self.good_table, "knobs": {"NO_SUCH_KNOB": 1}},
            {**self.good_table, "knobs": {"GEMV_ROWS_MAX": "16"}},
            {**self.good_table, "knobs": {"FP4_NATIVE": 1}},
            {**self.good_table, "sites": [
                {"op": "vxpu::fp8_linear", "shapes": "1x8->16", "impl": "reference"},
                {"op": "vxpu::fp8_linear", "shapes": "1x8->16", "impl": "cpu-kernel"},
            ]},
            {**self.good_table, "sites": [
                {"op": "vxpu::rotary", "impl": "reference"},
                {"op": "vxpu::rotary", "impl": "gpu-triton"},
            ]},
            {**self.good_table, "knobs_by_rows": [{"knobs": {}}]},
            {**self.good_table, "knobs_by_rows": [{"rows_max": "16", "knobs": {}}]},
            {**self.good_table, "knobs_by_rows": [{"rows_max": 16, "knobs": {"GEMV_ROWS_MAX": "16"}}]},
            {**self.good_table, "knobs_by_rows": [{"rows_max": True, "knobs": {}}]},
            {**self.good_table, "knobs_by_rows": [{"rows_max": 16, "knobs": {"NO_SUCH_KNOB": 1}}]},
            {**self.good_table, "blocks": []},
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    load_table(json.dumps(bad))

        # Coordinator-given tables must be inline JSON objects, not file paths.
        with self.assertRaises(ConfigError):
            Plan("cpu", triton_available=False, given={"VXPU_PLAN_TABLE": "/etc/table.json"})

    def test_precedence(self):
        table = load_table(json.dumps(self.good_table))
        # A site entry beats a shapes entry.
        site_match = table_entry(table, "vxpu::fp8_linear", "model.layers.1.engram.wkv", "1x8->16")
        self.assertIsNotNone(site_match)
        self.assertEqual(site_match.get("site"), "model.layers.1.engram.wkv")

        # A shapes entry applies when site does not match.
        shapes_match = table_entry(table, "vxpu::fp8_linear", "model.layers.3.attn.wo", "1x8->16")
        self.assertIsNotNone(shapes_match)
        self.assertEqual(shapes_match.get("shapes"), "1x8->16")

        # An op with neither the site nor the shapes matches nothing.
        no_match = table_entry(table, "vxpu::fp8_linear", "model.layers.3.attn.wo", "1x9->16")
        self.assertIsNone(no_match)

        # An op-level entry matches everywhere.
        op_match = table_entry(table, "vxpu::rotary", "anywhere", "any")
        self.assertIsNotNone(op_match)
        self.assertEqual(op_match.get("impl"), "reference")

    def test_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "table.json")
            with open(path, "w") as f:
                json.dump(self.good_table, f)

            old_env = os.environ.get("VXPU_PLAN_TABLE")
            try:
                os.environ["VXPU_PLAN_TABLE"] = path
                p = Plan("cpu", triton_available=False)
                self.assertEqual(p.choices["plan_table"].source, "env")
                self.assertIn("3 entries", str(p["plan_table"]))
                self.assertEqual(p.select("vxpu::fp8_linear", "cpu", key="1x8->16").name, "reference")
                self.assertEqual(p.select("vxpu::rotary", "cpu", key="whatever").name, "reference")
            finally:
                if old_env is None:
                    os.environ.pop("VXPU_PLAN_TABLE", None)
                else:
                    os.environ["VXPU_PLAN_TABLE"] = old_env

        # Coordinator provides an inline table.
        given = Plan("cpu", triton_available=False, given={"VXPU_PLAN_TABLE": json.dumps(self.good_table)})
        self.assertEqual(given.choices["plan_table"].source, "coordinator")

    def test_lowering_cpu(self):
        with FakeTensorMode() as mode:
            x = mode.from_tensor(torch.randn(1, 8, dtype=torch.bfloat16))
            w = mode.from_tensor(torch.randn(16, 8).to(torch.float8_e4m3fn))
            sc = mode.from_tensor(torch.ones(1, 1, dtype=torch.float8_e8m0fnu))

            def f(x):
                return torch.ops.vxpu.fp8_linear(x, w, sc)

            gm = make_fx(f, tracing_mode="fake")(x)
            node = next(n for n in gm.graph.nodes if str(n.target).startswith("vxpu.fp8_linear"))
            node.meta["nn_module_stack"] = {
                "L__self___model": ("model", "Model"),
                "L__self___model_layers_1": ("model.layers.1", "Block"),
                "wkv": ("model.layers.1.engram.wkv", "Linear"),
            }

            self.assertEqual(lower._site(node), ("model.layers.1.engram.wkv", 1))

            # A table naming reference: reference body is not lowerable, so it is kept.
            with tempfile.TemporaryDirectory() as tmp:
                record_path = os.path.join(tmp, "record.pb")

                os.environ["VXPU_PLAN_RECORD"] = record_path
                try:
                    p = Plan(
                        "cpu",
                        triton_available=False,
                        given={"VXPU_PLAN_TABLE": json.dumps(self.good_table)},
                    )
                    report = lower.lower(gm, p)
                    self.assertEqual(report, {"vxpu::fp8_linear": {"kept": {"reference": 1}}})
                    self.assertGreater(p._selections.get(("vxpu::fp8_linear", "reference", "1x8->16"), 0), 0)

                    rec = p.kernel_record()
                    self.assertEqual(len(rec.sites), 1)
                    row = rec.sites[0]
                    self.assertEqual(row.source, "table")
                    self.assertEqual(row.chosen, "reference")
                    self.assertEqual(row.site, "model.layers.1.engram.wkv")
                    self.assertEqual(row.shapes, "1x8->16")
                    self.assertEqual(row.layer, 1)
                    self.assertEqual(list(row.kernels), [])
                    self.assertEqual(row.bytes.weights, 129)
                    self.assertEqual(row.bytes.activations, 48)
                    self.assertEqual(row.bytes.state, 0)

                    # File at VXPU_PLAN_RECORD has knobs in effect and no gpu_capability on CPU.
                    self.assertTrue(os.path.exists(record_path))
                    disk_rec = plan.read_kernel_record(record_path)
                    self.assertEqual(disk_rec.knobs.GEMV_ROWS_MAX, 16)
                    self.assertFalse(disk_rec.HasField("gpu_capability"))

                    # Repeated lowering on the same plan resets plan.sites and does not accumulate duplicates.
                    lower.lower(gm, p)
                    self.assertEqual(len(p.kernel_record().sites), 1)
                finally:
                    os.environ.pop("VXPU_PLAN_RECORD", None)

            # A table naming gpu-fp8-gemv: lowering raises ConfigError, eager call falls back with a note.
            table_gpu = {
                "sites": [{"op": "vxpu::fp8_linear", "site": "model.layers.1.engram.wkv", "impl": "gpu-fp8-gemv"}],
            }
            p_gpu = Plan("cpu", triton_available=False, given={"VXPU_PLAN_TABLE": json.dumps(table_gpu)})

            gm_gpu = make_fx(f, tracing_mode="fake")(x)
            node_gpu = next(n for n in gm_gpu.graph.nodes if str(n.target).startswith("vxpu.fp8_linear"))
            node_gpu.meta["nn_module_stack"] = dict(node.meta["nn_module_stack"])

            with self.assertRaises(ConfigError):
                lower.lower(gm_gpu, p_gpu)

            eager_impl = p_gpu.select("vxpu::fp8_linear", "cpu", key="1x8->16", site="model.layers.1.engram.wkv")
            self.assertNotEqual(eager_impl.name, "gpu-fp8-gemv")
            self.assertEqual(eager_impl.name, "reference")
            self.assertTrue(any("could not run it and took the registry's choice" in note for note in p_gpu.notes))

    def test_apply_knobs_and_effective(self):
        table1 = {
            "knobs": {"GEMV_ROWS_MAX": 16, "FP4_NATIVE": False},
        }
        Plan("cpu", triton_available=False, given={"VXPU_PLAN_TABLE": json.dumps(table1)})
        self.assertEqual(triton_ops.GEMV_ROWS_MAX, 16)
        self.assertEqual(triton_ops.FP4_NATIVE, "0")
        eff1 = plan.effective_knobs()
        self.assertEqual(eff1["GEMV_ROWS_MAX"], 16)
        self.assertIs(eff1["FP4_NATIVE"], False)

        # A second table without FP4_NATIVE resets it to its import-time value.
        table2 = {
            "knobs": {"GEMV_ROWS_MAX": 8},
        }
        Plan("cpu", triton_available=False, given={"VXPU_PLAN_TABLE": json.dumps(table2)})
        self.assertEqual(triton_ops.GEMV_ROWS_MAX, 8)
        self.assertFalse(hasattr(triton_ops, "FP4_NATIVE"))
        eff2 = plan.effective_knobs()
        self.assertEqual(eff2["GEMV_ROWS_MAX"], 8)
        self.assertIsNone(eff2["FP4_NATIVE"])

        # Building a plan without a table resets all knobs.
        Plan("cpu", triton_available=False)
        self.assertFalse(hasattr(triton_ops, "GEMV_ROWS_MAX"))
        self.assertIsNone(plan.effective_knobs()["GEMV_ROWS_MAX"])

    def test_plan_file_table_skips_host_segments(self):
        prog = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            sites=[
                plan_pb2.PlanSite(id="int4_0", body="reference"),
                plan_pb2.PlanSite(id="moe_0", body="reference"),
            ],
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    host=False,
                    run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH,
                    call_sites=[plan_pb2.CallSite(node="int4_0", op="vxpu::int4_linear", body="reference")],
                ),
                plan_pb2.Segment(
                    name="submod_1",
                    host=True,
                    run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH,
                    call_sites=[plan_pb2.CallSite(node="moe_0", op="vxpu::moe_experts", body="reference")],
                ),
            ],
        )
        p = Plan("cpu", triton_available=False, program=prog)
        self.assertEqual(p.choices["plan_table"].source, "plan_file")
        self.assertIsNotNone(plan.table_entry(p.table, "vxpu::int4_linear"))
        self.assertEqual(plan.table_entry(p.table, "vxpu::int4_linear")["impl"], "reference")
        self.assertIsNone(plan.table_entry(p.table, "vxpu::moe_experts"))

    def test_knobs_for_rows(self):
        entries = [
            {"rows_max": 16, "knobs": {"GEMV_ROWS_MAX": 16}},
            {"rows_max": 5, "knobs": {"GEMV_ROWS_MAX": 5}},
        ]
        table = {"knobs_by_rows": entries}
        self.assertEqual(plan.knobs_for_rows(table, 1), {"GEMV_ROWS_MAX": 5})
        self.assertEqual(plan.knobs_for_rows(table, 5), {"GEMV_ROWS_MAX": 5})
        self.assertEqual(plan.knobs_for_rows(table, 6), {"GEMV_ROWS_MAX": 16})
        self.assertEqual(plan.knobs_for_rows(table, 16), {"GEMV_ROWS_MAX": 16})
        self.assertEqual(plan.knobs_for_rows(table, 17), {})

    def test_write_and_read_kernel_record_cleanup_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            rec_path = os.path.join(td, "kernel_record.pb")
            rec = plan_pb2.KernelRecord(device="cpu")
            plan.write_kernel_record(rec_path, rec)
            self.assertTrue(os.path.exists(rec_path))

            loaded = plan.read_kernel_record(rec_path)
            self.assertEqual(loaded.device, "cpu")

            # Verify temp file cleanup on replace failure
            with unittest.mock.patch("os.replace", side_effect=OSError("simulated failure")):
                with self.assertRaises(OSError):
                    plan.write_kernel_record(rec_path, rec)
            files = os.listdir(td)
            self.assertEqual(files, ["kernel_record.pb"])

    def test_write_catalog_cleanup_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            cat_path = os.path.join(td, "kernel_catalog.pb")
            cat = plan_pb2.KernelCatalog(
                bodies=[plan_pb2.KernelBody(name="test_body", op="vxpu::fp8_linear")]
            )
            plan.write_catalog(cat_path, cat)
            self.assertTrue(os.path.exists(cat_path))

            with open(cat_path, "rb") as f:
                loaded = plan_pb2.KernelCatalog()
                loaded.ParseFromString(f.read())
            self.assertEqual(len(loaded.bodies), 1)
            self.assertEqual(loaded.bodies[0].name, "test_body")

            with unittest.mock.patch("os.replace", side_effect=OSError("simulated failure")):
                with self.assertRaises(OSError):
                    plan.write_catalog(cat_path, cat)
            files = os.listdir(td)
            self.assertEqual(files, ["kernel_catalog.pb"])

    def test_kernel_record_and_catalog_refuse_json_path(self):
        """read_kernel_record, write_kernel_record and write_catalog refuse binary paths ending in .json."""
        with self.assertRaises(ValueError) as ctx:
            plan.read_kernel_record("record.json")
        self.assertIn("must not end in .json", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            plan.write_kernel_record("record.json", plan_pb2.KernelRecord())
        self.assertIn("must not end in .json", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            plan.write_catalog("catalog.json", plan_pb2.KernelCatalog())
        self.assertIn("must not end in .json", str(ctx.exception))

    def test_read_catalog_dir(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "b.json").write_text(
                '{"bodies":[{"op":"vxpu::rotary","name":"reference","devices":["cpu"],"numerics":"bit-identical","kind":"SITE_KIND_ATTENTION"}]}',
                encoding="utf-8",
            )
            (d / "a.json").write_text(
                '{"bodies":[{"op":"vxpu::allreduce","name":"reference","devices":["cpu"],"numerics":"bit-identical","kind":"SITE_KIND_SUM_SITE"}]}',
                encoding="utf-8",
            )
            cat = plan.read_catalog_dir(d)
            self.assertEqual([b.op for b in cat.bodies], ["vxpu::allreduce", "vxpu::rotary"])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            body = '{"bodies":[{"op":"vxpu::read","name":"reference","devices":["cpu"],"numerics":"bit-identical"}]}'
            (d / "a.json").write_text(body, encoding="utf-8")
            (d / "b.json").write_text(body, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate catalog body"):
                plan.read_catalog_dir(d)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.json").write_text(
                '{"bodies":[{"op":"vxpu::rotary","name":"gpu","devices":["cuda"],"numerics":"rounding","kind":"SITE_KIND_ATTENTION"}]}',
                encoding="utf-8",
            )
            (d / "b.json").write_text(
                '{"bodies":[{"op":"vxpu::rotary","name":"reference","devices":["cpu"],"numerics":"bit-identical","kind":"SITE_KIND_DENSE_GEMV"}]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "conflicting SiteKind"):
                plan.read_catalog_dir(d)

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "no \\.json files"):
                plan.read_catalog_dir(Path(td))

    def test_require_model_source(self):
        """require_model_source reads VXPU_REQUIRE_MODEL_SOURCE."""
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VXPU_REQUIRE_MODEL_SOURCE", None)
            self.assertFalse(plan.require_model_source())

        with unittest.mock.patch.dict(os.environ, {"VXPU_REQUIRE_MODEL_SOURCE": "1"}):
            self.assertTrue(plan.require_model_source())

        with unittest.mock.patch.dict(os.environ, {"VXPU_REQUIRE_MODEL_SOURCE": "0"}):
            self.assertFalse(plan.require_model_source())

    def test_step_graph_requires_packaged_dense_segments(self):
        """step_graph turns off unless program packages every dense segment."""
        switches = {"VXPU_DATAFLOW": "1", "VXPU_STEP_GRAPH": "1"}
        with unittest.mock.patch.dict(os.environ, {"VXPU_KERNELS": "1"}), \
             unittest.mock.patch.object(plan, "probe_hardware", return_value={"device": "cuda", "gpu": "NVIDIA L4"}):
            # No program
            p_none = plan.Plan("cuda", triton_available=True, given=switches, program=None)
            self.assertFalse(p_none["step_graph"])

            # Empty Program
            p_empty = plan.Plan("cuda", triton_available=True, given=switches, program=plan_pb2.Program())
            self.assertFalse(p_empty["step_graph"])

            # Pass-through Program (dense segment runs as plain torch)
            pt = plan_pb2.Program(
                name="decode",
                graph="decode.pt2",
                segments=[
                    plan_pb2.Segment(name="submod_0", host=False, run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH),
                    plan_pb2.Segment(name="submod_1", host=True, run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH),
                ],
            )
            p_pt = plan.Plan("cuda", triton_available=True, given=switches, program=pt)
            self.assertFalse(p_pt["step_graph"])

            # Packaged Program (all dense segments captured/packaged, host segment plain torch)
            pkg = plan_pb2.Program(
                name="decode",
                graph="decode.pt2",
                segments=[
                    plan_pb2.Segment(name="submod_0", host=False, run=plan_pb2.SEGMENT_RUN_CAPTURED, package_key="a" * 32),
                    plan_pb2.Segment(name="submod_1", host=True, run=plan_pb2.SEGMENT_RUN_PLAIN_TORCH),
                ],
            )
            p_pkg = plan.Plan("cuda", triton_available=True, given=switches, program=pkg)
            self.assertTrue(p_pkg["step_graph"])

    def test_catalog_driven_metadata_and_default_context(self):
        """Catalog metadata populates registered bodies, rejects contradictions, and ops.context defaults cleanly."""
        int4_bodies = {impl.name: impl for impl in plan.REGISTRY["vxpu::int4_linear"]}
        self.assertEqual(list(int4_bodies.keys()), ["gpu_triton", "reference"])
        self.assertTrue(int4_bodies["gpu_triton"].lowerable)
        self.assertEqual(int4_bodies["gpu_triton"].kind, plan_pb2.SITE_KIND_DENSE_GEMV)
        self.assertEqual(int4_bodies["gpu_triton"].condition.max_rows, 8)
        self.assertEqual(int4_bodies["reference"].devices, ("cpu", "cuda", "tpu"))
        self.assertEqual(int4_bodies["reference"].numerics, "bit-identical")

        with self.assertRaisesRegex(ValueError, "contradicts catalog"):
            plan.implementation("vxpu::int4_linear", "reference", devices=("cpu",))

        with self.assertRaisesRegex(ValueError, "devices and numerics are required"):
            plan.implementation("vxpu::nonexistent_op", "body")

        x = torch.zeros((2, 3, 16), dtype=torch.bfloat16)
        dev, key, ctx = ops.context("vxpu::unlisted_standard_op", x, 1e-5)
        self.assertEqual(dev, "cpu")
        self.assertEqual(key, "6x16")
        self.assertEqual(ctx, {"rows": 6})

        x1d = torch.zeros((16,), dtype=torch.bfloat16)
        dev1d, key1d, ctx1d = ops.context("vxpu::unlisted_standard_op", x1d)
        self.assertEqual(dev1d, "cpu")
        self.assertEqual(key1d, "1x16")
        self.assertEqual(ctx1d, {"rows": 1})

        with self.assertRaises(ops.NoTensorContextError):
            ops.context("vxpu::unlisted_standard_op", 42)


if __name__ == "__main__":
    unittest.main()

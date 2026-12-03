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

"""Tests for sequential plan-segment execution through run_segment."""

import unittest

import torch

from . import plan_pb2, segment_runner


def _make_submod(input_names: list[str], output_names: list[str]) -> torch.fx.GraphModule:
    """Builds a minimal GraphModule with the given placeholder and output node names."""
    graph = torch.fx.Graph()
    phs = [graph.placeholder(name) for name in input_names]
    anchor = phs[0]
    out_nodes: list[torch.fx.Node] = []
    for name in output_names:
        node = graph.create_node("call_function", torch.clone, args=(anchor,), name=name)
        out_nodes.append(node)
    if len(out_nodes) == 1:
        graph.output(out_nodes[0])
    else:
        graph.output(tuple(out_nodes))
    return torch.fx.GraphModule(torch.nn.Module(), graph)


class _RecordingObserver:
    """Minimal SegmentRecorder capturing event order for tests."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def begin_step(self) -> None:
        self.events.append("begin")

    def after_segment(self, index: int) -> None:
        self.events.append(f"seg:{index}")

    def end_step(self) -> None:
        self.events.append("end")


class SegmentRunnerUnitTest(unittest.TestCase):
    """Unit tests for run_segment and build_segment_runner slot wiring."""

    def test_multi_segment_reordered_reads_writes_and_resident_commit(self) -> None:
        """Verifies slot wiring strictly from Segment.reads/writes including resident updates."""
        split = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        split.register_buffer("weight", torch.tensor([2.0, 3.0]))
        split.register_buffer("cache", torch.tensor([10.0, 20.0]))

        # submod_0 expects (x, weight_attr, cache_attr) — deliberately reversed from plan reads.
        # submod_0 returns (h1, cache_new) — deliberately reversed from plan writes.
        sub0 = _make_submod(["x", "weight_attr", "cache_attr"], ["h1", "cache_new"])
        # submod_1 reads h1 (intermediate), cache_attr (pre-step resident), cache_new (updated resident).
        sub1 = _make_submod(["h1", "cache_attr", "cache_new"], ["logits"])

        calls: list[str] = []

        def fn0(*args: segment_runner.SlotValue) -> tuple[torch.Tensor, torch.Tensor]:
            x, w, c = args
            assert isinstance(x, torch.Tensor) and isinstance(w, torch.Tensor) and isinstance(c, torch.Tensor)
            calls.append("submod_0")
            return x * w, c + 1.0

        def fn1(*args: segment_runner.SlotValue) -> torch.Tensor:
            h1, old_c, new_c = args
            assert (
                isinstance(h1, torch.Tensor)
                and isinstance(old_c, torch.Tensor)
                and isinstance(new_c, torch.Tensor)
            )
            calls.append("submod_1")
            return h1 + old_c + new_c

        prog = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    host=False,
                    reads=[
                        plan_pb2.Value(name="b_cache", kind=plan_pb2.VALUE_KIND_RESIDENT, resident="cache"),
                        plan_pb2.Value(name="p_weight", kind=plan_pb2.VALUE_KIND_RESIDENT, resident="weight"),
                        plan_pb2.Value(name="x", kind=plan_pb2.VALUE_KIND_STEP_INPUT),
                    ],
                    writes=[
                        plan_pb2.Value(name="cache_new", kind=plan_pb2.VALUE_KIND_RESIDENT, resident="cache"),
                        plan_pb2.Value(name="h1", kind=plan_pb2.VALUE_KIND_INTERMEDIATE),
                    ],
                ),
                plan_pb2.Segment(
                    name="submod_1",
                    host=True,
                    reads=[
                        plan_pb2.Value(name="h1", kind=plan_pb2.VALUE_KIND_INTERMEDIATE),
                        plan_pb2.Value(name="b_cache", kind=plan_pb2.VALUE_KIND_RESIDENT, resident="cache"),
                        plan_pb2.Value(name="cache_new", kind=plan_pb2.VALUE_KIND_RESIDENT, resident="cache"),
                    ],
                    writes=[
                        plan_pb2.Value(name="logits", kind=plan_pb2.VALUE_KIND_STEP_OUTPUT),
                    ],
                ),
            ],
        )

        runner = segment_runner.build_segment_runner(
            split=split,
            program=prog,
            callables={"submod_0": fn0, "submod_1": fn1},
            submodules={"submod_0": sub0, "submod_1": sub1},
            attr_targets={"weight_attr": "weight", "cache_attr": "cache"},
            loaded=1,
        )
        self.assertEqual(runner.vxpu_segments, (2, 1))
        self.assertEqual([s.name for s in runner.segments], ["submod_0", "submod_1"])
        self.assertEqual([s.host for s in runner.segments], [False, True])

        obs = _RecordingObserver()
        runner.set_recorder(obs)

        # Step 1: x=[1, 2], w=[2, 3] -> h1=[2, 6]; old_c=[10, 20], new_c=[11, 21] -> logits=[23, 47].
        out1 = runner(x=torch.tensor([1.0, 2.0]))
        self.assertIsInstance(out1, torch.Tensor)
        assert isinstance(out1, torch.Tensor)
        self.assertTrue(torch.equal(out1, torch.tensor([23.0, 47.0])))
        self.assertEqual(calls, ["submod_0", "submod_1"])
        self.assertEqual(obs.events, ["begin", "seg:0", "seg:1", "end"])
        # Resident buffer was committed to [11, 21] at end of step 1.
        self.assertTrue(torch.equal(split.get_buffer("cache"), torch.tensor([11.0, 21.0])))

        # Step 2 (positional call): old_c=[11, 21], new_c=[12, 22] -> logits=[25, 49].
        runner.set_recorder(None)
        out2 = runner(torch.tensor([1.0, 2.0]))
        assert isinstance(out2, torch.Tensor)
        self.assertTrue(torch.equal(out2, torch.tensor([25.0, 49.0])))
        self.assertTrue(torch.equal(split.get_buffer("cache"), torch.tensor([12.0, 22.0])))

    def test_validation_rejects_broken_plan_wiring(self) -> None:
        """Rejects plans that read unwritten intermediates or declare no step outputs."""
        split = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        sub0 = _make_submod(["missing"], ["out"])
        prog_bad_read = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    reads=[plan_pb2.Value(name="missing", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                    writes=[plan_pb2.Value(name="out", kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)],
                )
            ],
        )
        with self.assertRaisesRegex(ValueError, "before any segment writes it"):
            segment_runner.build_segment_runner(
                split=split,
                program=prog_bad_read,
                callables={"submod_0": sub0},
                submodules={"submod_0": sub0},
                attr_targets={},
                loaded=0,
            )

        sub_no_out = _make_submod(["x"], ["mid"])
        prog_no_step_out = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    reads=[plan_pb2.Value(name="x", kind=plan_pb2.VALUE_KIND_STEP_INPUT)],
                    writes=[plan_pb2.Value(name="mid", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                )
            ],
        )
        with self.assertRaisesRegex(ValueError, "no step outputs"):
            segment_runner.build_segment_runner(
                split=split,
                program=prog_no_step_out,
                callables={"submod_0": sub_no_out},
                submodules={"submod_0": sub_no_out},
                attr_targets={},
                loaded=0,
            )

    def test_run_segment_arity_errors(self) -> None:
        """run_segment fails fast when callable output arity disagrees with output_slots."""
        env: list[segment_runner.SlotValue] = [torch.tensor([1.0]), torch.empty(0), torch.empty(0)]
        seg_expect_one = segment_runner.SegmentExecution(
            name="s0",
            host=False,
            callable=lambda *args: (args[0], args[0]),
            input_slots=(0,),
            output_slots=(1,),
        )
        with self.assertRaisesRegex(RuntimeError, "expected 1 tensor output"):
            segment_runner.run_segment(seg_expect_one, env)

        seg_expect_two = segment_runner.SegmentExecution(
            name="s1",
            host=False,
            callable=lambda *args: args[0],
            input_slots=(0,),
            output_slots=(1, 2),
        )
        with self.assertRaisesRegex(RuntimeError, "expected 2 outputs"):
            segment_runner.run_segment(seg_expect_two, env)

    def test_positional_step_input_order_follows_split_placeholders(self) -> None:
        """Positional calls follow split.graph placeholder order even when seg.reads is reversed."""
        top_graph = torch.fx.Graph()
        p_first = top_graph.placeholder("first")
        top_graph.placeholder("second")
        top_graph.output(p_first)
        split = torch.fx.GraphModule(torch.nn.Module(), top_graph)

        # seg.reads lists "second" before "first", reversed from split.graph's (first, second).
        sub0 = _make_submod(["second", "first"], ["out"])

        def fn0(*args: segment_runner.SlotValue) -> torch.Tensor:
            second, first = args
            assert isinstance(second, torch.Tensor) and isinstance(first, torch.Tensor)
            return first * 10.0 + second

        prog = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    reads=[
                        plan_pb2.Value(name="second", kind=plan_pb2.VALUE_KIND_STEP_INPUT),
                        plan_pb2.Value(name="first", kind=plan_pb2.VALUE_KIND_STEP_INPUT),
                    ],
                    writes=[plan_pb2.Value(name="out", kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)],
                )
            ],
        )

        runner = segment_runner.build_segment_runner(
            split=split,
            program=prog,
            callables={"submod_0": fn0},
            submodules={"submod_0": sub0},
            attr_targets={},
            loaded=0,
        )

        expected = torch.tensor([23.0])
        out_pos = runner(torch.tensor([2.0]), torch.tensor([3.0]))
        assert isinstance(out_pos, torch.Tensor)
        self.assertTrue(torch.equal(out_pos, expected))

        out_kw = runner(first=torch.tensor([2.0]), second=torch.tensor([3.0]))
        assert isinstance(out_kw, torch.Tensor)
        self.assertTrue(torch.equal(out_kw, expected))

        out_mixed = runner(torch.tensor([2.0]), second=torch.tensor([3.0]))
        assert isinstance(out_mixed, torch.Tensor)
        self.assertTrue(torch.equal(out_mixed, expected))

        with self.assertRaisesRegex(TypeError, "multiple values for step input 'first'"):
            runner(torch.tensor([2.0]), first=torch.tensor([3.0]))

        with self.assertRaisesRegex(TypeError, "unexpected step input keyword argument 'bogus'"):
            runner(torch.tensor([2.0]), bogus=torch.tensor([3.0]))

    def test_run_segment_recording_cpu_host_remote_and_hot_path(self) -> None:
        """run_segment records segment times and local host bodies while leaving remote sites unmeasured."""
        split = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        sub0 = _make_submod(["x"], ["h0"])
        sub1 = _make_submod(["h0"], ["h1"])
        sub2 = _make_submod(["h1"], ["out"])

        host_calls = 0
        remote_calls = 0

        def dense_fn(*args: segment_runner.SlotValue) -> torch.Tensor:
            x = args[0]
            assert isinstance(x, torch.Tensor)
            return x + 1.0

        def local_hot_fn(*args: segment_runner.SlotValue) -> torch.Tensor:
            x = args[0]
            assert isinstance(x, torch.Tensor)
            return x * 2.0

        def local_host_recorded(*args: torch.Tensor) -> segment_runner.HostCallResult:
            nonlocal host_calls
            host_calls += 1
            x = args[0]
            body = "cpu-fused" if x.shape[0] == 1 else "cpu-grouped"
            return segment_runner.HostCallResult(output=x * 2.0, body=body, rows=int(x.shape[0]))

        def remote_hot_fn(*args: segment_runner.SlotValue) -> torch.Tensor:
            x = args[0]
            assert isinstance(x, torch.Tensor)
            return x + 3.0

        def remote_host_recorded(*args: torch.Tensor) -> segment_runner.HostCallResult:
            nonlocal remote_calls
            remote_calls += 1
            return segment_runner.HostCallResult(output=args[0] + 3.0, body=None, rows=None)

        prog = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    host=False,
                    reads=[plan_pb2.Value(name="x", kind=plan_pb2.VALUE_KIND_STEP_INPUT)],
                    writes=[plan_pb2.Value(name="h0", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                ),
                plan_pb2.Segment(
                    name="submod_1",
                    host=True,
                    call_sites=[plan_pb2.CallSite(node="moe_experts", op="vxpu::moe_experts")],
                    reads=[plan_pb2.Value(name="h0", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                    writes=[plan_pb2.Value(name="h1", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                ),
                plan_pb2.Segment(
                    name="submod_2",
                    host=True,
                    call_sites=[plan_pb2.CallSite(node="moe_experts_1", op="vxpu::moe_experts")],
                    reads=[plan_pb2.Value(name="h1", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                    writes=[plan_pb2.Value(name="out", kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)],
                ),
            ],
        )

        runner = segment_runner.build_segment_runner(
            split=split,
            program=prog,
            callables={"submod_0": dense_fn, "submod_1": local_hot_fn, "submod_2": remote_hot_fn},
            submodules={"submod_0": sub0, "submod_1": sub1, "submod_2": sub2},
            attr_targets={},
            loaded=0,
            host_callables={"submod_1": local_host_recorded, "submod_2": remote_host_recorded},
            host_keys={"submod_1": ("experts", 0), "submod_2": ("experts", 1)},
        )

        # Hot path with recording off must never invoke host_callables.
        hot_out = runner(torch.tensor([5.0]))
        assert isinstance(hot_out, torch.Tensor)
        self.assertTrue(torch.equal(hot_out, torch.tensor([15.0])))
        self.assertEqual(host_calls, 0)
        self.assertEqual(remote_calls, 0)

        # Active recording captures per-segment time, local host bodies/row counts, and leaves remote unmeasured.
        remote_nodes: dict[tuple[str, int], object] = {("experts", 1): object()}
        self.assertEqual(runner.local_host_sites(remote_nodes), ("moe_experts",))
        rec = segment_runner.ExecutionRecord(device="cpu", local_host_sites=runner.local_host_sites(remote_nodes))
        runner.set_execution_record(rec)
        try:
            out1 = runner(torch.tensor([5.0]))
            out2 = runner(torch.tensor([5.0, 6.0, 7.0, 8.0]))
        finally:
            runner.set_execution_record(None)

        assert isinstance(out1, torch.Tensor)
        assert isinstance(out2, torch.Tensor)
        self.assertTrue(torch.equal(out1, torch.tensor([15.0])))
        self.assertTrue(torch.equal(out2, torch.tensor([15.0, 17.0, 19.0, 21.0])))
        self.assertEqual(host_calls, 2)
        self.assertEqual(remote_calls, 2)

        summary = rec.summary()
        self.assertEqual(set(summary.segment_measurements), {"submod_0", "submod_1", "submod_2"})
        for seg_us in summary.segment_measurements.values():
            self.assertGreaterEqual(seg_us, 0.0)
        self.assertEqual(set(summary.site_measurements), {"moe_experts"})
        self.assertEqual(set(summary.site_executed_bodies), {"moe_experts"})
        self.assertEqual(
            [(eb.body, list(eb.row_counts)) for eb in summary.site_executed_bodies["moe_experts"]],
            [("cpu-fused", [1]), ("cpu-grouped", [4])],
        )

        # Zero decode steps marks local host sites as measured-and-not-run and leaves remote sites unmeasured.
        zero_rec = segment_runner.ExecutionRecord(device="cpu", local_host_sites=runner.local_host_sites(remote_nodes))
        zero_summary = zero_rec.summary()
        self.assertEqual(zero_summary.segment_measurements, {})
        self.assertEqual(zero_summary.site_measurements, {})
        self.assertEqual(zero_summary.site_executed_bodies, {"moe_experts": []})

    def test_run_and_capture_snapshots_requested_segments(self) -> None:
        """run_and_capture returns the step output and detached snapshots of requested segments."""
        class _Sub0(torch.nn.Module):
            def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return x + w

        class _Sub1(torch.nn.Module):
            def forward(self, add: torch.Tensor) -> torch.Tensor:
                return add * 2.0

        sub0 = torch.fx.symbolic_trace(_Sub0())
        sub1 = torch.fx.symbolic_trace(_Sub1())
        top = torch.fx.Graph()
        px = top.placeholder("x")
        pw = top.get_attr("w")
        h = top.call_module("submod_0", (px, pw))
        y = top.call_module("submod_1", (h,))
        top.output((y,))
        root = torch.nn.Module()
        root.register_buffer("w", torch.tensor([1.0, 1.0, 1.0, 1.0]))
        root.add_module("submod_0", sub0)
        root.add_module("submod_1", sub1)
        split = torch.fx.GraphModule(root, top)
        prog = plan_pb2.Program(
            name="decode",
            graph="decode.pt2",
            segments=[
                plan_pb2.Segment(
                    name="submod_0",
                    host=False,
                    reads=[
                        plan_pb2.Value(name="x", kind=plan_pb2.VALUE_KIND_STEP_INPUT),
                        plan_pb2.Value(name="w", kind=plan_pb2.VALUE_KIND_RESIDENT, resident="w"),
                    ],
                    writes=[plan_pb2.Value(name="add", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                ),
                plan_pb2.Segment(
                    name="submod_1",
                    host=True,
                    reads=[plan_pb2.Value(name="add", kind=plan_pb2.VALUE_KIND_INTERMEDIATE)],
                    writes=[plan_pb2.Value(name="mul", kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)],
                ),
            ],
        )
        runner = segment_runner.build_segment_runner(
            split=split,
            program=prog,
            callables={"submod_0": sub0, "submod_1": sub1},
            submodules={"submod_0": sub0, "submod_1": sub1},
            attr_targets={"w": "w"},
            loaded=0,
        )
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        w = root.get_buffer("w")
        expected = runner(x)
        out, captured = runner.run_and_capture({"submod_1"}, x)
        assert isinstance(expected, torch.Tensor) and isinstance(out, torch.Tensor)
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(set(captured.keys()), {"submod_1"})
        seg_inputs, seg_out = captured["submod_1"]
        self.assertEqual(len(seg_inputs), 1)
        assert isinstance(seg_inputs[0], torch.Tensor) and isinstance(seg_out, torch.Tensor)
        self.assertTrue(torch.equal(seg_inputs[0], x + w))
        self.assertTrue(torch.equal(seg_out, (x + w) * 2.0))

    def test_build_segment_runner_from_graph_supports_slices_and_int_values(self) -> None:
        """build_segment_runner_from_graph executes full and sliced graphs including int scalars."""
        from dataclasses import dataclass
        from . import dataflow

        class _Sub0(torch.nn.Module):
            def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return x + w

        class _Sub1(torch.nn.Module):
            def forward(self, h: torch.Tensor) -> torch.Tensor:
                return h * 2.0

        sub0 = torch.fx.symbolic_trace(_Sub0())
        sub1 = torch.fx.symbolic_trace(_Sub1())
        top = torch.fx.Graph()
        px = top.placeholder("x")
        pw = top.get_attr("w")
        h = top.call_module("submod_0", (px, pw))
        y = top.call_module("submod_1", (h,))
        top.output((y,))
        root = torch.nn.Module()
        root.register_buffer("w", torch.tensor([1.0, 1.0, 1.0, 1.0]))
        root.add_module("submod_0", sub0)
        root.add_module("submod_1", sub1)
        split = torch.fx.GraphModule(root, top)

        graph = dataflow.Graph.from_split(split)
        full_runner = segment_runner.build_segment_runner_from_graph(split, graph)
        x = torch.tensor([2.0, 4.0, 6.0, 8.0])
        w = root.get_buffer("w")
        full_out = full_runner(x)
        assert isinstance(full_out, torch.Tensor)
        self.assertTrue(torch.equal(full_out, (x + w) * 2.0))

        first_slice = graph.slice(0, 1)
        second_slice = graph.slice(1, 2)
        r0 = segment_runner.build_segment_runner_from_graph(split, first_slice)
        r1 = segment_runner.build_segment_runner_from_graph(split, second_slice)
        recorded_indices: list[int] = []

        class _Recorder:
            def begin_step(self) -> None:
                pass

            def after_segment(self, index: int) -> None:
                recorded_indices.append(index)

            def end_step(self) -> None:
                pass

        r1.set_recorder(_Recorder())
        mid = r0(x)
        assert isinstance(mid, dict)
        sliced_out = r1(**mid)
        assert isinstance(sliced_out, torch.Tensor)
        self.assertTrue(torch.equal(sliced_out, full_out))
        self.assertEqual(recorded_indices, [1])

        # Verify scalar int pass-through as produced by SymInt prefill slices.
        class _AddScalar(torch.nn.Module):
            def forward(self, t: torch.Tensor, n: int) -> torch.Tensor:
                return t + n

        @dataclass
        class _FakeNode:
            name: str
            args: list[segment_runner.GraphRef]
            kwargs: dict[str, object]
            host: tuple[str, int] | None = None

        @dataclass
        class _FakeGraph:
            nodes: list[_FakeNode]
            inputs: list[str]
            output: tuple[segment_runner.GraphRef, ...]
            output_names: list[str] | None

        sub = torch.fx.symbolic_trace(_AddScalar())
        scalar_split = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        scalar_split.add_module("submod_0", sub)
        fake_graph = _FakeGraph(
            nodes=[_FakeNode("submod_0", [dataflow.Ref("input", name="x"), dataflow.Ref("input", name="n")], {})],
            inputs=["x", "n"],
            output=(dataflow.Ref("edge", node="submod_0"), dataflow.Ref("input", name="n")),
            output_names=["out", "n_pass"],
        )
        scalar_runner = segment_runner.build_segment_runner_from_graph(scalar_split, fake_graph)
        res = scalar_runner(x, 3)
        assert isinstance(res, dict)
        self.assertEqual(res["n_pass"], 3)
        assert isinstance(res["out"], torch.Tensor)
        self.assertTrue(torch.equal(res["out"], x + 3))


if __name__ == "__main__":
    unittest.main()

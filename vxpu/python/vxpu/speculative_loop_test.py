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

"""Unit tests for host-driven n-gram speculative while_loop execution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import unittest

import torch

from vxpu import speculative_loop, worker_memory, worker_pb2, worker_server, worker_stats


class _FakeSubgraph:
    def __init__(
        self,
        fn: Callable[[Sequence[worker_memory.ResidentTensor]], list[worker_memory.ResidentTensor]],
        *,
        cold: bool = False,
    ) -> None:
        self._fn = fn
        self._cold = cold
        self.calls: int = 0

    def execute_with_compile_info(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
        *,
        update_cudagraph_snapshot: bool = True,
        deferred_snapshots: object | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        del update_cudagraph_snapshot, deferred_snapshots
        self.calls += 1
        return self._fn(inputs), self._cold

    def close(self) -> None:
        return


def _rt(t: torch.Tensor) -> worker_memory.ResidentTensor:
    return worker_memory.ResidentTensor(tensor=t, read_only=False)


class SpeculativeLoopTest(unittest.TestCase):
    def test_propose_ngram_drafts_longest_and_most_recent(self) -> None:
        self.assertEqual(speculative_loop.propose_ngram_drafts([1], 3, 4), [])
        self.assertEqual(speculative_loop.propose_ngram_drafts([1, 2, 3, 4], 3, 4), [])
        # Prefers longest suffix (2-gram [2, 3] -> [9, 8]) over shorter suffix ([3] -> [7]).
        hist = [2, 3, 9, 8, 5, 3, 7, 2, 3]
        self.assertEqual(speculative_loop.propose_ngram_drafts(hist, 3, 4), [9, 8, 5])
        # Recency bias when the same 2-gram appears twice.
        hist_recent = [1, 2, 10, 11, 1, 2, 20, 21, 1, 2]
        self.assertEqual(speculative_loop.propose_ngram_drafts(hist_recent, 2, 4), [20, 21])

    def test_exact_acceptance_early_eos_and_rejection_rewind(self) -> None:
        # Target sequence for row 0 at positions 4..11: [7, 8, 9, 10, 2, 99, 99, 99] (EOS=2).
        # Prompt [7, 8, 9, 5] seeds history so after first_tok=7, n-gram proposes [8, 9, 5]:
        #   - draft[0]=8 accepted, draft[1]=9 accepted, draft[2]=5 REJECTED (target=10).
        #   - Then at step 4, target emits EOS=2 inside a draft batch and stops cleanly!
        targets = {4: 8, 5: 9, 6: 10, 7: 2, 8: 55, 9: 66, 10: 77}
        kv_written: list[tuple[int, int]] = []

        def run_body(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            step, cur_tok, out_tokens, done, eos_t = (x.tensor for x in inputs)
            pos = int(step.item()) + 3
            kv_written.append((pos, int(cur_tok[0].item())))
            nxt = torch.tensor([targets.get(pos, 2)], dtype=torch.int64)
            nxt = torch.where(done, torch.full_like(cur_tok, 2), nxt)
            next_done = done | (nxt.unsqueeze(-1) == eos_t).any(dim=-1)
            out_next = out_tokens.index_copy(1, step.unsqueeze(0), nxt.unsqueeze(1))
            return [_rt(step + 1), _rt(nxt), _rt(out_next), _rt(next_done)]

        def run_verify(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            v_toks, v_pos = inputs[0].tensor, inputs[1].tensor
            width = int(v_pos.shape[0])
            out = torch.zeros((1, width), dtype=torch.int64)
            for j in range(width):
                p = int(v_pos[j].item())
                kv_written.append((p, int(v_toks[0, j].item())))
                out[0, j] = targets.get(p, 2)
            return [_rt(out)]

        body_sub = _FakeSubgraph(run_body)
        verify_sub = _FakeSubgraph(run_verify)
        spec: speculative_loop.CompiledWhileLoopSpeculation[object] = (
            speculative_loop.CompiledWhileLoopSpeculation(
                verify_body=verify_sub,
                sample_guard=None,
                max_draft_depth=3,
                initial_draft_depth=3,
                max_ngram_order=4,
                step_idx=0,
                tok_idx=1,
                out_tokens_idx=2,
                has_done=True,
                done_idx=3,
                position_offset=3,
                max_steps=8,
                max_cache_len=16,
                pad_token_id=2,
                has_eos=True,
                eos_inv_idx=0,
                prompt_outer_slot=0,
                verify_carried_indices=(),
                verify_invariant_indices=(),
                output_tokens_inplace=False,
                pos_dtype=torch.int64,
            )
        )

        # Prompt has [7, 8, 9, 5, 10, 2, 42] so n-gram matches BOTH [7] -> [8, 9, 5] and [10] -> [2, 42].
        prompt = torch.tensor([[7, 8, 9, 5, 10, 2, 42]], dtype=torch.int64)
        out0 = torch.full((1, 8), 2, dtype=torch.int64)
        out0[0, 0] = 7
        carried = [
            _rt(torch.tensor(1, dtype=torch.int64)),
            _rt(torch.tensor([7], dtype=torch.int64)),
            _rt(out0.clone()),
            _rt(torch.tensor([False], dtype=torch.bool)),
        ]
        invariants = [_rt(torch.tensor([2], dtype=torch.int64))]

        def run_unspec() -> list[worker_memory.ResidentTensor]:
            cur = [
                _rt(torch.tensor(1, dtype=torch.int64)),
                _rt(torch.tensor([7], dtype=torch.int64)),
                _rt(out0.clone()),
                _rt(torch.tensor([False], dtype=torch.bool)),
            ]
            while int(cur[0].tensor.item()) < 8 and not bool(cur[3].tensor.all().item()):
                cur = run_body([*cur, *invariants])
            return cur

        ref_carried = run_unspec()
        got_carried, stats = speculative_loop.execute_speculative_while_loop(
            spec, body_sub, carried, invariants, prompt, 0, None, None, None, run_unspec
        )
        # Exact parity across all carried tensors (step, cur_tok, out_tokens, done).
        for i in range(4):
            self.assertTrue(
                torch.equal(got_carried[i].tensor, ref_carried[i].tensor),
                f"carried[{i}] mismatch: got={got_carried[i].tensor} ref={ref_carried[i].tensor}",
            )
        # Verify step 1: drafted [8, 9, 5], accepted [8, 9], rejected 5 -> emitted [8, 9, 10].
        # Verify step 2: drafted [2, 42, 7], target[0]=2 hits EOS immediately -> stops at step 5!
        self.assertEqual(int(got_carried[0].tensor.item()), 5)
        self.assertEqual(
            [int(got_carried[2].tensor[0, i].item()) for i in range(8)],
            [7, 8, 9, 10, 2, 2, 2, 2],
        )
        self.assertEqual(verify_sub.calls, 2)
        self.assertEqual(stats.decode_steps, 2)
        self.assertEqual(list(stats.drafted_by_position), [2, 2, 2])
        self.assertEqual(list(stats.accepted_by_position), [1, 1, 0])

    def test_early_eos_inside_accepted_draft_and_batch2_lockstep(self) -> None:
        # Row 0 hits EOS at step 2 (inside accepted draft j=1); row 1 rejects at j=1 then continues to EOS at step 4.
        targets_b = {
            0: {3: 8, 4: 2, 5: 99, 6: 99, 7: 99},
            1: {3: 11, 4: 13, 5: 14, 6: 2, 7: 99},
        }

        def run_body(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            step, cur_tok, out_tokens, done, eos_t = (x.tensor for x in inputs)
            pos = int(step.item()) + 2
            nxt = torch.tensor(
                [targets_b[0].get(pos, 2), targets_b[1].get(pos, 2)], dtype=torch.int64
            )
            nxt = torch.where(done, torch.full_like(cur_tok, 2), nxt)
            next_done = done | (nxt.unsqueeze(-1) == eos_t).any(dim=-1)
            out_next = out_tokens.index_copy(1, step.unsqueeze(0), nxt.unsqueeze(1))
            return [_rt(step + 1), _rt(nxt), _rt(out_next), _rt(next_done)]

        def run_verify(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            v_pos = inputs[1].tensor
            width = int(v_pos.shape[0])
            out = torch.zeros((2, width), dtype=torch.int64)
            for j in range(width):
                p = int(v_pos[j].item())
                out[0, j] = targets_b[0].get(p, 2)
                out[1, j] = targets_b[1].get(p, 2)
            return [_rt(out)]

        body_sub = _FakeSubgraph(run_body)
        verify_sub = _FakeSubgraph(run_verify)
        spec: speculative_loop.CompiledWhileLoopSpeculation[object] = (
            speculative_loop.CompiledWhileLoopSpeculation(
                verify_body=verify_sub,
                sample_guard=None,
                max_draft_depth=2,
                initial_draft_depth=2,
                max_ngram_order=3,
                step_idx=0,
                tok_idx=1,
                out_tokens_idx=2,
                has_done=True,
                done_idx=3,
                position_offset=2,
                max_steps=6,
                max_cache_len=16,
                pad_token_id=2,
                has_eos=True,
                eos_inv_idx=0,
                prompt_outer_slot=0,
                verify_carried_indices=(),
                verify_invariant_indices=(),
                output_tokens_inplace=False,
                pos_dtype=torch.int64,
            )
        )
        # Prompt seeds row 0: [7, 8, 2, 99], row 1: [10, 11, 99, 13, 14, 2]
        prompt = torch.tensor([[7, 8, 2, 99, 1, 1], [10, 11, 99, 13, 14, 2]], dtype=torch.int64)
        out0 = torch.full((2, 6), 2, dtype=torch.int64)
        out0[0, 0] = 7
        out0[1, 0] = 10
        invariants = [_rt(torch.tensor([2], dtype=torch.int64))]

        def init_carried() -> list[worker_memory.ResidentTensor]:
            return [
                _rt(torch.tensor(1, dtype=torch.int64)),
                _rt(torch.tensor([7, 10], dtype=torch.int64)),
                _rt(out0.clone()),
                _rt(torch.tensor([False, False], dtype=torch.bool)),
            ]

        def run_unspec() -> list[worker_memory.ResidentTensor]:
            cur = init_carried()
            while int(cur[0].tensor.item()) < 6 and not bool(cur[3].tensor.all().item()):
                cur = run_body([*cur, *invariants])
            return cur

        ref = run_unspec()
        got, stats = speculative_loop.execute_speculative_while_loop(
            spec, body_sub, init_carried(), invariants, prompt, 0, None, None, None, run_unspec
        )
        for i in range(4):
            self.assertTrue(torch.equal(got[i].tensor, ref[i].tensor), f"carried[{i}] mismatch")
        self.assertGreater(verify_sub.calls, 0)
        self.assertGreater(stats.accepted_by_position[0], 0)

    def test_sample_guard_and_zero_depth_fail_closed(self) -> None:
        fallback_calls = 0

        def run_unspec() -> list[worker_memory.ResidentTensor]:
            nonlocal fallback_calls
            fallback_calls += 1
            return [_rt(torch.tensor(1, dtype=torch.int64))]

        dummy = _FakeSubgraph(lambda xs: list(xs))
        guard = _FakeSubgraph(lambda xs: [xs[0]])
        spec: speculative_loop.CompiledWhileLoopSpeculation[object] = (
            speculative_loop.CompiledWhileLoopSpeculation(
                verify_body=dummy,
                sample_guard=guard,
                max_draft_depth=3,
                initial_draft_depth=3,
                max_ngram_order=4,
                step_idx=0,
                tok_idx=1,
                out_tokens_idx=2,
                has_done=False,
                done_idx=0,
                position_offset=0,
                max_steps=6,
                max_cache_len=16,
                pad_token_id=0,
                has_eos=False,
                eos_inv_idx=0,
                prompt_outer_slot=None,
                verify_carried_indices=(),
                verify_invariant_indices=(),
                output_tokens_inplace=False,
                pos_dtype=torch.int64,
            )
        )
        carried = [
            _rt(torch.tensor(0, dtype=torch.int64)),
            _rt(torch.tensor([1], dtype=torch.int64)),
            _rt(torch.zeros((1, 6), dtype=torch.int64)),
        ]
        # 1. Explicit depth 0 skips guard & verify and runs fallback.
        _, st0 = speculative_loop.execute_speculative_while_loop(
            spec, dummy, carried, [_rt(torch.tensor(False))], None, 0, 0, None, None, run_unspec
        )
        self.assertEqual(fallback_calls, 1)
        self.assertEqual(guard.calls, 0)
        self.assertEqual(st0.active_depth, 0)

        # 2. Active runtime sampling (guard=True) fails closed to fallback.
        _, st1 = speculative_loop.execute_speculative_while_loop(
            spec, dummy, carried, [_rt(torch.tensor(True))], None, 0, 3, None, None, run_unspec
        )
        self.assertEqual(fallback_calls, 2)
        self.assertEqual(guard.calls, 1)
        self.assertEqual(st1.active_depth, 0)

    def test_merge_speculation_stats(self) -> None:
        dst = worker_pb2.SpeculationRunStats()
        src1 = worker_pb2.SpeculationRunStats(
            decode_steps=3,
            drafted_by_position=[2, 2],
            accepted_by_position=[2, 1],
            verify_step_count=2,
            verify_step_total_ms=1.5,
            active_depth=2,
        )
        src2 = worker_pb2.SpeculationRunStats(
            decode_steps=4,
            drafted_by_position=[3, 2, 1],
            accepted_by_position=[1, 0, 0],
            base_step_count=1,
            base_step_total_ms=0.4,
            verify_step_count=3,
            verify_step_total_ms=2.0,
            active_depth=3,
        )
        speculative_loop.merge_speculation_stats(dst, src1)
        speculative_loop.merge_speculation_stats(dst, src2)
        self.assertEqual(dst.decode_steps, 7)
        self.assertEqual(list(dst.drafted_by_position), [5, 4, 1])
        self.assertEqual(list(dst.accepted_by_position), [3, 1, 0])
        self.assertEqual(dst.base_step_count, 1)
        self.assertEqual(dst.verify_step_count, 5)
        self.assertAlmostEqual(dst.verify_step_total_ms, 3.5)
        self.assertEqual(dst.active_depth, 3)

    def test_passthrough_done_preserved_without_eos_and_cold_timing_excluded(self) -> None:
        # Incoming done=[True, False] with has_done=True and has_eos=False must stay [True, False],
        # and cold compile steps must not pollute base_step_total_ms / verify_step_total_ms.
        def run_body(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            step, cur_tok, out_tokens, done = (x.tensor for x in inputs)
            nxt = cur_tok + 1
            out_next = out_tokens.index_copy(1, step.unsqueeze(0), nxt.unsqueeze(1))
            return [_rt(step + 1), _rt(nxt), _rt(out_next), _rt(done.clone())]

        def run_verify(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            return [_rt(inputs[0].tensor + 1)]

        body_sub = _FakeSubgraph(run_body, cold=True)
        verify_sub = _FakeSubgraph(run_verify, cold=True)
        spec: speculative_loop.CompiledWhileLoopSpeculation[object] = (
            speculative_loop.CompiledWhileLoopSpeculation(
                verify_body=verify_sub,
                sample_guard=None,
                max_draft_depth=2,
                initial_draft_depth=2,
                max_ngram_order=3,
                step_idx=0,
                tok_idx=1,
                out_tokens_idx=2,
                has_done=True,
                done_idx=3,
                position_offset=0,
                max_steps=5,
                max_cache_len=16,
                pad_token_id=0,
                has_eos=False,
                eos_inv_idx=0,
                prompt_outer_slot=0,
                verify_carried_indices=(),
                verify_invariant_indices=(),
                output_tokens_inplace=False,
                pos_dtype=torch.int64,
            )
        )
        # Prompt seeds drafts on step 1 (verify), then step 4 hits remaining_steps=1 (base fallback).
        prompt = torch.tensor([[3, 4, 5, 6], [10, 11, 12, 13]], dtype=torch.int64)
        carried = [
            _rt(torch.tensor(1, dtype=torch.int64)),
            _rt(torch.tensor([3, 10], dtype=torch.int64)),
            _rt(torch.zeros((2, 5), dtype=torch.int64)),
            _rt(torch.tensor([True, False], dtype=torch.bool)),
        ]
        orig_carried = list(carried)

        got, stats = speculative_loop.execute_speculative_while_loop(
            spec,
            body_sub,
            carried,
            (),
            prompt,
            0,
            None,
            None,
            None,
            lambda: carried,
        )
        self.assertTrue(torch.equal(got[3].tensor, torch.tensor([True, False], dtype=torch.bool)))
        self.assertEqual(carried, orig_carried)
        self.assertEqual(body_sub.calls, 1)
        self.assertEqual(verify_sub.calls, 1)
        self.assertEqual(stats.decode_steps, 2)
        self.assertEqual(stats.base_step_count, 0)
        self.assertEqual(stats.verify_step_count, 0)
        self.assertEqual(stats.base_step_total_ms, 0.0)
        self.assertEqual(stats.verify_step_total_ms, 0.0)

        warm_body = _FakeSubgraph(run_body, cold=False)
        warm_verify = _FakeSubgraph(run_verify, cold=False)
        warm_spec = speculative_loop.CompiledWhileLoopSpeculation(
            verify_body=warm_verify,
            sample_guard=None,
            max_draft_depth=2,
            initial_draft_depth=2,
            max_ngram_order=3,
            step_idx=0,
            tok_idx=1,
            out_tokens_idx=2,
            has_done=True,
            done_idx=3,
            position_offset=0,
            max_steps=5,
            max_cache_len=16,
            pad_token_id=0,
            has_eos=False,
            eos_inv_idx=0,
            prompt_outer_slot=0,
            verify_carried_indices=(),
            verify_invariant_indices=(),
            output_tokens_inplace=False,
            pos_dtype=torch.int64,
        )
        _, warm_stats = speculative_loop.execute_speculative_while_loop(
            warm_spec,
            warm_body,
            carried,
            (),
            prompt,
            0,
            None,
            None,
            None,
            lambda: carried,
        )
        self.assertEqual(warm_stats.decode_steps, 2)
        self.assertEqual(warm_stats.base_step_count, 1)
        self.assertEqual(warm_stats.verify_step_count, 1)
        self.assertGreater(warm_stats.base_step_total_ms, 0.0)
        self.assertGreater(warm_stats.verify_step_total_ms, 0.0)

    def test_while_loop_compile_outcome_includes_verify_body(self) -> None:
        def _empty_fn(name: str) -> worker_server._CompiledFunction:  # pyright: ignore[reportPrivateUsage]
            return worker_server._CompiledFunction(  # pyright: ignore[reportPrivateUsage]
                name=name,
                num_inputs=1,
                ops=(),
                output_slots=(0,),
                num_slots=1,
                device=torch.device("cpu"),
            )

        cond_fn = _empty_fn("cond")
        body_fn = _empty_fn("body")
        verify_fn = _empty_fn("verify")
        for sub in (cond_fn, body_fn, verify_fn):
            sub._compile_outcome = worker_stats.CompileOutcome(  # pyright: ignore[reportPrivateUsage]
                worker_stats.CompileStatus.UNCOMPILED, "inductor"
            )

        spec = speculative_loop.CompiledWhileLoopSpeculation(
            verify_body=verify_fn,
            sample_guard=None,
            max_draft_depth=2,
            initial_draft_depth=2,
            max_ngram_order=3,
            step_idx=0,
            tok_idx=0,
            out_tokens_idx=0,
            has_done=False,
            done_idx=0,
            position_offset=0,
            max_steps=4,
            max_cache_len=8,
            pad_token_id=0,
            has_eos=False,
            eos_inv_idx=0,
            prompt_outer_slot=None,
            verify_carried_indices=(),
            verify_invariant_indices=(),
            output_tokens_inplace=False,
            pos_dtype=torch.int64,
        )
        wl_op = worker_server._CompiledOp(  # pyright: ignore[reportPrivateUsage]
            op_name="",
            fn=None,
            args=(),
            kwargs=(),
            output_start=1,
            unpack_outputs=1,
            while_loop=worker_server._CompiledWhileLoop(  # pyright: ignore[reportPrivateUsage]
                cond=cond_fn,
                body=body_fn,
                carried_slots=(0,),
                invariant_slots=(),
                max_iterations=0,
                speculation=spec,
            ),
        )
        parent = worker_server._CompiledFunction(  # pyright: ignore[reportPrivateUsage]
            name="parent",
            num_inputs=1,
            ops=(wl_op,),
            output_slots=(1,),
            num_slots=2,
            device=torch.device("cpu"),
        )
        parent._compiled_while_subgraphs = True  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(parent.compile_outcome.status, worker_stats.CompileStatus.UNCOMPILED)

        # Compiling only body (leaving cond and verify_body uninvoked) reports COMPILED.
        body_fn._record_compiled("inductor")  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(parent.compile_outcome.status, worker_stats.CompileStatus.COMPILED)
        self.assertEqual(parent.compile_outcome.backend, "inductor")

        # Eager fallback on verify_body still surfaces EAGER_FALLBACK.
        verify_fn.record_eager_fallback("inductor", "verify boom")
        self.assertEqual(parent.compile_outcome.status, worker_stats.CompileStatus.EAGER_FALLBACK)
        self.assertIn("verify boom", parent.compile_outcome.error)


if __name__ == "__main__":
    unittest.main()

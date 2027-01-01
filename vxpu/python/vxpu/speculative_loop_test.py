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

    def test_propose_ngram_drafts_repeated_and_periodic_spans(self) -> None:
        # Repeated single-token spans draft full max_drafts tokens instead of 1.
        self.assertEqual(speculative_loop.propose_ngram_drafts([7, 7], 3, 4), [7, 7, 7])
        self.assertEqual(speculative_loop.propose_ngram_drafts([7, 7, 7, 7, 7], 3, 4), [7, 7, 7])
        self.assertEqual(
            speculative_loop.propose_ngram_drafts([1, 2, 7, 7, 7, 7, 7, 7, 7, 7], 3, 4),
            [7, 7, 7],
        )

        # Periodic multi-token spans repeat the period up to max_drafts.
        self.assertEqual(speculative_loop.propose_ngram_drafts([1, 2, 1, 2], 3, 4), [1, 2, 1])
        self.assertEqual(
            speculative_loop.propose_ngram_drafts([1, 2, 1, 2, 1, 2], 3, 4), [1, 2, 1]
        )
        self.assertEqual(
            speculative_loop.propose_ngram_drafts([9, 1, 2, 3, 1, 2, 3, 1], 4, 4),
            [2, 3, 1, 2],
        )

        # Non-periodic short match prefers an earlier full max_drafts match at the same order,
        # and falls back to the longest available continuation without periodic extension.
        self.assertEqual(
            speculative_loop.propose_ngram_drafts([10, 20, 30, 40, 10, 50, 10], 3, 4),
            [20, 30, 40],
        )
        self.assertEqual(speculative_loop.propose_ngram_drafts([5, 1, 6, 1], 3, 4), [6, 1])

        # Exact longer suffix still predicts the recorded exit token until the repeat exceeds it.
        self.assertEqual(
            speculative_loop.propose_ngram_drafts([7, 7, 7, 7, 9, 7, 7, 7, 7], 3, 4),
            [9, 7, 7],
        )
        self.assertEqual(
            speculative_loop.propose_ngram_drafts([7, 7, 7, 7, 9, 7, 7, 7, 7, 7], 3, 4),
            [7, 7, 7],
        )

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
                max_cache_len=6,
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
        # Prompt seeds drafts on step 1 (verify, remaining_cache=5 >= 3), then step 4
        # hits remaining_cache=2 < 3 (base fallback).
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
            max_cache_len=6,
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

    def test_online_markov_drafter_variable_order_and_bounded_eviction(self) -> None:
        drafter = speculative_loop.OnlineMarkovDrafter(max_order=3, max_entries=64, max_next_tokens=4)
        self.assertEqual(drafter.propose([1, 2], 3), [])
        # Higher-order context [3, 2] -> 7 takes priority over order-1 [2] -> 9.
        drafter.observe_transition([1, 2], 9)
        drafter.observe_transition([1, 2], 9)
        drafter.observe_transition([3, 2], 7)
        self.assertEqual(drafter.propose([3, 2], 1), [7])
        self.assertEqual(drafter.propose([99, 2], 1), [9])

        # Multi-token autoregressive rollout across orders 1..3.
        seq = [10, 11, 12, 13]
        for i in range(1, len(seq)):
            drafter.observe_transition(seq[:i], seq[i])
        self.assertEqual(drafter.propose([500, 10], 3), [11, 12, 13])

        # Bounded entry eviction keeps table size <= max_entries and retains recent contexts.
        bounded = speculative_loop.OnlineMarkovDrafter(max_order=1, max_entries=3, max_next_tokens=2)
        for tok in range(10):
            bounded.observe_transition([tok], tok + 100)
            self.assertLessEqual(len(bounded), 3)
        self.assertEqual(bounded.propose([0], 1), [])
        self.assertEqual(bounded.propose([9], 1), [109])

        # Per-context next-token cap retains the highest-count transition.
        fanout = speculative_loop.OnlineMarkovDrafter(max_order=1, max_entries=4, max_next_tokens=2)
        for _ in range(3):
            fanout.observe_transition([5], 50)
        fanout.observe_transition([5], 51)
        fanout.observe_transition([5], 52)
        fanout.observe_transition([5], 53)
        self.assertEqual(fanout.propose([5], 1), [50])

    def test_markov_learns_across_calls_with_exact_parity_and_ngram_priority(self) -> None:
        # Target sequence at positions 3..7: [11, 12, 13, 14, 2] (EOS=2).
        targets: dict[int, int] = {3: 11, 4: 12, 5: 13, 6: 14, 7: 2}

        def run_body(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            step, cur_tok, out_tokens, done, eos_t = (x.tensor for x in inputs)
            pos = int(step.item()) + 2
            nxt = torch.tensor([targets.get(pos, 2)], dtype=torch.int64)
            nxt = torch.where(done, torch.full_like(cur_tok, 2), nxt)
            next_done = done | (nxt.unsqueeze(-1) == eos_t).any(dim=-1)
            out_next = out_tokens.index_copy(1, step.unsqueeze(0), nxt.unsqueeze(1))
            return [_rt(step + 1), _rt(nxt), _rt(out_next), _rt(next_done)]

        def run_verify(
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            v_pos = inputs[1].tensor
            width = int(v_pos.shape[0])
            out = torch.zeros((1, width), dtype=torch.int64)
            for j in range(width):
                out[0, j] = targets.get(int(v_pos[j].item()), 2)
            return [_rt(out)]

        def make_spec(
            drafter: int,
        ) -> tuple[
            speculative_loop.CompiledWhileLoopSpeculation[object],
            _FakeSubgraph,
            _FakeSubgraph,
        ]:
            body_sub = _FakeSubgraph(run_body)
            verify_sub = _FakeSubgraph(run_verify)
            markov = (
                speculative_loop.OnlineMarkovDrafter(max_order=3, max_entries=64)
                if drafter == worker_pb2.SPECULATION_DRAFTER_MARKOV
                else None
            )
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
                    position_offset=2,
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
                    drafter=drafter,
                    markov=markov,
                )
            )
            return spec, body_sub, verify_sub

        invariants = [_rt(torch.tensor([2], dtype=torch.int64))]

        def init_carried() -> list[worker_memory.ResidentTensor]:
            out0 = torch.full((1, 8), 2, dtype=torch.int64)
            out0[0, 0] = 10
            return [
                _rt(torch.tensor(1, dtype=torch.int64)),
                _rt(torch.tensor([10], dtype=torch.int64)),
                _rt(out0),
                _rt(torch.tensor([False], dtype=torch.bool)),
            ]

        def run_unspec() -> list[worker_memory.ResidentTensor]:
            cur = init_carried()
            while int(cur[0].tensor.item()) < 8 and not bool(cur[3].tensor.all().item()):
                cur = run_body([*cur, *invariants])
            return cur

        ngram_spec, ngram_body, ngram_verify = make_spec(worker_pb2.SPECULATION_DRAFTER_NGRAM)
        markov_spec, markov_body, markov_verify = make_spec(worker_pb2.SPECULATION_DRAFTER_MARKOV)

        # Call 1: prompt lacks suffix; both run zero-draft verify steps (never invoking
        # body_fn) and Markov learns transitions online.
        prompt1 = torch.tensor([[90, 91, 92]], dtype=torch.int64)
        ref1 = run_unspec()
        got_n1, st_n1 = speculative_loop.execute_speculative_while_loop(
            ngram_spec, ngram_body, init_carried(), invariants, prompt1, 0, None, None, None, run_unspec
        )
        got_m1, st_m1 = speculative_loop.execute_speculative_while_loop(
            markov_spec, markov_body, init_carried(), invariants, prompt1, 0, None, None, None, run_unspec
        )
        self.assertEqual(ngram_body.calls, 0)
        self.assertEqual(markov_body.calls, 0)
        self.assertEqual(ngram_verify.calls, 5)
        self.assertEqual(markov_verify.calls, 5)
        self.assertEqual(sum(st_n1.drafted_by_position), 0)
        self.assertEqual(sum(st_m1.drafted_by_position), 0)
        for i in range(4):
            self.assertTrue(torch.equal(got_n1[i].tensor, ref1[i].tensor))
            self.assertTrue(torch.equal(got_m1[i].tensor, ref1[i].tensor))

        # Call 2: disjoint prompt without suffix; NGRAM still proposes 0 drafts across 5
        # single-token verify steps, while Markov drafts and finishes in 2 verify steps.
        prompt2 = torch.tensor([[80, 81, 82]], dtype=torch.int64)
        got_n2, st_n2 = speculative_loop.execute_speculative_while_loop(
            ngram_spec, ngram_body, init_carried(), invariants, prompt2, 0, None, None, None, run_unspec
        )
        got_m2, st_m2 = speculative_loop.execute_speculative_while_loop(
            markov_spec, markov_body, init_carried(), invariants, prompt2, 0, None, None, None, run_unspec
        )
        self.assertEqual(ngram_body.calls, 0)
        self.assertEqual(st_n2.base_step_count, 0)
        self.assertEqual(st_n2.verify_step_count, 5)
        self.assertEqual(sum(st_n2.drafted_by_position), 0)
        self.assertEqual(markov_body.calls, 0)
        self.assertEqual(markov_verify.calls, 7)
        self.assertEqual(st_m2.verify_step_count, 2)
        self.assertEqual(st_m2.base_step_count, 0)
        self.assertEqual(list(st_m2.accepted_by_position), [1, 1, 1])
        for i in range(4):
            self.assertTrue(torch.equal(got_n2[i].tensor, ref1[i].tensor))
            self.assertTrue(torch.equal(got_m2[i].tensor, ref1[i].tensor))

        # Call 3: exact prompt suffix [10] -> [40, 41, 42] overrides Markov [11, 12, 13]
        # and maintains exact parity even when draft[2]=42 is rejected (target=99).
        targets = {3: 40, 4: 41, 5: 99, 6: 2}
        prompt3 = torch.tensor([[10, 40, 41, 42]], dtype=torch.int64)
        ref3 = run_unspec()
        got_m3, st_m3 = speculative_loop.execute_speculative_while_loop(
            markov_spec, markov_body, init_carried(), invariants, prompt3, 0, None, None, None, run_unspec
        )
        self.assertGreaterEqual(st_m3.accepted_by_position[0], 1)
        self.assertGreaterEqual(st_m3.accepted_by_position[1], 1)
        for i in range(4):
            self.assertTrue(torch.equal(got_m3[i].tensor, ref3[i].tensor))

    def test_zero_draft_step_uses_verify_body_with_exact_parity_and_kv_overwrite(self) -> None:
        # Causal toy model whose output at position p depends on KV prefix 0..p.
        # Prompt [11, 12, 13, 14] misses first_tok=10 on step 0 (max_proposed == 0), so
        # verify_body writes dummy padding to cur_pos+1..cur_pos+K that later steps overwrite.
        prompt_vals = [11, 12, 13, 14]
        prompt = torch.tensor([prompt_vals], dtype=torch.int64)
        invariants = [_rt(torch.tensor([99], dtype=torch.int64))]

        def run_case(
            max_steps: int, max_cache_len: int
        ) -> tuple[
            list[worker_memory.ResidentTensor],
            list[worker_memory.ResidentTensor],
            torch.Tensor,
            torch.Tensor,
            _FakeSubgraph,
            _FakeSubgraph,
            worker_pb2.SpeculationRunStats,
        ]:
            def make_state() -> tuple[torch.Tensor, list[worker_memory.ResidentTensor]]:
                kv = torch.full((1, max_cache_len), -1, dtype=torch.int64)
                kv[0, : len(prompt_vals)] = prompt[0]
                out0 = torch.full((1, max_steps), 2, dtype=torch.int64)
                out0[0, 0] = 10
                return kv, [
                    _rt(torch.tensor(1, dtype=torch.int64)),
                    _rt(torch.tensor([10], dtype=torch.int64)),
                    _rt(out0),
                    _rt(torch.tensor([False], dtype=torch.bool)),
                ]

            def next_tok(kv: torch.Tensor, pos: int) -> int:
                return (int(kv[0, : pos + 1].sum().item()) + pos) % 23

            def make_body(
                kv: torch.Tensor,
            ) -> Callable[[Sequence[worker_memory.ResidentTensor]], list[worker_memory.ResidentTensor]]:
                def _body(inputs: Sequence[worker_memory.ResidentTensor]) -> list[worker_memory.ResidentTensor]:
                    step, cur_tok, out_tokens, done, eos_t = (x.tensor for x in inputs)
                    pos = int(step.item()) + 3
                    kv[0, pos] = cur_tok[0]
                    nxt = torch.where(done, torch.full_like(cur_tok, 2), torch.tensor([next_tok(kv, pos)], dtype=torch.int64))
                    return [
                        _rt(step + 1),
                        _rt(nxt),
                        _rt(out_tokens.index_copy(1, step.unsqueeze(0), nxt.unsqueeze(1))),
                        _rt(done | (nxt.unsqueeze(-1) == eos_t).any(dim=-1)),
                    ]
                return _body

            ref_kv, ref_carried = make_state()
            ref_body = make_body(ref_kv)
            while int(ref_carried[0].tensor.item()) < max_steps:
                ref_carried = ref_body([*ref_carried, *invariants])

            spec_kv, spec_carried = make_state()

            def _verify(inputs: Sequence[worker_memory.ResidentTensor]) -> list[worker_memory.ResidentTensor]:
                v_toks, v_pos = inputs[0].tensor, inputs[1].tensor
                out = torch.zeros((1, int(v_pos.shape[0])), dtype=torch.int64)
                for j in range(int(v_pos.shape[0])):
                    p = int(v_pos[j].item())
                    self.assertLess(p, max_cache_len)
                    spec_kv[0, p] = v_toks[0, j]
                    out[0, j] = next_tok(spec_kv, p)
                return [_rt(out)]

            body_sub, verify_sub = _FakeSubgraph(make_body(spec_kv)), _FakeSubgraph(_verify)
            spec = speculative_loop.CompiledWhileLoopSpeculation(
                verify_body=verify_sub, sample_guard=None, max_draft_depth=3, initial_draft_depth=3,
                max_ngram_order=4, step_idx=0, tok_idx=1, out_tokens_idx=2, has_done=True, done_idx=3,
                position_offset=3, max_steps=max_steps, max_cache_len=max_cache_len, pad_token_id=2,
                has_eos=True, eos_inv_idx=0, prompt_outer_slot=0, verify_carried_indices=(),
                verify_invariant_indices=(), output_tokens_inplace=False, pos_dtype=torch.int64,
            )
            got, stats = speculative_loop.execute_speculative_while_loop(
                spec, body_sub, spec_carried, invariants, prompt, 0, None, None, None, lambda: ref_carried
            )
            return got, ref_carried, spec_kv, ref_kv, body_sub, verify_sub, stats

        # Sufficient cache headroom: zero-draft step 0 and tail step stay on verify_body.
        got, ref, spec_kv, ref_kv, body_sub, verify_sub, stats = run_case(max_steps=6, max_cache_len=16)
        for i in range(4):
            self.assertTrue(torch.equal(got[i].tensor, ref[i].tensor))
        self.assertTrue(torch.equal(spec_kv[:, :9], ref_kv[:, :9]))
        self.assertEqual(body_sub.calls, 0)
        self.assertEqual(stats.base_step_count, 0)
        self.assertEqual(stats.verify_step_count, verify_sub.calls)
        self.assertGreater(stats.verify_step_count, 0)
        self.assertLess(stats.drafted_by_position[0], stats.verify_step_count)

        # Cache tail (remaining_cache < verify_width=4): falls back to body_fn safely.
        t_got, t_ref, t_kv, t_ref_kv, t_body, t_verify, t_stats = run_case(max_steps=4, max_cache_len=8)
        for i in range(4):
            self.assertTrue(torch.equal(t_got[i].tensor, t_ref[i].tensor))
        self.assertTrue(torch.equal(t_kv[:, :7], t_ref_kv[:, :7]))
        self.assertEqual((t_verify.calls, t_body.calls), (1, 2))
        self.assertEqual((t_stats.verify_step_count, t_stats.base_step_count), (1, 2))

    def test_compile_function_speculation_drafter_selection(self) -> None:
        def make_req(
            drafter: worker_pb2.SpeculationDrafter,
        ) -> worker_pb2.DefineFunctionRequest:
            cond = worker_pb2.FunctionSubgraph(num_inputs=3, ops=[], output_slots=[0])
            body = worker_pb2.FunctionSubgraph(num_inputs=3, ops=[], output_slots=[0, 1, 2])
            verify = worker_pb2.FunctionSubgraph(num_inputs=2, ops=[], output_slots=[0])
            return worker_pb2.DefineFunctionRequest(
                name="drafter_select",
                num_inputs=3,
                ops=[
                    worker_pb2.FunctionOp(
                        unpack_outputs=3,
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=cond,
                            body=body,
                            carried_slots=[0, 1, 2],
                            speculation=worker_pb2.WhileLoopSpeculationPlan(
                                verify_body=verify,
                                max_draft_depth=2,
                                initial_draft_depth=2,
                                max_ngram_order=4,
                                step_carried_index=0,
                                token_carried_index=1,
                                output_tokens_carried_index=2,
                                max_steps=4,
                                max_cache_len=8,
                                drafter=drafter,
                            ),
                        ),
                    )
                ],
                output_slots=[3],
            )

        fn_default = worker_server.compile_function(
            make_req(worker_pb2.SPECULATION_DRAFTER_UNSPECIFIED), torch.device("cpu")
        )
        wl_default = fn_default.ops[0].while_loop
        assert wl_default is not None and wl_default.speculation is not None
        self.assertEqual(wl_default.speculation.drafter, worker_pb2.SPECULATION_DRAFTER_NGRAM)
        self.assertIsNone(wl_default.speculation.markov)

        fn_ngram = worker_server.compile_function(
            make_req(worker_pb2.SPECULATION_DRAFTER_NGRAM), torch.device("cpu")
        )
        wl_ngram = fn_ngram.ops[0].while_loop
        assert wl_ngram is not None and wl_ngram.speculation is not None
        self.assertEqual(wl_ngram.speculation.drafter, worker_pb2.SPECULATION_DRAFTER_NGRAM)
        self.assertIsNone(wl_ngram.speculation.markov)

        fn_markov = worker_server.compile_function(
            make_req(worker_pb2.SPECULATION_DRAFTER_MARKOV), torch.device("cpu")
        )
        wl_markov = fn_markov.ops[0].while_loop
        assert wl_markov is not None and wl_markov.speculation is not None
        self.assertEqual(wl_markov.speculation.drafter, worker_pb2.SPECULATION_DRAFTER_MARKOV)
        self.assertIsInstance(wl_markov.speculation.markov, speculative_loop.OnlineMarkovDrafter)

        # Unknown proto3 open-enum value (field 22 varint 99) must fail DefineFunction validation.
        req_unknown = make_req(worker_pb2.SPECULATION_DRAFTER_UNSPECIFIED)
        req_unknown.ops[0].while_loop.speculation.MergeFromString(b"\xb0\x01\x63")
        with self.assertRaises(ValueError):
            worker_server.compile_function(req_unknown, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()

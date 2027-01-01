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

"""Host-driven lossless speculative execution for DefineFunction WhileLoopOp."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time
from typing import Generic, Protocol, TypeVar

import torch

from vxpu import worker_memory, worker_pb2

_TSnapshots_contra = TypeVar("_TSnapshots_contra", contravariant=True)

DEFAULT_MARKOV_MAX_ORDER = 3
DEFAULT_MARKOV_MAX_ENTRIES = 4096
DEFAULT_MARKOV_MAX_NEXT_TOKENS = 8

VALID_SPECULATION_DRAFTERS: frozenset[int] = frozenset(
    {
        worker_pb2.SPECULATION_DRAFTER_UNSPECIFIED,
        worker_pb2.SPECULATION_DRAFTER_NGRAM,
        worker_pb2.SPECULATION_DRAFTER_MARKOV,
    }
)


class CompiledSubgraphRunner(Protocol[_TSnapshots_contra]):
    """Protocol for compiled or eager DefineFunction subgraphs invoked during speculation."""

    def execute_with_compile_info(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
        *,
        update_cudagraph_snapshot: bool = True,
        deferred_snapshots: _TSnapshots_contra | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]: ...

    def close(self) -> None: ...


class OnlineMarkovDrafter:
    """Bounded online variable-order Markov transition table for draft token lookup."""

    def __init__(
        self,
        *,
        max_order: int = DEFAULT_MARKOV_MAX_ORDER,
        max_entries: int = DEFAULT_MARKOV_MAX_ENTRIES,
        max_next_tokens: int = DEFAULT_MARKOV_MAX_NEXT_TOKENS,
    ) -> None:
        self._max_order = max(0, max_order)
        self._max_entries = max(0, max_entries)
        self._max_next_tokens = max(0, max_next_tokens)
        self._table: OrderedDict[tuple[int, ...], dict[int, int]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._table)

    @property
    def max_order(self) -> int:
        return self._max_order

    def clear(self) -> None:
        """Removes all learned token transitions."""
        self._table.clear()

    def observe_transition(self, history: Sequence[int], next_token: int) -> None:
        """Records transitions from trailing history suffixes to next_token."""
        hist_len = len(history)
        if (
            hist_len == 0
            or self._max_order == 0
            or self._max_entries == 0
            or self._max_next_tokens == 0
        ):
            return
        upper = min(self._max_order, hist_len)
        for order in range(1, upper + 1):
            ctx = tuple(history[hist_len - order :])
            counts = self._table.get(ctx)
            if counts is None:
                if len(self._table) >= self._max_entries:
                    self._table.popitem(last=False)
                self._table[ctx] = {next_token: 1}
            else:
                self._table.move_to_end(ctx)
                cnt = counts.pop(next_token, 0) + 1
                if len(counts) >= self._max_next_tokens:
                    victim = min(counts, key=counts.__getitem__)
                    del counts[victim]
                counts[next_token] = cnt

    def _predict_next(self, window: Sequence[int]) -> int | None:
        win_len = len(window)
        for order in range(min(self._max_order, win_len), 0, -1):
            ctx = tuple(window[win_len - order :])
            counts = self._table.get(ctx)
            if not counts:
                continue
            self._table.move_to_end(ctx)
            best_tok = -1
            best_count = 0
            for tok, cnt in counts.items():
                if cnt >= best_count:
                    best_tok = tok
                    best_count = cnt
            if best_count > 0:
                return best_tok
        return None

    def propose(self, history: Sequence[int], max_drafts: int) -> list[int]:
        """Proposes up to max_drafts tokens by rolling out highest-order matches."""
        if max_drafts <= 0 or not history or not self._table or self._max_order == 0:
            return []
        window = list(history[-self._max_order :])
        drafts: list[int] = []
        for _ in range(max_drafts):
            nxt = self._predict_next(window)
            if nxt is None:
                break
            drafts.append(nxt)
            window.append(nxt)
            if len(window) > self._max_order:
                del window[0]
        return drafts


@dataclass
class CompiledWhileLoopSpeculation(Generic[_TSnapshots_contra]):
    """Compiled verify subgraph and planner-verified slot bindings for a WhileLoopOp."""

    verify_body: CompiledSubgraphRunner[_TSnapshots_contra]
    sample_guard: CompiledSubgraphRunner[_TSnapshots_contra] | None
    max_draft_depth: int
    initial_draft_depth: int
    max_ngram_order: int
    step_idx: int
    tok_idx: int
    out_tokens_idx: int
    has_done: bool
    done_idx: int
    position_offset: int
    max_steps: int
    max_cache_len: int
    pad_token_id: int
    has_eos: bool
    eos_inv_idx: int
    prompt_outer_slot: int | None
    verify_carried_indices: tuple[int, ...]
    verify_invariant_indices: tuple[int, ...]
    output_tokens_inplace: bool
    pos_dtype: torch.dtype
    drafter: int = worker_pb2.SPECULATION_DRAFTER_NGRAM
    markov_max_order: int = DEFAULT_MARKOV_MAX_ORDER
    markov: OnlineMarkovDrafter | None = None


@dataclass
class _SpecLoopState:
    carried: list[worker_memory.ResidentTensor]
    step_val: int
    emitted_iters: int
    cur_tokens: list[int]
    done_flags: list[bool]
    histories: list[list[int]]
    drafted_by_pos: list[int]
    accepted_by_pos: list[int]
    markov: OnlineMarkovDrafter | None = None
    decode_steps: int = 0
    base_step_count: int = 0
    base_step_total_ms: float = 0.0
    verify_step_count: int = 0
    verify_step_total_ms: float = 0.0
    draft_step_total_ms: float = 0.0


def propose_ngram_drafts(
    history: Sequence[int], max_drafts: int, max_ngram_order: int
) -> list[int]:
    """Proposes up to max_drafts continuation tokens matching the longest recent suffix in history."""
    hist_len = len(history)
    if max_drafts <= 0 or max_ngram_order <= 0 or hist_len < 2:
        return []
    last = history[hist_len - 1]
    upper_n = min(max_ngram_order, hist_len - 1)
    for n in range(upper_n, 0, -1):
        suffix_start = hist_len - n
        best_start = -1
        best_avail = 0
        for start in range(suffix_start - 1, -1, -1):
            if history[start + n - 1] != last:
                continue
            matched = True
            for offset in range(n - 1):
                if history[start + offset] != history[suffix_start + offset]:
                    matched = False
                    break
            if not matched:
                continue
            cont_start = start + n
            avail = suffix_start - start
            if avail >= max_drafts:
                return [int(history[i]) for i in range(cont_start, cont_start + max_drafts)]
            if avail <= n:
                # The match overlaps or borders the suffix, so history ends with a
                # period of length avail. Repeat that period to fill max_drafts tokens.
                return [int(history[cont_start + (i % avail)]) for i in range(max_drafts)]
            if avail > best_avail:
                best_start = start
                best_avail = avail
        if best_start >= 0:
            cont_start = best_start + n
            return [int(history[i]) for i in range(cont_start, hist_len)]
    return []


def merge_speculation_stats(
    dst: worker_pb2.SpeculationRunStats, src: worker_pb2.SpeculationRunStats
) -> None:
    """Accumulates raw speculative run counts and step timings from src into dst."""
    dst.decode_steps += src.decode_steps
    dst.base_step_count += src.base_step_count
    dst.base_step_total_ms += src.base_step_total_ms
    dst.verify_step_count += src.verify_step_count
    dst.verify_step_total_ms += src.verify_step_total_ms
    dst.draft_step_total_ms += src.draft_step_total_ms
    dst.active_depth = src.active_depth
    dst.active_drafter = src.active_drafter
    max_pos = max(len(dst.drafted_by_position), len(src.drafted_by_position))
    while len(dst.drafted_by_position) < max_pos:
        dst.drafted_by_position.append(0)
    while len(dst.accepted_by_position) < max_pos:
        dst.accepted_by_position.append(0)
    for idx, val in enumerate(src.drafted_by_position):
        dst.drafted_by_position[idx] += val
    for idx, val in enumerate(src.accepted_by_position):
        dst.accepted_by_position[idx] += val


def _tensor_to_int_list_1d(t: torch.Tensor) -> list[int]:
    if int(t.shape[0]) == 1:
        return [int(t.item())]
    cpu = t.detach().cpu()
    return [int(cpu[i].item()) for i in range(int(cpu.shape[0]))]


def _tensor_to_bool_list_1d(t: torch.Tensor) -> list[bool]:
    if int(t.shape[0]) == 1:
        return [bool(t.item())]
    cpu = t.detach().cpu()
    return [bool(cpu[i].item()) for i in range(int(cpu.shape[0]))]


def _tensor_to_int_grid_2d(t: torch.Tensor) -> list[list[int]]:
    cpu = t.detach().cpu()
    rows = int(cpu.shape[0])
    cols = int(cpu.shape[1])
    return [[int(cpu[r, c].item()) for c in range(cols)] for r in range(rows)]


def _init_histories(
    batch_size: int,
    step_val: int,
    cur_tokens: Sequence[int],
    out_tokens: torch.Tensor,
    prompt_tensor: torch.Tensor | None,
) -> list[list[int]]:
    prompt_rows: list[list[int]] | None = None
    if prompt_tensor is not None and prompt_tensor.ndim == 2 and int(prompt_tensor.shape[0]) == batch_size:
        prompt_rows = _tensor_to_int_grid_2d(prompt_tensor)
    prefix_rows: list[list[int]] | None = (
        _tensor_to_int_grid_2d(out_tokens[:, :step_val]) if step_val > 0 else None
    )
    histories: list[list[int]] = []
    for b in range(batch_size):
        row: list[int] = []
        if prompt_rows is not None:
            row.extend(prompt_rows[b])
        if prefix_rows is not None:
            row.extend(prefix_rows[b])
        if not row or row[-1] != cur_tokens[b]:
            row.append(cur_tokens[b])
        histories.append(row)
    return histories


def _should_skip_speculation(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    carried: Sequence[worker_memory.ResidentTensor],
    invariants: Sequence[worker_memory.ResidentTensor],
    deferred_snapshots: _TSnapshots_contra | None,
) -> bool:
    if spec.sample_guard is not None:
        guard_out, _ = spec.sample_guard.execute_with_compile_info(
            invariants,
            update_cudagraph_snapshot=False,
            deferred_snapshots=deferred_snapshots,
        )
        if len(guard_out) != 1 or guard_out[0].tensor.ndim != 0 or guard_out[0].tensor.dtype != torch.bool:
            return True
        if bool(guard_out[0].tensor.item()):
            return True
    step_t = carried[spec.step_idx].tensor
    tok_t = carried[spec.tok_idx].tensor
    out_t = carried[spec.out_tokens_idx].tensor
    if step_t.ndim != 0 or tok_t.ndim != 1 or out_t.ndim != 2:
        return True
    batch_size = int(tok_t.shape[0])
    if int(out_t.shape[0]) != batch_size or int(out_t.shape[1]) < spec.max_steps:
        return True
    if spec.has_done:
        done_t = carried[spec.done_idx].tensor
        if done_t.ndim != 1 or int(done_t.shape[0]) != batch_size or done_t.dtype != torch.bool:
            return True
    return False


def _resolve_active_drafter(
    plan_drafter: int, requested_drafter: int | None
) -> worker_pb2.SpeculationDrafter:
    if requested_drafter is not None and requested_drafter not in VALID_SPECULATION_DRAFTERS:
        raise ValueError(f"unsupported speculation_drafter value {requested_drafter}")
    chosen = (
        plan_drafter
        if requested_drafter is None
        or requested_drafter == worker_pb2.SPECULATION_DRAFTER_UNSPECIFIED
        else requested_drafter
    )
    if chosen == worker_pb2.SPECULATION_DRAFTER_MARKOV:
        return worker_pb2.SPECULATION_DRAFTER_MARKOV
    return worker_pb2.SPECULATION_DRAFTER_NGRAM


def _propose_row_drafts(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    markov: OnlineMarkovDrafter | None,
    history: Sequence[int],
    cap_depth: int,
) -> list[int]:
    drafts = propose_ngram_drafts(history, cap_depth, spec.max_ngram_order)
    if drafts:
        return drafts
    if markov is None:
        return []
    return markov.propose(history, cap_depth)


def _propose_batch_drafts(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    state: _SpecLoopState,
    batch_size: int,
    active_depth: int,
    remaining_steps: int,
    remaining_cache: int,
) -> tuple[list[list[int]], int]:
    verify_width = spec.max_draft_depth + 1
    if remaining_steps < 2 or remaining_cache < verify_width:
        return [], 0
    t_draft = time.perf_counter()
    cap_depth = min(active_depth, remaining_steps - 1)
    draft_rows: list[list[int]] = []
    for b in range(batch_size):
        if spec.has_eos and state.done_flags[b]:
            draft_rows.append([spec.pad_token_id] * cap_depth)
        else:
            draft_rows.append(
                _propose_row_drafts(spec, state.markov, state.histories[b], cap_depth)
            )
    active_lens = [
        len(draft_rows[b])
        for b in range(batch_size)
        if not (spec.has_eos and state.done_flags[b])
    ]
    max_proposed = min(active_lens) if active_lens else 0
    state.draft_step_total_ms += (time.perf_counter() - t_draft) * 1e3
    return draft_rows, max_proposed


def _run_base_step(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    body_fn: CompiledSubgraphRunner[_TSnapshots_contra],
    state: _SpecLoopState,
    invariants: Sequence[worker_memory.ResidentTensor],
    eos_set: frozenset[int],
    batch_size: int,
    compiled_flag: list[bool] | None,
    deferred_snapshots: _TSnapshots_contra | None,
) -> None:
    loop_inputs = [*state.carried, *invariants]
    t_base = time.perf_counter()
    next_carried, body_cold = body_fn.execute_with_compile_info(
        loop_inputs,
        update_cudagraph_snapshot=False,
        deferred_snapshots=deferred_snapshots,
    )
    del loop_inputs
    if body_cold and compiled_flag is not None:
        compiled_flag[0] = True
    state.carried = next_carried
    state.step_val += 1
    prev_done = state.done_flags
    state.cur_tokens = _tensor_to_int_list_1d(state.carried[spec.tok_idx].tensor)
    if spec.has_eos:
        state.done_flags = [
            prev_done[b] or (state.cur_tokens[b] in eos_set) for b in range(batch_size)
        ]
    if not body_cold:
        state.base_step_total_ms += (time.perf_counter() - t_base) * 1e3
        state.base_step_count += 1
    state.decode_steps += 1
    state.emitted_iters += 1
    markov = state.markov
    for b in range(batch_size):
        if not (spec.has_eos and prev_done[b]):
            tok = state.cur_tokens[b]
            if markov is not None:
                markov.observe_transition(state.histories[b], tok)
            state.histories[b].append(tok)


def _match_and_commit_verified_tokens(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    state: _SpecLoopState,
    target_grid: Sequence[Sequence[int]],
    draft_rows: Sequence[Sequence[int]],
    max_proposed: int,
    eos_set: frozenset[int],
    max_iterations: int,
    device: torch.device,
    tok_dtype: torch.dtype,
    step_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> None:
    batch_size = len(state.cur_tokens)
    emitted_cols: list[list[int]] = []
    was_done_cols: list[list[bool]] = []
    cur_done = list(state.done_flags)
    accepted_drafts = 0
    for j in range(max_proposed + 1):
        was_done_cols.append(list(cur_done))
        col: list[int] = []
        next_done: list[bool] = []
        for b in range(batch_size):
            if spec.has_eos and cur_done[b]:
                tok_b = spec.pad_token_id
                done_b = True
            else:
                tok_b = target_grid[b][j]
                done_b = (tok_b in eos_set) if spec.has_eos else cur_done[b]
            col.append(tok_b)
            next_done.append(done_b)
        emitted_cols.append(col)
        cur_done = next_done
        if j > 0:
            accepted_drafts = j
        if (spec.has_eos and all(cur_done)) or (state.step_val + j + 1 >= spec.max_steps):
            break
        if max_iterations > 0 and (state.emitted_iters + j + 1 >= max_iterations):
            break
        if j < max_proposed and not all(
            (spec.has_eos and cur_done[b]) or draft_rows[b][j] == col[b]
            for b in range(batch_size)
        ):
            break

    for p in range(max_proposed):
        state.drafted_by_pos[p] += 1
    for p in range(accepted_drafts):
        state.accepted_by_pos[p] += 1

    num_emitted = len(emitted_cols)
    emitted_t = torch.tensor(
        [[emitted_cols[j][b] for j in range(num_emitted)] for b in range(batch_size)],
        dtype=out_dtype,
        device=device,
    )
    out_buf = state.carried[spec.out_tokens_idx].tensor
    if not spec.output_tokens_inplace:
        out_buf = out_buf.clone()
    out_buf[:, state.step_val : state.step_val + num_emitted] = emitted_t
    if not spec.output_tokens_inplace:
        state.carried[spec.out_tokens_idx] = worker_memory.ResidentTensor(
            tensor=out_buf, read_only=False
        )
    markov = state.markov
    for j in range(num_emitted):
        for b in range(batch_size):
            if not (spec.has_eos and was_done_cols[j][b]):
                tok = emitted_cols[j][b]
                if markov is not None:
                    markov.observe_transition(state.histories[b], tok)
                state.histories[b].append(tok)

    state.step_val += num_emitted
    state.emitted_iters += num_emitted
    state.cur_tokens = emitted_cols[-1]
    state.done_flags = cur_done
    state.carried[spec.step_idx] = worker_memory.ResidentTensor(
        tensor=torch.tensor(state.step_val, dtype=step_dtype, device=device), read_only=False
    )
    state.carried[spec.tok_idx] = worker_memory.ResidentTensor(
        tensor=torch.tensor(state.cur_tokens, dtype=tok_dtype, device=device), read_only=False
    )
    if spec.has_done:
        state.carried[spec.done_idx] = worker_memory.ResidentTensor(
            tensor=torch.tensor(state.done_flags, dtype=torch.bool, device=device), read_only=False
        )


def _run_verify_step(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    state: _SpecLoopState,
    invariants: Sequence[worker_memory.ResidentTensor],
    draft_rows: Sequence[Sequence[int]],
    max_proposed: int,
    cur_pos: int,
    eos_set: frozenset[int],
    max_iterations: int,
    device: torch.device,
    tok_dtype: torch.dtype,
    step_dtype: torch.dtype,
    out_dtype: torch.dtype,
    compiled_flag: list[bool] | None,
    deferred_snapshots: _TSnapshots_contra | None,
) -> None:
    verify_width = spec.max_draft_depth + 1
    token_grid: list[list[int]] = []
    for b, cur_tok in enumerate(state.cur_tokens):
        row = [cur_tok, *(draft_rows[b][:max_proposed] if max_proposed > 0 else ())]
        fill_tok = spec.pad_token_id if spec.has_eos else cur_tok
        while len(row) < verify_width:
            row.append(fill_tok)
        token_grid.append(row)
    verify_tokens = torch.tensor(token_grid, dtype=tok_dtype, device=device)
    verify_positions = torch.arange(
        cur_pos, cur_pos + verify_width, dtype=spec.pos_dtype, device=device
    )
    verify_inputs: list[worker_memory.ResidentTensor] = [
        worker_memory.ResidentTensor(tensor=verify_tokens, read_only=False),
        worker_memory.ResidentTensor(tensor=verify_positions, read_only=False),
        *(state.carried[c_idx] for c_idx in spec.verify_carried_indices),
        *(invariants[i_idx] for i_idx in spec.verify_invariant_indices),
    ]

    t_verify = time.perf_counter()
    verify_outs, verify_cold = spec.verify_body.execute_with_compile_info(
        verify_inputs,
        update_cudagraph_snapshot=False,
        deferred_snapshots=deferred_snapshots,
    )
    del verify_inputs
    if verify_cold and compiled_flag is not None:
        compiled_flag[0] = True
    for out_offset, c_idx in enumerate(spec.verify_carried_indices):
        state.carried[c_idx] = verify_outs[1 + out_offset]
    target_grid = _tensor_to_int_grid_2d(verify_outs[0].tensor)
    if not verify_cold:
        state.verify_step_total_ms += (time.perf_counter() - t_verify) * 1e3
        state.verify_step_count += 1
    state.decode_steps += 1

    _match_and_commit_verified_tokens(
        spec,
        state,
        target_grid,
        draft_rows,
        max_proposed,
        eos_set,
        max_iterations,
        device,
        tok_dtype,
        step_dtype,
        out_dtype,
    )


def execute_speculative_while_loop(
    spec: CompiledWhileLoopSpeculation[_TSnapshots_contra],
    body_fn: CompiledSubgraphRunner[_TSnapshots_contra],
    carried: list[worker_memory.ResidentTensor],
    invariants: Sequence[worker_memory.ResidentTensor],
    prompt_tensor: torch.Tensor | None,
    max_iterations: int,
    requested_depth: int | None,
    compiled_flag: list[bool] | None,
    deferred_snapshots: _TSnapshots_contra | None,
    run_unspeculated: Callable[[], list[worker_memory.ResidentTensor]],
    requested_drafter: int | None = None,
) -> tuple[list[worker_memory.ResidentTensor], worker_pb2.SpeculationRunStats]:
    """Runs a planner-verified speculative while_loop or fails closed to run_unspeculated."""
    active_drafter = _resolve_active_drafter(spec.drafter, requested_drafter)
    active_depth = spec.initial_draft_depth if requested_depth is None else requested_depth
    active_depth = max(0, min(active_depth, spec.max_draft_depth))
    if active_depth <= 0 or _should_skip_speculation(spec, carried, invariants, deferred_snapshots):
        return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)

    active_markov: OnlineMarkovDrafter | None = None
    if active_drafter == worker_pb2.SPECULATION_DRAFTER_MARKOV:
        if spec.markov is None:
            spec.markov = OnlineMarkovDrafter(max_order=spec.markov_max_order)
        active_markov = spec.markov

    step_t = carried[spec.step_idx].tensor
    tok_t = carried[spec.tok_idx].tensor
    out_t = carried[spec.out_tokens_idx].tensor
    batch_size = int(tok_t.shape[0])
    step_val = int(step_t.item())
    cur_tokens = _tensor_to_int_list_1d(tok_t)
    done_flags = (
        _tensor_to_bool_list_1d(carried[spec.done_idx].tensor)
        if spec.has_done
        else [False] * batch_size
    )
    eos_set: frozenset[int] = (
        frozenset(_tensor_to_int_list_1d(invariants[spec.eos_inv_idx].tensor))
        if spec.has_eos
        else frozenset()
    )
    state = _SpecLoopState(
        carried=list(carried),
        step_val=step_val,
        emitted_iters=0,
        cur_tokens=cur_tokens,
        done_flags=done_flags,
        histories=_init_histories(batch_size, step_val, cur_tokens, out_t, prompt_tensor),
        drafted_by_pos=[0] * spec.max_draft_depth,
        accepted_by_pos=[0] * spec.max_draft_depth,
        markov=active_markov,
    )

    verify_width = spec.max_draft_depth + 1
    while state.step_val < spec.max_steps:
        if (spec.has_eos and all(state.done_flags)) or (
            max_iterations > 0 and state.emitted_iters >= max_iterations
        ):
            break
        remaining_steps = spec.max_steps - state.step_val
        if max_iterations > 0:
            remaining_steps = min(remaining_steps, max_iterations - state.emitted_iters)
        cur_pos = state.step_val + spec.position_offset
        remaining_cache = spec.max_cache_len - cur_pos
        if cur_pos < 0 or remaining_cache < verify_width:
            _run_base_step(
                spec,
                body_fn,
                state,
                invariants,
                eos_set,
                batch_size,
                compiled_flag,
                deferred_snapshots,
            )
            continue
        draft_rows, max_proposed = _propose_batch_drafts(
            spec, state, batch_size, active_depth, remaining_steps, remaining_cache
        )
        _run_verify_step(
            spec,
            state,
            invariants,
            draft_rows,
            max_proposed,
            cur_pos,
            eos_set,
            max_iterations,
            tok_t.device,
            tok_t.dtype,
            step_t.dtype,
            out_t.dtype,
            compiled_flag,
            deferred_snapshots,
        )

    stats = worker_pb2.SpeculationRunStats(
        decode_steps=state.decode_steps,
        drafted_by_position=state.drafted_by_pos,
        accepted_by_position=state.accepted_by_pos,
        base_step_count=state.base_step_count,
        base_step_total_ms=state.base_step_total_ms,
        verify_step_count=state.verify_step_count,
        verify_step_total_ms=state.verify_step_total_ms,
        draft_step_total_ms=state.draft_step_total_ms,
        active_depth=active_depth,
        active_drafter=active_drafter,
    )
    return state.carried, stats

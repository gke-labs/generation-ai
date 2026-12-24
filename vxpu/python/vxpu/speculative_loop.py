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

"""Host-driven lossless n-gram speculative execution for DefineFunction WhileLoopOp."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time
from typing import Generic, Protocol, TypeVar

import torch

from vxpu import worker_memory, worker_pb2

_TSnapshots_contra = TypeVar("_TSnapshots_contra", contravariant=True)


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


@dataclass(frozen=True)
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


def propose_ngram_drafts(
    history: Sequence[int], max_drafts: int, max_ngram_order: int
) -> list[int]:
    """Proposes up to max_drafts continuation tokens matching the longest recent suffix in history."""
    hist_len = len(history)
    if max_drafts <= 0 or max_ngram_order <= 0 or hist_len < 2:
        return []
    upper_n = min(max_ngram_order, hist_len - 1)
    for n in range(upper_n, 0, -1):
        suffix_start = hist_len - n
        # Search from the most recent occurrence backward for recency bias.
        for start in range(suffix_start - 1, -1, -1):
            matched = True
            for offset in range(n):
                if history[start + offset] != history[suffix_start + offset]:
                    matched = False
                    break
            if matched:
                cont_start = start + n
                cont_end = min(hist_len, cont_start + max_drafts)
                if cont_end > cont_start:
                    return [int(history[i]) for i in range(cont_start, cont_end)]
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
    cpu = t.detach().cpu()
    return [int(cpu[i].item()) for i in range(int(cpu.shape[0]))]


def _tensor_to_bool_list_1d(t: torch.Tensor) -> list[bool]:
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
    prefix_rows: list[list[int]] | None = None
    if step_val > 0:
        prefix_rows = _tensor_to_int_grid_2d(out_tokens[:, :step_val])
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
) -> tuple[list[worker_memory.ResidentTensor], worker_pb2.SpeculationRunStats]:
    """Runs a planner-verified speculative while_loop or fails closed to run_unspeculated."""
    active_depth = spec.initial_draft_depth if requested_depth is None else requested_depth
    active_depth = max(0, min(active_depth, spec.max_draft_depth))
    if active_depth <= 0:
        return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)

    if spec.sample_guard is not None:
        guard_out, _ = spec.sample_guard.execute_with_compile_info(
            invariants,
            update_cudagraph_snapshot=False,
            deferred_snapshots=deferred_snapshots,
        )
        if len(guard_out) != 1 or guard_out[0].tensor.ndim != 0 or guard_out[0].tensor.dtype != torch.bool:
            return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)
        if bool(guard_out[0].tensor.item()):
            return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)

    step_tensor = carried[spec.step_idx].tensor
    tok_tensor = carried[spec.tok_idx].tensor
    out_tokens_tensor = carried[spec.out_tokens_idx].tensor
    if step_tensor.ndim != 0 or tok_tensor.ndim != 1 or out_tokens_tensor.ndim != 2:
        return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)
    batch_size = int(tok_tensor.shape[0])
    if int(out_tokens_tensor.shape[0]) != batch_size or int(out_tokens_tensor.shape[1]) < spec.max_steps:
        return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)
    if spec.has_done:
        done_tensor = carried[spec.done_idx].tensor
        if done_tensor.ndim != 1 or int(done_tensor.shape[0]) != batch_size or done_tensor.dtype != torch.bool:
            return run_unspeculated(), worker_pb2.SpeculationRunStats(active_depth=0)

    device = tok_tensor.device
    tok_dtype = tok_tensor.dtype
    step_dtype = step_tensor.dtype
    out_dtype = out_tokens_tensor.dtype
    step_val = int(step_tensor.item())
    cur_tokens = _tensor_to_int_list_1d(tok_tensor)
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
    histories = _init_histories(batch_size, step_val, cur_tokens, out_tokens_tensor, prompt_tensor)
    verify_width = spec.max_draft_depth + 1
    drafted_by_pos = [0] * spec.max_draft_depth
    accepted_by_pos = [0] * spec.max_draft_depth
    decode_steps = 0
    base_step_count = 0
    base_step_total_ms = 0.0
    verify_step_count = 0
    verify_step_total_ms = 0.0
    draft_step_total_ms = 0.0
    emitted_iters = 0

    while step_val < spec.max_steps:
        if spec.has_eos and all(done_flags):
            break
        if max_iterations > 0 and emitted_iters >= max_iterations:
            break
        remaining_steps = spec.max_steps - step_val
        if max_iterations > 0:
            remaining_steps = min(remaining_steps, max_iterations - emitted_iters)
        cur_pos = step_val + spec.position_offset
        remaining_cache = spec.max_cache_len - cur_pos

        draft_rows: list[list[int]] = []
        max_proposed = 0
        if remaining_steps >= 2 and remaining_cache >= verify_width:
            t_draft = time.perf_counter()
            cap_depth = min(active_depth, remaining_steps - 1)
            for b in range(batch_size):
                if spec.has_eos and done_flags[b]:
                    draft_rows.append([spec.pad_token_id] * cap_depth)
                else:
                    draft_rows.append(
                        propose_ngram_drafts(histories[b], cap_depth, spec.max_ngram_order)
                    )
            active_lens = [
                len(draft_rows[b])
                for b in range(batch_size)
                if not (spec.has_eos and done_flags[b])
            ]
            max_proposed = min(active_lens) if active_lens else 0
            draft_step_total_ms += (time.perf_counter() - t_draft) * 1e3

        if max_proposed == 0:
            t_base = time.perf_counter()
            next_carried, body_cold = body_fn.execute_with_compile_info(
                [*carried, *invariants],
                update_cudagraph_snapshot=False,
                deferred_snapshots=deferred_snapshots,
            )
            if body_cold and compiled_flag is not None:
                compiled_flag[0] = True
            carried = next_carried
            step_val += 1
            prev_done = done_flags
            cur_tokens = _tensor_to_int_list_1d(carried[spec.tok_idx].tensor)
            if spec.has_done:
                done_flags = _tensor_to_bool_list_1d(carried[spec.done_idx].tensor)
            base_step_total_ms += (time.perf_counter() - t_base) * 1e3
            base_step_count += 1
            decode_steps += 1
            emitted_iters += 1
            for b in range(batch_size):
                if not (spec.has_eos and prev_done[b]):
                    histories[b].append(cur_tokens[b])
            continue

        token_grid: list[list[int]] = []
        for b in range(batch_size):
            row = [cur_tokens[b]]
            row.extend(draft_rows[b][:max_proposed])
            fill_tok = spec.pad_token_id if spec.has_eos else cur_tokens[b]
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
        ]
        for c_idx in spec.verify_carried_indices:
            verify_inputs.append(carried[c_idx])
        for i_idx in spec.verify_invariant_indices:
            verify_inputs.append(invariants[i_idx])

        t_verify = time.perf_counter()
        verify_outs, verify_cold = spec.verify_body.execute_with_compile_info(
            verify_inputs,
            update_cudagraph_snapshot=False,
            deferred_snapshots=deferred_snapshots,
        )
        if verify_cold and compiled_flag is not None:
            compiled_flag[0] = True

        for out_offset, c_idx in enumerate(spec.verify_carried_indices):
            carried[c_idx] = verify_outs[1 + out_offset]

        target_grid = _tensor_to_int_grid_2d(verify_outs[0].tensor)
        verify_step_total_ms += (time.perf_counter() - t_verify) * 1e3
        verify_step_count += 1
        decode_steps += 1
        emitted_cols: list[list[int]] = []
        was_done_cols: list[list[bool]] = []
        cur_done = list(done_flags)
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
                    done_b = spec.has_eos and (tok_b in eos_set)
                col.append(tok_b)
                next_done.append(done_b)
            emitted_cols.append(col)
            cur_done = next_done
            if j > 0:
                accepted_drafts = j
            if (spec.has_eos and all(cur_done)) or (step_val + j + 1 >= spec.max_steps):
                break
            if max_iterations > 0 and (emitted_iters + j + 1 >= max_iterations):
                break
            if j < max_proposed:
                if not all(
                    (spec.has_eos and cur_done[b]) or draft_rows[b][j] == col[b]
                    for b in range(batch_size)
                ):
                    break

        for p in range(max_proposed):
            drafted_by_pos[p] += 1
        for p in range(accepted_drafts):
            accepted_by_pos[p] += 1

        num_emitted = len(emitted_cols)
        emitted_t = torch.tensor(
            [[emitted_cols[j][b] for j in range(num_emitted)] for b in range(batch_size)],
            dtype=out_dtype,
            device=device,
        )
        out_buf = carried[spec.out_tokens_idx].tensor
        if not spec.output_tokens_inplace:
            out_buf = out_buf.clone()
        out_buf[:, step_val : step_val + num_emitted] = emitted_t
        carried[spec.out_tokens_idx] = worker_memory.ResidentTensor(
            tensor=out_buf, read_only=False
        )

        for j in range(num_emitted):
            for b in range(batch_size):
                if not (spec.has_eos and was_done_cols[j][b]):
                    histories[b].append(emitted_cols[j][b])

        step_val += num_emitted
        emitted_iters += num_emitted
        cur_tokens = emitted_cols[-1]
        done_flags = cur_done
        carried[spec.step_idx] = worker_memory.ResidentTensor(
            tensor=torch.tensor(step_val, dtype=step_dtype, device=device), read_only=False
        )
        carried[spec.tok_idx] = worker_memory.ResidentTensor(
            tensor=torch.tensor(cur_tokens, dtype=tok_dtype, device=device), read_only=False
        )
        if spec.has_done:
            carried[spec.done_idx] = worker_memory.ResidentTensor(
                tensor=torch.tensor(done_flags, dtype=torch.bool, device=device), read_only=False
            )

    stats = worker_pb2.SpeculationRunStats(
        decode_steps=decode_steps,
        drafted_by_position=drafted_by_pos,
        accepted_by_position=accepted_by_pos,
        base_step_count=base_step_count,
        base_step_total_ms=base_step_total_ms,
        verify_step_count=verify_step_count,
        verify_step_total_ms=verify_step_total_ms,
        draft_step_total_ms=draft_step_total_ms,
        active_depth=active_depth,
    )
    return carried, stats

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

"""Triton CUDA kernel using PTX prefetch.global.L2 for vxpu::l2_prefetch."""

import triton
import triton.language as tl


@triton.jit
def l2_prefetch_kernel(
    ptr,
    out_ptr,
    n_bytes,
    BLOCK: tl.constexpr,
    LINE_BYTES: tl.constexpr,
):
    """Issues strided 128-byte PTX prefetch.global.L2 hints across a contiguous buffer."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n_lines = (tl.cast(n_bytes, tl.int64) + (LINE_BYTES - 1)) // LINE_BYTES
    step = tl.cast(num_progs, tl.int64) * BLOCK
    start = tl.cast(pid, tl.int64) * BLOCK
    tid = tl.arange(0, BLOCK).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)

    while start < n_lines:
        line_idx = start + tid
        mask = line_idx < n_lines
        addr = (ptr + line_idx * LINE_BYTES).to(tl.uint64)
        # Mark the inline asm pure so PyTorch's Triton TTIR mutation analysis does not
        # conservatively treat ptr as mutated and clone the weight tensor. Folding the
        # opaque asm output into a per-CTA reduction stored to out_ptr keeps LLVM from
        # eliminating the prefetch loop.
        v = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .pred %p;
                setp.ne.s32 %p, $2, 0;
                @%p prefetch.global.L2 [$1];
                mov.b32 $0, 0;
            }
            """,
            constraints="=r,l,r",
            args=[addr, mask.to(tl.int32)],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        acc = acc ^ v
        start += step

    tl.store(out_ptr + pid, tl.sum(acc, axis=0))

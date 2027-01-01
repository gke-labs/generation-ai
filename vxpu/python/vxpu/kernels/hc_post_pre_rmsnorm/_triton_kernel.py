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

"""Triton JIT kernels for fused Hyper-Connection post-residual mixing, pre-reduction, and RMSNorm."""

import triton
import triton.language as tl


@triton.jit
def hc_post_pre_rmsnorm_hc4_kernel(
    y_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    pre_ptr,
    w_ptr,
    x_next_ptr,
    x_normed_ptr,
    N,
    eps,
    BLOCK0: tl.constexpr,
    BLOCK1: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    """Computes x_next and x_normed for HC=4 in one launch with zero residual re-reads.

    When HAS_TAIL is True (e.g. N=5120 split into BLOCK0=4096 and BLOCK1=1024),
    processes the leading power-of-two chunk unmasked and the tail chunk separately
    in registers to avoid wasted padded lanes and register spills.
    """
    row = tl.program_id(0).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    out_ty = x_next_ptr.dtype.element_ty
    eps_f32 = tl.cast(eps, tl.float32)

    y_row = y_ptr + row * n64
    res_row = res_ptr + row * (4 * n64)
    post_row = post_ptr + row * 4
    comb_row = comb_ptr + row * 16
    pre_row = pre_ptr + row * 4
    x_next_row = x_next_ptr + row * (4 * n64)
    x_normed_row = x_normed_ptr + row * n64

    p0 = tl.load(post_row + 0).to(tl.float32)
    p1 = tl.load(post_row + 1).to(tl.float32)
    p2 = tl.load(post_row + 2).to(tl.float32)
    p3 = tl.load(post_row + 3).to(tl.float32)
    pre0 = tl.load(pre_row + 0).to(tl.float32)
    pre1 = tl.load(pre_row + 1).to(tl.float32)
    pre2 = tl.load(pre_row + 2).to(tl.float32)
    pre3 = tl.load(pre_row + 3).to(tl.float32)

    c00 = tl.load(comb_row + 0).to(tl.float32)
    c01 = tl.load(comb_row + 1).to(tl.float32)
    c02 = tl.load(comb_row + 2).to(tl.float32)
    c03 = tl.load(comb_row + 3).to(tl.float32)
    c10 = tl.load(comb_row + 4).to(tl.float32)
    c11 = tl.load(comb_row + 5).to(tl.float32)
    c12 = tl.load(comb_row + 6).to(tl.float32)
    c13 = tl.load(comb_row + 7).to(tl.float32)
    c20 = tl.load(comb_row + 8).to(tl.float32)
    c21 = tl.load(comb_row + 9).to(tl.float32)
    c22 = tl.load(comb_row + 10).to(tl.float32)
    c23 = tl.load(comb_row + 11).to(tl.float32)
    c30 = tl.load(comb_row + 12).to(tl.float32)
    c31 = tl.load(comb_row + 13).to(tl.float32)
    c32 = tl.load(comb_row + 14).to(tl.float32)
    c33 = tl.load(comb_row + 15).to(tl.float32)

    if HAS_TAIL:
        o0 = tl.arange(0, BLOCK0)
        y0 = tl.load(y_row + o0).to(tl.float32)
        r00 = tl.load(res_row + 0 * n64 + o0).to(tl.float32)
        r01 = tl.load(res_row + 1 * n64 + o0).to(tl.float32)
        r02 = tl.load(res_row + 2 * n64 + o0).to(tl.float32)
        r03 = tl.load(res_row + 3 * n64 + o0).to(tl.float32)

        x00 = (p0 * y0 + c00 * r00 + c10 * r01 + c20 * r02 + c30 * r03).to(out_ty)
        tl.store(x_next_row + 0 * n64 + o0, x00)
        x01 = (p1 * y0 + c01 * r00 + c11 * r01 + c21 * r02 + c31 * r03).to(out_ty)
        tl.store(x_next_row + 1 * n64 + o0, x01)
        x02 = (p2 * y0 + c02 * r00 + c12 * r01 + c22 * r02 + c32 * r03).to(out_ty)
        tl.store(x_next_row + 2 * n64 + o0, x02)
        x03 = (p3 * y0 + c03 * r00 + c13 * r01 + c23 * r02 + c33 * r03).to(out_ty)
        tl.store(x_next_row + 3 * n64 + o0, x03)

        h0 = (
            pre0 * x00.to(tl.float32)
            + pre1 * x01.to(tl.float32)
            + pre2 * x02.to(tl.float32)
            + pre3 * x03.to(tl.float32)
        ).to(out_ty).to(tl.float32)

        o1 = BLOCK0 + tl.arange(0, BLOCK1)
        m1 = o1 < N
        y1 = tl.load(y_row + o1, mask=m1, other=0.0).to(tl.float32)
        r10 = tl.load(res_row + 0 * n64 + o1, mask=m1, other=0.0).to(tl.float32)
        r11 = tl.load(res_row + 1 * n64 + o1, mask=m1, other=0.0).to(tl.float32)
        r12 = tl.load(res_row + 2 * n64 + o1, mask=m1, other=0.0).to(tl.float32)
        r13 = tl.load(res_row + 3 * n64 + o1, mask=m1, other=0.0).to(tl.float32)

        x10 = (p0 * y1 + c00 * r10 + c10 * r11 + c20 * r12 + c30 * r13).to(out_ty)
        tl.store(x_next_row + 0 * n64 + o1, x10, mask=m1)
        x11 = (p1 * y1 + c01 * r10 + c11 * r11 + c21 * r12 + c31 * r13).to(out_ty)
        tl.store(x_next_row + 1 * n64 + o1, x11, mask=m1)
        x12 = (p2 * y1 + c02 * r10 + c12 * r11 + c22 * r12 + c32 * r13).to(out_ty)
        tl.store(x_next_row + 2 * n64 + o1, x12, mask=m1)
        x13 = (p3 * y1 + c03 * r10 + c13 * r11 + c23 * r12 + c33 * r13).to(out_ty)
        tl.store(x_next_row + 3 * n64 + o1, x13, mask=m1)

        pre1_acc = (
            pre0 * x10.to(tl.float32)
            + pre1 * x11.to(tl.float32)
            + pre2 * x12.to(tl.float32)
            + pre3 * x13.to(tl.float32)
        )
        h1 = tl.where(m1, pre1_acc.to(out_ty).to(tl.float32), 0.0)

        w0 = tl.load(w_ptr + o0).to(tl.float32)
        w1 = tl.load(w_ptr + o1, mask=m1, other=0.0).to(tl.float32)
        ss = tl.sum(h0 * h0, axis=0) + tl.sum(h1 * h1, axis=0)
        rstd = tl.rsqrt(ss / tl.cast(N, tl.float32) + eps_f32)
        tl.store(x_normed_row + o0, (h0 * rstd * w0).to(out_ty))
        tl.store(x_normed_row + o1, (h1 * rstd * w1).to(out_ty), mask=m1)
    else:
        o0 = tl.arange(0, BLOCK0)
        m0 = o0 < N
        y0 = tl.load(y_row + o0, mask=m0, other=0.0).to(tl.float32)
        r00 = tl.load(res_row + 0 * n64 + o0, mask=m0, other=0.0).to(tl.float32)
        r01 = tl.load(res_row + 1 * n64 + o0, mask=m0, other=0.0).to(tl.float32)
        r02 = tl.load(res_row + 2 * n64 + o0, mask=m0, other=0.0).to(tl.float32)
        r03 = tl.load(res_row + 3 * n64 + o0, mask=m0, other=0.0).to(tl.float32)

        x00 = (p0 * y0 + c00 * r00 + c10 * r01 + c20 * r02 + c30 * r03).to(out_ty)
        tl.store(x_next_row + 0 * n64 + o0, x00, mask=m0)
        x01 = (p1 * y0 + c01 * r00 + c11 * r01 + c21 * r02 + c31 * r03).to(out_ty)
        tl.store(x_next_row + 1 * n64 + o0, x01, mask=m0)
        x02 = (p2 * y0 + c02 * r00 + c12 * r01 + c22 * r02 + c32 * r03).to(out_ty)
        tl.store(x_next_row + 2 * n64 + o0, x02, mask=m0)
        x03 = (p3 * y0 + c03 * r00 + c13 * r01 + c23 * r02 + c33 * r03).to(out_ty)
        tl.store(x_next_row + 3 * n64 + o0, x03, mask=m0)

        w0 = tl.load(w_ptr + o0, mask=m0, other=0.0).to(tl.float32)
        pre0_acc = (
            pre0 * x00.to(tl.float32)
            + pre1 * x01.to(tl.float32)
            + pre2 * x02.to(tl.float32)
            + pre3 * x03.to(tl.float32)
        )
        h0 = tl.where(m0, pre0_acc.to(out_ty).to(tl.float32), 0.0)
        var = tl.sum(h0 * h0, axis=0) / tl.cast(N, tl.float32)
        rstd = tl.rsqrt(var + eps_f32)
        tl.store(x_normed_row + o0, (h0 * rstd * w0).to(out_ty), mask=m0)


@triton.jit
def hc_post_pre_rmsnorm_hc4_split_part_kernel(
    y_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    pre_ptr,
    x_next_ptr,
    h_ptr,
    partial_ss_ptr,
    N,
    PSS_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Computes one split-N tile of x_next, pre-reduced h, and partial sum-of-squares for HC=4."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    out_ty = x_next_ptr.dtype.element_ty

    y_row = y_ptr + row * n64
    res_row = res_ptr + row * (4 * n64)
    post_row = post_ptr + row * 4
    comb_row = comb_ptr + row * 16
    pre_row = pre_ptr + row * 4
    x_next_row = x_next_ptr + row * (4 * n64)
    h_row = h_ptr + row * n64

    p0 = tl.load(post_row + 0).to(tl.float32)
    p1 = tl.load(post_row + 1).to(tl.float32)
    p2 = tl.load(post_row + 2).to(tl.float32)
    p3 = tl.load(post_row + 3).to(tl.float32)
    pre0 = tl.load(pre_row + 0).to(tl.float32)
    pre1 = tl.load(pre_row + 1).to(tl.float32)
    pre2 = tl.load(pre_row + 2).to(tl.float32)
    pre3 = tl.load(pre_row + 3).to(tl.float32)

    c00 = tl.load(comb_row + 0).to(tl.float32)
    c01 = tl.load(comb_row + 1).to(tl.float32)
    c02 = tl.load(comb_row + 2).to(tl.float32)
    c03 = tl.load(comb_row + 3).to(tl.float32)
    c10 = tl.load(comb_row + 4).to(tl.float32)
    c11 = tl.load(comb_row + 5).to(tl.float32)
    c12 = tl.load(comb_row + 6).to(tl.float32)
    c13 = tl.load(comb_row + 7).to(tl.float32)
    c20 = tl.load(comb_row + 8).to(tl.float32)
    c21 = tl.load(comb_row + 9).to(tl.float32)
    c22 = tl.load(comb_row + 10).to(tl.float32)
    c23 = tl.load(comb_row + 11).to(tl.float32)
    c30 = tl.load(comb_row + 12).to(tl.float32)
    c31 = tl.load(comb_row + 13).to(tl.float32)
    c32 = tl.load(comb_row + 14).to(tl.float32)
    c33 = tl.load(comb_row + 15).to(tl.float32)

    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_N:
        y = tl.load(y_row + offs).to(tl.float32)
        r0 = tl.load(res_row + 0 * n64 + offs).to(tl.float32)
        r1 = tl.load(res_row + 1 * n64 + offs).to(tl.float32)
        r2 = tl.load(res_row + 2 * n64 + offs).to(tl.float32)
        r3 = tl.load(res_row + 3 * n64 + offs).to(tl.float32)

        x0 = (p0 * y + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(out_ty)
        tl.store(x_next_row + 0 * n64 + offs, x0)
        h_acc = pre0 * x0.to(tl.float32)
        x1 = (p1 * y + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(out_ty)
        tl.store(x_next_row + 1 * n64 + offs, x1)
        h_acc += pre1 * x1.to(tl.float32)
        x2 = (p2 * y + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(out_ty)
        tl.store(x_next_row + 2 * n64 + offs, x2)
        h_acc += pre2 * x2.to(tl.float32)
        x3 = (p3 * y + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(out_ty)
        tl.store(x_next_row + 3 * n64 + offs, x3)
        h_acc += pre3 * x3.to(tl.float32)

        h_out = h_acc.to(out_ty)
        tl.store(h_row + offs, h_out)
        hf = h_out.to(tl.float32)
        ss = tl.sum(hf * hf, axis=0)
    else:
        mask = offs < N
        y = tl.load(y_row + offs, mask=mask, other=0.0).to(tl.float32)
        r0 = tl.load(res_row + 0 * n64 + offs, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(res_row + 1 * n64 + offs, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(res_row + 2 * n64 + offs, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(res_row + 3 * n64 + offs, mask=mask, other=0.0).to(tl.float32)

        x0 = (p0 * y + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(out_ty)
        tl.store(x_next_row + 0 * n64 + offs, x0, mask=mask)
        h_acc = pre0 * x0.to(tl.float32)
        x1 = (p1 * y + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(out_ty)
        tl.store(x_next_row + 1 * n64 + offs, x1, mask=mask)
        h_acc += pre1 * x1.to(tl.float32)
        x2 = (p2 * y + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(out_ty)
        tl.store(x_next_row + 2 * n64 + offs, x2, mask=mask)
        h_acc += pre2 * x2.to(tl.float32)
        x3 = (p3 * y + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(out_ty)
        tl.store(x_next_row + 3 * n64 + offs, x3, mask=mask)
        h_acc += pre3 * x3.to(tl.float32)

        h_out = h_acc.to(out_ty)
        tl.store(h_row + offs, h_out, mask=mask)
        hf = tl.where(mask, h_out.to(tl.float32), 0.0)
        ss = tl.sum(hf * hf, axis=0)
    tl.store(partial_ss_ptr + row * PSS_STRIDE + pid_n, ss)


@triton.jit
def hc_post_pre_rmsnorm_hc4_split_norm_kernel(
    h_ptr,
    w_ptr,
    partial_ss_ptr,
    x_normed_ptr,
    N,
    inv_n,
    eps,
    SPLIT_N: tl.constexpr,
    PSS_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Reduces split-N partial sum-of-squares and applies RMSNorm to one output tile."""
    row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    out_ty = x_normed_ptr.dtype.element_ty
    inv_n_f32 = tl.cast(inv_n, tl.float32)
    eps_f32 = tl.cast(eps, tl.float32)

    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_N:
        # Preload read-only weight before gdc_wait so weight loads overlap pass 1.
        w = tl.load(w_ptr + offs).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        s_offs = tl.arange(0, PSS_STRIDE)
        ss_vec = tl.load(partial_ss_ptr + row * PSS_STRIDE + s_offs, mask=s_offs < SPLIT_N, other=0.0)
        h = tl.load(h_ptr + row * n64 + offs).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(ss_vec, axis=0) * inv_n_f32 + eps_f32)
        tl.store(x_normed_ptr + row * n64 + offs, (h * rstd * w).to(out_ty))
    else:
        mask = offs < N
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        s_offs = tl.arange(0, PSS_STRIDE)
        ss_vec = tl.load(partial_ss_ptr + row * PSS_STRIDE + s_offs, mask=s_offs < SPLIT_N, other=0.0)
        h = tl.load(h_ptr + row * n64 + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(ss_vec, axis=0) * inv_n_f32 + eps_f32)
        tl.store(x_normed_ptr + row * n64 + offs, (h * rstd * w).to(out_ty), mask=mask)


@triton.jit
def hc_post_pre_rmsnorm_kernel(
    y_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    pre_ptr,
    w_ptr,
    x_next_ptr,
    x_normed_ptr,
    N,
    eps,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Computes x_next and x_normed for general HC <= 16 and arbitrary N in one launch."""
    row = tl.program_id(0).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    out_ty = x_next_ptr.dtype.element_ty
    eps_f32 = tl.cast(eps, tl.float32)

    y_row = y_ptr + row * n64
    res_row = res_ptr + row * (HC * n64)
    post_row = post_ptr + row * HC
    comb_row = comb_ptr + row * (HC * HC)
    pre_row = pre_ptr + row * HC
    x_next_row = x_next_ptr + row * (HC * n64)
    x_normed_row = x_normed_ptr + row * n64

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        y_vec = tl.load(y_row + offs, mask=mask, other=0.0).to(tl.float32)
        pre_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for j in tl.static_range(HC):
            p_j = tl.load(post_row + j).to(tl.float32)
            acc = p_j * y_vec
            for i in tl.static_range(HC):
                c_ij = tl.load(comb_row + i * HC + j).to(tl.float32)
                r_i = tl.load(res_row + i * n64 + offs, mask=mask, other=0.0).to(tl.float32)
                acc += c_ij * r_i
            x_next_j = acc.to(out_ty)
            tl.store(x_next_row + j * n64 + offs, x_next_j, mask=mask)
            pre_j = tl.load(pre_row + j).to(tl.float32)
            pre_acc += pre_j * x_next_j.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        h = tl.where(mask, pre_acc.to(out_ty).to(tl.float32), 0.0)
        var = tl.sum(h * h, axis=0) / tl.cast(N, tl.float32)
        rstd = tl.rsqrt(var + eps_f32)
        tl.store(x_normed_row + offs, (h * rstd * w).to(out_ty), mask=mask)
    else:
        ss = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            y_vec = tl.load(y_row + offs, mask=mask, other=0.0).to(tl.float32)
            pre_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for j in tl.static_range(HC):
                p_j = tl.load(post_row + j).to(tl.float32)
                acc = p_j * y_vec
                for i in tl.static_range(HC):
                    c_ij = tl.load(comb_row + i * HC + j).to(tl.float32)
                    r_i = tl.load(res_row + i * n64 + offs, mask=mask, other=0.0).to(tl.float32)
                    acc += c_ij * r_i
                x_next_j = acc.to(out_ty)
                tl.store(x_next_row + j * n64 + offs, x_next_j, mask=mask)
                pre_j = tl.load(pre_row + j).to(tl.float32)
                pre_acc += pre_j * x_next_j.to(tl.float32)
            reduced = pre_acc.to(out_ty)
            tl.store(x_normed_row + offs, reduced, mask=mask)
            h = reduced.to(tl.float32)
            ss += tl.where(mask, h * h, 0.0)
        rstd = tl.rsqrt(tl.sum(ss, axis=0) / tl.cast(N, tl.float32) + eps_f32)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            h = tl.load(x_normed_row + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(x_normed_row + offs, (h * rstd * w).to(out_ty), mask=mask)

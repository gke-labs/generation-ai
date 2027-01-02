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

"""Triton JIT kernels for block-scaled FP8 (e4m3fn) dense linear layers."""

import triton
import triton.language as tl


@triton.jit
def _load_matvec_xw(
    x_base, w_base, n_mask, k_start, K,
    BK: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
):
    """Loads one activation slice and row-major FP8 weight tile as float32."""
    k_offs = k_start + tl.arange(0, BK)
    if EVEN_K:
        x_vec = tl.load(x_base + k_offs, eviction_policy="evict_last").to(tl.float32)
    else:
        x_vec = tl.load(
            x_base + k_offs, mask=k_offs < K, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)

    if EVEN_K and EVEN_N:
        w = tl.load(w_base + k_offs[None, :]).to(tl.float32)
    elif EVEN_K:
        w = tl.load(w_base + k_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
    else:
        w = tl.load(
            w_base + k_offs[None, :], mask=n_mask[:, None] & (k_offs[None, :] < K), other=0.0
        ).to(tl.float32)
    return x_vec, w


@triton.jit
def _load_vec_f32(ptr, offs, lim, EVEN: tl.constexpr, EVICT: tl.constexpr):
    """Loads a 1D vector as float32 with optional tail masking and cache policy."""
    if EVEN:
        return tl.load(ptr + offs, eviction_policy=EVICT).to(tl.float32)
    return tl.load(ptr + offs, mask=offs < lim, other=0.0, eviction_policy=EVICT).to(tl.float32)


@triton.jit
def _load_w_1d(ptr, row_valid, offs, lim, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Loads one 1D FP8 weight row slice as float32."""
    if EVEN_K and EVEN_N:
        return tl.load(ptr + offs).to(tl.float32)
    if EVEN_K:
        return tl.load(ptr + offs, mask=row_valid, other=0.0).to(tl.float32)
    return tl.load(ptr + offs, mask=row_valid & (offs < lim), other=0.0).to(tl.float32)


@triton.jit
def _load_vec16_w(ptr, row_valid, k_offs, chunk_mask, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Loads a (T, V) FP8 weight tile with streaming eviction policy as float32."""
    if EVEN_K and EVEN_N:
        return tl.load(ptr + k_offs, eviction_policy="evict_first").to(tl.float32)
    if EVEN_K:
        return tl.load(ptr + k_offs, mask=row_valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if EVEN_N:
        return tl.load(ptr + k_offs, mask=chunk_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    return tl.load(
        ptr + k_offs, mask=row_valid & chunk_mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)


@triton.jit
def _load_u32_w(ptr, row_valid, offs, mask, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Loads a packed int32 FP8 weight tile with streaming eviction policy."""
    if EVEN_K and EVEN_N:
        return tl.load(ptr + offs, eviction_policy="evict_first")
    if EVEN_K:
        return tl.load(ptr + offs, mask=row_valid, other=0, eviction_policy="evict_first")
    if EVEN_N:
        return tl.load(ptr + offs, mask=mask, other=0, eviction_policy="evict_first")
    return tl.load(ptr + offs, mask=row_valid & mask, other=0, eviction_policy="evict_first")


@triton.jit
def _u32_dot4_bf16(w_i32, x_i64, USE_SM100: tl.constexpr):
    """Computes an exact float32 dot of 4 packed e4m3fn weights with 4 packed bf16 inputs.

    On SM >= 10.0, cvt.rn.bf16x2.e4m3x2 converts two FP8 weights directly to bfloat16x2
    so INT32 shift/mask widens them to exact float32 without stalling the F2F unit. On
    SM 8.9-9.x, cvt.rn.f16x2.e4m3x2 + cvt.f32.f16 provides the bit-exact fallback.
    """
    if USE_SM100:
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b16 %b0, %b1;
                .reg .b32 %x01, %x23, %w01, %w23, %t0, %t1, %t2, %t3, %u0, %u1, %u2, %u3;
                .reg .f32 %fw0, %fw1, %fw2, %fw3, %fx0, %fx1, %fx2, %fx3, %acc;
                mov.b32 {%b0, %b1}, $1;
                mov.b64 {%x01, %x23}, $2;
                cvt.rn.bf16x2.e4m3x2 %w01, %b0;
                cvt.rn.bf16x2.e4m3x2 %w23, %b1;
                shl.b32 %t0, %w01, 16; and.b32 %t1, %w01, 0xffff0000;
                shl.b32 %t2, %w23, 16; and.b32 %t3, %w23, 0xffff0000;
                shl.b32 %u0, %x01, 16; and.b32 %u1, %x01, 0xffff0000;
                shl.b32 %u2, %x23, 16; and.b32 %u3, %x23, 0xffff0000;
                mov.b32 %fw0, %t0; mov.b32 %fw1, %t1; mov.b32 %fw2, %t2; mov.b32 %fw3, %t3;
                mov.b32 %fx0, %u0; mov.b32 %fx1, %u1; mov.b32 %fx2, %u2; mov.b32 %fx3, %u3;
                mul.rn.f32 %acc, %fw0, %fx0;
                fma.rn.f32 %acc, %fw1, %fx1, %acc;
                fma.rn.f32 %acc, %fw2, %fx2, %acc;
                fma.rn.f32 $0,   %fw3, %fx3, %acc;
            }
            """,
            constraints="=f,r,l",
            args=[w_i32, x_i64],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b16 %b0, %b1, %h0, %h1, %h2, %h3;
            .reg .b32 %x01, %x23, %w01, %w23, %u0, %u1, %u2, %u3;
            .reg .f32 %fw0, %fw1, %fw2, %fw3, %fx0, %fx1, %fx2, %fx3, %acc;
            mov.b32 {%b0, %b1}, $1;
            mov.b64 {%x01, %x23}, $2;
            cvt.rn.f16x2.e4m3x2 %w01, %b0;
            cvt.rn.f16x2.e4m3x2 %w23, %b1;
            mov.b32 {%h0, %h1}, %w01;
            mov.b32 {%h2, %h3}, %w23;
            cvt.f32.f16 %fw0, %h0; cvt.f32.f16 %fw1, %h1;
            cvt.f32.f16 %fw2, %h2; cvt.f32.f16 %fw3, %h3;
            shl.b32 %u0, %x01, 16; and.b32 %u1, %x01, 0xffff0000;
            shl.b32 %u2, %x23, 16; and.b32 %u3, %x23, 0xffff0000;
            mov.b32 %fx0, %u0; mov.b32 %fx1, %u1; mov.b32 %fx2, %u2; mov.b32 %fx3, %u3;
            mul.rn.f32 %acc, %fw0, %fx0;
            fma.rn.f32 %acc, %fw1, %fx1, %acc;
            fma.rn.f32 %acc, %fw2, %fx2, %acc;
            fma.rn.f32 $0,   %fw3, %fx3, %acc;
        }
        """,
        constraints="=f,r,l",
        args=[w_i32, x_i64],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _swiglu_epilogue(gate, up, swiglu_limit, HAS_LIMIT: tl.constexpr):
    """Applies optional DeepSeek-V4.1 clamping and SiLU-multiply in float32."""
    if HAS_LIMIT:
        limit_f32 = tl.cast(swiglu_limit, tl.float32)
        gate = tl.minimum(gate, limit_f32, propagate_nan=tl.PropagateNan.ALL)
        up = tl.minimum(
            tl.maximum(up, -limit_f32, propagate_nan=tl.PropagateNan.ALL),
            limit_f32,
            propagate_nan=tl.PropagateNan.ALL,
        )
    return (gate * tl.sigmoid(gate)) * up


@triton.jit
def _load_x_i64(ptr, offs, mask, EVEN_K: tl.constexpr):
    """Loads a packed int64 bfloat16 activation tile with L1/L2 cache retention."""
    if EVEN_K:
        return tl.load(ptr + offs, eviction_policy="evict_last")
    return tl.load(ptr + offs, mask=mask, other=0, eviction_policy="evict_last")


@triton.jit
def _u32_accum_tile(
    a0, a1, a2, a3, b0, b1, b2, b3,
    w0, w1, w2, w3,
    x_i64_ptr, ku64, x_offs, x_mask,
    s_row, su_row, s_offs, SK,
    M_ROWS: tl.constexpr, ROW_COUNT: tl.constexpr, BN: tl.constexpr,
    FUSE_SWIGLU: tl.constexpr, USE_SM100: tl.constexpr, EVEN_K: tl.constexpr,
):
    """Accumulates one K-tile of packed u32 FP8 weights against M_ROWS activation rows."""
    s_vec = _load_vec_f32(s_row, s_offs, SK, EVEN_K, "evict_last")
    su_vec = _load_vec_f32(su_row, s_offs, SK, EVEN_K, "evict_last") if FUSE_SWIGLU else s_vec
    s1_vec = su_vec if (FUSE_SWIGLU and BN == 1) else s_vec
    x0 = _load_x_i64(x_i64_ptr, x_offs, x_mask, EVEN_K)
    a0 += s_vec * tl.sum(_u32_dot4_bf16(w0, x0, USE_SM100), axis=1)
    if M_ROWS == 1:
        if ROW_COUNT >= 2:
            a1 += s1_vec * tl.sum(_u32_dot4_bf16(w1, x0, USE_SM100), axis=1)
        if ROW_COUNT >= 4:
            s23_vec = su_vec if FUSE_SWIGLU else s_vec
            a2 += s23_vec * tl.sum(_u32_dot4_bf16(w2, x0, USE_SM100), axis=1)
            a3 += s23_vec * tl.sum(_u32_dot4_bf16(w3, x0, USE_SM100), axis=1)
    else:
        if ROW_COUNT >= 2:
            b0 += s1_vec * tl.sum(_u32_dot4_bf16(w1, x0, USE_SM100), axis=1)
        x1 = _load_x_i64(x_i64_ptr + ku64, x_offs, x_mask, EVEN_K)
        a1 += s_vec * tl.sum(_u32_dot4_bf16(w0, x1, USE_SM100), axis=1)
        if ROW_COUNT >= 2:
            b1 += s1_vec * tl.sum(_u32_dot4_bf16(w1, x1, USE_SM100), axis=1)
        if M_ROWS >= 3:
            x2 = _load_x_i64(x_i64_ptr + 2 * ku64, x_offs, x_mask, EVEN_K)
            a2 += s_vec * tl.sum(_u32_dot4_bf16(w0, x2, USE_SM100), axis=1)
            if ROW_COUNT >= 2:
                b2 += s1_vec * tl.sum(_u32_dot4_bf16(w1, x2, USE_SM100), axis=1)
        if M_ROWS >= 4:
            x3 = _load_x_i64(x_i64_ptr + 3 * ku64, x_offs, x_mask, EVEN_K)
            a3 += s_vec * tl.sum(_u32_dot4_bf16(w0, x3, USE_SM100), axis=1)
            if ROW_COUNT >= 2:
                b3 += s1_vec * tl.sum(_u32_dot4_bf16(w1, x3, USE_SM100), axis=1)
    return a0, a1, a2, a3, b0, b1, b2, b3


@triton.jit
def _store_mrow_col(y_ptr, n0, n64, out, M_ROWS: tl.constexpr):
    """Stores M_ROWS (2..4) outputs for one column n0 to y_ptr."""
    M_PAD: tl.constexpr = 2 if M_ROWS == 2 else 4
    m_offs = tl.arange(0, M_PAD)
    if M_ROWS == M_PAD:
        tl.store(y_ptr + m_offs * n64 + n0, out.to(y_ptr.dtype.element_ty))
    else:
        tl.store(y_ptr + m_offs * n64 + n0, out.to(y_ptr.dtype.element_ty), mask=m_offs < M_ROWS)


@triton.jit
def fp8_block_matvec_u32_kernel(
    x_i64_ptr, w_i32_ptr, s_ptr, bias_ptr, y_ptr, N, K, SK,
    BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
    BN: tl.constexpr, T: tl.constexpr, V: tl.constexpr,
    USE_SM100: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr, SINGLE_TILE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    swiglu_limit=0.0,
    FUSE_SWIGLU: tl.constexpr = False,
    HAS_LIMIT: tl.constexpr = False,
    M_ROWS: tl.constexpr = 1,
):
    """Packed int32(FP8) + int64(BF16) matvec for M_ROWS in 1..4 with W-only 2-stage pipelining.

    Viewing four FP8 weights as int32 and four bfloat16 activations as int64 aligns both
    operands to the same (T, V // 4) layout with zero shared-memory layout conversion.
    Multi-tile loops prefetch the next weight tile before loading L1/L2 activations and
    computing the current PTX dot product so cold DRAM loads overlap with arithmetic.
    For M_ROWS in 2..4 (where BN == 1), each loaded weight tile is reused across all
    M_ROWS activation rows before advancing K. When FUSE_SWIGLU is True, weights have
    shape [2 * N, K] in contiguous [gate; up] layout and the epilogue computes
    silu(clamp(gate)) * clamp(up) before storing N rows.
    """
    BK: tl.constexpr = T * V
    V_U32: tl.constexpr = V // 4
    V_PER_SCALE: tl.constexpr = BLOCK_K_SCALE // V
    ROW_COUNT: tl.constexpr = (2 * BN) if FUSE_SWIGLU else BN

    pid_n = tl.program_id(0).to(tl.int64)
    n0 = pid_n * BN
    n64 = tl.cast(N, tl.int64)
    # Express V-aligned int32 row strides as literal multiples of V_U32 so Triton emits
    # coalesced vector loads on non-power-of-two K strides such as 384, 576, and 1536.
    ku64 = (tl.cast(K // 4, tl.int64) // V_U32) * V_U32
    sk64 = tl.cast(SK, tl.int64)
    s_row = s_ptr + (n0 // BLOCK_N_SCALE) * sk64
    su_row = s_ptr + ((n0 + n64) // BLOCK_N_SCALE) * sk64
    w0_base = w_i32_ptr + n0 * ku64
    if FUSE_SWIGLU and BN == 1:
        w1_base = w_i32_ptr + (n0 + n64) * ku64
        v1 = n0 < N
    else:
        w1_base = w0_base + ku64
        v1 = (n0 + 1) < N
    if FUSE_SWIGLU:
        w2_base = w_i32_ptr + (n0 + n64) * ku64
        w3_base = w2_base + ku64
        v2 = n0 < N
        v3 = (n0 + 1) < N
    else:
        w2_base = w0_base + 2 * ku64
        w3_base = w0_base + 3 * ku64
        v2 = (n0 + 2) < N
        v3 = (n0 + 3) < N

    t_offs = tl.arange(0, T)
    s0_offs = t_offs // V_PER_SCALE
    wu_offs = t_offs[:, None] * V_U32 + tl.arange(0, V_U32)[None, :]
    k_chunks = K // V

    a0 = tl.zeros((T,), dtype=tl.float32)
    a1 = tl.zeros((T,), dtype=tl.float32)
    a2 = tl.zeros((T,), dtype=tl.float32)
    a3 = tl.zeros((T,), dtype=tl.float32)
    b0 = tl.zeros((T,), dtype=tl.float32)
    b1 = tl.zeros((T,), dtype=tl.float32)
    b2 = tl.zeros((T,), dtype=tl.float32)
    b3 = tl.zeros((T,), dtype=tl.float32)

    if SINGLE_TILE:
        tm = (t_offs < k_chunks)[:, None]
        w0 = _load_u32_w(w0_base, n0 < N, wu_offs, tm, EVEN_K, EVEN_N)
        w1 = _load_u32_w(w1_base, v1, wu_offs, tm, EVEN_K, EVEN_N) if ROW_COUNT >= 2 else w0
        w2 = _load_u32_w(w2_base, v2, wu_offs, tm, EVEN_K, EVEN_N) if ROW_COUNT >= 4 else w0
        w3 = _load_u32_w(w3_base, v3, wu_offs, tm, EVEN_K, EVEN_N) if ROW_COUNT >= 4 else w0
        a0, a1, a2, a3, b0, b1, b2, b3 = _u32_accum_tile(
            a0, a1, a2, a3, b0, b1, b2, b3, w0, w1, w2, w3,
            x_i64_ptr, ku64, wu_offs, tm, s_row, su_row, s0_offs, SK,
            M_ROWS, ROW_COUNT, BN, FUSE_SWIGLU, USE_SM100, EVEN_K,
        )
    else:
        # Caller guarantees K > BK whenever SINGLE_TILE is False, so k_full_end >= BK.
        k_full_end = (K // BK) * BK
        dummy = t_offs[:, None] >= 0
        w0_cur = _load_u32_w(w0_base, n0 < N, wu_offs, dummy, True, EVEN_N)
        w1_cur = _load_u32_w(w1_base, v1, wu_offs, dummy, True, EVEN_N) if ROW_COUNT >= 2 else w0_cur
        w2_cur = _load_u32_w(w2_base, v2, wu_offs, dummy, True, EVEN_N) if ROW_COUNT >= 4 else w0_cur
        w3_cur = _load_u32_w(w3_base, v3, wu_offs, dummy, True, EVEN_N) if ROW_COUNT >= 4 else w0_cur

        for k_next in tl.range(BK, K if EVEN_K else k_full_end, BK, loop_unroll_factor=2):
            k_cur = k_next - BK
            w_nxt_offs = (k_next // 4) + wu_offs
            w_cur_offs = (k_cur // 4) + wu_offs
            s_cur_offs = (k_cur // BLOCK_K_SCALE) + s0_offs
            w0_nxt = _load_u32_w(w0_base, n0 < N, w_nxt_offs, dummy, True, EVEN_N)
            w1_nxt = _load_u32_w(w1_base, v1, w_nxt_offs, dummy, True, EVEN_N) if ROW_COUNT >= 2 else w0_nxt
            w2_nxt = _load_u32_w(w2_base, v2, w_nxt_offs, dummy, True, EVEN_N) if ROW_COUNT >= 4 else w0_nxt
            w3_nxt = _load_u32_w(w3_base, v3, w_nxt_offs, dummy, True, EVEN_N) if ROW_COUNT >= 4 else w0_nxt
            a0, a1, a2, a3, b0, b1, b2, b3 = _u32_accum_tile(
                a0, a1, a2, a3, b0, b1, b2, b3, w0_cur, w1_cur, w2_cur, w3_cur,
                x_i64_ptr, ku64, w_cur_offs, dummy, s_row, su_row, s_cur_offs, SK,
                M_ROWS, ROW_COUNT, BN, FUSE_SWIGLU, USE_SM100, True,
            )
            w0_cur, w1_cur, w2_cur, w3_cur = w0_nxt, w1_nxt, w2_nxt, w3_nxt

        k_last = (K if EVEN_K else k_full_end) - BK
        w_last_offs = (k_last // 4) + wu_offs
        s_last_offs = (k_last // BLOCK_K_SCALE) + s0_offs
        if not EVEN_K:
            w_t_offs = (k_full_end // 4) + wu_offs
            tm = ((k_full_end // V) + t_offs < k_chunks)[:, None]
            w0_t = _load_u32_w(w0_base, n0 < N, w_t_offs, tm, False, EVEN_N)
            w1_t = _load_u32_w(w1_base, v1, w_t_offs, tm, False, EVEN_N) if ROW_COUNT >= 2 else w0_t
            w2_t = _load_u32_w(w2_base, v2, w_t_offs, tm, False, EVEN_N) if ROW_COUNT >= 4 else w0_t
            w3_t = _load_u32_w(w3_base, v3, w_t_offs, tm, False, EVEN_N) if ROW_COUNT >= 4 else w0_t
        a0, a1, a2, a3, b0, b1, b2, b3 = _u32_accum_tile(
            a0, a1, a2, a3, b0, b1, b2, b3, w0_cur, w1_cur, w2_cur, w3_cur,
            x_i64_ptr, ku64, w_last_offs, dummy, s_row, su_row, s_last_offs, SK,
            M_ROWS, ROW_COUNT, BN, FUSE_SWIGLU, USE_SM100, True,
        )
        if not EVEN_K:
            s_t_offs = (k_full_end // BLOCK_K_SCALE) + s0_offs
            a0, a1, a2, a3, b0, b1, b2, b3 = _u32_accum_tile(
                a0, a1, a2, a3, b0, b1, b2, b3, w0_t, w1_t, w2_t, w3_t,
                x_i64_ptr, ku64, w_t_offs, tm, s_row, su_row, s_t_offs, SK,
                M_ROWS, ROW_COUNT, BN, FUSE_SWIGLU, USE_SM100, False,
            )

    if M_ROWS == 1:
        if FUSE_SWIGLU:
            if BN == 1:
                gate, up = tl.split(tl.sum(tl.join(a0, a1), axis=0))
                if EVEN_N or (n0 < N):
                    if HAS_BIAS:
                        gate += tl.load(bias_ptr + n0).to(tl.float32)
                        up += tl.load(bias_ptr + n0 + n64).to(tl.float32)
                    out = _swiglu_epilogue(gate, up, swiglu_limit, HAS_LIMIT)
                    tl.store(y_ptr + n0, out.to(y_ptr.dtype.element_ty))
            else:
                gu = tl.sum(tl.reshape(tl.join(tl.join(a0, a1), tl.join(a2, a3)), (T, 4)), axis=0)
                gate, up = tl.split(tl.reshape(gu, (2, 2)))
                n_offs = n0 + tl.arange(0, 2)
                if HAS_BIAS:
                    gate += _load_vec_f32(bias_ptr, n_offs, N, EVEN_N, "")
                    up += _load_vec_f32(bias_ptr + n64, n_offs, N, EVEN_N, "")
                out = _swiglu_epilogue(gate, up, swiglu_limit, HAS_LIMIT)
                if EVEN_N:
                    tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty))
                else:
                    tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_offs < N)
        elif BN == 1:
            out = tl.sum(a0, axis=0)
            if EVEN_N or (n0 < N):
                if HAS_BIAS:
                    out += tl.load(bias_ptr + n0).to(tl.float32)
                tl.store(y_ptr + n0, out.to(y_ptr.dtype.element_ty))
        elif BN == 2:
            out = tl.sum(tl.join(a0, a1), axis=0)
            n_offs = n0 + tl.arange(0, 2)
            if HAS_BIAS:
                out += _load_vec_f32(bias_ptr, n_offs, N, EVEN_N, "")
            if EVEN_N:
                tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty))
            else:
                tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_offs < N)
        else:
            out = tl.sum(tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (T, 4)), axis=0)
            n_offs = n0 + tl.arange(0, 4)
            if HAS_BIAS:
                out += _load_vec_f32(bias_ptr, n_offs, N, EVEN_N, "")
            if EVEN_N:
                tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty))
            else:
                tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_offs < N)
    elif not FUSE_SWIGLU:
        out = tl.sum(tl.join(a0, a1), axis=0) if M_ROWS == 2 else _reduce_4(a0, a1, a2, a3, T)
        if EVEN_N or (n0 < N):
            if HAS_BIAS:
                out += tl.load(bias_ptr + n0).to(tl.float32)
            _store_mrow_col(y_ptr, n0, n64, out, M_ROWS)
    else:
        if M_ROWS == 2:
            ab = tl.reshape(_reduce_4(a0, b0, a1, b1, T), (2, 2))
        else:
            v0 = tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (T, 4))
            v1 = tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (T, 4))
            ab = tl.reshape(tl.sum(tl.reshape(tl.join(v0, v1), (T, 8)), axis=0), (4, 2))
        gate, up = tl.split(ab)
        if EVEN_N or (n0 < N):
            if HAS_BIAS:
                gate += tl.load(bias_ptr + n0).to(tl.float32)
                up += tl.load(bias_ptr + n0 + n64).to(tl.float32)
            out = _swiglu_epilogue(gate, up, swiglu_limit, HAS_LIMIT)
            _store_mrow_col(y_ptr, n0, n64, out, M_ROWS)


@triton.jit
def fp8_block_matvec_vec16_kernel(
    x_ptr, w_ptr, s_ptr, bias_ptr, y_ptr, N, K, SK,
    BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
    BN: tl.constexpr, T: tl.constexpr, V: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr, SINGLE_TILE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    swiglu_limit=0.0,
    FUSE_SWIGLU: tl.constexpr = False,
    HAS_LIMIT: tl.constexpr = False,
):
    """Vectorized M=1 FP8 matvec with thread-local V-element dot and post-scaling.

    Each thread loads a contiguous V-byte FP8 slice (V=16 for 128-bit loads or V=8 for
    64-bit loads with higher warp occupancy) inside one BLOCK_K_SCALE block, reduces the
    V products in registers, and scales once per chunk. Holding one scalar accumulator
    per row cuts register usage and supports single-tile execution without a K-loop on
    short projections. When FUSE_SWIGLU is True (BN=1), rows n0 and n0 + N are computed
    together and combined with silu(clamp(gate)) * clamp(up) before storing.
    """
    BK: tl.constexpr = T * V
    V_PER_SCALE: tl.constexpr = BLOCK_K_SCALE // V
    ROW_COUNT: tl.constexpr = 2 if FUSE_SWIGLU else BN

    pid_n = tl.program_id(0).to(tl.int64)
    n0 = pid_n * BN
    n64 = tl.cast(N, tl.int64)
    # Express V-aligned row strides as literal multiples of V so Triton emits
    # coalesced vector loads even on non-power-of-two K strides such as 576.
    k64 = (tl.cast(K, tl.int64) // V) * V
    sk64 = tl.cast(SK, tl.int64)
    s_row = s_ptr + (n0 // BLOCK_N_SCALE) * sk64
    su_row = s_ptr + ((n0 + n64) // BLOCK_N_SCALE) * sk64
    w0_base = w_ptr + n0 * k64
    if FUSE_SWIGLU:
        w1_base = w_ptr + (n0 + n64) * k64
        v1 = n0 < N
    else:
        w1_base = w0_base + k64
        v1 = (n0 + 1) < N

    t_offs = tl.arange(0, T)
    s0_offs = t_offs // V_PER_SCALE
    kv_offs = t_offs[:, None] * V + tl.arange(0, V)[None, :]
    k_chunks = K // V

    a0 = tl.zeros((T,), dtype=tl.float32)
    a1 = tl.zeros((T,), dtype=tl.float32)

    if SINGLE_TILE:
        tm = (t_offs < k_chunks)[:, None]
        s_vec = _load_vec_f32(s_row, s0_offs, SK, EVEN_K, "evict_last")
        su_vec = _load_vec_f32(su_row, s0_offs, SK, EVEN_K, "evict_last") if FUSE_SWIGLU else s_vec
        if EVEN_K:
            x_vec = tl.load(x_ptr + kv_offs, eviction_policy="evict_last").to(tl.float32)
        else:
            x_vec = tl.load(
                x_ptr + kv_offs, mask=tm, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
        w0 = _load_vec16_w(w0_base, n0 < N, kv_offs, tm, EVEN_K, EVEN_N)
        a0 = s_vec * tl.sum(w0 * x_vec, axis=1)
        if ROW_COUNT == 2:
            w1 = _load_vec16_w(w1_base, v1, kv_offs, tm, EVEN_K, EVEN_N)
            a1 = su_vec * tl.sum(w1 * x_vec, axis=1)
    else:
        k_full_end = (K // BK) * BK
        dummy_mask = t_offs[:, None] >= 0
        for k_start in range(0, K if EVEN_K else k_full_end, BK):
            k_offs = k_start + kv_offs
            s_offs = (k_start // BLOCK_K_SCALE) + s0_offs
            s_vec = tl.load(s_row + s_offs, eviction_policy="evict_last").to(tl.float32)
            su_vec = (
                tl.load(su_row + s_offs, eviction_policy="evict_last").to(tl.float32)
                if FUSE_SWIGLU
                else s_vec
            )
            x_vec = tl.load(x_ptr + k_offs, eviction_policy="evict_last").to(tl.float32)
            w0 = _load_vec16_w(w0_base, n0 < N, k_offs, dummy_mask, True, EVEN_N)
            a0 += s_vec * tl.sum(w0 * x_vec, axis=1)
            if ROW_COUNT == 2:
                w1 = _load_vec16_w(w1_base, v1, k_offs, dummy_mask, True, EVEN_N)
                a1 += su_vec * tl.sum(w1 * x_vec, axis=1)
        if not EVEN_K:
            k_offs = k_full_end + kv_offs
            s_offs = (k_full_end // BLOCK_K_SCALE) + s0_offs
            tm = ((k_full_end // V) + t_offs < k_chunks)[:, None]
            s_vec = _load_vec_f32(s_row, s_offs, SK, False, "evict_last")
            su_vec = _load_vec_f32(su_row, s_offs, SK, False, "evict_last") if FUSE_SWIGLU else s_vec
            x_vec = tl.load(
                x_ptr + k_offs, mask=tm, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            w0 = _load_vec16_w(w0_base, n0 < N, k_offs, tm, False, EVEN_N)
            a0 += s_vec * tl.sum(w0 * x_vec, axis=1)
            if ROW_COUNT == 2:
                w1 = _load_vec16_w(w1_base, v1, k_offs, tm, False, EVEN_N)
                a1 += su_vec * tl.sum(w1 * x_vec, axis=1)

    if FUSE_SWIGLU:
        gate, up = tl.split(tl.sum(tl.join(a0, a1), axis=0))
        if EVEN_N or (n0 < N):
            if HAS_BIAS:
                gate += tl.load(bias_ptr + n0).to(tl.float32)
                up += tl.load(bias_ptr + n0 + n64).to(tl.float32)
            out = _swiglu_epilogue(gate, up, swiglu_limit, HAS_LIMIT)
            tl.store(y_ptr + n0, out.to(y_ptr.dtype.element_ty))
    elif BN == 1:
        out = tl.sum(a0, axis=0)
        if EVEN_N or (n0 < N):
            if HAS_BIAS:
                out += tl.load(bias_ptr + n0).to(tl.float32)
            tl.store(y_ptr + n0, out.to(y_ptr.dtype.element_ty))
    else:
        out = tl.sum(tl.join(a0, a1), axis=0)
        n_offs = n0 + tl.arange(0, 2)
        if HAS_BIAS:
            out += _load_vec_f32(bias_ptr, n_offs, N, EVEN_N, "")
        if EVEN_N:
            tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty))
        else:
            tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_offs < N)


@triton.jit
def _scale_k_vec(vec, s_vec, BLOCK_K_SCALE: tl.constexpr, BK: tl.constexpr):
    """Scales a 1D (BK,) float32 vector by its per-block K scales in registers."""
    S_PER_BK: tl.constexpr = BK // BLOCK_K_SCALE
    return tl.reshape(tl.reshape(vec, (S_PER_BK, BLOCK_K_SCALE)) * s_vec[:, None], (BK,))


@triton.jit
def _reduce_4(a0, a1, a2, a3, BK: tl.constexpr):
    """Reduces four 1D (BK,) vectors into a 4-element vector in one barrier."""
    return tl.sum(tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (BK, 4)), axis=0)


@triton.jit
def _finish_mrow(
    a0, a1, a2, a3, w_base, row_valid, n_idx,
    x_ptr, s_row, bias_ptr, y_ptr, K, SK, k64, n64, k_main_end,
    M_ROWS: tl.constexpr, BLOCK_K_SCALE: tl.constexpr, BK: tl.constexpr,
    BK_TAIL: tl.constexpr, EVEN_TAIL: tl.constexpr, EVEN_N: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Reduces M_ROWS (2..4) accumulators for one output row, adds tail and bias, and stores."""
    out = tl.sum(tl.join(a0, a1), axis=0) if M_ROWS == 2 else _reduce_4(a0, a1, a2, a3, BK)
    if BK_TAIL > 0:
        S_PER_TAIL: tl.constexpr = BK_TAIL // BLOCK_K_SCALE
        kt_offs = k_main_end + tl.arange(0, BK_TAIL)
        st_offs = (k_main_end // BLOCK_K_SCALE) + tl.arange(0, S_PER_TAIL)
        st = _load_vec_f32(s_row, st_offs, SK, EVEN_TAIL, "evict_last")
        wt_s = _scale_k_vec(
            _load_w_1d(w_base, row_valid, kt_offs, K, EVEN_TAIL, EVEN_N), st, BLOCK_K_SCALE, BK_TAIL
        )
        t0 = wt_s * _load_vec_f32(x_ptr, kt_offs, K, EVEN_TAIL, "evict_last")
        t1 = wt_s * _load_vec_f32(x_ptr + k64, kt_offs, K, EVEN_TAIL, "evict_last")
        if M_ROWS == 2:
            out += tl.sum(tl.join(t0, t1), axis=0)
        else:
            t2 = wt_s * _load_vec_f32(x_ptr + 2 * k64, kt_offs, K, EVEN_TAIL, "evict_last")
            if M_ROWS == 4:
                t3 = wt_s * _load_vec_f32(x_ptr + 3 * k64, kt_offs, K, EVEN_TAIL, "evict_last")
            else:
                t3 = tl.zeros((BK_TAIL,), dtype=tl.float32)
            out += _reduce_4(t0, t1, t2, t3, BK_TAIL)
    if EVEN_N or row_valid:
        if HAS_BIAS:
            out += tl.load(bias_ptr + n_idx).to(tl.float32)
        if M_ROWS == 2:
            tl.store(y_ptr + tl.arange(0, 2) * n64 + n_idx, out.to(y_ptr.dtype.element_ty))
        else:
            m_offs = tl.arange(0, 4)
            if M_ROWS == 4:
                tl.store(y_ptr + m_offs * n64 + n_idx, out.to(y_ptr.dtype.element_ty))
            else:
                tl.store(y_ptr + m_offs * n64 + n_idx, out.to(y_ptr.dtype.element_ty), mask=m_offs < M_ROWS)


@triton.jit
def fp8_block_matvec_1d_kernel(
    x_ptr, w_ptr, s_ptr, bias_ptr, y_ptr, N, K, SK,
    M_ROWS: tl.constexpr, BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, BK_TAIL: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_TAIL: tl.constexpr, EVEN_N: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Barrier-free 1D K-vectorized FP8 matvec for uniform-N block scales and M <= 4.

    Pre-scaling x (for M=1) or w (for M=2..4) inside the K-loop eliminates inner-loop
    cross-warp reductions and shared-memory barriers, reducing once at the epilogue.
    """
    pid_n = tl.program_id(0).to(tl.int64)
    n0 = pid_n * BN
    k64, n64, sk64 = tl.cast(K, tl.int64), tl.cast(N, tl.int64), tl.cast(SK, tl.int64)
    s_row = s_ptr + (n0 // BLOCK_N_SCALE) * sk64
    w_base0, w_base1 = w_ptr + n0 * k64, w_ptr + (n0 + 1) * k64

    S_PER_BK: tl.constexpr = BK // BLOCK_K_SCALE
    k_arange = tl.arange(0, BK)
    s_arange = tl.arange(0, S_PER_BK)
    k_main_end = (K // BK) * BK if BK_TAIL > 0 else K
    MAIN_EVEN: tl.constexpr = EVEN_K or (BK_TAIL > 0)

    a0 = tl.zeros((BK,), dtype=tl.float32)
    a1 = tl.zeros((BK,), dtype=tl.float32)
    a2 = tl.zeros((BK,), dtype=tl.float32)
    a3 = tl.zeros((BK,), dtype=tl.float32)
    b0 = tl.zeros((BK,), dtype=tl.float32)
    b1 = tl.zeros((BK,), dtype=tl.float32)
    b2 = tl.zeros((BK,), dtype=tl.float32)
    b3 = tl.zeros((BK,), dtype=tl.float32)

    for k_start in range(0, k_main_end, BK):
        k_offs = k_start + k_arange
        s_offs = (k_start // BLOCK_K_SCALE) + s_arange
        s_vec = _load_vec_f32(s_row, s_offs, SK, MAIN_EVEN, "evict_last")
        x0 = _load_vec_f32(x_ptr, k_offs, K, MAIN_EVEN, "evict_last")
        if M_ROWS == 1:
            x_scaled = _scale_k_vec(x0, s_vec, BLOCK_K_SCALE, BK)
            a0 += _load_w_1d(w_base0, n0 < N, k_offs, K, MAIN_EVEN, EVEN_N) * x_scaled
            if BN == 2:
                b0 += _load_w_1d(w_base1, n0 + 1 < N, k_offs, K, MAIN_EVEN, EVEN_N) * x_scaled
        else:
            x1 = _load_vec_f32(x_ptr + k64, k_offs, K, MAIN_EVEN, "evict_last")
            x2 = _load_vec_f32(x_ptr + 2 * k64, k_offs, K, MAIN_EVEN, "evict_last") if M_ROWS >= 3 else x0
            x3 = _load_vec_f32(x_ptr + 3 * k64, k_offs, K, MAIN_EVEN, "evict_last") if M_ROWS >= 4 else x0
            w0_s = _scale_k_vec(
                _load_w_1d(w_base0, n0 < N, k_offs, K, MAIN_EVEN, EVEN_N), s_vec, BLOCK_K_SCALE, BK
            )
            a0 += w0_s * x0
            a1 += w0_s * x1
            if M_ROWS >= 3:
                a2 += w0_s * x2
            if M_ROWS >= 4:
                a3 += w0_s * x3
            if BN == 2:
                w1_s = _scale_k_vec(
                    _load_w_1d(w_base1, n0 + 1 < N, k_offs, K, MAIN_EVEN, EVEN_N), s_vec, BLOCK_K_SCALE, BK
                )
                b0 += w1_s * x0
                b1 += w1_s * x1
                if M_ROWS >= 3:
                    b2 += w1_s * x2
                if M_ROWS >= 4:
                    b3 += w1_s * x3

    if M_ROWS == 1:
        out = tl.sum(a0, axis=0) if BN == 1 else tl.sum(tl.join(a0, b0), axis=0)
        if BK_TAIL > 0:
            S_PER_TAIL: tl.constexpr = BK_TAIL // BLOCK_K_SCALE
            kt_offs = k_main_end + tl.arange(0, BK_TAIL)
            st_offs = (k_main_end // BLOCK_K_SCALE) + tl.arange(0, S_PER_TAIL)
            st = _load_vec_f32(s_row, st_offs, SK, EVEN_TAIL, "evict_last")
            xt_s = _scale_k_vec(
                _load_vec_f32(x_ptr, kt_offs, K, EVEN_TAIL, "evict_last"), st, BLOCK_K_SCALE, BK_TAIL
            )
            wt0 = _load_w_1d(w_base0, n0 < N, kt_offs, K, EVEN_TAIL, EVEN_N) * xt_s
            if BN == 1:
                out += tl.sum(wt0, axis=0)
            else:
                wt1 = _load_w_1d(w_base1, n0 + 1 < N, kt_offs, K, EVEN_TAIL, EVEN_N) * xt_s
                out += tl.sum(tl.join(wt0, wt1), axis=0)
        if BN == 1:
            if EVEN_N or (n0 < N):
                if HAS_BIAS:
                    out += tl.load(bias_ptr + n0).to(tl.float32)
                tl.store(y_ptr + n0, out.to(y_ptr.dtype.element_ty))
        else:
            n_offs = n0 + tl.arange(0, 2)
            if HAS_BIAS:
                out += _load_vec_f32(bias_ptr, n_offs, N, EVEN_N, "")
            if EVEN_N:
                tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty))
            else:
                tl.store(y_ptr + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_offs < N)
    else:
        _finish_mrow(
            a0, a1, a2, a3, w_base0, n0 < N, n0, x_ptr, s_row, bias_ptr, y_ptr,
            K, SK, k64, n64, k_main_end, M_ROWS, BLOCK_K_SCALE, BK, BK_TAIL, EVEN_TAIL, EVEN_N, HAS_BIAS,
        )
        if BN == 2:
            _finish_mrow(
                b0, b1, b2, b3, w_base1, n0 + 1 < N, n0 + 1, x_ptr, s_row, bias_ptr, y_ptr,
                K, SK, k64, n64, k_main_end, M_ROWS, BLOCK_K_SCALE, BK, BK_TAIL, EVEN_TAIL, EVEN_N, HAS_BIAS,
            )


@triton.jit
def fp8_block_matvec_kernel(
    x_ptr, w_ptr, s_ptr, bias_ptr, y_ptr, M, N, K, SK,
    BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
    SCALE_MODE: tl.constexpr, UNIFORM_N_SCALE: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Fallback coalesced FP8 matvec for small K (SCALE_MODE=1) or odd block_k (SCALE_MODE=2)."""
    pid = tl.program_id(0).to(tl.int64)
    pid_n = pid // M
    pid_m = pid % M
    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N

    k64, n64, sk64 = tl.cast(K, tl.int64), tl.cast(N, tl.int64), tl.cast(SK, tl.int64)
    x_base = x_ptr + pid_m * k64
    w_base = w_ptr + n_offs[:, None] * k64
    if UNIFORM_N_SCALE:
        s_base = s_ptr + ((pid_n * BN) // BLOCK_N_SCALE) * sk64
    else:
        s_base = s_ptr + (n_offs // BLOCK_N_SCALE)[:, None] * sk64

    out = tl.zeros((BN,), dtype=tl.float32)
    if SCALE_MODE == 1:
        for k_start in range(0, K, BK):
            x_vec, w = _load_matvec_xw(x_base, w_base, n_mask, k_start, K, BK, EVEN_K, EVEN_N)
            k_blk = tl.cast(k_start, tl.int64) // BLOCK_K_SCALE
            if UNIFORM_N_SCALE:
                sc = tl.load(s_base + k_blk)
            else:
                sc = tl.load(s_ptr + (n_offs // BLOCK_N_SCALE) * sk64 + k_blk, mask=n_mask, other=0.0)
            out += tl.sum(w * x_vec[None, :], axis=1) * sc
    else:
        for k_start in range(0, K, BK):
            x_vec, w = _load_matvec_xw(x_base, w_base, n_mask, k_start, K, BK, False, False)
            k_offs = k_start + tl.arange(0, BK)
            k_mask = k_offs < K
            k_blk = k_offs // BLOCK_K_SCALE
            if UNIFORM_N_SCALE:
                sc = tl.load(s_base + k_blk, mask=k_mask, other=0.0)
                out += tl.sum(w * (x_vec * sc)[None, :], axis=1)
            else:
                sc = tl.load(s_base + k_blk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                out += tl.sum((w * sc) * x_vec[None, :], axis=1)

    if HAS_BIAS:
        out += tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + pid_m * n64 + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def fp8_block_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    K,
    SK,
    BLOCK_N_SCALE: tl.constexpr,
    BLOCK_K_SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    UNIFORM_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Fused tiled block-scaled FP8 GEMM for decode and prefill."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offs = pid_m.to(tl.int64) * BM + tl.arange(0, BM)
    n_offs = pid_n.to(tl.int64) * BN + tl.arange(0, BN)
    m_mask = m_offs < M
    n_mask = n_offs < N

    k64 = tl.cast(K, tl.int64)
    n64 = tl.cast(N, tl.int64)
    sk64 = tl.cast(SK, tl.int64)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    if UNIFORM_SCALE:
        n_blk = (pid_n.to(tl.int64) * BN) // BLOCK_N_SCALE
        for k0 in range(0, K, BK):
            k_offs = tl.arange(0, BK).to(tl.int64) + k0
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * k64 + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_fp8 = tl.load(
                w_ptr + n_offs[None, :] * k64 + k_offs[:, None],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            # Every finite float8_e4m3fn value is bit-exact in bfloat16, float16, and float32.
            w_cast = w_fp8.to(x_tile.dtype)
            k_blk = tl.cast(k0, tl.int64) // BLOCK_K_SCALE
            sc = tl.load(s_ptr + n_blk * sk64 + k_blk)
            if IS_FP32:
                tile = tl.dot(x_tile, w_cast, input_precision="ieee")
            else:
                tile = tl.dot(x_tile, w_cast)
            acc += tile * sc
    else:
        n_blk_offs = n_offs // BLOCK_N_SCALE
        for k0 in range(0, K, BK):
            k_offs = tl.arange(0, BK).to(tl.int64) + k0
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * k64 + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_fp8 = tl.load(
                w_ptr + n_offs[None, :] * k64 + k_offs[:, None],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            sc = tl.load(
                s_ptr + n_blk_offs[None, :] * sk64 + (k_offs // BLOCK_K_SCALE)[:, None],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            w_scaled = (w_fp8.to(tl.float32) * sc).to(x_tile.dtype)
            if IS_FP32:
                acc = tl.dot(x_tile, w_scaled, acc, input_precision="ieee")
            else:
                acc = tl.dot(x_tile, w_scaled, acc)

    if HAS_BIAS:
        b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        acc += b[None, :]

    tl.store(
        y_ptr + m_offs[:, None] * n64 + n_offs[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )

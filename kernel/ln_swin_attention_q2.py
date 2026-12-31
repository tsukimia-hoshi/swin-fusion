"""TileLang implementation for Swin attention quadrant Q2."""

import torch
import tilelang
import tilelang.language as T

try:
    from ._common import (
        L2ChunkMixin,
        _TILELANG_PASS_CONFIGS,
        device_smem_bytes,
        dynamic_symbol,
        make_add_swin_bias_and_mask,
        supports_async_copy,
    )
except ImportError:
    from _common import (
        L2ChunkMixin,
        _TILELANG_PASS_CONFIGS,
        device_smem_bytes,
        dynamic_symbol,
        make_add_swin_bias_and_mask,
        supports_async_copy,
    )


_FLAT_OUTPUT_TILE = 64


@tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
def make_swin_ln_qkv_precompute(
    FEATURE_H,
    FEATURE_W,
    C,
    NUM_HEADS,
    WINDOW=8,
    BLOCK_K=48,
    THREADS=128,
    NUM_STAGES=1,
    HEAD_PIPELINE_STAGES=1,
    LN_EPS=1.0e-5,
    dtype="float16",
    accum_dtype="float32",
    FLAT_PROJECTION=False,
):
    """Pipeline stage A: LayerNorm + QKV projection into a scratch buffer.

    One CTA per 64-token group.  The scratch layout is
    [B*WINDOWS*NUM_ATTN_BLOCKS, 64, 3*C] with Q/K/V occupying contiguous
    C-column slices (head-major, matching the QKV projection).
    """
    assert FEATURE_H % WINDOW == 0
    assert FEATURE_W % WINDOW == 0
    assert C % NUM_HEADS == 0

    WINDOW_H = WINDOW
    WINDOW_W = WINDOW
    WINDOW_TOKENS = WINDOW_H * WINDOW_W
    assert WINDOW_TOKENS % 64 == 0
    ATTN_BLOCK = 64
    NUM_ATTN_BLOCKS = WINDOW_TOKENS // ATTN_BLOCK

    NUM_WIN_H = FEATURE_H // WINDOW_H
    NUM_WIN_W = FEATURE_W // WINDOW_W
    WINDOWS_PER_IMG = NUM_WIN_H * NUM_WIN_W

    HEAD_DIM = C // NUM_HEADS
    HEAD_DIM_PAD = ((HEAD_DIM + 15) // 16) * 16
    assert HEAD_DIM_PAD % 16 == 0
    if HEAD_DIM_PAD == HEAD_DIM:
        assert C % BLOCK_K == 0
    else:
        assert BLOCK_K % 16 == 0

    ATTN_SCALE = HEAD_DIM ** -0.5
    LAYER_NORM_EPS = float(LN_EPS)
    SHIFT_SIZE = WINDOW // 2
    LN_TILE = 64 if (not FLAT_PROJECTION or C >= 64) else (32 if C >= 32 else 16)
    FLAT_BN = _FLAT_OUTPUT_TILE
    FLAT_BK = BLOCK_K
    FLAT_NK = (C + FLAT_BK - 1) // FLAT_BK
    FLAT_NN = (3 * C + FLAT_BN - 1) // FLAT_BN
    FLAT_ALIGNED = (C % FLAT_BK == 0 and (3 * C) % FLAT_BN == 0)
    USE_ASYNC = supports_async_copy()
    BATCH = dynamic_symbol("BATCH")

    @T.prim_func
    def main(
        X: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
        Wqkv: T.Tensor((3 * C, C), dtype),
        Bqkv: T.Tensor((3 * C,), dtype),
        QKVLNGammaSum: T.Tensor((3 * C,), T.float32),
        QKVLNBetaSum: T.Tensor((3 * C,), T.float32),
        ShiftEnabled: T.Tensor((1,), "int32"),
        QKVOut: T.Tensor(
            (BATCH * WINDOWS_PER_IMG * NUM_ATTN_BLOCKS, ATTN_BLOCK, 3 * C),
            dtype,
        ),
    ):
        B_rt = X.shape[0]
        with T.Kernel(B_rt * WINDOWS_PER_IMG * NUM_ATTN_BLOCKS, threads=THREADS) as bw:
            LN_frag = T.alloc_fragment((ATTN_BLOCK, LN_TILE), accum_dtype)
            x_sum = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            x_sumsq = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            x_mean_s = T.alloc_shared((ATTN_BLOCK,), accum_dtype)
            x_rstd_s = T.alloc_shared((ATTN_BLOCK,), accum_dtype)

            X_all_s = T.alloc_shared((FLAT_NK, ATTN_BLOCK, FLAT_BK), dtype) if FLAT_PROJECTION else None
            W_dense = T.alloc_shared((FLAT_BN, FLAT_BK), dtype) if FLAT_PROJECTION else None
            Proj = T.alloc_fragment((ATTN_BLOCK, FLAT_BN), accum_dtype) if FLAT_PROJECTION else None
            Wq_s = None if FLAT_PROJECTION else T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            Wk_s = None if FLAT_PROJECTION else T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            Wv_s = None if FLAT_PROJECTION else T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            X_frag = None if FLAT_PROJECTION else T.alloc_fragment((ATTN_BLOCK, BLOCK_K), dtype)
            Q_frag = None if FLAT_PROJECTION else T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            K_frag = None if FLAT_PROJECTION else T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            V_frag = None if FLAT_PROJECTION else T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            Q_bias = None if FLAT_PROJECTION else T.alloc_fragment((HEAD_DIM_PAD,), dtype)
            K_bias = None if FLAT_PROJECTION else T.alloc_fragment((HEAD_DIM_PAD,), dtype)
            V_bias = None if FLAT_PROJECTION else T.alloc_fragment((HEAD_DIM_PAD,), dtype)

            shift_enabled = ShiftEnabled[0]
            shift_offset = shift_enabled * SHIFT_SIZE
            b = bw // (WINDOWS_PER_IMG * NUM_ATTN_BLOCKS)
            rem = bw - b * WINDOWS_PER_IMG * NUM_ATTN_BLOCKS
            win_flat = rem // NUM_ATTN_BLOCKS
            qb = rem - win_flat * NUM_ATTN_BLOCKS
            win_h = win_flat // NUM_WIN_W
            win_w = win_flat - win_h * NUM_WIN_W

            if FLAT_PROJECTION:
                for ko in T.serial(FLAT_NK):
                    for i, k in T.Parallel(ATTN_BLOCK, FLAT_BK):
                        c_idx = ko * FLAT_BK + k
                        token_idx = qb * ATTN_BLOCK + i
                        gh = (win_h * WINDOW_H + token_idx // WINDOW_W + shift_offset) % FEATURE_H
                        gw = (win_w * WINDOW_W + token_idx % WINDOW_W + shift_offset) % FEATURE_W
                        X_all_s[ko, i, k] = X[b, gh, gw, c_idx] if c_idx < C else T.cast(0, dtype)
                T.sync_threads()

            T.clear(x_sum)
            T.clear(x_sumsq)
            for ko in T.serial(T.ceildiv(C, LN_TILE)):
                for i, j in T.Parallel(ATTN_BLOCK, LN_TILE):
                    c_idx = ko * LN_TILE + j
                    if c_idx < C:
                        if FLAT_PROJECTION:
                            LN_frag[i, j] = T.cast(X_all_s[c_idx // FLAT_BK, i, c_idx % FLAT_BK], accum_dtype)
                        else:
                            token_idx = qb * ATTN_BLOCK + i
                            gh = (win_h * WINDOW_H + token_idx // WINDOW_W + shift_offset) % FEATURE_H
                            gw = (win_w * WINDOW_W + token_idx % WINDOW_W + shift_offset) % FEATURE_W
                            LN_frag[i, j] = T.cast(X[b, gh, gw, c_idx], accum_dtype)
                    else:
                        LN_frag[i, j] = T.cast(0, accum_dtype)
                T.reduce_sum(LN_frag, x_sum, dim=1, clear=False)
                for i, j in T.Parallel(ATTN_BLOCK, LN_TILE):
                    LN_frag[i, j] = LN_frag[i, j] * LN_frag[i, j]
                T.reduce_sum(LN_frag, x_sumsq, dim=1, clear=False)

            T.copy(x_sum, x_mean_s)
            T.copy(x_sumsq, x_rstd_s)
            for i in T.Parallel(ATTN_BLOCK):
                xm = x_mean_s[i] / T.cast(C, accum_dtype)
                x_var = x_rstd_s[i] / T.cast(C, accum_dtype) - xm * xm
                x_mean_s[i] = xm
                x_rstd_s[i] = T.rsqrt(x_var + T.cast(LAYER_NORM_EPS, accum_dtype))

            if FLAT_PROJECTION:
                for no in T.serial(FLAT_NN):
                    T.clear(Proj)
                    for ko in T.Pipelined(FLAT_NK, num_stages=2 if (FLAT_ALIGNED and USE_ASYNC) else 1):
                        if FLAT_ALIGNED:
                            T.copy(Wqkv[no * FLAT_BN:(no + 1) * FLAT_BN, ko * FLAT_BK:(ko + 1) * FLAT_BK], W_dense)
                        else:
                            for n, k in T.Parallel(FLAT_BN, FLAT_BK):
                                out_c = no * FLAT_BN + n
                                in_c = ko * FLAT_BK + k
                                W_dense[n, k] = Wqkv[out_c, in_c] if (out_c < 3 * C and in_c < C) else T.cast(0, dtype)
                        T.gemm(X_all_s[ko, :, :], W_dense, Proj, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i, n in T.Parallel(ATTN_BLOCK, FLAT_BN):
                        out_c = no * FLAT_BN + n
                        if out_c < 3 * C:
                            v = (Proj[i, n] - x_mean_s[i] * QKVLNGammaSum[out_c]) * x_rstd_s[i] + QKVLNBetaSum[out_c] + T.cast(Bqkv[out_c], accum_dtype)
                            QKVOut[bw, i, out_c] = T.cast(T.if_then_else(out_c < C, v * T.cast(ATTN_SCALE, accum_dtype), v), dtype)
            else:
                for bh in T.Pipelined(NUM_HEADS, num_stages=HEAD_PIPELINE_STAGES):
                    for d in T.Parallel(HEAD_DIM_PAD):
                        head_c = bh * HEAD_DIM + d
                        if d < HEAD_DIM:
                            Q_bias[d] = Bqkv[0 * C + head_c]
                            K_bias[d] = Bqkv[1 * C + head_c]
                            V_bias[d] = Bqkv[2 * C + head_c]
                        else:
                            Q_bias[d] = T.cast(0, dtype)
                            K_bias[d] = T.cast(0, dtype)
                            V_bias[d] = T.cast(0, dtype)

                    T.clear(Q_frag)
                    T.clear(K_frag)
                    T.clear(V_frag)
                    for ko in T.Pipelined(T.ceildiv(C, BLOCK_K), num_stages=NUM_STAGES):
                        for i, k in T.Parallel(ATTN_BLOCK, BLOCK_K):
                            c_idx = ko * BLOCK_K + k
                            token_idx = qb * ATTN_BLOCK + i
                            gh = (win_h * WINDOW_H + token_idx // WINDOW_W + shift_offset) % FEATURE_H
                            gw = (win_w * WINDOW_W + token_idx % WINDOW_W + shift_offset) % FEATURE_W
                            X_frag[i, k] = X[b, gh, gw, c_idx] if c_idx < C else T.cast(0, dtype)

                        if HEAD_DIM == HEAD_DIM_PAD and C % BLOCK_K == 0:
                            T.copy(Wqkv[bh * HEAD_DIM:(bh + 1) * HEAD_DIM, ko * BLOCK_K:(ko + 1) * BLOCK_K], Wq_s)
                            T.copy(Wqkv[C + bh * HEAD_DIM:C + (bh + 1) * HEAD_DIM, ko * BLOCK_K:(ko + 1) * BLOCK_K], Wk_s)
                            T.copy(Wqkv[2 * C + bh * HEAD_DIM:2 * C + (bh + 1) * HEAD_DIM, ko * BLOCK_K:(ko + 1) * BLOCK_K], Wv_s)
                        else:
                            for d, k in T.Parallel(HEAD_DIM_PAD, BLOCK_K):
                                c_idx = ko * BLOCK_K + k
                                head_c = bh * HEAD_DIM + d
                                if d < HEAD_DIM and c_idx < C:
                                    Wq_s[d, k] = Wqkv[head_c, c_idx]
                                    Wk_s[d, k] = Wqkv[C + head_c, c_idx]
                                    Wv_s[d, k] = Wqkv[2 * C + head_c, c_idx]
                                else:
                                    Wq_s[d, k] = T.cast(0, dtype)
                                    Wk_s[d, k] = T.cast(0, dtype)
                                    Wv_s[d, k] = T.cast(0, dtype)

                        T.gemm(X_frag, Wq_s, Q_frag, transpose_B=True)
                        T.gemm(X_frag, Wk_s, K_frag, transpose_B=True)
                        T.gemm(X_frag, Wv_s, V_frag, transpose_B=True)

                    for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                        if d < HEAD_DIM:
                            head_c = bh * HEAD_DIM + d
                            q_proj = (T.cast(Q_frag[i, d], accum_dtype) - x_mean_s[i] * QKVLNGammaSum[0 * C + head_c]) * x_rstd_s[i] + QKVLNBetaSum[0 * C + head_c] + T.cast(Q_bias[d], accum_dtype)
                            k_proj = (T.cast(K_frag[i, d], accum_dtype) - x_mean_s[i] * QKVLNGammaSum[1 * C + head_c]) * x_rstd_s[i] + QKVLNBetaSum[1 * C + head_c] + T.cast(K_bias[d], accum_dtype)
                            v_proj = (T.cast(V_frag[i, d], accum_dtype) - x_mean_s[i] * QKVLNGammaSum[2 * C + head_c]) * x_rstd_s[i] + QKVLNBetaSum[2 * C + head_c] + T.cast(V_bias[d], accum_dtype)
                            QKVOut[bw, i, 0 * C + head_c] = T.cast(q_proj * T.cast(ATTN_SCALE, accum_dtype), dtype)
                            QKVOut[bw, i, 1 * C + head_c] = T.cast(k_proj, dtype)
                            QKVOut[bw, i, 2 * C + head_c] = T.cast(v_proj, dtype)

    return main


@tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
def make_swin_attention_outproj_precomputed(
    FEATURE_H,
    FEATURE_W,
    C,
    NUM_HEADS,
    WINDOW=8,
    BLOCK_N=48,
    BLOCK_H=48,
    THREADS=128,
    OUT_PROJ_PIPELINE_STAGES=2,
    dtype="float16",
    accum_dtype="float32",
    mask_value=-100.0,
):
    """Pipeline stage B: window attention + batched out-projection."""
    assert FEATURE_H % WINDOW == 0
    assert FEATURE_W % WINDOW == 0
    assert C % NUM_HEADS == 0

    WINDOW_H = WINDOW
    WINDOW_W = WINDOW
    WINDOW_TOKENS = WINDOW_H * WINDOW_W
    assert WINDOW_TOKENS % 64 == 0
    ATTN_BLOCK = 64
    NUM_ATTN_BLOCKS = WINDOW_TOKENS // 64
    NUM_WIN_H = FEATURE_H // WINDOW_H
    NUM_WIN_W = FEATURE_W // WINDOW_W
    WINDOWS_PER_IMG = NUM_WIN_H * NUM_WIN_W

    HEAD_DIM = C // NUM_HEADS
    HEAD_DIM_PAD = ((HEAD_DIM + 15) // 16) * 16
    assert HEAD_DIM_PAD % 16 == 0
    if HEAD_DIM_PAD == HEAD_DIM:
        assert C % BLOCK_N == 0
        assert C % BLOCK_H == 0
    else:
        assert BLOCK_N % 16 == 0 and BLOCK_H % 16 == 0

    LOG2E = 1.4426950408889634
    MASK_VALUE = float(mask_value)
    SHIFT_SIZE = WINDOW // 2
    SHIFT_SPLIT = WINDOW - SHIFT_SIZE
    C_PAD = ((C + BLOCK_H - 1) // BLOCK_H) * BLOCK_H
    BATCH = dynamic_symbol("BATCH")

    add_swin_bias_and_mask = make_add_swin_bias_and_mask(
        num_win_h=NUM_WIN_H,
        num_win_w=NUM_WIN_W,
        window_w=WINDOW_W,
        attn_block=ATTN_BLOCK,
        shift_split=SHIFT_SPLIT,
        mask_value=MASK_VALUE,
        accum_dtype=accum_dtype,
    )

    @T.prim_func
    def main(
        QKVIn: T.Tensor((BATCH * WINDOWS_PER_IMG * NUM_ATTN_BLOCKS, 64, 3 * C), dtype),
        SwinRelPosBias: T.Tensor((NUM_HEADS, WINDOW_TOKENS, WINDOW_TOKENS), dtype),
        Wout: T.Tensor((C, C), dtype),
        Bout: T.Tensor((C,), dtype),
        X: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
        ShiftEnabled: T.Tensor((1,), "int32"),
        O: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
    ):
        B_rt = X.shape[0]
        with T.Kernel(B_rt * WINDOWS_PER_IMG * NUM_ATTN_BLOCKS, threads=THREADS) as bw:
            Q_s = T.alloc_shared((ATTN_BLOCK, HEAD_DIM_PAD), dtype)
            K_s = T.alloc_shared((64, HEAD_DIM_PAD), dtype)
            V_s = T.alloc_shared((64, HEAD_DIM_PAD), dtype)
            O_all_s = T.alloc_shared((ATTN_BLOCK, C_PAD), dtype)
            Wout_s = T.alloc_shared((BLOCK_N, BLOCK_H), dtype)

            S_frag = T.alloc_fragment((ATTN_BLOCK, 64), accum_dtype)
            P_frag = T.alloc_fragment((ATTN_BLOCK, 64), dtype)
            O_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            OutProj_frag = T.alloc_fragment((ATTN_BLOCK, BLOCK_N), accum_dtype)

            row_max = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_max_prev = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_scale = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_sum = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_sum_tile = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)

            shift_enabled = ShiftEnabled[0]
            shift_offset = shift_enabled * SHIFT_SIZE
            units_per_batch = WINDOWS_PER_IMG * NUM_ATTN_BLOCKS
            b = bw // units_per_batch
            rem = bw - b * units_per_batch
            win_flat = rem // NUM_ATTN_BLOCKS
            qb = rem - win_flat * NUM_ATTN_BLOCKS
            win_h = win_flat // NUM_WIN_W
            win_w = win_flat - win_h * NUM_WIN_W
            kv_base = b * units_per_batch + win_flat * NUM_ATTN_BLOCKS

            if C_PAD > C:
                for i, c in T.Parallel(ATTN_BLOCK, C_PAD - C):
                    O_all_s[i, C + c] = T.cast(0, dtype)

            for bh in T.serial(NUM_HEADS):
                for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                    Q_s[i, d] = QKVIn[kv_base + qb, i, bh * HEAD_DIM + d] if d < HEAD_DIM else T.cast(0, dtype)

                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        K_s[i, d] = QKVIn[kv_base, i, 1 * C + bh * HEAD_DIM + d]
                        V_s[i, d] = QKVIn[kv_base, i, 2 * C + bh * HEAD_DIM + d]
                    else:
                        K_s[i, d] = T.cast(0, dtype)
                        V_s[i, d] = T.cast(0, dtype)

                T.clear(S_frag)
                T.gemm(Q_s, K_s, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                add_swin_bias_and_mask(S_frag, SwinRelPosBias, bh, qb * ATTN_BLOCK, 0, shift_enabled, win_h, win_w)

                T.fill(row_max, -T.infinity(accum_dtype))
                T.reduce_max(S_frag, row_max, dim=1, clear=False)
                for i, j in T.Parallel(ATTN_BLOCK, 64):
                    S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)
                T.clear(row_sum)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=False)
                T.copy(S_frag, P_frag)
                T.clear(O_frag)
                T.gemm(P_frag, V_s, O_frag, policy=T.GemmWarpPolicy.FullRow)

                for kb in T.serial(1, NUM_ATTN_BLOCKS):
                    for i, d in T.Parallel(64, HEAD_DIM_PAD):
                        if d < HEAD_DIM:
                            K_s[i, d] = QKVIn[kv_base + kb, i, 1 * C + bh * HEAD_DIM + d]
                            V_s[i, d] = QKVIn[kv_base + kb, i, 2 * C + bh * HEAD_DIM + d]
                        else:
                            K_s[i, d] = T.cast(0, dtype)
                            V_s[i, d] = T.cast(0, dtype)

                    T.clear(S_frag)
                    T.gemm(Q_s, K_s, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    add_swin_bias_and_mask(S_frag, SwinRelPosBias, bh, qb * ATTN_BLOCK, kb * ATTN_BLOCK, shift_enabled, win_h, win_w)

                    T.copy(row_max, row_max_prev)
                    T.fill(row_max, -T.infinity(accum_dtype))
                    T.reduce_max(S_frag, row_max, dim=1, clear=False)
                    for i in T.Parallel(ATTN_BLOCK):
                        row_max[i] = T.max(row_max[i], row_max_prev[i])
                        row_scale[i] = T.exp2((row_max_prev[i] - row_max[i]) * LOG2E)
                    for i, j in T.Parallel(ATTN_BLOCK, 64):
                        S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)
                    T.clear(row_sum_tile)
                    T.reduce_sum(S_frag, row_sum_tile, dim=1, clear=False)
                    for i in T.Parallel(ATTN_BLOCK):
                        row_sum[i] = row_sum[i] * row_scale[i] + row_sum_tile[i]
                    T.copy(S_frag, P_frag)
                    for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                        O_frag[i, d] = O_frag[i, d] * row_scale[i]
                    T.gemm(P_frag, V_s, O_frag, policy=T.GemmWarpPolicy.FullRow)

                for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        O_all_s[i, bh * HEAD_DIM + d] = T.cast(O_frag[i, d] / row_sum[i], dtype)

            for no in T.serial(T.ceildiv(C, BLOCK_N)):
                T.clear(OutProj_frag)
                for ho in T.Pipelined(T.ceildiv(C, BLOCK_H), num_stages=OUT_PROJ_PIPELINE_STAGES):
                    for n, h in T.Parallel(BLOCK_N, BLOCK_H):
                        out_c = no * BLOCK_N + n
                        in_c = ho * BLOCK_H + h
                        Wout_s[n, h] = Wout[out_c, in_c] if (out_c < C and in_c < C) else T.cast(0, dtype)
                    T.gemm(
                        O_all_s[:, ho * BLOCK_H:(ho + 1) * BLOCK_H],
                        Wout_s,
                        OutProj_frag,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                for i, n in T.Parallel(ATTN_BLOCK, BLOCK_N):
                    token_idx = qb * ATTN_BLOCK + i
                    out_c = no * BLOCK_N + n
                    if out_c < C:
                        local_h = token_idx // WINDOW_W
                        local_w = token_idx - local_h * WINDOW_W
                        gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                        gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                        O[b, gh, gw, out_c] = T.cast(OutProj_frag[i, n], dtype) + Bout[out_c] + X[b, gh, gw, out_c]

    return main


class _TileLangPipelineKernel(L2ChunkMixin):
    """Callable pair (kernel A -> kernel B) with a cached QKV scratch."""

    def __init__(
        self,
        kernel_a,
        kernel_b,
        num_windows: int,
        num_qkv_groups: int,
        tokens_per_img: int,
    ):
        self.kernel_a = kernel_a
        self.kernel_b = kernel_b
        self.num_windows = num_windows
        self.num_qkv_groups = num_qkv_groups
        self.tokens_per_img = tokens_per_img
        self._init_l2_chunking()
        self._scratch_buffers = {}

    def _scratch(self, B: int, C: int, device, dtype) -> torch.Tensor:
        key = (B, C, device, dtype)
        buf = self._scratch_buffers.get(key)
        if buf is None:
            buf = torch.empty(
                (B * self.num_windows * self.num_qkv_groups, 64, 3 * C),
                device=device,
                dtype=dtype,
            )
            self._scratch_buffers[key] = buf
        return buf

    def __call__(
        self,
        x,
        wqkv,
        bqkv,
        wout,
        bout,
        rel_bias,
        qkv_ln_gamma_sum,
        qkv_ln_beta_sum,
        shift_flag,
        out,
    ):
        for xs, outs in self._batch_chunks(x, out):
            scratch = self._scratch(xs.shape[0], xs.shape[-1], xs.device, xs.dtype)
            self.kernel_a(xs, wqkv, bqkv, qkv_ln_gamma_sum, qkv_ln_beta_sum, shift_flag, scratch)
            self.kernel_b(scratch, rel_bias, wout, bout, xs, shift_flag, outs)
        return out


def make_q2_kernel(
    FEATURE_H,
    FEATURE_W,
    C,
    NUM_HEADS,
    WINDOW=8,
    BLOCK_K=48,
    BLOCK_N=48,
    BLOCK_H=48,
    THREADS=128,
    NUM_STAGES=1,
    HEAD_PIPELINE_STAGES=1,
    OUT_PROJ_PIPELINE_STAGES=2,
    LN_EPS=1.0e-5,
    dtype="float16",
    accum_dtype="float32",
    mask_value=-100.0,
):
    """Build Q2 as LN+QKV kernel A followed by attention+projection kernel B."""
    WINDOWS_PER_IMG = (FEATURE_H // WINDOW) * (FEATURE_W // WINDOW)
    NUM_QKV_GROUPS = (WINDOW * WINDOW) // 64
    _flat_nk = (C + BLOCK_K - 1) // BLOCK_K
    _flat_stages = 2 if (C % BLOCK_K == 0 and (3 * C) % _FLAT_OUTPUT_TILE == 0 and supports_async_copy()) else 1
    _flat_smem = (64 * _flat_nk + _FLAT_OUTPUT_TILE * _flat_stages) * BLOCK_K * 2 + 2048
    smem_per_sm = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_multiprocessor
    # Pack narrow heads into one output tile. For wider heads, cache the full
    # input only when shared memory leaves room for two CTAs per SM.
    packs_heads = C // NUM_HEADS < _FLAT_OUTPUT_TILE
    flat = (
        _flat_smem <= device_smem_bytes()
        and (packs_heads or 2 * _flat_smem <= smem_per_sm)
        and dtype in ("float16", "bfloat16")
        and accum_dtype == "float32"
        and THREADS == 128
        and NUM_STAGES == 1
        and HEAD_PIPELINE_STAGES == 1
    )
    kernel_a = make_swin_ln_qkv_precompute(
        FEATURE_H,
        FEATURE_W,
        C,
        NUM_HEADS,
        WINDOW=WINDOW,
        BLOCK_K=BLOCK_K,
        THREADS=THREADS,
        NUM_STAGES=NUM_STAGES,
        HEAD_PIPELINE_STAGES=HEAD_PIPELINE_STAGES,
        FLAT_PROJECTION=flat,
        LN_EPS=LN_EPS,
        dtype=dtype,
        accum_dtype=accum_dtype,
    )
    kernel_b = make_swin_attention_outproj_precomputed(
        FEATURE_H,
        FEATURE_W,
        C,
        NUM_HEADS,
        WINDOW=WINDOW,
        BLOCK_N=BLOCK_N,
        BLOCK_H=BLOCK_H,
        THREADS=THREADS,
        OUT_PROJ_PIPELINE_STAGES=OUT_PROJ_PIPELINE_STAGES,
        dtype=dtype,
        accum_dtype=accum_dtype,
        mask_value=mask_value,
    )
    return _TileLangPipelineKernel(
        kernel_a,
        kernel_b,
        num_windows=WINDOWS_PER_IMG,
        num_qkv_groups=NUM_QKV_GROUPS,
        tokens_per_img=FEATURE_H * FEATURE_W,
    )


__all__ = [
    "make_q2_kernel",
    "make_swin_ln_qkv_precompute",
    "make_swin_attention_outproj_precomputed",
    "_TileLangPipelineKernel",
]

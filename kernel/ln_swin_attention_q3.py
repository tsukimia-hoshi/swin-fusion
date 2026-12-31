"""TileLang implementation for Swin attention quadrant Q3."""

import tilelang
import tilelang.language as T

try:
    from ._common import AttentionOutputKernel, _TILELANG_PASS_CONFIGS, dynamic_symbol, make_add_swin_bias_and_mask
except ImportError:
    from _common import AttentionOutputKernel, _TILELANG_PASS_CONFIGS, dynamic_symbol, make_add_swin_bias_and_mask


@tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
def make_q3_tilelang_kernel(
    FEATURE_H,
    FEATURE_W,
    C,
    NUM_HEADS,
    WINDOW=8,
    BLOCK_K=48,
    THREADS=128,
    NUM_STAGES=1,
    LN_EPS=1.0e-5,
    dtype="float16",
    accum_dtype="float32",
    mask_value=-100.0,
):
    assert FEATURE_H % WINDOW == 0
    assert FEATURE_W % WINDOW == 0
    assert C % NUM_HEADS == 0

    WINDOW_H = WINDOW
    WINDOW_W = WINDOW
    WINDOW_TOKENS = WINDOW_H * WINDOW_W
    assert WINDOW_TOKENS % 16 == 0
    ATTN_BLOCK = 64
    assert WINDOW_TOKENS % ATTN_BLOCK == 0
    NUM_ATTN_BLOCKS = WINDOW_TOKENS // ATTN_BLOCK

    NUM_WIN_H = FEATURE_H // WINDOW_H
    NUM_WIN_W = FEATURE_W // WINDOW_W
    WINDOWS_PER_IMG = NUM_WIN_H * NUM_WIN_W

    HEAD_DIM = C // NUM_HEADS
    # Head boundaries that are not 16-aligned cannot be expressed as MMA
    # fragment dimensions.  Pad the QKV/attention axis to the next 16
    # multiple and zero-fill the extra lanes; every guard below is a
    # compile-time no-op when HEAD_DIM is already 16-aligned.
    HEAD_DIM_PAD = ((HEAD_DIM + 15) // 16) * 16
    assert HEAD_DIM_PAD % 16 == 0
    if HEAD_DIM_PAD == HEAD_DIM:
        assert C % BLOCK_K == 0
    else:
        assert BLOCK_K % 16 == 0

    ATTN_SCALE = HEAD_DIM ** -0.5
    LOG2E = 1.4426950408889634
    MASK_VALUE = float(mask_value)
    LAYER_NORM_EPS = float(LN_EPS)
    SHIFT_SIZE = WINDOW // 2
    SHIFT_SPLIT = WINDOW - SHIFT_SIZE


    LN_TILE = 64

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
        X: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
        Wqkv: T.Tensor((3 * C, C), dtype),
        Bqkv: T.Tensor((3 * C,), dtype),
        SwinRelPosBias: T.Tensor((NUM_HEADS, WINDOW_TOKENS, WINDOW_TOKENS), dtype),
        QKVLNGammaSum: T.Tensor((3 * C,), T.float32),
        QKVLNBetaSum: T.Tensor((3 * C,), T.float32),
        ShiftEnabled: T.Tensor((1,), "int32"),
        O: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
    ):
        B_rt = X.shape[0]

        with T.Kernel(B_rt * WINDOWS_PER_IMG * NUM_HEADS, threads=THREADS) as unit:
            # Keep the QKV projection accumulator on the same 64-token
            # granularity as the online-softmax loop.  For 16x16 windows,
            # allocating projection fragments for all 256 tokens at once
            # pushes the generated kernel to the per-thread register limit.
            # The block loop below preserves the exact projection while
            # bounding the live fragment footprint for both window sizes.
            X_frag = T.alloc_fragment((ATTN_BLOCK, BLOCK_K), dtype)
            x_sum = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype)
            x_sumsq = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype)
            if NUM_ATTN_BLOCKS == 1:
                x_mean = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype)
                x_rstd = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype)
            # Shared (layout-free) bridge for the LN sums: reduce_sum leaves
            # its destination with a reduce-output layout that the rest of
            # this kernel cannot consume; staging through shared memory
            # yields normal-layout x_mean/x_rstd for the QKV projection.
            x_sum_s = T.alloc_shared((WINDOW_TOKENS,), accum_dtype)
            x_sumsq_s = T.alloc_shared((WINDOW_TOKENS,), accum_dtype)

            Wq_s = T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            Wk_s = T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            Wv_s = T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)

            LN_frag = T.alloc_fragment((WINDOW_TOKENS, LN_TILE), accum_dtype)

            Q_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            K_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            V_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)

            # Both 8x8 and 16x16 use the same 64-token online-softmax path.
            # The leading dimension is naturally 1 for 8x8 and 4 for 16x16.
            Q_s = T.alloc_shared(
                (NUM_ATTN_BLOCKS, ATTN_BLOCK, HEAD_DIM_PAD), dtype
            )
            K_s = T.alloc_shared(
                (NUM_ATTN_BLOCKS, ATTN_BLOCK, HEAD_DIM_PAD), dtype
            )
            V_s = T.alloc_shared(
                (NUM_ATTN_BLOCKS, ATTN_BLOCK, HEAD_DIM_PAD), dtype
            )

            S_frag = T.alloc_fragment((ATTN_BLOCK, ATTN_BLOCK), accum_dtype)
            P_frag = T.alloc_fragment((ATTN_BLOCK, ATTN_BLOCK), dtype)
            O_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)

            row_max = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_max_prev = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_scale = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_sum = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_sum_tile = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)

            Q_bias = T.alloc_fragment((HEAD_DIM_PAD,), dtype)
            K_bias = T.alloc_fragment((HEAD_DIM_PAD,), dtype)
            V_bias = T.alloc_fragment((HEAD_DIM_PAD,), dtype)

            shift_enabled = ShiftEnabled[0]
            shift_offset = shift_enabled * SHIFT_SIZE

            bh = unit % NUM_HEADS
            bw = unit // NUM_HEADS
            b = bw // WINDOWS_PER_IMG
            win_flat = bw - b * WINDOWS_PER_IMG
            win_h = win_flat // NUM_WIN_W
            win_w = win_flat - win_h * NUM_WIN_W

            # Per-token LayerNorm statistics over C, computed with T.reduce_sum
            # instead of a serial pass over the channel axis.
            #
            # tile-ai/tilelang#2399: T.reduce_sum aborts at compile time when
            # the reduced width does not divide the thread count. LN_TILE=64
            # therefore provides a fixed reduction width that divides the
            # target THREADS=128, while clear=False accumulates each channel
            # tile's partial sum/sum-of-squares.
            #
            # reduce_sum leaves x_sum/x_sumsq with a reduce-output layout that
            # cannot be consumed by the normal-layout loops below (the QKV
            # projection). The sums are staged through the layout-free shared
            # buffers x_sum_s/x_sumsq_s, so x_mean/x_rstd come out
            # normal-layout.
            T.clear(x_sum)
            T.clear(x_sumsq)
            for ko in T.serial(T.ceildiv(C, LN_TILE)):
                for i, j in T.Parallel(WINDOW_TOKENS, LN_TILE):
                    c_idx = ko * LN_TILE + j

                    local_h = i // WINDOW_W
                    local_w = i - local_h * WINDOW_W

                    base_h = win_h * WINDOW_H + local_h
                    base_w = win_w * WINDOW_W + local_w

                    gh = (base_h + shift_offset) % FEATURE_H
                    gw = (base_w + shift_offset) % FEATURE_W

                    if c_idx < C:
                        LN_frag[i, j] = T.cast(X[b, gh, gw, c_idx], accum_dtype)
                    else:
                        LN_frag[i, j] = T.cast(0, accum_dtype)

                T.reduce_sum(LN_frag, x_sum, dim=1, clear=False)

                for i, j in T.Parallel(WINDOW_TOKENS, LN_TILE):
                    LN_frag[i, j] = LN_frag[i, j] * LN_frag[i, j]
                T.reduce_sum(LN_frag, x_sumsq, dim=1, clear=False)

            T.copy(x_sum, x_sum_s)
            T.copy(x_sumsq, x_sumsq_s)
            if NUM_ATTN_BLOCKS == 1:
                for i in T.Parallel(WINDOW_TOKENS):
                    x_mean[i] = x_sum_s[i] / T.cast(C, accum_dtype)
                    x_var = (
                        x_sumsq_s[i] / T.cast(C, accum_dtype)
                        - x_mean[i] * x_mean[i]
                    )
                    x_rstd[i] = T.rsqrt(x_var + T.cast(LAYER_NORM_EPS, accum_dtype))
            else:
                for i in T.Parallel(WINDOW_TOKENS):
                    x_mean_value = x_sum_s[i] / T.cast(C, accum_dtype)
                    x_var = (
                        x_sumsq_s[i] / T.cast(C, accum_dtype)
                        - x_mean_value * x_mean_value
                    )
                    x_sum_s[i] = x_mean_value
                    x_sumsq_s[i] = T.rsqrt(
                        x_var + T.cast(LAYER_NORM_EPS, accum_dtype)
                    )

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

            for pb in T.serial(NUM_ATTN_BLOCKS):
                T.clear(Q_frag)
                T.clear(K_frag)
                T.clear(V_frag)
                for ko in T.Pipelined(T.ceildiv(C, BLOCK_K), num_stages=NUM_STAGES):
                    for i, k in T.Parallel(ATTN_BLOCK, BLOCK_K):
                        c_idx = ko * BLOCK_K + k
                        token_idx = pb * ATTN_BLOCK + i

                        local_h = token_idx // WINDOW_W
                        local_w = token_idx - local_h * WINDOW_W

                        base_h = win_h * WINDOW_H + local_h
                        base_w = win_w * WINDOW_W + local_w

                        gh = (base_h + shift_offset) % FEATURE_H
                        gw = (base_w + shift_offset) % FEATURE_W

                        if c_idx < C:
                            X_frag[i, k] = X[b, gh, gw, c_idx]
                        else:
                            X_frag[i, k] = T.cast(0, dtype)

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

                    T.gemm(
                        X_frag,
                        Wq_s,
                        Q_frag,
                        transpose_B=True,
                    )
                    T.gemm(
                        X_frag,
                        Wk_s,
                        K_frag,
                        transpose_B=True,
                    )
                    T.gemm(
                        X_frag,
                        Wv_s,
                        V_frag,
                        transpose_B=True,
                    )

                for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        if NUM_ATTN_BLOCKS == 1:
                            x_mean_value = x_mean[i]
                            x_rstd_value = x_rstd[i]
                        else:
                            token_idx = pb * ATTN_BLOCK + i
                            x_mean_value = x_sum_s[token_idx]
                            x_rstd_value = x_sumsq_s[token_idx]
                        q_proj = (
                            (T.cast(Q_frag[i, d], accum_dtype)
                             - x_mean_value * QKVLNGammaSum[0 * C + bh * HEAD_DIM + d])
                            * x_rstd_value
                            + QKVLNBetaSum[0 * C + bh * HEAD_DIM + d]
                            + T.cast(Q_bias[d], accum_dtype)
                        )
                        k_proj = (
                            (T.cast(K_frag[i, d], accum_dtype)
                             - x_mean_value * QKVLNGammaSum[1 * C + bh * HEAD_DIM + d])
                            * x_rstd_value
                            + QKVLNBetaSum[1 * C + bh * HEAD_DIM + d]
                            + T.cast(K_bias[d], accum_dtype)
                        )
                        v_proj = (
                            (T.cast(V_frag[i, d], accum_dtype)
                             - x_mean_value * QKVLNGammaSum[2 * C + bh * HEAD_DIM + d])
                            * x_rstd_value
                            + QKVLNBetaSum[2 * C + bh * HEAD_DIM + d]
                            + T.cast(V_bias[d], accum_dtype)
                        )

                        Q_s[pb, i, d] = T.cast(
                            q_proj * T.cast(ATTN_SCALE, accum_dtype),
                            dtype,
                        )
                        K_s[pb, i, d] = T.cast(k_proj, dtype)
                        V_s[pb, i, d] = T.cast(v_proj, dtype)
                    else:
                        Q_s[pb, i, d] = T.cast(0, dtype)
                        K_s[pb, i, d] = T.cast(0, dtype)
                        V_s[pb, i, d] = T.cast(0, dtype)

            # The exact same online-softmax loop is used by both window
            # sizes. NUM_ATTN_BLOCKS is 1 for 8x8 and 4 for 16x16.
            for qb in T.serial(NUM_ATTN_BLOCKS):
                # First K/V block is the online-softmax prologue.  It
                # initializes max/sum/O directly, so the 8x8 single-block
                # case pays no redundant -inf rescale machinery.
                T.clear(S_frag)
                T.gemm(
                    Q_s[qb, :, :],
                    K_s[0, :, :],
                    S_frag,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                add_swin_bias_and_mask(
                    S_frag,
                    SwinRelPosBias,
                    bh,
                    qb * ATTN_BLOCK,
                    0,
                    shift_enabled,
                    win_h,
                    win_w,
                )

                T.fill(row_max, -T.infinity(accum_dtype))
                T.reduce_max(S_frag, row_max, dim=1, clear=False)
                for i, j in T.Parallel(ATTN_BLOCK, ATTN_BLOCK):
                    S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)
                T.clear(row_sum)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=False)
                T.copy(S_frag, P_frag)
                T.clear(O_frag)
                T.gemm(
                    P_frag,
                    V_s[0, :, :],
                    O_frag,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                for kb in T.serial(1, NUM_ATTN_BLOCKS):
                    T.clear(S_frag)
                    T.gemm(
                        Q_s[qb, :, :],
                        K_s[kb, :, :],
                        S_frag,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                    add_swin_bias_and_mask(
                        S_frag,
                        SwinRelPosBias,
                        bh,
                        qb * ATTN_BLOCK,
                        kb * ATTN_BLOCK,
                        shift_enabled,
                        win_h,
                        win_w,
                    )

                    T.copy(row_max, row_max_prev)
                    T.fill(row_max, -T.infinity(accum_dtype))
                    T.reduce_max(S_frag, row_max, dim=1, clear=False)

                    for i in T.Parallel(ATTN_BLOCK):
                        row_max[i] = T.max(row_max[i], row_max_prev[i])
                        row_scale[i] = T.exp2((row_max_prev[i] - row_max[i]) * LOG2E)

                    for i, j in T.Parallel(ATTN_BLOCK, ATTN_BLOCK):
                        S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)

                    T.clear(row_sum_tile)
                    T.reduce_sum(S_frag, row_sum_tile, dim=1, clear=False)

                    for i in T.Parallel(ATTN_BLOCK):
                        row_sum[i] = row_sum[i] * row_scale[i] + row_sum_tile[i]

                    T.copy(S_frag, P_frag)
                    for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                        O_frag[i, d] = O_frag[i, d] * row_scale[i]
                    T.gemm(
                        P_frag,
                        V_s[kb, :, :],
                        O_frag,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                    O_frag[i, d] = O_frag[i, d] / row_sum[i]

                # Q3 writes attention output; projection and residual are eager C.
                for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                    q_idx = qb * ATTN_BLOCK + i
                    out_c = bh * HEAD_DIM + d
                    if d < HEAD_DIM:
                        local_h = q_idx // WINDOW_W
                        local_w = q_idx - local_h * WINDOW_W
                        base_h = win_h * WINDOW_H + local_h
                        base_w = win_w * WINDOW_W + local_w
                        gh = (base_h + shift_offset) % FEATURE_H
                        gw = (base_w + shift_offset) % FEATURE_W
                        O[b, gh, gw, out_c] = T.cast(O_frag[i, d], dtype)

    return main


def make_q3_kernel(*, FEATURE_H, FEATURE_W, C, NUM_HEADS, WINDOW=8, **kwargs):
    """One CTA per (window, head); PyTorch applies projection and residual."""
    keys = {"BLOCK_K", "THREADS", "NUM_STAGES", "LN_EPS", "dtype", "accum_dtype", "mask_value"}
    base = make_q3_tilelang_kernel(FEATURE_H, FEATURE_W, C, NUM_HEADS, WINDOW=WINDOW,
                                   **{k: v for k, v in kwargs.items() if k in keys})
    return AttentionOutputKernel(base, FEATURE_H, FEATURE_W)

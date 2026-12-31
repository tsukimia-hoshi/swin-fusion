"""TileLang implementation for Swin attention quadrant Q1."""

import torch
import tilelang
import tilelang.language as T

try:
    from ._common import (
        _TILELANG_PASS_CONFIGS,
        device_smem_bytes,
        dynamic_symbol,
        make_add_swin_bias_and_mask,
        supports_async_copy,
    )
except ImportError:
    from _common import (
        _TILELANG_PASS_CONFIGS,
        device_smem_bytes,
        dynamic_symbol,
        make_add_swin_bias_and_mask,
        supports_async_copy,
    )


def _select_fused_group_heads(
    num_heads: int,
    base_bytes: int,
    per_head_bytes: int,
    smem_bytes: int,
) -> int:
    for candidate in (num_heads, num_heads // 2, num_heads // 4, 1):
        if (
            candidate > 0
            and num_heads % candidate == 0
            and base_bytes + candidate * per_head_bytes <= smem_bytes
        ):
            return candidate
    # Projection stages can reuse shared storage; the sum is conservative.
    return 1


def _device_smem_bytes() -> int:
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return int(getattr(props, "shared_memory_per_multiprocessor", 0) or 102400)
    except Exception:
        return 102400


@tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
def _make_q1_w8_streaming(
    FEATURE_H,
    FEATURE_W,
    C,
    NUM_HEADS,
    BLOCK_K=64,
    BLOCK_N=64,
    LN_EPS=1.0e-5,
    dtype="float16",
    accum_dtype="float32",
    mask_value=-100.0,
):
    WINDOW = 8
    NUM_WIN_H = FEATURE_H // WINDOW
    NUM_WIN_W = FEATURE_W // WINDOW
    WINDOWS_PER_IMG = NUM_WIN_H * NUM_WIN_W
    HEAD_DIM = C // NUM_HEADS
    HEAD_DIM_PAD = ((HEAD_DIM + 15) // 16) * 16
    BK = BLOCK_K
    BN = BLOCK_N
    NK = (C + BK - 1) // BK
    NN = (C + BN - 1) // BN
    ATTN_SCALE = HEAD_DIM ** -0.5
    LOG2E = 1.4426950408889634
    MASK_VALUE = float(mask_value)
    LAYER_NORM_EPS = float(LN_EPS)
    SHIFT_SIZE = WINDOW // 2
    SHIFT_SPLIT = WINDOW - SHIFT_SIZE
    ROW_POLICY = T.GemmWarpPolicy.FullRow
    BATCH = dynamic_symbol("BATCH")

    W_ROWS = max(HEAD_DIM_PAD, BN)
    W_COLS = max(BK, HEAD_DIM_PAD)
    FRAG_OUT = (NUM_HEADS <= 4 and HEAD_DIM_PAD <= 64)
    _smem = device_smem_bytes()
    o_bytes = 0 if FRAG_OUT else (NUM_HEADS * 64 * HEAD_DIM_PAD * 2)
    kv_bytes = 64 * max(HEAD_DIM_PAD, BN) * 2
    slot_bytes = W_ROWS * W_COLS * 2
    ALIGNED_W = (C % BK == 0 and C % BN == 0 and HEAD_DIM == HEAD_DIM_PAD)
    USE_ASYNC = supports_async_copy() and ALIGNED_W
    CACHE_X = (NK * 64 * BK * 2 + o_bytes + kv_bytes + slot_bytes + 1024) <= min(98304, _smem - 2048)
    x_bytes = (NK * 64 * BK * 2) if CACHE_X else (64 * BK * 2)
    W_SLOTS = 2 if (USE_ASYNC and (x_bytes + o_bytes + kv_bytes + 2 * slot_bytes + 1024) <= min(50176, _smem // 2)) else 1

    LN_TILE = 64 if C >= 64 else (32 if C >= 32 else 16)
    LN_ITERS = (C + LN_TILE - 1) // LN_TILE
    NUM_QKV_TILES = 3 * NUM_HEADS * NK
    NUM_W_TILES = NUM_QKV_TILES + NN * NUM_HEADS

    add_swin_bias_and_mask = make_add_swin_bias_and_mask(
        num_win_h=NUM_WIN_H,
        num_win_w=NUM_WIN_W,
        window_w=WINDOW,
        attn_block=64,
        shift_split=SHIFT_SPLIT,
        mask_value=MASK_VALUE,
        accum_dtype=accum_dtype,
    )

    @T.macro
    def prefetch_w(Wqkv, Wout, W_s, t):
        if USE_ASYNC:
            if t < NUM_QKV_TILES:
                _bh = t // (3 * NK)
                _qkv = (t // NK) % 3
                _ko = t % NK
                _rb = _qkv * C + _bh * HEAD_DIM
                T.async_copy(
                    Wqkv[_rb:_rb + HEAD_DIM, _ko * BK:(_ko + 1) * BK],
                    W_s[t % W_SLOTS, 0:HEAD_DIM_PAD, 0:BK],
                )
            elif t < NUM_W_TILES:
                _ot = t - NUM_QKV_TILES
                _no = _ot // NUM_HEADS
                _bh = _ot % NUM_HEADS
                T.async_copy(
                    Wout[_no * BN:(_no + 1) * BN, _bh * HEAD_DIM:(_bh + 1) * HEAD_DIM],
                    W_s[t % W_SLOTS, 0:BN, 0:HEAD_DIM_PAD],
                )

    @T.macro
    def load_w_sync(Wqkv, Wout, W_s, t):
        if t < NUM_QKV_TILES:
            _bh = t // (3 * NK)
            _qkv = (t // NK) % 3
            _ko = t % NK
            _rb = _qkv * C + _bh * HEAD_DIM
            for d, k in T.Parallel(HEAD_DIM_PAD, BK):
                c_idx = _ko * BK + k
                if d < HEAD_DIM and c_idx < C:
                    W_s[0, d, k] = Wqkv[_rb + d, c_idx]
                else:
                    W_s[0, d, k] = T.cast(0, dtype)
        elif t < NUM_W_TILES:
            _ot = t - NUM_QKV_TILES
            _no = _ot // NUM_HEADS
            _bh = _ot % NUM_HEADS
            for n, d in T.Parallel(BN, HEAD_DIM_PAD):
                out_c = _no * BN + n
                if out_c < C and d < HEAD_DIM:
                    W_s[0, n, d] = Wout[out_c, _bh * HEAD_DIM + d]
                else:
                    W_s[0, n, d] = T.cast(0, dtype)

    @T.macro
    def stream_gemm(Wqkv, Wout, W_s, A, Cf, t, n_cols, k_cols):
        if USE_ASYNC:
            T.ptx_wait_group(0)
            T.sync_threads()
            if W_SLOTS >= 2:
                prefetch_w(Wqkv, Wout, W_s, t + 1)
                T.gemm(A, W_s[t % W_SLOTS, 0:n_cols, 0:k_cols], Cf, transpose_B=True, policy=ROW_POLICY)
                if not CACHE_X:
                    T.sync_threads()
            else:
                T.gemm(A, W_s[0, 0:n_cols, 0:k_cols], Cf, transpose_B=True, policy=ROW_POLICY)
                T.sync_threads()
                prefetch_w(Wqkv, Wout, W_s, t + 1)
        else:
            T.sync_threads()
            load_w_sync(Wqkv, Wout, W_s, t)
            T.sync_threads()
            T.gemm(A, W_s[0, 0:n_cols, 0:k_cols], Cf, transpose_B=True, policy=ROW_POLICY)
            if not CACHE_X:
                T.sync_threads()

    @T.prim_func
    def main(
        X: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
        Wqkv: T.Tensor((3 * C, C), dtype),
        Bqkv: T.Tensor((3 * C,), dtype),
        Wout: T.Tensor((C, C), dtype),
        Bout: T.Tensor((C,), dtype),
        SwinRelPosBias: T.Tensor((NUM_HEADS, 64, 64), dtype),
        QKVLNGammaSum: T.Tensor((3 * C,), T.float32),
        QKVLNBetaSum: T.Tensor((3 * C,), T.float32),
        ShiftEnabled: T.Tensor((1,), "int32"),
        O: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
    ):
        B_rt = X.shape[0]
        with T.Kernel(B_rt * WINDOWS_PER_IMG, threads=128) as bw:
            X_all_s = T.alloc_shared((NK, 64, BK), dtype) if CACHE_X else None
            X_s = None if CACHE_X else T.alloc_shared((64, BK), dtype)
            W_s = T.alloc_shared((W_SLOTS, W_ROWS, W_COLS), dtype)
            KV_s = T.alloc_shared((64, max(HEAD_DIM_PAD, BN)), dtype)
            O_all_s = None if FRAG_OUT else T.alloc_shared((NUM_HEADS, 64, HEAD_DIM_PAD), dtype)
            x_stat_s = T.alloc_shared((2, 64), accum_dtype)

            LN_frag = T.alloc_fragment((64, LN_TILE), accum_dtype)
            x_sum = T.alloc_fragment((64,), accum_dtype)
            x_sumsq = T.alloc_fragment((64,), accum_dtype)
            x_mean = T.alloc_fragment((64,), accum_dtype)
            x_rstd = T.alloc_fragment((64,), accum_dtype)

            S_frag = T.alloc_fragment((64, 64), accum_dtype)
            P_frag = T.alloc_fragment((64, 64), dtype)
            Proj_frag = S_frag if HEAD_DIM_PAD == 64 else T.alloc_fragment((64, HEAD_DIM_PAD), accum_dtype)
            Q_half = P_frag if HEAD_DIM_PAD == 64 else T.alloc_fragment((64, HEAD_DIM_PAD), dtype)
            Out_frag = S_frag if BN == 64 else T.alloc_fragment((64, BN), accum_dtype)

            O0 = T.alloc_fragment((64, HEAD_DIM_PAD), dtype) if (FRAG_OUT and NUM_HEADS >= 2) else Q_half
            O1 = T.alloc_fragment((64, HEAD_DIM_PAD), dtype) if (FRAG_OUT and NUM_HEADS >= 3) else Q_half
            O2 = T.alloc_fragment((64, HEAD_DIM_PAD), dtype) if (FRAG_OUT and NUM_HEADS >= 4) else Q_half
            row_max = T.alloc_fragment((64,), accum_dtype)
            row_sum = T.alloc_fragment((64,), accum_dtype)

            shift_enabled = ShiftEnabled[0]
            shift_offset = shift_enabled * SHIFT_SIZE
            b = bw // WINDOWS_PER_IMG
            win_flat = bw - b * WINDOWS_PER_IMG
            win_h = win_flat // NUM_WIN_W
            win_w = win_flat - win_h * NUM_WIN_W

            if CACHE_X:
                prefetch_w(Wqkv, Wout, W_s, 0)
                for ko in T.serial(NK):
                    for i, k in T.Parallel(64, BK):
                        c_idx = ko * BK + k
                        gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                        gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                        X_all_s[ko, i, k] = X[b, gh, gw, c_idx] if c_idx < C else T.cast(0, dtype)
                T.sync_threads()

            T.clear(x_sum)
            T.clear(x_sumsq)
            for ko in T.serial(LN_ITERS):
                for i, j in T.Parallel(64, LN_TILE):
                    c_idx = ko * LN_TILE + j
                    if c_idx < C:
                        if CACHE_X:
                            LN_frag[i, j] = T.cast(X_all_s[c_idx // BK, i, c_idx % BK], accum_dtype)
                        else:
                            gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                            gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                            LN_frag[i, j] = T.cast(X[b, gh, gw, c_idx], accum_dtype)
                    else:
                        LN_frag[i, j] = T.cast(0, accum_dtype)
                T.reduce_sum(LN_frag, x_sum, dim=1, clear=False)
                for i, j in T.Parallel(64, LN_TILE):
                    LN_frag[i, j] = LN_frag[i, j] * LN_frag[i, j]
                T.reduce_sum(LN_frag, x_sumsq, dim=1, clear=False)
            T.copy(x_sum, x_stat_s[0, :])
            T.copy(x_sumsq, x_stat_s[1, :])
            for i in T.Parallel(64):
                xm = x_stat_s[0, i] / T.cast(C, accum_dtype)
                x_mean[i] = xm
                x_rstd[i] = T.rsqrt(
                    x_stat_s[1, i] / T.cast(C, accum_dtype) - xm * xm + T.cast(LAYER_NORM_EPS, accum_dtype)
                )


            if not CACHE_X:
                prefetch_w(Wqkv, Wout, W_s, 0)

            for bh in T.serial(NUM_HEADS):
                # Q projection
                T.clear(Proj_frag)
                for ko in T.serial(NK):
                    if CACHE_X:
                        stream_gemm(Wqkv, Wout, W_s, X_all_s[ko, :, :], Proj_frag, bh * 3 * NK + ko, HEAD_DIM_PAD, BK)
                    else:
                        for i, k in T.Parallel(64, BK):
                            c_idx = ko * BK + k
                            gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                            gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                            if c_idx < C:
                                X_s[i, k] = X[b, gh, gw, c_idx]
                            else:
                                X_s[i, k] = T.cast(0, dtype)
                        stream_gemm(Wqkv, Wout, W_s, X_s, Proj_frag, bh * 3 * NK + ko, HEAD_DIM_PAD, BK)
                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        hc = bh * HEAD_DIM + d
                        v = (Proj_frag[i, d] - x_mean[i] * QKVLNGammaSum[hc]) * x_rstd[i] + QKVLNBetaSum[hc] + T.cast(Bqkv[hc], accum_dtype)
                        Q_half[i, d] = T.cast(v * T.cast(ATTN_SCALE, accum_dtype), dtype)
                    else:
                        Q_half[i, d] = T.cast(0, dtype)

                # K projection
                T.clear(Proj_frag)
                for ko in T.serial(NK):
                    if CACHE_X:
                        stream_gemm(Wqkv, Wout, W_s, X_all_s[ko, :, :], Proj_frag, bh * 3 * NK + NK + ko, HEAD_DIM_PAD, BK)
                    else:
                        for i, k in T.Parallel(64, BK):
                            c_idx = ko * BK + k
                            gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                            gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                            if c_idx < C:
                                X_s[i, k] = X[b, gh, gw, c_idx]
                            else:
                                X_s[i, k] = T.cast(0, dtype)
                        stream_gemm(Wqkv, Wout, W_s, X_s, Proj_frag, bh * 3 * NK + NK + ko, HEAD_DIM_PAD, BK)
                T.sync_threads()
                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        hc = C + bh * HEAD_DIM + d
                        v = (Proj_frag[i, d] - x_mean[i] * QKVLNGammaSum[hc]) * x_rstd[i] + QKVLNBetaSum[hc] + T.cast(Bqkv[hc], accum_dtype)
                        KV_s[i, d] = T.cast(v, dtype)
                    else:
                        KV_s[i, d] = T.cast(0, dtype)
                T.sync_threads()

                # Softmax(Q @ K^T + rel_bias + shift_mask)
                T.clear(S_frag)
                T.gemm(Q_half, KV_s[:, 0:HEAD_DIM_PAD], S_frag, transpose_B=True, policy=ROW_POLICY)
                add_swin_bias_and_mask(S_frag, SwinRelPosBias, bh, 0, 0, shift_enabled, win_h, win_w)
                T.fill(row_max, -T.infinity(accum_dtype))
                T.reduce_max(S_frag, row_max, dim=1, clear=False)
                for i, j in T.Parallel(64, 64):
                    S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)
                T.clear(row_sum)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=False)
                for i, j in T.Parallel(64, 64):
                    P_frag[i, j] = T.cast(S_frag[i, j] / row_sum[i], dtype)

                # V projection
                T.clear(Proj_frag)
                for ko in T.serial(NK):
                    if CACHE_X:
                        stream_gemm(Wqkv, Wout, W_s, X_all_s[ko, :, :], Proj_frag, bh * 3 * NK + 2 * NK + ko, HEAD_DIM_PAD, BK)
                    else:
                        for i, k in T.Parallel(64, BK):
                            c_idx = ko * BK + k
                            gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                            gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                            if c_idx < C:
                                X_s[i, k] = X[b, gh, gw, c_idx]
                            else:
                                X_s[i, k] = T.cast(0, dtype)
                        stream_gemm(Wqkv, Wout, W_s, X_s, Proj_frag, bh * 3 * NK + 2 * NK + ko, HEAD_DIM_PAD, BK)
                T.sync_threads()
                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        hc = 2 * C + bh * HEAD_DIM + d
                        v = (Proj_frag[i, d] - x_mean[i] * QKVLNGammaSum[hc]) * x_rstd[i] + QKVLNBetaSum[hc] + T.cast(Bqkv[hc], accum_dtype)
                        KV_s[i, d] = T.cast(v, dtype)
                    else:
                        KV_s[i, d] = T.cast(0, dtype)
                T.sync_threads()

                T.clear(Proj_frag)
                T.gemm(P_frag, KV_s[:, 0:HEAD_DIM_PAD], Proj_frag, policy=ROW_POLICY)
                if FRAG_OUT:
                    if bh == NUM_HEADS - 1:
                        for i, d in T.Parallel(64, HEAD_DIM_PAD):
                            Q_half[i, d] = T.cast(Proj_frag[i, d], dtype)
                    elif bh == 0:
                        for i, d in T.Parallel(64, HEAD_DIM_PAD):
                            O0[i, d] = T.cast(Proj_frag[i, d], dtype)
                    elif bh == 1:
                        for i, d in T.Parallel(64, HEAD_DIM_PAD):
                            O1[i, d] = T.cast(Proj_frag[i, d], dtype)
                    else:
                        for i, d in T.Parallel(64, HEAD_DIM_PAD):
                            O2[i, d] = T.cast(Proj_frag[i, d], dtype)
                else:
                    for i, d in T.Parallel(64, HEAD_DIM_PAD):
                        O_all_s[bh, i, d] = T.cast(Proj_frag[i, d], dtype)

            for no in T.serial(NN):
                T.clear(Out_frag)
                for bh in T.serial(NUM_HEADS):
                    _t = NUM_QKV_TILES + no * NUM_HEADS + bh
                    if FRAG_OUT:
                        if bh == NUM_HEADS - 1:
                            stream_gemm(Wqkv, Wout, W_s, Q_half, Out_frag, _t, BN, HEAD_DIM_PAD)
                        elif bh == 0:
                            stream_gemm(Wqkv, Wout, W_s, O0, Out_frag, _t, BN, HEAD_DIM_PAD)
                        elif bh == 1:
                            stream_gemm(Wqkv, Wout, W_s, O1, Out_frag, _t, BN, HEAD_DIM_PAD)
                        else:
                            stream_gemm(Wqkv, Wout, W_s, O2, Out_frag, _t, BN, HEAD_DIM_PAD)
                    else:
                        stream_gemm(Wqkv, Wout, W_s, O_all_s[bh, :, :], Out_frag, _t, BN, HEAD_DIM_PAD)
                T.sync_threads()
                for i, n in T.Parallel(64, BN):
                    out_c = no * BN + n
                    if out_c < C:
                        if CACHE_X:
                            KV_s[i, n] = T.cast(Out_frag[i, n], dtype) + Bout[out_c] + X_all_s[out_c // BK, i, out_c % BK]
                        else:
                            gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                            gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                            KV_s[i, n] = T.cast(Out_frag[i, n], dtype) + Bout[out_c] + X[b, gh, gw, out_c]
                T.sync_threads()
                for i, n in T.Parallel(64, BN):
                    out_c = no * BN + n
                    if out_c < C:
                        gh = (win_h * 8 + i // 8 + shift_offset) % FEATURE_H
                        gw = (win_w * 8 + i % 8 + shift_offset) % FEATURE_W
                        O[b, gh, gw, out_c] = KV_s[i, n]

    return main


@tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
def _make_q1_general(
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
    WINDOW_H = WINDOW
    WINDOW_W = WINDOW
    WINDOW_TOKENS = WINDOW_H * WINDOW_W
    ATTN_BLOCK = 64
    NUM_ATTN_BLOCKS = WINDOW_TOKENS // ATTN_BLOCK

    NUM_WIN_H = FEATURE_H // WINDOW_H
    NUM_WIN_W = FEATURE_W // WINDOW_W
    WINDOWS_PER_IMG = NUM_WIN_H * NUM_WIN_W

    HEAD_DIM = C // NUM_HEADS
    HEAD_DIM_PAD = ((HEAD_DIM + 15) // 16) * 16
    ATTN_SCALE = HEAD_DIM ** -0.5
    LOG2E = 1.4426950408889634
    MASK_VALUE = float(mask_value)
    LAYER_NORM_EPS = float(LN_EPS)
    SHIFT_SIZE = WINDOW // 2
    SHIFT_SPLIT = WINDOW - SHIFT_SIZE
    LN_TILE = 64

    QKV_BYTES = 3 * WINDOW_TOKENS * HEAD_DIM_PAD * 2
    WEIGHT_BYTES = 3 * HEAD_DIM_PAD * BLOCK_K * 2
    WOUT_TILE_BYTES = BLOCK_N * BLOCK_H * 2
    _smem = _device_smem_bytes()
    _BASE_BYTES = QKV_BYTES + WEIGHT_BYTES + WOUT_TILE_BYTES + 2 * WINDOW_TOKENS * 4
    _O_ALL_GROUP_BYTES = WINDOW_TOKENS * HEAD_DIM_PAD * 2

    if QKV_BYTES + _O_ALL_GROUP_BYTES > _smem:
        raise ValueError(f"Q1 window buffers exceed shared memory for C={C}, heads={NUM_HEADS}, W={WINDOW}.")
    GROUP_HEADS = _select_fused_group_heads(NUM_HEADS, _BASE_BYTES, _O_ALL_GROUP_BYTES, _smem)
    NUM_GROUPS = NUM_HEADS // GROUP_HEADS
    GROUP_K = GROUP_HEADS * HEAD_DIM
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

    @T.macro
    def flush_group_outproj(
        group_id: T.int32,
        b: T.int32,
        win_h: T.int32,
        win_w: T.int32,
        shift_offset: T.int32,
        X: T.Buffer,
        Wout: T.Buffer,
        Bout: T.Buffer,
        O: T.Buffer,
        O_all_s: T.Buffer,
        Wout_s: T.Buffer,
        OutProj_frag: T.Buffer,
    ):
        for no in T.serial(T.ceildiv(C, BLOCK_N)):
            T.clear(OutProj_frag)
            for ho in T.Pipelined(T.ceildiv(GROUP_K, BLOCK_H), num_stages=OUT_PROJ_PIPELINE_STAGES):
                for n, h in T.Parallel(BLOCK_N, BLOCK_H):
                    out_c = no * BLOCK_N + n
                    in_c = ho * BLOCK_H + h
                    if out_c < C and in_c < GROUP_K:
                        Wout_s[n, h] = Wout[out_c, group_id * GROUP_K + in_c]
                    else:
                        Wout_s[n, h] = T.cast(0, dtype)
                T.gemm(
                    O_all_s[:, ho * BLOCK_H:(ho + 1) * BLOCK_H],
                    Wout_s,
                    OutProj_frag,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )
            for i, n in T.Parallel(WINDOW_TOKENS, BLOCK_N):
                out_c = no * BLOCK_N + n
                if out_c < C:
                    local_h = i // WINDOW_W
                    local_w = i - local_h * WINDOW_W
                    gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                    gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                    if group_id == NUM_GROUPS - 1:
                        y_final = T.cast(OutProj_frag[i, n], accum_dtype)
                        if NUM_GROUPS > 1:
                            y_final = y_final + T.cast(O[b, gh, gw, out_c], accum_dtype)
                        O[b, gh, gw, out_c] = T.cast(y_final, dtype) + Bout[out_c] + X[b, gh, gw, out_c]
                    elif group_id == 0:
                        O[b, gh, gw, out_c] = T.cast(OutProj_frag[i, n], dtype)
                    else:
                        O[b, gh, gw, out_c] = T.cast(
                            T.cast(O[b, gh, gw, out_c], accum_dtype) + OutProj_frag[i, n],
                            dtype,
                        )

    @T.prim_func
    def main(
        X: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
        Wqkv: T.Tensor((3 * C, C), dtype),
        Bqkv: T.Tensor((3 * C,), dtype),
        Wout: T.Tensor((C, C), dtype),
        Bout: T.Tensor((C,), dtype),
        SwinRelPosBias: T.Tensor((NUM_HEADS, WINDOW_TOKENS, WINDOW_TOKENS), dtype),
        QKVLNGammaSum: T.Tensor((3 * C,), T.float32),
        QKVLNBetaSum: T.Tensor((3 * C,), T.float32),
        ShiftEnabled: T.Tensor((1,), "int32"),
        O: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
    ):
        B_rt = X.shape[0]
        with T.Kernel(B_rt * WINDOWS_PER_IMG, threads=THREADS) as bw:
            X_frag = T.alloc_fragment((ATTN_BLOCK, BLOCK_K), dtype)
            x_sum = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype)
            x_sumsq = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype)
            x_mean = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype) if NUM_ATTN_BLOCKS == 1 else None
            x_rstd = T.alloc_fragment((WINDOW_TOKENS,), accum_dtype) if NUM_ATTN_BLOCKS == 1 else None
            x_sum_s = T.alloc_shared((WINDOW_TOKENS,), accum_dtype)
            x_sumsq_s = T.alloc_shared((WINDOW_TOKENS,), accum_dtype)

            Wq_s = T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            Wk_s = T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            Wv_s = T.alloc_shared((HEAD_DIM_PAD, BLOCK_K), dtype)
            LN_frag = T.alloc_fragment((WINDOW_TOKENS, LN_TILE), accum_dtype)

            Q_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            K_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            V_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)

            Q_s = T.alloc_shared((NUM_ATTN_BLOCKS, ATTN_BLOCK, HEAD_DIM_PAD), dtype)
            K_s = T.alloc_shared((NUM_ATTN_BLOCKS, ATTN_BLOCK, HEAD_DIM_PAD), dtype)
            V_s = T.alloc_shared((NUM_ATTN_BLOCKS, ATTN_BLOCK, HEAD_DIM_PAD), dtype)

            S_frag = T.alloc_fragment((ATTN_BLOCK, ATTN_BLOCK), accum_dtype)
            P_frag = T.alloc_fragment((ATTN_BLOCK, ATTN_BLOCK), dtype)
            O_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            O_head_cast = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), dtype)

            GROUP_K_PAD = ((GROUP_K + BLOCK_H - 1) // BLOCK_H) * BLOCK_H
            O_all_s = T.alloc_shared((WINDOW_TOKENS, GROUP_K_PAD), dtype)
            Wout_s = T.alloc_shared((BLOCK_N, BLOCK_H), dtype)
            OutProj_frag = T.alloc_fragment((WINDOW_TOKENS, BLOCK_N), accum_dtype)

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
            b = bw // WINDOWS_PER_IMG
            win_flat = bw - b * WINDOWS_PER_IMG
            win_h = win_flat // NUM_WIN_W
            win_w = win_flat - win_h * NUM_WIN_W

            if GROUP_K_PAD > GROUP_K:
                for i, c in T.Parallel(WINDOW_TOKENS, GROUP_K_PAD - GROUP_K):
                    O_all_s[i, GROUP_K + c] = T.cast(0, dtype)

            T.clear(x_sum)
            T.clear(x_sumsq)
            for ko in T.serial(T.ceildiv(C, LN_TILE)):
                for i, j in T.Parallel(WINDOW_TOKENS, LN_TILE):
                    c_idx = ko * LN_TILE + j
                    local_h = i // WINDOW_W
                    local_w = i - local_h * WINDOW_W
                    gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                    gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                    LN_frag[i, j] = T.cast(X[b, gh, gw, c_idx], accum_dtype) if c_idx < C else T.cast(0, accum_dtype)
                T.reduce_sum(LN_frag, x_sum, dim=1, clear=False)
                for i, j in T.Parallel(WINDOW_TOKENS, LN_TILE):
                    LN_frag[i, j] = LN_frag[i, j] * LN_frag[i, j]
                T.reduce_sum(LN_frag, x_sumsq, dim=1, clear=False)

            T.copy(x_sum, x_sum_s)
            T.copy(x_sumsq, x_sumsq_s)
            if NUM_ATTN_BLOCKS == 1:
                for i in T.Parallel(WINDOW_TOKENS):
                    x_mean[i] = x_sum_s[i] / T.cast(C, accum_dtype)
                    x_var = x_sumsq_s[i] / T.cast(C, accum_dtype) - x_mean[i] * x_mean[i]
                    x_rstd[i] = T.rsqrt(x_var + T.cast(LAYER_NORM_EPS, accum_dtype))
            else:
                for i in T.Parallel(WINDOW_TOKENS):
                    x_mv = x_sum_s[i] / T.cast(C, accum_dtype)
                    x_var = x_sumsq_s[i] / T.cast(C, accum_dtype) - x_mv * x_mv
                    x_sum_s[i] = x_mv
                    x_sumsq_s[i] = T.rsqrt(x_var + T.cast(LAYER_NORM_EPS, accum_dtype))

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
                            gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                            gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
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
                            if NUM_ATTN_BLOCKS == 1:
                                xm = x_mean[i]
                                xr = x_rstd[i]
                            else:
                                token_idx = pb * ATTN_BLOCK + i
                                xm = x_sum_s[token_idx]
                                xr = x_sumsq_s[token_idx]
                            q_proj = (T.cast(Q_frag[i, d], accum_dtype) - xm * QKVLNGammaSum[0 * C + bh * HEAD_DIM + d]) * xr + QKVLNBetaSum[0 * C + bh * HEAD_DIM + d] + T.cast(Q_bias[d], accum_dtype)
                            k_proj = (T.cast(K_frag[i, d], accum_dtype) - xm * QKVLNGammaSum[1 * C + bh * HEAD_DIM + d]) * xr + QKVLNBetaSum[1 * C + bh * HEAD_DIM + d] + T.cast(K_bias[d], accum_dtype)
                            v_proj = (T.cast(V_frag[i, d], accum_dtype) - xm * QKVLNGammaSum[2 * C + bh * HEAD_DIM + d]) * xr + QKVLNBetaSum[2 * C + bh * HEAD_DIM + d] + T.cast(V_bias[d], accum_dtype)
                            Q_s[pb, i, d] = T.cast(q_proj * T.cast(ATTN_SCALE, accum_dtype), dtype)
                            K_s[pb, i, d] = T.cast(k_proj, dtype)
                            V_s[pb, i, d] = T.cast(v_proj, dtype)
                        else:
                            Q_s[pb, i, d] = T.cast(0, dtype)
                            K_s[pb, i, d] = T.cast(0, dtype)
                            V_s[pb, i, d] = T.cast(0, dtype)

                for qb in T.serial(NUM_ATTN_BLOCKS):
                    T.clear(S_frag)
                    T.gemm(Q_s[qb, :, :], K_s[0, :, :], S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    add_swin_bias_and_mask(S_frag, SwinRelPosBias, bh, qb * ATTN_BLOCK, 0, shift_enabled, win_h, win_w)
                    T.fill(row_max, -T.infinity(accum_dtype))
                    T.reduce_max(S_frag, row_max, dim=1, clear=False)
                    for i, j in T.Parallel(ATTN_BLOCK, ATTN_BLOCK):
                        S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)
                    T.clear(row_sum)
                    T.reduce_sum(S_frag, row_sum, dim=1, clear=False)
                    T.copy(S_frag, P_frag)
                    T.clear(O_frag)
                    T.gemm(P_frag, V_s[0, :, :], O_frag, policy=T.GemmWarpPolicy.FullRow)

                    for kb in T.serial(1, NUM_ATTN_BLOCKS):
                        T.clear(S_frag)
                        T.gemm(Q_s[qb, :, :], K_s[kb, :, :], S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        add_swin_bias_and_mask(S_frag, SwinRelPosBias, bh, qb * ATTN_BLOCK, kb * ATTN_BLOCK, shift_enabled, win_h, win_w)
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
                        T.gemm(P_frag, V_s[kb, :, :], O_frag, policy=T.GemmWarpPolicy.FullRow)

                    for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                        O_frag[i, d] = O_frag[i, d] / row_sum[i]
                    T.copy(O_frag, O_head_cast)

                    for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                        q_idx = qb * ATTN_BLOCK + i
                        if d < HEAD_DIM:
                            O_all_s[q_idx, (bh % GROUP_HEADS) * HEAD_DIM + d] = O_head_cast[i, d]

                if NUM_GROUPS > 1 and (bh + 1) % GROUP_HEADS == 0:
                    flush_group_outproj(
                        bh // GROUP_HEADS, b, win_h, win_w, shift_offset,
                        X, Wout, Bout, O, O_all_s, Wout_s, OutProj_frag,
                    )

            if NUM_GROUPS == 1:
                flush_group_outproj(
                    0, b, win_h, win_w, shift_offset,
                    X, Wout, Bout, O, O_all_s, Wout_s, OutProj_frag,
                )

    return main


def make_q1_kernel(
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
    assert FEATURE_H % WINDOW == 0
    assert FEATURE_W % WINDOW == 0
    assert C % NUM_HEADS == 0
    assert (WINDOW * WINDOW) % 64 == 0
    HEAD_DIM = C // NUM_HEADS
    HEAD_DIM_PAD = ((HEAD_DIM + 15) // 16) * 16
    if HEAD_DIM_PAD == HEAD_DIM:
        assert C % BLOCK_K == 0
        assert C % BLOCK_N == 0
        assert C % BLOCK_H == 0
    else:
        assert BLOCK_K % 16 == 0 and BLOCK_N % 16 == 0 and BLOCK_H % 16 == 0

    _smem = device_smem_bytes()
    _w_rows = max(HEAD_DIM_PAD, BLOCK_N)
    _w_cols = max(BLOCK_K, HEAD_DIM_PAD)
    _frag_out = (NUM_HEADS <= 4 and HEAD_DIM_PAD <= 64)
    _o_bytes = 0 if _frag_out else (NUM_HEADS * 64 * HEAD_DIM_PAD * 2)
    _kv_bytes = 64 * max(HEAD_DIM_PAD, BLOCK_N) * 2
    _slot_bytes = _w_rows * _w_cols * 2
    _min_smem = 64 * BLOCK_K * 2 + _o_bytes + _kv_bytes + _slot_bytes + 2048
    if (
        WINDOW == 8
        and HEAD_DIM_PAD <= 64
        and accum_dtype == "float32"
        and dtype in ("float16", "bfloat16")
        and THREADS == 128
        and NUM_STAGES == 1
        and HEAD_PIPELINE_STAGES == 1
        and _min_smem <= _smem
    ):
        return _make_q1_w8_streaming(
            FEATURE_H=FEATURE_H,
            FEATURE_W=FEATURE_W,
            C=C,
            NUM_HEADS=NUM_HEADS,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
            LN_EPS=LN_EPS,
            dtype=dtype,
            accum_dtype=accum_dtype,
            mask_value=mask_value,
        )

    return _make_q1_general(
        FEATURE_H=FEATURE_H,
        FEATURE_W=FEATURE_W,
        C=C,
        NUM_HEADS=NUM_HEADS,
        WINDOW=WINDOW,
        BLOCK_K=BLOCK_K,
        BLOCK_N=BLOCK_N,
        BLOCK_H=BLOCK_H,
        THREADS=THREADS,
        NUM_STAGES=NUM_STAGES,
        HEAD_PIPELINE_STAGES=HEAD_PIPELINE_STAGES,
        OUT_PROJ_PIPELINE_STAGES=OUT_PROJ_PIPELINE_STAGES,
        LN_EPS=LN_EPS,
        dtype=dtype,
        accum_dtype=accum_dtype,
        mask_value=mask_value,
    )


__all__ = ["make_q1_kernel"]

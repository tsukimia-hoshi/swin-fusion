"""Swin attention quadrant Q4 with an eager Torch stage-A and TileLang stage-B."""

import torch
import tilelang
import tilelang.language as T

try:
    from ._common import AttentionOutputKernel, L2ChunkMixin, _TILELANG_PASS_CONFIGS, dynamic_symbol, make_add_swin_bias_and_mask
except ImportError:
    from _common import AttentionOutputKernel, L2ChunkMixin, _TILELANG_PASS_CONFIGS, dynamic_symbol, make_add_swin_bias_and_mask


@tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
def make_q4_attention_only(
    FEATURE_H,
    FEATURE_W,
    C,
    NUM_HEADS,
    WINDOW=8,
    THREADS=128,
    dtype="float16",
    accum_dtype="float32",
    mask_value=-100.0,
):
    """One CTA owns one (window, 64-token query block, head)."""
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
    ATTN_SCALE = HEAD_DIM ** -0.5
    LOG2E = 1.4426950408889634
    MASK_VALUE = float(mask_value)
    SHIFT_SIZE = WINDOW // 2
    SHIFT_SPLIT = WINDOW - SHIFT_SIZE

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
        QKVIn: T.Tensor((BATCH, FEATURE_H, FEATURE_W, 3 * C), dtype),
        SwinRelPosBias: T.Tensor((NUM_HEADS, WINDOW_TOKENS, WINDOW_TOKENS), dtype),
        ShiftEnabled: T.Tensor((1,), "int32"),
        O: T.Tensor((BATCH, FEATURE_H, FEATURE_W, C), dtype),
    ):
        B_rt = QKVIn.shape[0]
        with T.Kernel(
            B_rt * WINDOWS_PER_IMG * NUM_ATTN_BLOCKS * NUM_HEADS,
            threads=THREADS,
        ) as bw:
            Q_s = T.alloc_shared((ATTN_BLOCK, HEAD_DIM_PAD), dtype)
            K_s = T.alloc_shared((64, HEAD_DIM_PAD), dtype)
            V_s = T.alloc_shared((64, HEAD_DIM_PAD), dtype)

            S_frag = T.alloc_fragment((ATTN_BLOCK, 64), accum_dtype)
            P_frag = T.alloc_fragment((ATTN_BLOCK, 64), dtype)
            O_frag = T.alloc_fragment((ATTN_BLOCK, HEAD_DIM_PAD), accum_dtype)
            row_max = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_max_prev = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_scale = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_sum = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)
            row_sum_tile = T.alloc_fragment((ATTN_BLOCK,), accum_dtype)

            shift_enabled = ShiftEnabled[0]
            shift_offset = shift_enabled * SHIFT_SIZE

            units_per_batch = WINDOWS_PER_IMG * NUM_ATTN_BLOCKS * NUM_HEADS
            b = bw // units_per_batch
            rem = bw - b * units_per_batch
            win_flat = rem // (NUM_ATTN_BLOCKS * NUM_HEADS)
            rem_q = rem - win_flat * NUM_ATTN_BLOCKS * NUM_HEADS
            qb = rem_q // NUM_HEADS
            bh = rem_q - qb * NUM_HEADS
            win_h = win_flat // NUM_WIN_W
            win_w = win_flat - win_h * NUM_WIN_W

            if NUM_ATTN_BLOCKS == 1:
                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        local_h = i // WINDOW_W
                        local_w = i - local_h * WINDOW_W
                        gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                        gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                        c = bh * HEAD_DIM + d
                        Q_s[i, d] = T.cast(T.cast(QKVIn[b, gh, gw, c], accum_dtype) * T.cast(ATTN_SCALE, accum_dtype), dtype)
                        K_s[i, d] = QKVIn[b, gh, gw, C + c]
                        V_s[i, d] = QKVIn[b, gh, gw, 2 * C + c]
                    else:
                        Q_s[i, d] = T.cast(0, dtype)
                        K_s[i, d] = T.cast(0, dtype)
                        V_s[i, d] = T.cast(0, dtype)
            else:
                for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        token_idx = qb * ATTN_BLOCK + i
                        local_h = token_idx // WINDOW_W
                        local_w = token_idx - local_h * WINDOW_W
                        gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                        gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                        Q_s[i, d] = T.cast(
                            T.cast(QKVIn[b, gh, gw, bh * HEAD_DIM + d], accum_dtype)
                            * T.cast(ATTN_SCALE, accum_dtype),
                            dtype,
                        )
                    else:
                        Q_s[i, d] = T.cast(0, dtype)

                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        local_h = i // WINDOW_W
                        local_w = i - local_h * WINDOW_W
                        gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                        gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                        K_s[i, d] = QKVIn[b, gh, gw, 1 * C + bh * HEAD_DIM + d]
                        V_s[i, d] = QKVIn[b, gh, gw, 2 * C + bh * HEAD_DIM + d]
                    else:
                        K_s[i, d] = T.cast(0, dtype)
                        V_s[i, d] = T.cast(0, dtype)

            T.clear(S_frag)
            T.gemm(
                Q_s,
                K_s,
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
            for i, j in T.Parallel(ATTN_BLOCK, 64):
                S_frag[i, j] = T.exp2((S_frag[i, j] - row_max[i]) * LOG2E)
            T.clear(row_sum)
            T.reduce_sum(S_frag, row_sum, dim=1, clear=False)
            T.copy(S_frag, P_frag)
            T.clear(O_frag)
            T.gemm(
                P_frag,
                V_s,
                O_frag,
                policy=T.GemmWarpPolicy.FullRow,
            )

            for kb in T.serial(1, NUM_ATTN_BLOCKS):
                for i, d in T.Parallel(64, HEAD_DIM_PAD):
                    if d < HEAD_DIM:
                        token_idx = kb * ATTN_BLOCK + i
                        local_h = token_idx // WINDOW_W
                        local_w = token_idx - local_h * WINDOW_W
                        gh = (win_h * WINDOW_H + local_h + shift_offset) % FEATURE_H
                        gw = (win_w * WINDOW_W + local_w + shift_offset) % FEATURE_W
                        K_s[i, d] = QKVIn[b, gh, gw, 1 * C + bh * HEAD_DIM + d]
                        V_s[i, d] = QKVIn[b, gh, gw, 2 * C + bh * HEAD_DIM + d]
                    else:
                        K_s[i, d] = T.cast(0, dtype)
                        V_s[i, d] = T.cast(0, dtype)

                T.clear(S_frag)
                T.gemm(
                    Q_s,
                    K_s,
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

                for i, j in T.Parallel(ATTN_BLOCK, 64):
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
                    V_s,
                    O_frag,
                    policy=T.GemmWarpPolicy.FullRow,
                )

            for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                O_frag[i, d] = O_frag[i, d] / row_sum[i]

            for i, d in T.Parallel(ATTN_BLOCK, HEAD_DIM_PAD):
                token_idx = qb * ATTN_BLOCK + i
                out_c = bh * HEAD_DIM + d
                if d < HEAD_DIM:
                    local_h = token_idx // WINDOW_W
                    local_w = token_idx - local_h * WINDOW_W
                    base_h = win_h * WINDOW_H + local_h
                    base_w = win_w * WINDOW_W + local_w
                    gh = (base_h + shift_offset) % FEATURE_H
                    gw = (base_w + shift_offset) % FEATURE_W
                    O[b, gh, gw, out_c] = T.cast(O_frag[i, d], dtype)

    return main


class _Q4PipelineKernel(L2ChunkMixin):
    """Eager LN/QKV followed by TileLang attention."""

    def __init__(
        self,
        kernel_b,
        tokens_per_img: int,
        ln_eps: float,
    ):
        self.kernel_b = kernel_b
        self.tokens_per_img = tokens_per_img
        self.ln_eps = ln_eps
        self._init_l2_chunking()

    def __call__(self, x, wqkv, bqkv, rel_bias, norm_a, norm_b, shift_flag, out):
        for xs, outs in self._batch_chunks(x, out):
            normalized = torch.nn.functional.layer_norm(
                xs, (xs.shape[-1],), norm_a, norm_b, self.ln_eps
            )
            qkv = torch.nn.functional.linear(normalized, wqkv, bqkv)
            self.kernel_b(qkv, rel_bias, shift_flag, outs)
        return out


def make_q4_kernel(*, FEATURE_H, FEATURE_W, C, NUM_HEADS, WINDOW=8, **kwargs):
    b_keys = {"THREADS", "dtype", "accum_dtype", "mask_value"}
    kb = make_q4_attention_only(FEATURE_H, FEATURE_W, C, NUM_HEADS,
                                 WINDOW=WINDOW,
                                 **{k: v for k, v in kwargs.items() if k in b_keys})
    base = _Q4PipelineKernel(kb, tokens_per_img=FEATURE_H * FEATURE_W,
                             ln_eps=kwargs.get("LN_EPS", 1.0e-5))
    return AttentionOutputKernel(base, FEATURE_H, FEATURE_W)


__all__ = ["make_q4_kernel"]

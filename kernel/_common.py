"""Shared TileLang helpers and L2-chunking mixin for Swin attention kernels."""

import os
import torch
import tilelang.language as T


_TILELANG_PASS_CONFIGS = {
    "tl.enable_aggressive_shared_memory_merge": False,
    "tl.enable_fast_math": True,
}


def dynamic_symbol(name: str):
    try:
        return T.dyn[name]
    except Exception:
        return T.dynamic(name)


def supports_async_copy() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def device_smem_bytes() -> int:
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return int(
            getattr(props, "shared_memory_per_block_optin", 0)
            or getattr(props, "shared_memory_per_multiprocessor", 0)
            or 102400
        )
    except Exception:
        return 102400


def make_add_swin_bias_and_mask(
    *,
    num_win_h: int,
    num_win_w: int,
    window_w: int,
    attn_block: int,
    shift_split: int,
    mask_value: float,
    accum_dtype: str,
):
    """Build the @T.macro adding relative-position bias and shifted-window mask."""

    @T.macro
    def add_swin_bias_and_mask(
        S_frag: T.Buffer,
        rel_bias: T.Buffer,
        bh: T.int32,
        q_base: T.int32,
        kv_base: T.int32,
        shift_enabled: T.int32,
        win_h: T.int32,
        win_w: T.int32,
    ):
        if win_h == num_win_h - 1 or win_w == num_win_w - 1:
            for i, j in T.Parallel(attn_block, attn_block):
                q_idx = q_base + i
                kv_idx = kv_base + j
                q_h = q_idx // window_w
                q_w = q_idx - q_h * window_w
                kv_h = kv_idx // window_w
                kv_w = kv_idx - kv_h * window_w
                if (
                    (
                        win_h == num_win_h - 1
                        and (
                            (q_h < shift_split and kv_h >= shift_split)
                            or (q_h >= shift_split and kv_h < shift_split)
                        )
                    )
                    or (
                        win_w == num_win_w - 1
                        and (
                            (q_w < shift_split and kv_w >= shift_split)
                            or (q_w >= shift_split and kv_w < shift_split)
                        )
                    )
                ):
                    S_frag[i, j] = (
                        S_frag[i, j]
                        + rel_bias[bh, q_idx, kv_idx]
                        + T.cast(shift_enabled, accum_dtype) * T.float32(mask_value)
                    )
                else:
                    S_frag[i, j] = S_frag[i, j] + rel_bias[bh, q_idx, kv_idx]
        else:
            for i, j in T.Parallel(attn_block, attn_block):
                q_idx = q_base + i
                kv_idx = kv_base + j
                S_frag[i, j] = S_frag[i, j] + rel_bias[bh, q_idx, kv_idx]

    return add_swin_bias_and_mask


class L2ChunkMixin:
    """Shared L2-aware batch chunking policy for multi-kernel attention pipelines."""

    _L2_FALLBACK_BYTES = {
        (7, 5): 4 << 20,
        (8, 0): 40 << 20,
        (8, 6): 40 << 20,
        (8, 9): 48 << 20,
        (9, 0): 50 << 20,
    }
    DEFAULT_L2_CHUNK_FRACTION = 1.0
    DEFAULT_L2_CHUNK_MIN_RATIO = 1.5

    def _init_l2_chunking(self) -> None:
        self.l2_chunk_fraction = self.DEFAULT_L2_CHUNK_FRACTION
        self.l2_chunk_min_ratio = float(
            os.environ.get("SWIN_L2_CHUNK_MIN_RATIO", self.DEFAULT_L2_CHUNK_MIN_RATIO)
        )
        self.enable_l2_chunking = os.environ.get("SWIN_L2_CHUNK", "1") != "0"
        self._l2_override = os.environ.get("SWIN_L2_CHUNK_BYTES")
        self._l2_cache = {}
        self._chunk_cache = {}

    def _l2_bytes(self, device) -> int:
        if self._l2_override:
            try:
                return int(self._l2_override)
            except ValueError:
                pass
        cached = self._l2_cache.get(device)
        if cached is not None:
            return cached
        try:
            props = torch.cuda.get_device_properties(device)
            l2 = int(getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0)
            if l2 > 0:
                self._l2_cache[device] = l2
                return l2
        except Exception:
            pass
        try:
            capability = torch.cuda.get_device_capability(device)
            l2 = self._L2_FALLBACK_BYTES.get(capability, 40 << 20)
        except Exception:
            l2 = 40 << 20
        self._l2_cache[device] = l2
        return l2

    def _chunk_batch(self, B: int, per_img: int, device) -> int:
        budget = max(1, int(self._l2_bytes(device) * self.l2_chunk_fraction))
        total = B * per_img
        min_total = int(budget * self.l2_chunk_min_ratio)
        if per_img > budget or total <= budget or total < min_total:
            return B
        return max(1, min(B, budget // per_img))

    def _chunk_batch_if_enabled(self, B: int, per_img: int, device) -> int:
        if not self.enable_l2_chunking or B <= 1:
            return B
        key = (B, per_img, device)
        chunk = self._chunk_cache.get(key)
        if chunk is None:
            chunk = self._chunk_batch(B, per_img, device)
            self._chunk_cache[key] = chunk
        return chunk


    def _batch_chunks(self, x, out):
        batch, channels = x.shape[0], x.shape[-1]
        chunk = self._chunk_batch_if_enabled(
            batch, self.tokens_per_img * 3 * channels * 2, x.device
        )
        if chunk >= batch:
            yield x, out
        else:
            for start in range(0, batch, chunk):
                yield x[start:start + chunk], out[start:start + chunk]


class AttentionOutputKernel:
    """Apply the output projection to a cached attention buffer."""

    def __init__(self, base, feature_h, feature_w):
        self.base = base
        self.feature_h = int(feature_h)
        self.feature_w = int(feature_w)
        self._attn_buffers = {}

    @torch.no_grad()
    def __call__(self, x, wqkv, bqkv, wout, bout, rel_bias,
                 norm_a, norm_b, shift_flag, out):
        key = (x.shape[0], x.shape[-1], x.device, x.dtype)
        attn = self._attn_buffers.get(key)
        if attn is None:
            attn = torch.empty((key[0], self.feature_h, self.feature_w, key[1]),
                               device=x.device, dtype=x.dtype)
            self._attn_buffers[key] = attn
        self.base(x, wqkv, bqkv, rel_bias, norm_a, norm_b, shift_flag, attn)
        projected = torch.nn.functional.linear(attn, wout, bout)
        torch.add(projected, x, out=out)
        return out

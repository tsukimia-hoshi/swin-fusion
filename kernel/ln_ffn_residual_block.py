"""BLC LayerNorm, FFN and residual with native Swin weight layout."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any, Dict, Mapping, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

try:
    import tilelang
    import tilelang.language as T
except Exception:  # TileLang is optional until the TileLang path is used.
    tilelang = None
    T = None


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------


try:
    from ._runtime import DropPath, cache_tensor, dense_output, dtype_to_tilelang, finish_output, mark_cuda_graph_step, torch_compile_disable
except ImportError:
    from _runtime import DropPath, cache_tensor, dense_output, dtype_to_tilelang, finish_output, mark_cuda_graph_step, torch_compile_disable


def _first_divisor(n: int, preferred: Tuple[int, ...]) -> int:
    return next((v for v in preferred if n % v == 0), n)


@dataclass(frozen=True)
class TileLangFFNConfig:
    BLOCK_M: int = 64
    BLOCK_H: int = 64
    BLOCK_K: int = 64
    THREADS: int = 128
    NUM_STAGES: int = 1
    accum_dtype: str = "float32"

_ALLOWED_CFG_KEYS = {f.name for f in fields(TileLangFFNConfig)}


def normalize_tilelang_cfg(
    cfg: Optional[Union[TileLangFFNConfig, Mapping[str, Any]]],
    *,
    C: int,
    hidden_features: int,
    M: Optional[int] = None,
) -> TileLangFFNConfig:
    needs_pad = (C % 16 != 0) or (hidden_features % 16 != 0)
    if isinstance(cfg, TileLangFFNConfig):
        out = cfg
    else:
        data: Dict[str, Any] = {}
        if cfg is not None:
            unknown = set(cfg) - _ALLOWED_CFG_KEYS
            if unknown:
                raise ValueError(f"Unknown tilelang_cfg keys: {sorted(unknown)}")
            data.update(dict(cfg))

        block_m = _first_divisor(M, (64, 96, 128, 32)) if M is not None else 64
        if needs_pad:
            block_h = next((v for v in (64, 48, 32, 16) if hidden_features % v == 0), 64)
            defaults = TileLangFFNConfig(BLOCK_M=block_m, BLOCK_H=block_h, BLOCK_K=48)
        else:
            defaults = TileLangFFNConfig(
                BLOCK_M=block_m,
                BLOCK_H=_first_divisor(hidden_features, (64, 96, 128, 32, 16)),
                BLOCK_K=_first_divisor(C, (64, 48, 96, 32, 16)),
            )
        for k, v in defaults.__dict__.items():
            data.setdefault(k, v)
        out = TileLangFFNConfig(**data)

    if out.THREADS <= 0:
        raise ValueError("THREADS must be positive.")
    if out.NUM_STAGES <= 0:
        raise ValueError("NUM_STAGES must be positive.")

    if out.BLOCK_M <= 0 or (M is not None and M % out.BLOCK_M != 0):
        raise ValueError(f"BLOCK_M={out.BLOCK_M} must be a positive divisor of M={M}.")

    if needs_pad:
        for name in ("BLOCK_K", "BLOCK_H"):
            val = int(getattr(out, name))
            if val <= 0 or val % 16 != 0:
                raise ValueError(
                    f"{name}={val} must be a positive multiple of 16 for the padded FFN path "
                    f"(C={C}, hidden_features={hidden_features})."
                )
    else:
        for name, dim in (("BLOCK_K", C), ("BLOCK_H", hidden_features)):
            val = int(getattr(out, name))
            if val <= 0 or dim % val != 0:
                raise ValueError(f"{name}={val} must be a positive divisor of {dim}.")
        if out.BLOCK_K % 16 != 0 or out.BLOCK_H % 16 != 0:
            raise ValueError("BLOCK_K and BLOCK_H must be multiples of 16 for this TensorCore tiling scheme.")
    return out


_TILELANG_PASS_CONFIGS = {
    "tl.enable_aggressive_shared_memory_merge": True,
    "tl.enable_fast_math": True,
}


def _device_smem_optin_bytes() -> int:
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return int(
            getattr(props, "shared_memory_per_block_optin", 0)
            or getattr(props, "shared_memory_per_multiprocessor", 0)
            or 65536
        )
    except Exception:
        return 65536


def _supports_async_copy() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


if tilelang is not None:

    @tilelang.jit(pass_configs=_TILELANG_PASS_CONFIGS)
    def make_ln_ffn_residual_tilelang_swin_layout(
        M,
        C,
        HIDDEN,
        BLOCK_M=64,
        BLOCK_H=64,
        BLOCK_K=64,
        THREADS=128,
        NUM_STAGES=1,
        LN_EPS=1.0e-5,
        dtype="float16",
        accum_dtype="float32",
        use_tanh_gelu=False,
    ):
        """Unified fused HSF kernel with hardware-capacity-derived streaming.

        One kernel serves aligned and unaligned Swin shapes across SM75 and
        SM80+ GPUs.  Shared-memory caching of the input token tile (``CACHE_X``),
        double-buffered ``cp.async`` weight prefetch (``W_SLOTS``), and
        fragment-resident hidden activations (``FRAG_HIDDEN``) are derived
        directly from tensor geometry, TensorCore warp ownership, and the
        target device's shared-memory / async-copy capabilities.

        Parameters seen by the kernel:
          X:     (M, C)
          W1LN:  (HIDDEN, C) folded first-layer weight, native fc1 layout
          W2:    (C, HIDDEN) native fc2 layout
          Y:     (M, C)
        """
        BM = int(BLOCK_M)
        BH = int(BLOCK_H)
        BK = int(BLOCK_K)
        BN = BK
        THREADS = int(THREADS)
        assert M % BM == 0
        assert BM % 16 == 0 and BK % 16 == 0 and BH % 16 == 0
        assert THREADS % 32 == 0

        NK = (C + BK - 1) // BK
        NN = NK
        NH = (HIDDEN + BH - 1) // BH
        KO_LIST = list(range(NK))
        NN_LIST = list(range(NN))
        ALIGNED_C = (C % BK == 0)
        ALIGNED_H = (HIDDEN % BH == 0)

        LAYER_NORM_EPS = float(LN_EPS)
        USE_TANH_GELU = bool(use_tanh_gelu)

        # Keep hidden activations in register fragments whenever BM divides the
        # warp-row MMA tile count (16 * num_warps), matching FullRow ownership
        # across FC1 and FC2 without a shared-memory round-trip.
        FRAG_HIDDEN = (BM % (16 * (THREADS // 32)) == 0)
        GEMM_POLICY = T.GemmWarpPolicy.FullRow if FRAG_HIDDEN else T.GemmWarpPolicy.Square

        W_ROWS = max(BH, BN)
        W_COLS = max(BK, BH)
        elem_bytes = 2
        w_slot_bytes = W_ROWS * W_COLS * elem_bytes
        hid_s_bytes = 0 if FRAG_HIDDEN else (BM * BH * elem_bytes)
        stat_bytes = 2 * BM * 4
        x_one_bytes = BM * BK * elem_bytes
        x_all_bytes = NK * x_one_bytes
        smem_cap = max(49152, _device_smem_optin_bytes() - 4096)

        USE_ASYNC = _supports_async_copy() and ALIGNED_C and ALIGNED_H
        W_SLOTS = 2 if (USE_ASYNC and (x_one_bytes + 2 * w_slot_bytes + hid_s_bytes + stat_bytes) <= smem_cap) else 1
        CACHE_X = (x_all_bytes + W_SLOTS * w_slot_bytes + hid_s_bytes + stat_bytes) <= smem_cap
        STAGE_EPILOGUE = (W_ROWS >= BM and W_COLS >= BN)

        # LN_TILE must divide THREADS so partial T.reduce_sum lowers cleanly;
        # when CACHE_X is enabled, also divide BK so X_buf reads stay strictly in-bounds.
        _max_ln_tile = 64 if THREADS % 64 == 0 else (32 if THREADS % 32 == 0 else 16)
        LN_TILE = math.gcd(BK, _max_ln_tile) if CACHE_X else _max_ln_tile
        LN_SUB = (BK // LN_TILE) if CACHE_X else 1
        LN_ITERS = NK if CACHE_X else (C + LN_TILE - 1) // LN_TILE

        @T.macro
        def accum_ln_tile(LN_frag, x_sum, x_sumsq):
            T.reduce_sum(LN_frag, x_sum, dim=1, clear=False)
            for i, j in T.Parallel(BM, LN_TILE):
                LN_frag[i, j] = LN_frag[i, j] * LN_frag[i, j]
            T.reduce_sum(LN_frag, x_sumsq, dim=1, clear=False)

        @T.macro
        def load_w1(W1, W_s, slot, ho, ko):
            if USE_ASYNC:
                T.async_copy(
                    W1[ho * BH:(ho + 1) * BH, ko * BK:(ko + 1) * BK],
                    W_s[slot, 0:BH, 0:BK],
                )
            elif ALIGNED_H and ALIGNED_C:
                for h, k in T.Parallel(BH, BK):
                    W_s[slot, h, k] = W1[ho * BH + h, ko * BK + k]
            else:
                for h, k in T.Parallel(BH, BK):
                    hc = ho * BH + h
                    kc = ko * BK + k
                    W_s[slot, h, k] = W1[hc, kc] if (hc < HIDDEN and kc < C) else T.cast(0, dtype)

        @T.macro
        def load_w2(W2, W_s, slot, ho, no):
            if USE_ASYNC:
                T.async_copy(
                    W2[no * BN:(no + 1) * BN, ho * BH:(ho + 1) * BH],
                    W_s[slot, 0:BN, 0:BH],
                )
            elif ALIGNED_C and ALIGNED_H:
                for n, h in T.Parallel(BN, BH):
                    W_s[slot, n, h] = W2[no * BN + n, ho * BH + h]
            else:
                for n, h in T.Parallel(BN, BH):
                    nc = no * BN + n
                    hc = ho * BH + h
                    W_s[slot, n, h] = W2[nc, hc] if (nc < C and hc < HIDDEN) else T.cast(0, dtype)

        @T.macro
        def load_x_tile(X, X_buf, slot, by, ko):
            if ALIGNED_C:
                T.copy(X[by * BM:(by + 1) * BM, ko * BK:(ko + 1) * BK], X_buf[slot, :, :])
            else:
                for i, k in T.Parallel(BM, BK):
                    c_idx = ko * BK + k
                    X_buf[slot, i, k] = X[by * BM + i, c_idx] if c_idx < C else T.cast(0, dtype)

        @T.macro
        def w1_step(X, X_buf, W1LN, W2, W_s, Hid_f, by, ho, ko):
            x_slot = ko if CACHE_X else 0
            if USE_ASYNC and W_SLOTS == 2:
                T.ptx_wait_group(0)
                T.sync_threads()
                if not CACHE_X:
                    load_x_tile(X, X_buf, 0, by, ko)
                    T.sync_threads()
                if ko + 1 < NK:
                    load_w1(W1LN, W_s, (ko + 1) % 2, ho, ko + 1)
                else:
                    load_w2(W2, W_s, NK % 2, ho, 0)
                T.gemm(
                    X_buf[x_slot, :, :],
                    W_s[ko % 2, 0:BH, 0:BK],
                    Hid_f,
                    transpose_B=True,
                    policy=GEMM_POLICY,
                )
            else:
                T.sync_threads()
                if not CACHE_X:
                    load_x_tile(X, X_buf, 0, by, ko)
                load_w1(W1LN, W_s, 0, ho, ko)
                if USE_ASYNC:
                    T.ptx_wait_group(0)
                T.sync_threads()
                T.gemm(
                    X_buf[x_slot, :, :],
                    W_s[0, 0:BH, 0:BK],
                    Hid_f,
                    transpose_B=True,
                    policy=GEMM_POLICY,
                )

        @T.macro
        def hidden_epilogue(Hid_f, Hid_dst, x_mean, x_rstd, gamma_sum, beta_sum, B1, ho):
            for i, h in T.Parallel(BM, BH):
                c = ho * BH + h
                if ALIGNED_H or c < HIDDEN:
                    v = (
                        (T.cast(Hid_f[i, h], accum_dtype) - x_mean[i] * gamma_sum[c]) * x_rstd[i]
                        + beta_sum[c]
                        + T.cast(B1[c], accum_dtype)
                    )
                    if USE_TANH_GELU:
                        Hid_dst[i, h] = T.cast(
                            0.5 * v * (1.0 + T.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))),
                            dtype,
                        )
                    else:
                        Hid_dst[i, h] = T.cast(v * 0.5 * (1.0 + T.erf(v * 0.70710678118654752440)), dtype)
                else:
                    Hid_dst[i, h] = T.cast(0, dtype)

        @T.macro
        def w2_step(W1LN, W2, W_s, Hid_h, Hid_s, Yf, ho, no):
            if USE_ASYNC and W_SLOTS == 2:
                T.ptx_wait_group(0)
                T.sync_threads()
                if no + 1 < NN:
                    load_w2(W2, W_s, (NK + no + 1) % 2, ho, no + 1)
                elif ho + 1 < NH:
                    load_w1(W1LN, W_s, 0, ho + 1, 0)
                T.gemm(
                    Hid_h if FRAG_HIDDEN else Hid_s,
                    W_s[(NK + no) % 2, 0:BN, 0:BH],
                    Yf,
                    transpose_B=True,
                    policy=GEMM_POLICY,
                )
            else:
                T.sync_threads()
                load_w2(W2, W_s, 0, ho, no)
                if USE_ASYNC:
                    T.ptx_wait_group(0)
                T.sync_threads()
                T.gemm(
                    Hid_h if FRAG_HIDDEN else Hid_s,
                    W_s[0, 0:BN, 0:BH],
                    Yf,
                    transpose_B=True,
                    policy=GEMM_POLICY,
                )

        @T.macro
        def store_tile(X, X_buf, W_s, Yf, B2, Y, by, no):
            if STAGE_EPILOGUE:
                T.sync_threads()
                for i, n in T.Parallel(BM, BN):
                    c = no * BN + n
                    if ALIGNED_C or c < C:
                        res = X_buf[no, i, n] if CACHE_X else X[by * BM + i, c]
                        W_s[0, i, n] = T.cast(Yf[i, n], dtype) + B2[c] + res
                T.sync_threads()
                for i, n in T.Parallel(BM, BN):
                    c = no * BN + n
                    if ALIGNED_C or c < C:
                        Y[by * BM + i, c] = W_s[0, i, n]
            else:
                for i, n in T.Parallel(BM, BN):
                    c = no * BN + n
                    if ALIGNED_C or c < C:
                        res = X_buf[no, i, n] if CACHE_X else X[by * BM + i, c]
                        Y[by * BM + i, c] = T.cast(Yf[i, n], dtype) + B2[c] + res

        @T.prim_func
        def main(
            X: T.Tensor((M, C), dtype),
            W1LN: T.Tensor((HIDDEN, C), dtype),
            B1: T.Tensor((HIDDEN,), dtype),
            W1LNGammaSum: T.Tensor((HIDDEN,), T.float32),
            W1LNBetaSum: T.Tensor((HIDDEN,), T.float32),
            W2: T.Tensor((C, HIDDEN), dtype),
            B2: T.Tensor((C,), dtype),
            Y: T.Tensor((M, C), dtype),
        ):
            with T.Kernel(M // BM, threads=THREADS) as by:
                X_buf = T.alloc_shared((NK if CACHE_X else 1, BM, BK), dtype)
                W_s = T.alloc_shared((W_SLOTS, W_ROWS, W_COLS), dtype)
                Hid_s = None if FRAG_HIDDEN else T.alloc_shared((BM, BH), dtype)
                x_stat_s = T.alloc_shared((2, BM), accum_dtype)

                LN_frag = T.alloc_fragment((BM, LN_TILE), accum_dtype)
                x_sum = T.alloc_fragment((BM,), accum_dtype)
                x_sumsq = T.alloc_fragment((BM,), accum_dtype)
                x_mean = T.alloc_fragment((BM,), accum_dtype)
                x_rstd = T.alloc_fragment((BM,), accum_dtype)
                Hid_f = T.alloc_fragment((BM, BH), accum_dtype)
                Hid_h = T.alloc_fragment((BM, BH), dtype) if FRAG_HIDDEN else None
                Y_tiles = [T.alloc_fragment((BM, BN), accum_dtype) for _ in NN_LIST]

                if USE_ASYNC and W_SLOTS == 2:
                    load_w1(W1LN, W_s, 0, 0, 0)
                if CACHE_X:
                    for ko in T.serial(NK):
                        load_x_tile(X, X_buf, ko, by, ko)
                    T.sync_threads()

                T.clear(x_sum)
                T.clear(x_sumsq)
                if CACHE_X:
                    for ko in T.serial(NK):
                        if LN_SUB == 1:
                            for i, j in T.Parallel(BM, LN_TILE):
                                LN_frag[i, j] = T.cast(X_buf[ko, i, j], accum_dtype)
                            accum_ln_tile(LN_frag, x_sum, x_sumsq)
                        else:
                            for s in T.serial(LN_SUB):
                                for i, j in T.Parallel(BM, LN_TILE):
                                    LN_frag[i, j] = T.cast(X_buf[ko, i, s * LN_TILE + j], accum_dtype)
                                accum_ln_tile(LN_frag, x_sum, x_sumsq)
                else:
                    for ko in T.serial(LN_ITERS):
                        for i, j in T.Parallel(BM, LN_TILE):
                            c_idx = ko * LN_TILE + j
                            if c_idx < C:
                                LN_frag[i, j] = T.cast(X[by * BM + i, c_idx], accum_dtype)
                            else:
                                LN_frag[i, j] = T.cast(0, accum_dtype)
                        accum_ln_tile(LN_frag, x_sum, x_sumsq)

                T.copy(x_sum, x_stat_s[0, :])
                T.copy(x_sumsq, x_stat_s[1, :])
                for i in T.Parallel(BM):
                    xm = x_stat_s[0, i] / T.cast(C, accum_dtype)
                    x_mean[i] = xm
                    x_rstd[i] = T.rsqrt(
                        x_stat_s[1, i] / T.cast(C, accum_dtype) - xm * xm + T.cast(LAYER_NORM_EPS, accum_dtype)
                    )

                for no in NN_LIST:
                    T.clear(Y_tiles[no])
                for ho in T.serial(T.ceildiv(HIDDEN, BH)):
                    T.clear(Hid_f)
                    for ko in KO_LIST:
                        w1_step(X, X_buf, W1LN, W2, W_s, Hid_f, by, ho, ko)
                    hidden_epilogue(Hid_f, Hid_h if FRAG_HIDDEN else Hid_s, x_mean, x_rstd, W1LNGammaSum, W1LNBetaSum, B1, ho)
                    for no in NN_LIST:
                        w2_step(W1LN, W2, W_s, Hid_h, Hid_s, Y_tiles[no], ho, no)
                for no in NN_LIST:
                    store_tile(X, X_buf, W_s, Y_tiles[no], B2, Y, by, no)

        return main

else:

    def make_ln_ffn_residual_tilelang_swin_layout(*args, **kwargs):
        raise ImportError(
            "tilelang is not installed. Install tilelang or construct the module with enable_tilelang=False."
        )


# -----------------------------------------------------------------------------
# Module
# -----------------------------------------------------------------------------


class FusedLNFFNResidualBlock(nn.Module):
    """BLC FFN tail: PyTorch training and optional fused TileLang inference."""

    def __init__(
        self,
        dim: int,
        *,
        norm2: nn.Module,
        mlp_ratio: float = 4.0,
        dtype: Optional[torch.dtype] = torch.float16,
        device: Optional[Union[str, torch.device]] = None,
        ln_eps: float = 1.0e-5,
        drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU,
        enable_tilelang: bool = True,
        tilelang_cfg: Optional[Union[TileLangFFNConfig, Mapping[str, Any]]] = None,
        use_tanh_gelu: bool = False,
    ):
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")
        if mlp_ratio <= 0.0:
            raise ValueError("mlp_ratio must be positive.")

        self.dim = int(dim)
        self.mlp_ratio = float(mlp_ratio)
        self.hidden_features = int(self.dim * self.mlp_ratio)
        if self.hidden_features <= 0:
            raise ValueError("hidden_features must be positive.")

        self.ln_eps = float(ln_eps)
        self.enable_tilelang = bool(enable_tilelang)
        self.use_tanh_gelu = bool(use_tanh_gelu)

        self._block_m_explicit = isinstance(tilelang_cfg, TileLangFFNConfig) or (tilelang_cfg is not None and "BLOCK_M" in tilelang_cfg)
        self.tilelang_cfg = normalize_tilelang_cfg(
            tilelang_cfg,
            C=self.dim,
            hidden_features=self.hidden_features,
            M=None,
        )

        factory_kwargs = {"device": device, "dtype": dtype}

        # ``norm2`` is owned by the parent SwinTransformerBlock so the block's
        # state_dict exposes it as ``norm2.*`` (matching the original Swin block).
        # We hold an *unregistered* reference here so the torch LayerNorm call and
        # the LayerNorm-fold used by the TileLang path can read norm2's
        # weight/bias without creating a duplicate state_dict key under ``mlp.*``.
        # ``object.__setattr__`` bypasses nn.Module.__setattr__ so the module is
        # not auto-registered as a child of this submodule.
        object.__setattr__(self, "_norm2", norm2)

        # The MLP tail is flattened to top-level ``fc1``/``fc2`` (matching the
        # original Swin ``Mlp`` layout) so that, when this submodule is registered
        # as the block's ``mlp``, the state_dict keys are exactly ``mlp.fc1.*``
        # and ``mlp.fc2.*``. ``act`` and ``drop`` carry no parameters.
        self.fc1 = nn.Linear(self.dim, self.hidden_features, **factory_kwargs)
        self.act = nn.GELU(approximate="tanh") if self.use_tanh_gelu else act_layer()
        self.fc2 = nn.Linear(self.hidden_features, self.dim, **factory_kwargs)
        self.drop = nn.Dropout(drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        buffer_dtype = dtype if dtype is not None else torch.get_default_dtype()
        self.register_buffer(
            "_w1_ln_weight_cache",
            torch.empty((0,), device=device, dtype=buffer_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_w1_ln_gamma_sum_cache",
            torch.empty((0,), device=device, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_w1_ln_beta_sum_cache",
            torch.empty((0,), device=device, dtype=torch.float32),
            persistent=False,
        )

        self._tilelang_kernel_cache: Dict[Tuple[Any, ...], Any] = {}
        self._tilelang_cache_dirty = True

    @property
    def norm2(self) -> nn.Module:
        """The block's ``norm2`` LayerNorm (owned by the parent SwinTransformerBlock).

        Exposed under this name so the torch forward and the TileLang
        LayerNorm-fold read it exactly as before the refactor; it is an
        unregistered reference, so it never appears under ``mlp.*`` in the
        state_dict.
        """
        return self._norm2

    def _apply_mlp(self, x: torch.Tensor) -> torch.Tensor:
        """fc1 -> act -> drop -> fc2 -> drop, identical to the original Swin ``Mlp``."""
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, mlp_ratio={self.mlp_ratio}, hidden_features={self.hidden_features}, "
            f"enable_tilelang={self.enable_tilelang}, "
            f"ln_eps={self.ln_eps}, use_tanh_gelu={self.use_tanh_gelu}, "
            f"tilelang_cfg={self.tilelang_cfg}, weight_layout=swin_native"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if not mode:
            self.mark_tilelang_cache_dirty()
        return self

    def _apply(self, fn):
        super()._apply(fn)
        self._clear_runtime_tilelang_state()
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.mark_tilelang_cache_dirty()

    def _clear_runtime_tilelang_state(self) -> None:
        self._tilelang_kernel_cache = {}
        self._tilelang_cache_dirty = True

    def mark_tilelang_cache_dirty(self) -> None:
        self._tilelang_cache_dirty = True

    @torch.no_grad()
    def load_from_swin_transformer_block_(self, block: nn.Module) -> "FusedLNFFNResidualBlock":
        """Copy MLP weights from a standard SwinTransformerBlock.

        ``norm2`` is owned by the parent block and is copied there, not here.
        """
        self.fc1.load_state_dict(block.mlp.fc1.state_dict())
        self.fc2.load_state_dict(block.mlp.fc2.state_dict())
        self.mark_tilelang_cache_dirty()
        return self

    @torch.no_grad()
    def load_from_ffn_tail_(self, norm2: nn.Module, mlp: nn.Module) -> "FusedLNFFNResidualBlock":
        """Copy weights from standalone norm2 and mlp modules.

        ``norm2`` is owned by the parent block; only the MLP weights (``fc1``/
        ``fc2``) are copied here.
        """
        self.fc1.load_state_dict(mlp.fc1.state_dict())
        self.fc2.load_state_dict(mlp.fc2.state_dict())
        self.mark_tilelang_cache_dirty()
        return self

    def set_tilelang_cfg(self, cfg: Union[TileLangFFNConfig, Mapping[str, Any]]) -> None:
        self.tilelang_cfg = normalize_tilelang_cfg(cfg, C=self.dim, hidden_features=self.hidden_features, M=None)
        self._block_m_explicit = isinstance(cfg, TileLangFFNConfig) or "BLOCK_M" in cfg

    def set_tilelang_enabled(self, enabled: bool = True) -> None:
        self.enable_tilelang = bool(enabled)

    @torch.no_grad()
    def refresh_tilelang_weight_cache(self) -> None:
        """Public compatibility wrapper for refreshing the native-layout cache."""
        if not self.fc1.weight.is_floating_point():
            raise TypeError("MLP weights must be floating point tensors.")
        self._refresh_tilelang_tensor_cache(self.fc1.weight.dtype, self.fc1.weight.device)

    def forward(
        self,
        x: torch.Tensor,
        x_size: Optional[Tuple[int, int]] = None,
        *,
        out: Optional[torch.Tensor] = None,
        use_tilelang: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run the fused LN -> FFN -> residual block on BLC tensors.

        ``x_size`` is accepted for call-site compatibility with Swin-style blocks
        but is not used; the sequence length is always read from ``x.shape[1]``.
        """
        if x_size is not None:
            if x.dim() != 3:
                raise ValueError(f"Expected BLC input with rank 3, got shape {tuple(x.shape)}")
            H, W = x_size
            if int(H) * int(W) != x.shape[1]:
                raise ValueError(f"x_size={x_size} is incompatible with sequence length L={x.shape[1]}.")

        if x.dim() != 3:
            raise ValueError(f"Expected BLC input with rank 3, got shape {tuple(x.shape)}")
        if x.shape[-1] != self.dim:
            raise ValueError(f"Input channel C={x.shape[-1]} does not match module dim={self.dim}.")

        want_tilelang = self.enable_tilelang if use_tilelang is None else bool(use_tilelang)
        if (not self.training) and want_tilelang:
            return self._forward_tilelang_disabled(x, out=out)

        return self.forward_torch(x, out=out)

    def forward_torch(self, x: torch.Tensor, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pure PyTorch implementation with the same BLC interface as TileLang."""
        if x.dim() != 3:
            raise ValueError(f"Expected BLC input with rank 3, got shape {tuple(x.shape)}")
        if x.shape[-1] != self.dim:
            raise ValueError(f"Input channel C={x.shape[-1]} does not match module dim={self.dim}.")

        y = x + self.drop_path(self._apply_mlp(self.norm2(x)))
        if out is not None:
            if out.shape != y.shape:
                raise ValueError(f"out shape {tuple(out.shape)} must match input/output shape {tuple(y.shape)}.")
            if out.dtype != y.dtype or out.device != y.device:
                raise ValueError("out must have the same dtype and device as x.")
            out.copy_(y)
            return out
        return y

    @torch_compile_disable
    def _forward_tilelang_disabled(self, x: torch.Tensor, *, out: Optional[torch.Tensor]) -> torch.Tensor:
        if tilelang is None:
            raise ImportError("tilelang is not installed. Set enable_tilelang=False to use the PyTorch eval path.")
        if not x.is_cuda:
            raise RuntimeError("TileLang path requires a CUDA input tensor. Set use_tilelang=False for CPU.")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError(f"TileLang path requires fp16/bf16 input, got {x.dtype}.")
        if x.dtype != self.fc1.weight.dtype:
            raise TypeError(f"TileLang path requires input dtype {self.fc1.weight.dtype}, got {x.dtype}.")
        if x.device != self.fc1.weight.device:
            raise RuntimeError(f"Input device {x.device} differs from parameter device {self.fc1.weight.device}.")
        if not self.fc2.weight.is_contiguous():
            raise RuntimeError("TileLang path expects native mlp.fc2.weight to be contiguous.")
        if not isinstance(self.act, nn.GELU):
            raise RuntimeError("TileLang path supports nn.GELU only; use enable_tilelang=False for custom activations.")

        B, L, C = x.shape
        M = B * L
        kernel = self._select_or_compile_tilelang_kernel(M, x.dtype)

        if (
            self._tilelang_cache_dirty
            or self._w1_ln_weight_cache.numel() == 0
            or self._w1_ln_gamma_sum_cache.numel() == 0
            or self._w1_ln_beta_sum_cache.numel() == 0
        ):
            self._refresh_tilelang_tensor_cache(x.dtype, x.device)

        x_2d = x.contiguous().view(M, C)
        dst = dense_output(x, out)

        mark_cuda_graph_step()
        kernel(
            x_2d,
            self._w1_ln_weight_cache,
            self.fc1.bias,
            self._w1_ln_gamma_sum_cache,
            self._w1_ln_beta_sum_cache,
            self.fc2.weight,
            self.fc2.bias,
            dst.view(M, C),
        )

        return finish_output(dst, out)

    def _normalize_cfg_for_runtime(self, M: int) -> TileLangFFNConfig:
        cfg = self.tilelang_cfg
        if not self._block_m_explicit and M % cfg.BLOCK_M:
            cfg = replace(cfg, BLOCK_M=_first_divisor(M, (64, 96, 128, 32)))
        return normalize_tilelang_cfg(cfg, C=self.dim, hidden_features=self.hidden_features, M=M)

    def _select_or_compile_tilelang_kernel(self, M: int, dtype: torch.dtype):
        key = (M, dtype, self.tilelang_cfg, self._block_m_explicit,
               self.ln_eps, self.use_tanh_gelu)
        kernel = self._tilelang_kernel_cache.get(key)
        if kernel is None:
            cfg = self._normalize_cfg_for_runtime(M)
            kernel = self._compile_candidate_kernel(M, dtype, cfg)
            self._tilelang_kernel_cache[key] = kernel
        return kernel

    def _compile_candidate_kernel(self, M: int, dtype: torch.dtype, cfg: TileLangFFNConfig):
        return make_ln_ffn_residual_tilelang_swin_layout(
            M=int(M),
            C=self.dim,
            HIDDEN=self.hidden_features,
            LN_EPS=self.ln_eps,
            dtype=dtype_to_tilelang(dtype),
            use_tanh_gelu=self.use_tanh_gelu,
            **vars(cfg),
        )

    @torch.no_grad()
    def _refresh_tilelang_tensor_cache(self, dtype: torch.dtype, device: torch.device) -> None:
        w1_f32 = self.fc1.weight.detach().to(device=device, dtype=torch.float32).contiguous()
        ln_weight = getattr(self.norm2, "weight", None)
        ln_bias = getattr(self.norm2, "bias", None)
        if ln_weight is None:
            ln_weight_f32 = torch.ones((1, self.dim), device=device, dtype=torch.float32)
        else:
            ln_weight_f32 = ln_weight.detach().to(device=device, dtype=torch.float32).view(1, self.dim)
        if ln_bias is None:
            ln_bias_f32 = torch.zeros((1, self.dim), device=device, dtype=torch.float32)
        else:
            ln_bias_f32 = ln_bias.detach().to(device=device, dtype=torch.float32).view(1, self.dim)

        w1_ln_weight_f32 = w1_f32 * ln_weight_f32
        w1_ln_beta_f32 = w1_f32 * ln_bias_f32

        cache_tensor(self, "_w1_ln_weight_cache", w1_ln_weight_f32, dtype)
        cache_tensor(self, "_w1_ln_gamma_sum_cache", w1_ln_weight_f32.sum(dim=1), torch.float32)
        cache_tensor(self, "_w1_ln_beta_sum_cache", w1_ln_beta_f32.sum(dim=1), torch.float32)
        self._tilelang_cache_dirty = False

__all__ = [
    "FusedLNFFNResidualBlock",
    "TileLangFFNConfig",
    "normalize_tilelang_cfg",
    "make_ln_ffn_residual_tilelang_swin_layout",
]

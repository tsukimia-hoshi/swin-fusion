"""Swin attention: PyTorch reference and selector-directed Q1-Q4 inference."""
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn

if __package__:
    from ._runtime import (DropPath, cache_tensor, dense_output, dtype_to_tilelang,
                           finish_output, mark_cuda_graph_step, torch_compile_disable)
else:
    from _runtime import (DropPath, cache_tensor, dense_output, dtype_to_tilelang,
                          finish_output, mark_cuda_graph_step, torch_compile_disable)


def _window_partition_bhwc(x: torch.Tensor, window: int) -> torch.Tensor:
    B, H, W, C = x.shape
    return (
        x.view(B, H // window, window, W // window, window, C)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(-1, window * window, C)
    )


def _window_reverse_bhwc(x_windows: torch.Tensor, window: int, H: int, W: int) -> torch.Tensor:
    NW, N, C = x_windows.shape
    B = NW // ((H // window) * (W // window))
    return (
        x_windows.view(B, H // window, W // window, window, window, C)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(B, H, W, C)
    )


@dataclass(frozen=True)
class TileLangSwinConfig:
    BLOCK_K: int = 64
    BLOCK_N: int = 64
    BLOCK_H: int = 64
    THREADS: int = 128
    NUM_STAGES: int = 1
    HEAD_PIPELINE_STAGES: int = 1
    OUT_PROJ_PIPELINE_STAGES: int = 2
    accum_dtype: str = "float32"



def normalize_tilelang_cfg(cfg, *, C: int, head_dim: Optional[int] = None) -> TileLangSwinConfig:
    padded = head_dim is not None and head_dim % 16 != 0
    if not isinstance(cfg, TileLangSwinConfig):
        # Pick projection tiles against the stored (possibly head-padded) width.
        width = C // head_dim * ((head_dim + 15) // 16 * 16) if padded else C
        preferred = (32, 48, 16) if padded else (32, 48, 64) if C == 96 else (64, 48, 32)
        block = next((v for v in preferred if width % v == 0), width)
        cfg = replace(TileLangSwinConfig(BLOCK_K=block, BLOCK_N=block, BLOCK_H=block), **(cfg or {}))
    for name in ("BLOCK_K", "BLOCK_N", "BLOCK_H"):
        val = getattr(cfg, name)
        if val <= 0 or (val % 16 if padded else C % val):
            raise ValueError(f"{name}={val} is incompatible with C={C}, head_dim={head_dim}.")
    if cfg.THREADS <= 0:
        raise ValueError("THREADS must be positive.")
    return cfg


class FusedShiftedSwinWindowAttention(nn.Module):
    """BHWC attention with an explicit quadrant and fixed compilation tiles."""

    def __init__(
        self,
        dim: int,
        *,
        norm1: nn.Module,
        window_size: int = 8,
        num_heads: int = 1,
        quadrant: int = 1,
        dtype: torch.dtype = torch.float16,
        device: Optional[Union[str, torch.device]] = None,
        ln_eps: float = 1.0e-5,
        mask_value: float = -100.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        enable_tilelang: bool = True,
        tilelang_cfg: Optional[Union[TileLangSwinConfig, Mapping[str, Any]]] = None,
        use_shift_window: bool = False,
    ):
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(f"num_heads={num_heads} must divide dim={dim}.")
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        try:
            quadrant = int(quadrant)
        except (TypeError, ValueError) as exc:
            raise ValueError("quadrant must be an integer from 1 to 4.") from exc
        if quadrant not in (1, 2, 3, 4):
            raise ValueError(f"quadrant={quadrant} must be one of 1, 2, 3, or 4.")

        self.dim = int(dim)
        self.window_size = int(window_size)
        self.num_heads = int(num_heads)
        self.quadrant = quadrant
        self.head_dim = self.dim // self.num_heads
        self.attn_scale = self.head_dim ** -0.5
        self.ln_eps = float(ln_eps)
        self.mask_value = float(mask_value)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.enable_tilelang = bool(enable_tilelang)
        self.use_shift_window = bool(use_shift_window)

        self.tilelang_cfg = normalize_tilelang_cfg(tilelang_cfg, C=self.dim, head_dim=self.head_dim)
        factory_kwargs = {"device": device, "dtype": dtype}

        # Parent owns norm1 and its checkpoint keys.
        object.__setattr__(self, "_norm1", norm1)

        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True, **factory_kwargs)
        self.proj = nn.Linear(self.dim, self.dim, bias=True, **factory_kwargs)

        rel_table_shape = (
            (2 * self.window_size - 1) * (2 * self.window_size - 1),
            self.num_heads,
        )
        self.relative_position_bias_table = nn.Parameter(torch.zeros(rel_table_shape, **factory_kwargs))

        # Persistent (matches the original WindowAttention, whose checkpoint key
        # is ``attn.relative_position_index``) so original Swin weights load
        # directly into this submodule with no remapping.
        self.register_buffer(
            "relative_position_index",
            self._build_relative_position_index(self.window_size, device=device),
            persistent=True,
        )
        for name in ("_rel_pos_bias_cache", "_qkv_ln_gamma_sum_cache", "_qkv_ln_beta_sum_cache", "_packed_qkv"):
            self.register_buffer(name, None, persistent=False)
        self.register_buffer("_tl_shift_flag_off", torch.zeros((1,), device=device, dtype=torch.int32), persistent=False)
        self.register_buffer("_tl_shift_flag_on", torch.ones((1,), device=device, dtype=torch.int32), persistent=False)

        self._tilelang_kernel_cache: Dict[Tuple[Any, ...], Any] = {}
        self._prepared = None

        self.reset_parameters()

    @staticmethod
    def _build_relative_position_index(window_size: int, device: Optional[Union[str, torch.device]]) -> torch.Tensor:
        coords_h = torch.arange(window_size, device=device)
        coords_w = torch.arange(window_size, device=device)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0)
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        return relative_coords.sum(-1)

    @property
    def norm(self) -> nn.Module:
        """LayerNorm owned by the parent block."""
        return self._norm1

    def reset_parameters(self) -> None:
        # norm1 is owned/initialized by the parent block; do not reset it here.
        self.qkv.reset_parameters()
        self.proj.reset_parameters()
        with torch.no_grad():
            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.mark_tilelang_cache_dirty()

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}, "
            f"enable_tilelang={self.enable_tilelang}, quadrant={self.quadrant}, "
            f"use_shift_window={self.use_shift_window}, ln_eps={self.ln_eps}, "
            f"tilelang_cfg={self.tilelang_cfg}"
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

    def _clear_runtime_tilelang_state(self) -> None:
        self._tilelang_kernel_cache.clear()
        self.mark_tilelang_cache_dirty()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.mark_tilelang_cache_dirty()

    def mark_tilelang_cache_dirty(self) -> None:
        self._prepared = None

    @torch.no_grad()
    def load_from_linear_layers_(self, qkv: nn.Linear, proj: nn.Linear) -> "FusedShiftedSwinWindowAttention":
        """Copy weights from standard Swin nn.Linear layers."""
        if qkv.weight.shape != (3 * self.dim, self.dim):
            raise ValueError(f"qkv.weight must have shape {(3 * self.dim, self.dim)}, got {tuple(qkv.weight.shape)}")
        if proj.weight.shape != (self.dim, self.dim):
            raise ValueError(f"proj.weight must have shape {(self.dim, self.dim)}, got {tuple(proj.weight.shape)}")
        if qkv.bias is None or proj.bias is None:
            raise ValueError("Standard Swin qkv/proj Linear layers are expected to have bias=True.")
        self.qkv.weight.copy_(qkv.weight)
        self.qkv.bias.copy_(qkv.bias)
        self.proj.weight.copy_(proj.weight)
        self.proj.bias.copy_(proj.bias)
        self.mark_tilelang_cache_dirty()
        return self

    @torch.no_grad()
    def load_from_swin_transformer_block_(self, block: nn.Module) -> "FusedShiftedSwinWindowAttention":
        """Copy attention weights from a standard SwinTransformerBlock.

        ``norm1`` is owned by the parent block and is copied there, not here.
        """
        self.qkv.load_state_dict(block.attn.qkv.state_dict())
        self.proj.load_state_dict(block.attn.proj.state_dict())
        self.relative_position_bias_table.copy_(block.attn.relative_position_bias_table)
        self.relative_position_index.copy_(
            block.attn.relative_position_index.to(device=self.relative_position_index.device)
        )
        self.mark_tilelang_cache_dirty()
        return self


    def get_relative_bias_dense(self) -> torch.Tensor:
        N = self.window_size * self.window_size
        rel = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        return rel.view(N, N, self.num_heads).permute(2, 0, 1).contiguous()

    def set_tilelang_cfg(self, cfg: Union[TileLangSwinConfig, Mapping[str, Any]]) -> None:
        self.tilelang_cfg = normalize_tilelang_cfg(cfg, C=self.dim, head_dim=self.head_dim)

    def set_tilelang_enabled(self, enabled: bool = True) -> None:
        self.enable_tilelang = bool(enabled)

    def set_shift_enabled(self, enabled: bool = True) -> None:
        self.use_shift_window = bool(enabled)

    def forward(
        self,
        x: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        use_tilelang: Optional[bool] = None,
        use_shift_window: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run attention and its residual on a BHWC input."""
        if x.dim() != 4:
            raise ValueError(f"Expected BHWC input with rank 4, got shape {tuple(x.shape)}")
        if x.shape[-1] != self.dim:
            raise ValueError(f"Input channel C={x.shape[-1]} does not match module dim={self.dim}.")
        if x.shape[1] % self.window_size != 0 or x.shape[2] % self.window_size != 0:
            raise ValueError("Input H and W must be divisible by window_size.")

        shift = self.use_shift_window if use_shift_window is None else bool(use_shift_window)
        want_tilelang = self.enable_tilelang if use_tilelang is None else bool(use_tilelang)
        if (not self.training) and want_tilelang:
            return self._forward_tilelang(x, out=out, use_shift_window=shift)

        return self.forward_torch(x, out=out, use_shift_window=shift)

    def forward_torch(
        self,
        x: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        use_shift_window: Optional[bool] = None,
    ) -> torch.Tensor:
        """Pure PyTorch implementation with the same BHWC interface as TileLang."""
        if x.dim() != 4:
            raise ValueError(f"Expected BHWC input with rank 4, got shape {tuple(x.shape)}")

        B, H, W, C = x.shape
        if C != self.dim:
            raise ValueError(f"Input channel C={C} does not match module dim={self.dim}.")
        if H % self.window_size != 0 or W % self.window_size != 0:
            raise ValueError("Input H and W must be divisible by window_size.")

        shift = self.use_shift_window if use_shift_window is None else bool(use_shift_window)
        shift_size = self._torch_runtime_shift_size(H, W, shift)

        shortcut = x

        # Match SwinLNQKVAttentionResidualBHWC exactly: LayerNorm is applied
        # directly to BHWC and normalizes the last dimension C.
        x = self.norm(x)

        if shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = _window_partition_bhwc(shifted_x, self.window_size)
        attn_mask = self._make_torch_shift_mask(H, W, x.dtype, x.device) if shift_size > 0 else None
        attn_windows = self._window_attention_torch(x_windows, attn_mask=attn_mask)

        shifted_x = _window_reverse_bhwc(attn_windows, self.window_size, H, W)

        if shift_size > 0:
            x = torch.roll(shifted_x, shifts=(shift_size, shift_size), dims=(1, 2))
        else:
            x = shifted_x

        y = shortcut + self.drop_path(x)

        if out is not None:
            if out.shape != y.shape:
                raise ValueError(f"out shape {tuple(out.shape)} must match input/output shape {tuple(y.shape)}.")
            if out.dtype != y.dtype or out.device != y.device:
                raise ValueError("out must have the same dtype and device as x.")
            out.copy_(y)
            return out

        return y

    def _window_attention_torch(
        self,
        x_windows: torch.Tensor,
        *,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B_, N, C = x_windows.shape
        qkv = self.qkv(x_windows)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.attn_scale
        attn = q @ k.transpose(-2, -1)
        attn = attn + self.get_relative_bias_dense().to(dtype=attn.dtype).unsqueeze(0)

        if attn_mask is not None:
            nW = attn_mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + attn_mask.unsqueeze(1).unsqueeze(0).to(dtype=attn.dtype)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def _torch_runtime_shift_size(self, H: int, W: int, use_shift_window: bool) -> int:
        return self.window_size // 2 if use_shift_window and min(H, W) > self.window_size else 0

    def _make_torch_shift_mask(
        self,
        H: int,
        W: int,
        dtype: torch.dtype,
        device: torch.device,
        *, mask_value=None,
    ) -> torch.Tensor:
        window = self.window_size
        shift_size = window // 2

        img_mask = torch.zeros((1, H, W, 1), device=device, dtype=dtype)
        slices = (
            slice(0, -window),
            slice(-window, -shift_size),
            slice(-shift_size, None),
        )

        cnt = 0
        for h in slices:
            for w in slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = _window_partition_bhwc(img_mask, window).view(-1, window * window)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, self.mask_value if mask_value is None else mask_value)
        return attn_mask

    @torch_compile_disable
    def _forward_tilelang(
        self,
        x: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        use_shift_window: bool,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise RuntimeError("TileLang path requires a CUDA input tensor. Set use_tilelang=False for CPU.")
        if x.dtype != self.qkv.weight.dtype:
            raise TypeError(f"TileLang path requires input dtype {self.qkv.weight.dtype}, got {x.dtype}.")
        if x.device != self.qkv.weight.device:
            raise RuntimeError(f"Input device {x.device} differs from parameter device {self.qkv.weight.device}.")

        x = x.contiguous()
        dst = dense_output(x, out)
        _, h, w, _ = x.shape
        shifted = bool(self._torch_runtime_shift_size(h, w, use_shift_window))
        kernel = self._get_kernel(h, w, x.dtype)
        if self._prepared is None or self._prepared[0] != self.quadrant:
            self._refresh_tilelang_tensor_cache(x.dtype)
        shift_flag = self._tl_shift_flag_on if shifted else self._tl_shift_flag_off
        mark_cuda_graph_step()
        kernel(x, *self._prepared[1], shift_flag, dst)
        return finish_output(dst, out)

    def _get_kernel(self, h, w, dtype):
        key = (self.quadrant, h, w, dtype, self.tilelang_cfg, self.ln_eps, self.mask_value)
        kernel = self._tilelang_kernel_cache.get(key)
        if kernel is None:
            name = f"ln_swin_attention_q{self.quadrant}"
            module = import_module(f".{name}", __package__) if __package__ else import_module(name)
            factory = getattr(module, f"make_q{self.quadrant}_kernel")
            kernel = factory(FEATURE_H=h, FEATURE_W=w, C=self.dim, NUM_HEADS=self.num_heads,
                             WINDOW=self.window_size, LN_EPS=self.ln_eps, mask_value=self.mask_value,
                             dtype=dtype_to_tilelang(dtype), **vars(self.tilelang_cfg))
            self._tilelang_kernel_cache[key] = kernel
        return kernel

    @torch.no_grad()
    def _refresh_tilelang_tensor_cache(self, dtype):
        rel = cache_tensor(self, "_rel_pos_bias_cache", self.get_relative_bias_dense(), dtype)
        if self.quadrant == 4:
            # Stage A runs native LayerNorm before its linear projection.
            wqkv, norm_a, norm_b = self.qkv.weight, self.norm.weight, self.norm.bias
        else:
            weight = self.qkv.weight.float()
            scaled = weight * self.norm.weight.float()
            wqkv = cache_tensor(self, "_packed_qkv", scaled, dtype)
            norm_a = cache_tensor(self, "_qkv_ln_gamma_sum_cache", scaled.sum(1), torch.float32)
            norm_b = cache_tensor(self, "_qkv_ln_beta_sum_cache", (weight * self.norm.bias.float()).sum(1), torch.float32)
        self._prepared = self.quadrant, (wqkv, self.qkv.bias, self.proj.weight, self.proj.bias, rel, norm_a, norm_b)

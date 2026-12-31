"""Swin block combining fused attention and FFN residual stages."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

if __package__:
    from .ln_swin_attention_residual_block import FusedShiftedSwinWindowAttention
    from .ln_ffn_residual_block import FusedLNFFNResidualBlock
else:
    from ln_swin_attention_residual_block import FusedShiftedSwinWindowAttention
    from ln_ffn_residual_block import FusedLNFFNResidualBlock


class SwinTransformerBlock(nn.Module):
    """Swin block with BLC and BHWC entry points."""

    def __init__(
        self,
        dim: int,
        input_resolution: Optional[Tuple[int, int]],
        num_heads: int,
        window_size: int = 8,
        use_shift_window: bool = False,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: Type[nn.Module] = nn.GELU,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        *,
        dtype: Optional[torch.dtype] = None,
        device: Optional[Union[str, torch.device]] = None,
        ln_eps: float = 1.0e-5,
        mask_value: float = -100.0,
        enable_tilelang: bool = True,
        quadrant: int = 1,
        attn_tilelang_cfg: Optional[Union[Any, Mapping[str, Any]]] = None,
        ffn_tilelang_cfg: Optional[Union[Any, Mapping[str, Any]]] = None,
        attn_kwargs: Optional[Mapping[str, Any]] = None,
        ffn_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        if qk_scale is not None:
            raise ValueError(
                "qk_scale is not supported by FusedShiftedSwinWindowAttention; "
                "use the default head_dim ** -0.5 scale."
            )
        if not qkv_bias:
            raise ValueError(
                "qkv_bias=False is not supported by the fused attention submodule; "
                "it expects standard Swin qkv/proj Linear layers with bias=True."
            )
        if norm_layer is not nn.LayerNorm:
            raise ValueError(
                "This wrapper currently supports nn.LayerNorm only, because the "
                "fused attention submodule owns norm1 internally."
            )

        self.dim = int(dim)
        self.input_resolution = input_resolution
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)

        # Match the usual Swin rule for very small fixed input resolutions.
        if input_resolution is not None and min(input_resolution) <= window_size:
            window_size = min(input_resolution)


        self.window_size = int(window_size)

        self.use_shift_window = use_shift_window

        attn_kwargs = dict(attn_kwargs or {})
        ffn_kwargs = dict(ffn_kwargs or {})

        factory_kwargs = {"device": device, "dtype": dtype}

        self.norm1 = norm_layer(self.dim, eps=ln_eps, **factory_kwargs)
        self.norm2 = norm_layer(self.dim, eps=ln_eps, **factory_kwargs)

        self.attn = FusedShiftedSwinWindowAttention(
            dim=self.dim,
            norm1=self.norm1,
            window_size=self.window_size,
            num_heads=self.num_heads,
            dtype=dtype,
            device=device,
            ln_eps=ln_eps,
            mask_value=mask_value,
            quadrant=quadrant,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            enable_tilelang=enable_tilelang,
            tilelang_cfg=attn_tilelang_cfg,
            use_shift_window=self.use_shift_window,
            **attn_kwargs,
        )

        self.mlp = FusedLNFFNResidualBlock(
            dim=self.dim,
            norm2=self.norm2,
            mlp_ratio=self.mlp_ratio,
            dtype=dtype,
            device=device,
            ln_eps=ln_eps,
            drop=drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            act_layer=act_layer,
            enable_tilelang=enable_tilelang,
            tilelang_cfg=ffn_tilelang_cfg,
            **ffn_kwargs,
        )

        if (
            self.use_shift_window
            and self.input_resolution is not None
            and min(self.input_resolution) > self.window_size
        ):
            H, W = self.input_resolution
            attn_mask = self.attn._make_torch_shift_mask(
                H, W, torch.float32, torch.device("cpu"), mask_value=-100.0
            )
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, input_resolution={self.input_resolution}, "
            f"num_heads={self.num_heads}, window_size={self.window_size}, "
            f"shift={self.use_shift_window}, mlp_ratio={self.mlp_ratio}"
        )

    @staticmethod
    def no_weight_decay_keywords():
        return {"relative_position_bias_table"}

    def set_tilelang_enabled(self, enabled: bool = True) -> None:
        self.attn.set_tilelang_enabled(enabled)
        self.mlp.set_tilelang_enabled(enabled)

    @torch.no_grad()
    def load_from_swin_transformer_block_(self, block: nn.Module) -> "SwinTransformerBlock":
        """Copy weights from a standard/original SwinTransformerBlock instance."""
        self.norm1.load_state_dict(block.norm1.state_dict())
        self.attn.load_from_swin_transformer_block_(block)
        self.norm2.load_state_dict(block.norm2.state_dict())
        self.mlp.load_from_swin_transformer_block_(block)
        return self

    def forward(
        self,
        x: torch.Tensor,
        x_size: Optional[Tuple[int, int]] = None,
        *,
        out: Optional[torch.Tensor] = None,
        use_tilelang: Optional[bool] = None,
        use_attn_tilelang: Optional[bool] = None,
        use_ffn_tilelang: Optional[bool] = None,
    ) -> torch.Tensor:
        """Original-style BLC forward.

        Args:
            x: ``(B, L, C)`` tensor.
            x_size: ``(H, W)``.  If omitted, ``input_resolution`` is used.
            out: optional BLC output tensor for the final FFN output.
            use_tilelang: optional shared override passed to both submodules.
            use_attn_tilelang/use_ffn_tilelang: optional per-submodule overrides.
        """
        if x.dim() != 3:
            raise ValueError(f"Expected original-style BLC input with rank 3, got shape {tuple(x.shape)}.")

        H, W = self._resolve_x_size(x, x_size)
        B, L, C = x.shape
        if C != self.dim:
            raise ValueError(f"Input channel C={C} does not match module dim={self.dim}.")
        if L != H * W:
            raise ValueError(f"x_size={(H, W)} is incompatible with sequence length L={L}.")

        return self._forward_bhwc(
            x.reshape(B, H, W, C), out, use_tilelang,
            use_attn_tilelang, use_ffn_tilelang, output_bhwc=False,
        )

    def forward_bhwc(
        self,
        x: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        use_tilelang: Optional[bool] = None,
        use_attn_tilelang: Optional[bool] = None,
        use_ffn_tilelang: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run the block on BHWC input and return BHWC output."""
        if x.dim() != 4:
            raise ValueError(f"Expected BHWC input with rank 4, got shape {tuple(x.shape)}.")
        if x.shape[-1] != self.dim:
            raise ValueError(f"Input channel C={x.shape[-1]} does not match module dim={self.dim}.")
        return self._forward_bhwc(
            x, out, use_tilelang, use_attn_tilelang, use_ffn_tilelang,
            output_bhwc=True,
        )

    def _forward_bhwc(
        self, x, out, use_tilelang, use_attn_tilelang, use_ffn_tilelang, *, output_bhwc,
    ):
        B, H, W, C = x.shape
        attn_use_tl = use_tilelang if use_attn_tilelang is None else use_attn_tilelang
        ffn_use_tl = use_tilelang if use_ffn_tilelang is None else use_ffn_tilelang
        x = self.attn(
            x, out=None, use_tilelang=attn_use_tl,
            use_shift_window=self.use_shift_window,
        )
        x_blc = x.reshape(B, H * W, C)
        if not output_bhwc:
            return self.mlp(x_blc, x_size=(H, W), out=out, use_tilelang=ffn_use_tl)

        if out is not None:
            if out.shape != (B, H, W, C):
                raise ValueError(f"out shape {tuple(out.shape)} must match input/output shape {(B, H, W, C)}.")
            if out.dtype != x.dtype or out.device != x.device:
                raise ValueError("out must have the same dtype and device as x.")
            try:
                out_blc = out.view(B, H * W, C)
            except RuntimeError:
                out_blc = None
            if out_blc is not None:
                self.mlp(x_blc, x_size=(H, W), out=out_blc, use_tilelang=ffn_use_tl)
                return out

        y = self.mlp(x_blc, x_size=(H, W), use_tilelang=ffn_use_tl).reshape(B, H, W, C)
        if out is not None:
            out.copy_(y)
            return out
        return y

    def _resolve_x_size(self, x: torch.Tensor, x_size: Optional[Tuple[int, int]]) -> Tuple[int, int]:
        if x_size is None:
            if self.input_resolution is None:
                raise ValueError("x_size must be provided when input_resolution=None.")
            x_size = self.input_resolution

        if len(x_size) != 2:
            raise ValueError(f"x_size must be a pair (H, W), got {x_size!r}.")
        H, W = int(x_size[0]), int(x_size[1])
        if H <= 0 or W <= 0:
            raise ValueError(f"x_size must be positive, got {(H, W)}.")
        return H, W


__all__ = ["SwinTransformerBlock"]

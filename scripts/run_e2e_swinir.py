"""End-to-end SwinIR-S (Lightweight, C=60) and SwinIR-M (Classical, C=180) benchmark.

Compare a compiled PyTorch reference with a supplied per-block execution plan.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import bench_common as bc
import e2e_plan
from run_e2e_unet import ConvBHWC, TorchSwinBlockBHWC, replace_with_fused


class RSTB(nn.Module):
    """Residual Swin Transformer Block (6 Swin blocks + 3x3 channels-last conv + skip)."""

    def __init__(self, dim: int, resolution: Tuple[int, int], depth: int, num_heads: int,
                 window_size: int = 8, mlp_ratio: float = 2.0, use_sdpa: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([
            TorchSwinBlockBHWC(
                dim, resolution, num_heads, window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio, use_sdpa=use_sdpa,
            )
            for i in range(depth)
        ])
        self.conv = ConvBHWC(dim, dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for blk in self.blocks:
            y = blk(y)
        return self.conv(y) + x


class SwinIR(nn.Module):
    """Standard SwinIR (2x SR) in native BHWC layout."""

    def __init__(self, resolution: Tuple[int, int], embed_dim: int, depths: List[int],
                 num_heads: List[int], window_size: int = 8, mlp_ratio: float = 2.0,
                 upscale: int = 2, use_sdpa: bool = False, upsampler: str = "pixelshuffle"):
        super().__init__()
        self.register_buffer("mean", torch.tensor((0.4488, 0.4371, 0.4040)).view(1, 1, 1, 3), persistent=False)
        self.img_range = 1.0
        self.upsampler = upsampler
        self.conv_first = ConvBHWC(3, embed_dim, 3, padding=1)
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.layers = nn.ModuleList([
            RSTB(embed_dim, resolution, d, h, window_size=window_size, mlp_ratio=mlp_ratio, use_sdpa=use_sdpa)
            for d, h in zip(depths, num_heads)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.conv_after_body = ConvBHWC(embed_dim, embed_dim, 3, padding=1)
        self.upscale = upscale
        if upsampler == "pixelshuffledirect":
            self.upsample_conv = ConvBHWC(embed_dim, 3 * upscale * upscale, 3, padding=1)
        elif upsampler == "pixelshuffle":
            self.conv_before_upsample = ConvBHWC(embed_dim, 64, 3, padding=1)
            self.upsample_conv = ConvBHWC(64, 64 * upscale * upscale, 3, padding=1)
            self.conv_last = ConvBHWC(64, 3, 3, padding=1)
        else:
            raise ValueError(f"unsupported upsampler: {upsampler}")

    def prepare_biases(self, B: int) -> None:
        for m in self.modules():
            if isinstance(m, TorchSwinBlockBHWC):
                m.prepare_static_bias(B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) * self.img_range
        x_first = self.conv_first(x)
        y = self.patch_norm(x_first)
        for layer in self.layers:
            y = layer(y)
        y = self.conv_after_body(self.norm(y)) + x_first
        if self.upsampler == "pixelshuffle":
            y = torch.nn.functional.leaky_relu(self.conv_before_upsample(y), negative_slope=0.01)
        y = self.upsample_conv(y)
        B, H, W, C = y.shape
        u = self.upscale
        y = y.view(B, H, W, C // (u * u), u, u).permute(0, 1, 4, 2, 5, 3).reshape(B, H * u, W * u, C // (u * u))
        if self.upsampler == "pixelshuffle":
            y = self.conv_last(y)
        return y / self.img_range + self.mean



SWINIR_SPECS = {
    "swinir_s": {"embed_dim": 60, "depths": [6, 6, 6, 6], "num_heads": [6, 6, 6, 6], "window_size": 8, "mlp_ratio": 2.0, "upsampler": "pixelshuffledirect"},
    "swinir_m": {"embed_dim": 180, "depths": [6, 6, 6, 6, 6, 6], "num_heads": [6, 6, 6, 6, 6, 6], "window_size": 8, "mlp_ratio": 2.0, "upsampler": "pixelshuffle"},
}


@torch.inference_mode()
def run_one(model_name, H, W, B, out_dir, rounds, calls, plan_path):
    gpu_tag = bc.detect_gpu_tag()
    key = e2e_plan.swinir_key(model_name, H, W, B)
    expected = e2e_plan.swinir_manifest([(model_name,H,W,B)])['models'][key]
    plan = e2e_plan.load_plan(plan_path, gpu_tag, key, expected)
    spec = SWINIR_SPECS[model_name]
    torch.manual_seed(20261120)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = SwinIR((H,W), **spec).eval().cuda().half().to(memory_format=torch.channels_last)
    e2e_plan.validate_blocks(net, TorchSwinBlockBHWC, B, expected)
    for block in net.modules():
        if isinstance(block, TorchSwinBlockBHWC):
            block.use_sdpa = bc.use_sdpa(block.head_dim)
    net_ours = replace_with_fused(net, B, plan)
    net.prepare_biases(B)
    x = torch.rand((B,H,W,3), device='cuda', dtype=torch.float16)
    compiled = bc.compile_ref(net)
    ref = compiled(x).clone()
    actual = net_ours(x)
    torch.cuda.synchronize()
    corr = bc.check_correctness(actual, ref, rtol=0.02, atol=0.02)
    if not corr['pass']:
        raise RuntimeError(f'Full SwinIR correctness failed: {corr}')
    timings = bc.interleaved_time_graphs({'torch_ref': lambda: compiled(x), 'selected': lambda: net_ours(x)}, warmup=10, rounds=rounds, calls_per_round=calls, seed=700+H+B)
    result = {'metadata': bc.env_metadata(), 'model': model_name, 'spec': spec, 'H': H, 'W': W, 'B': B,
              'program_key': key, 'weights': 'random_initialized', 'plan': plan, 'full_network': timings, 'correctness': corr,
              'speedup': timings['torch_ref']['ms'] / timings['selected']['ms']}
    (out_dir / f'{model_name}_{gpu_tag}_{H}x{W}_b{B}.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--calls", type=int, default=20)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configs = e2e_plan.SWINIR_CONFIGS
    for m, H, W, B in configs:
        print(f"=== {m} {H}x{W} B={B} ===", flush=True)
        run_one(m, H, W, B, args.output_dir, args.rounds, args.calls, args.plan)
    print("[e2e_swinir] COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""End-to-end 40-block High-Resolution Swin U-Net benchmark (512x512, B=1 and B=4).

Compare a compiled PyTorch reference with a supplied per-block execution plan.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import bench_common as bc
import e2e_plan
import ln_swin_attention_residual_block as attn_mod
import ln_ffn_residual_block as ffn_mod


class ConvBHWC(nn.Conv2d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class MergeBHWC(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat((x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]), dim=-1)
        return self.reduction(self.norm(x))


class ExpandBHWC(nn.Module):
    def __init__(self, H: int, C: int):
        super().__init__()
        self.H, self.C = H, C
        self.expand = nn.Linear(C, 2 * C, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.expand(x).view(B, self.H, self.H, 2, 2, self.C // 2)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(B, 2 * self.H, 2 * self.H, self.C // 2)


class TorchSwinBlockBHWC(nn.Module):
    """Clean BHWC PyTorch Swin block supporting both standard matmul and SDPA."""

    def __init__(self, dim: int, resolution: Tuple[int, int], num_heads: int, window_size: int = 8,
                 shift_size: int = 0, mlp_ratio: float = 2.0, use_sdpa: bool = False):
        super().__init__()
        self.dim = dim
        self.input_resolution = resolution
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.shift_size = shift_size if min(resolution) > window_size else 0
        self.mlp_ratio = mlp_ratio
        self.use_sdpa = use_sdpa

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.register_buffer(
            "relative_position_index",
            attn_mod.FusedShiftedSwinWindowAttention._build_relative_position_index(window_size, device=None),
            persistent=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

        # Precompute static shift mask (float16-compatible at runtime)
        H, W = resolution
        if self.shift_size > 0:
            img_mask = torch.zeros((1, H, W, 1))
            slices = (slice(0, -window_size), slice(-window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for hs in slices:
                for ws in slices:
                    img_mask[:, hs, ws, :] = cnt
                    cnt += 1
            mw = bc._window_partition(img_mask, window_size).view(-1, window_size * window_size)
            mask = mw.unsqueeze(1) - mw.unsqueeze(2)
            mask = mask.masked_fill(mask != 0, -100.0)
        else:
            mask = None
        self.register_buffer("shift_mask", mask, persistent=False)
        self.register_buffer("_static_bias", None, persistent=False)

    @torch.no_grad()
    def prepare_static_bias(self, B: int) -> None:
        N = self.window_size * self.window_size
        rel = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        rel = rel.view(N, N, self.num_heads).permute(2, 0, 1).contiguous()  # (h, N, N)
        if self.shift_mask is not None:
            bias = (rel.unsqueeze(0) + self.shift_mask.to(rel.dtype).unsqueeze(1)).repeat(B, 1, 1, 1).contiguous()
        else:
            bias = rel.unsqueeze(0).contiguous()
        self._static_bias = bias

    def forward_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        shortcut = x
        y = self.norm1(x)
        if self.shift_size > 0:
            y = torch.roll(y, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        xw = bc._window_partition(y, self.window_size)
        B_, S, _ = xw.shape
        qkv = self.qkv(xw).reshape(B_, S, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        bias = self._static_bias
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, scale=self.scale)
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1) + bias
            attn = torch.softmax(attn, dim=-1)
            out = attn @ v
        out = self.proj(out.transpose(1, 2).reshape(B_, S, C))
        out = bc._window_reverse(out, self.window_size, H, W)
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return shortcut + out

    def forward_ffn(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_ffn(self.forward_attn(x))


class FusedSwinBlockBHWC(nn.Module):
    """Drop-in fused BHWC Swin block configured by (attn_quadrant, ffn_route)."""

    def __init__(self, src: TorchSwinBlockBHWC, B: int, quadrant: int, ffn_route: str):
        super().__init__()
        self.H, self.W = src.input_resolution
        self.C = src.dim
        self.shift_size = src.shift_size
        self.quadrant = quadrant
        self.ffn_route = ffn_route

        self.norm1 = copy.deepcopy(src.norm1)
        self.norm2 = copy.deepcopy(src.norm2)

        self.attention = attn_mod.FusedShiftedSwinWindowAttention(
            self.C, norm1=self.norm1, window_size=src.window_size, num_heads=src.num_heads,
            quadrant=quadrant, dtype=torch.float16, device="cuda",
            ln_eps=self.norm1.eps, use_shift_window=bool(src.shift_size), enable_tilelang=True,
        ).eval()
        with torch.no_grad():
            self.attention.qkv.load_state_dict(src.qkv.state_dict())
            self.attention.proj.load_state_dict(src.proj.state_dict())
            self.attention.relative_position_bias_table.copy_(src.relative_position_bias_table)
            self.attention.relative_position_index.copy_(src.relative_position_index)
            self.attention.mark_tilelang_cache_dirty()

        if ffn_route == "hsf":
            self.ffn = ffn_mod.FusedLNFFNResidualBlock(
                self.C, norm2=self.norm2, mlp_ratio=src.mlp_ratio, dtype=torch.float16,
                device="cuda", ln_eps=self.norm2.eps, enable_tilelang=True,
            ).eval()
            with torch.no_grad():
                self.ffn.fc1.load_state_dict(src.fc1.state_dict())
                self.ffn.fc2.load_state_dict(src.fc2.state_dict())
                self.ffn.mark_tilelang_cache_dirty()
            self.fc1 = None
            self.fc2 = None
            self.compiled_ffn = None
        else:
            self.ffn = None
            self.fc1 = copy.deepcopy(src.fc1)
            self.fc2 = copy.deepcopy(src.fc2)
            def staged(z):
                return z + self.fc2(F.gelu(self.fc1(self.norm2(z))))
            self._staged_fn = staged
            self.compiled_ffn = bc.compile_ref(staged)

        self.attn_out = torch.empty((B, self.H, self.W, self.C), device="cuda", dtype=torch.float16)
        self.ffn_out = torch.empty((B, self.H * self.W, self.C), device="cuda", dtype=torch.float16)
        self.eval()

    def forward_attn(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(x, out=self.attn_out, use_tilelang=True)

    def forward_ffn(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        if self.ffn_route == "hsf":
            return self.ffn(x.view(B, H * W, C), out=self.ffn_out, use_tilelang=True).view(B, H, W, C)
        return self.compiled_ffn(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_ffn(self.forward_attn(x))


def _make_stage(H: int, C: int, heads: int, use_sdpa: bool) -> nn.Sequential:
    return nn.Sequential(*[
        TorchSwinBlockBHWC(C, (H, H), heads, window_size=8, shift_size=0 if i % 2 == 0 else 4, mlp_ratio=2.0, use_sdpa=use_sdpa)
        for i in range(8)
    ])


class HighResUNet(nn.Module):
    def __init__(self, use_sdpa: bool = False):
        super().__init__()
        self.conv_in = ConvBHWC(3, 64, 3, padding=1)
        self.enc = nn.ModuleList([_make_stage(512, 64, 1, use_sdpa), _make_stage(256, 128, 2, use_sdpa), _make_stage(128, 256, 4, use_sdpa)])
        self.down = nn.ModuleList([MergeBHWC(64), MergeBHWC(128)])
        self.up = nn.ModuleList([ExpandBHWC(128, 256), ExpandBHWC(256, 128)])
        self.fuse = nn.ModuleList([nn.Linear(256, 128), nn.Linear(128, 64)])
        self.dec = nn.ModuleList([_make_stage(256, 128, 2, use_sdpa), _make_stage(512, 64, 1, use_sdpa)])
        self.conv_out = ConvBHWC(64, 3, 3, padding=1)

    def prepare_biases(self, B: int) -> None:
        for m in self.modules():
            if isinstance(m, TorchSwinBlockBHWC):
                m.prepare_static_bias(B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        skips = []
        for i, layer in enumerate(self.enc):
            x = layer(x)
            if i < 2:
                skips.append(x)
                x = self.down[i](x)
        for up, fuse, layer, skip in zip(self.up, self.fuse, self.dec, reversed(skips)):
            x = layer(fuse(torch.cat((up(x), skip), dim=-1)))
        return self.conv_out(x)


def replace_with_fused(net, B, plan):
    opt = copy.deepcopy(net)
    targets = [(name, m) for name, m in opt.named_modules() if isinstance(m, TorchSwinBlockBHWC)]
    for name, blk in targets:
        route = plan[name]
        parent = opt.get_submodule(name.rsplit('.', 1)[0])
        setattr(parent, name.rsplit('.', 1)[1], FusedSwinBlockBHWC(blk, B, int(route['attention'][1:]), route['ffn']))
    return opt


@torch.inference_mode()
def run_batch(B, out_dir, rounds, calls, plan_path, blocks=False):
    gpu_tag = bc.detect_gpu_tag()
    key = e2e_plan.unet_key(B)
    expected = e2e_plan.unet_manifest([B])['models'][key]
    plan = e2e_plan.load_plan(plan_path, gpu_tag, key, expected)
    torch.manual_seed(20261120)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = HighResUNet().eval().cuda().half().to(memory_format=torch.channels_last)
    e2e_plan.validate_blocks(net, TorchSwinBlockBHWC, B, expected)
    for block in net.modules():
        if isinstance(block, TorchSwinBlockBHWC):
            block.use_sdpa = bc.use_sdpa(block.head_dim)
    net_ours = replace_with_fused(net, B, plan)
    net.prepare_biases(B)
    x = torch.rand((B, 512, 512, 3), device='cuda', dtype=torch.float16)
    compiled = bc.compile_ref(net)
    ref = compiled(x).clone()
    actual = net_ours(x)
    torch.cuda.synchronize()
    corr = bc.check_correctness(actual, ref)
    if not corr['pass']:
        raise RuntimeError(f'Full U-Net correctness failed: {corr}')
    timings = bc.interleaved_time_graphs({'torch_ref': lambda: compiled(x), 'selected': lambda: net_ours(x)}, warmup=10, rounds=rounds, calls_per_round=calls, seed=900+B)
    block_rows = []
    if blocks:
        del ref, actual, compiled
        seen = set()
        for name, shape in expected.items():
            route = plan[name]
            group = tuple(shape[k] for k in ('B','H','W','C','h','w','shift','r')) + (route['attention'], route['ffn'])
            if group in seen:
                continue
            seen.add(group)
            reference_block = net.get_submodule(name)
            selected_block = net_ours.get_submodule(name)
            inp = torch.rand((B, shape['H'], shape['W'], shape['C']), device='cuda', dtype=torch.float16)
            block_ref = bc.compile_ref(reference_block)
            expected_output = block_ref(inp).clone()
            selected_output = selected_block(inp)
            torch.cuda.synchronize()
            block_corr = bc.check_correctness(selected_output, expected_output)
            if not block_corr['pass']:
                raise RuntimeError(f'Block {name} correctness failed: {block_corr}')
            block_timings = bc.interleaved_time_graphs(
                {'torch_ref': lambda: block_ref(inp), 'selected': lambda: selected_block(inp)},
                warmup=10, rounds=rounds, calls_per_round=calls, seed=300+len(block_rows))
            block_rows.append({'name': name, 'shape': shape, 'selected': route,
                               'correctness': block_corr, 'timings': block_timings,
                               'speedup': block_timings['torch_ref']['ms'] / block_timings['selected']['ms']})
            del block_ref, inp, expected_output, selected_output
    result = {'metadata': bc.env_metadata(), 'batch': B, 'program_key': key, 'plan': plan,
              'full_network': timings, 'correctness': corr, 'blocks': block_rows,
              'speedup': timings['torch_ref']['ms'] / timings['selected']['ms']}
    (out_dir / f'unet_{gpu_tag}_b{B}.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--blocks", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--calls", type=int, default=20)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for B in args.batches:
        print(f"=== HighResUNet B={B} ===", flush=True)
        run_batch(B, args.output_dir, args.rounds, args.calls, args.plan, args.blocks)
    print("[e2e_unet] COMPLETE", flush=True)


if __name__ == "__main__":
    main()

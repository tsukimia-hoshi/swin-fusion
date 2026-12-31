"""Shared timing, correctness, and unified PyTorch baseline helpers for rebench_v2."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kernel"
if str(KERNEL_DIR) not in sys.path:
    sys.path.insert(0, str(KERNEL_DIR))

import ln_swin_attention_residual_block as attn_mod
import ln_ffn_residual_block as ffn_mod


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kernel_hashes() -> Dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(KERNEL_DIR.glob("*.py"))}


def use_sdpa(head_dim: int) -> bool:
    """Choose one PyTorch attention implementation before compiling the shape."""
    return head_dim % 8 == 0


def compile_ref(fn):
    # The cohort deliberately specializes one callable at many static shapes.
    # Keep Dynamo from reverting to eager after the first few specializations.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 128)
    return torch.compile(fn, mode="default", dynamic=False)


def detect_gpu_tag() -> str:
    name = torch.cuda.get_device_name(0).upper()
    if "A100" in name:
        return "a100_40gb"
    if "L4" in name:
        return "l4"
    if "T4" in name:
        return "t4"
    return name.lower().replace(" ", "_")


def env_metadata() -> Dict[str, Any]:
    import tilelang
    props = torch.cuda.get_device_properties(0)
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,memory.total", "--format=csv"],
            text=True,
        ).strip()
    except Exception:
        smi = ""
    return {
        "gpu_tag": detect_gpu_tag(),
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "l2_bytes": getattr(props, "L2_cache_size", 0),
        "total_memory_bytes": props.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "tilelang": getattr(tilelang, "__version__", "?"),
        "nvidia_smi": smi,
        "kernel_sha256": kernel_hashes(),
        "timestamp_utc": utc_now(),
    }


def _window_partition(x: torch.Tensor, w: int) -> torch.Tensor:
    B, H, W, C = x.shape
    return x.view(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, w * w, C)


def _window_reverse(xw: torch.Tensor, w: int, H: int, W: int) -> torch.Tensor:
    NW, N, C = xw.shape
    B = NW // ((H // w) * (W // w))
    return xw.view(B, H // w, W // w, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)


def make_torch_attn_fn(
    module: attn_mod.FusedShiftedSwinWindowAttention,
    H: int,
    W: int,
    B: int,
    shift: bool,
    use_sdpa: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a clean PyTorch Swin attention callable with static bias+mask precomputed outside timing."""
    w = module.window_size
    shift_size = module._torch_runtime_shift_size(H, W, shift)
    rel = module.get_relative_bias_dense().to(dtype=dtype, device=device)  # (h, S, S)
    if shift_size > 0:
        mask = module._make_torch_shift_mask(H, W, dtype, device)  # (nW, S, S)
        bias = (rel.unsqueeze(0) + mask.unsqueeze(1)).repeat(B, 1, 1, 1).contiguous()
    else:
        bias = rel.unsqueeze(0).contiguous()

    dim = module.dim
    num_heads = module.num_heads
    head_dim = module.head_dim
    scale = module.attn_scale
    ln_w, ln_b, ln_eps = module.norm.weight, module.norm.bias, module.ln_eps
    qkv_w, qkv_b = module.qkv.weight, module.qkv.bias
    proj_w, proj_b = module.proj.weight, module.proj.bias

    def fn(x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        y = F.layer_norm(x, (dim,), ln_w, ln_b, ln_eps)
        if shift_size > 0:
            y = torch.roll(y, shifts=(-shift_size, -shift_size), dims=(1, 2))
        xw = _window_partition(y, w)
        B_, S, C = xw.shape
        qkv = F.linear(xw, qkv_w, qkv_b)
        qkv = qkv.reshape(B_, S, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, scale=scale)
        else:
            attn = (q * scale) @ k.transpose(-2, -1) + bias
            attn = torch.softmax(attn, dim=-1)
            out = attn @ v
        out = out.transpose(1, 2).reshape(B_, S, C)
        out = F.linear(out, proj_w, proj_b)
        out = _window_reverse(out, w, H, W)
        if shift_size > 0:
            out = torch.roll(out, shifts=(shift_size, shift_size), dims=(1, 2))
        return shortcut + out

    return fn


def make_torch_ffn_fn(block: ffn_mod.FusedLNFFNResidualBlock) -> Callable[[torch.Tensor], torch.Tensor]:
    dim = block.dim
    ln_w, ln_b, ln_eps = block.norm2.weight, block.norm2.bias, block.ln_eps
    w1, b1 = block.fc1.weight, block.fc1.bias
    w2, b2 = block.fc2.weight, block.fc2.bias
    approx = block.act.approximate

    def fn(x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x, (dim,), ln_w, ln_b, ln_eps)
        y = F.linear(y, w1, b1)
        y = F.gelu(y, approximate=approx)
        y = F.linear(y, w2, b2)
        return x + y

    return fn


def check_correctness(actual: torch.Tensor, reference: torch.Tensor, rtol: float = 0.01, atol: float = 0.01) -> Dict[str, Any]:
    diff = (actual.float() - reference.float()).abs()
    finite = bool(torch.isfinite(actual).all().item())
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    ref_norm = float(reference.float().norm().item())
    rel_l2 = float(diff.norm().item() / ref_norm) if ref_norm > 0 else 0.0
    passed = finite and bool(torch.isclose(actual, reference, rtol=rtol, atol=atol).all().item())
    return {
        "finite": finite,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "pass": passed,
    }


def capture_cuda_graph(fn: Callable[[], torch.Tensor]) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, y


def interleaved_time(
    calls: Dict[str, Callable[[], Any]],
    *,
    warmup: int = 10,
    rounds: int = 5,
    calls_per_round: int = 20,
    seed: int = 20261120,
) -> Dict[str, Dict[str, Any]]:
    """Randomized round-interleaved CUDA-event timing; returns median of round medians."""
    for fn in calls.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    rng = random.Random(seed)
    round_samples: Dict[str, List[List[float]]] = {k: [] for k in calls}
    names = list(calls)
    for _ in range(rounds):
        order = names[:]
        rng.shuffle(order)
        for name in order:
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(calls_per_round)]
            for a, b in ev:
                a.record()
                calls[name]()
                b.record()
            torch.cuda.synchronize()
            round_samples[name].append([float(a.elapsed_time(b)) for a, b in ev])
    out = {}
    for name, samples in round_samples.items():
        rmeds = [float(statistics.median(r)) for r in samples]
        med = float(statistics.median(rmeds))
        out[name] = {
            "ms": med,
            "round_medians_ms": rmeds,
            "round_spread_rel": (max(rmeds) - min(rmeds)) / med if med > 0 else 0.0,
        }
    return out


def interleaved_time_graphs(
    calls: Dict[str, Callable[[], torch.Tensor]],
    *,
    warmup: int = 10,
    rounds: int = 5,
    calls_per_round: int = 20,
    seed: int = 20261120,
) -> Dict[str, Dict[str, Any]]:
    """Capture CUDA Graphs for all callables that succeed, then run interleaved replay timing."""
    graphs: Dict[str, torch.cuda.CUDAGraph] = {}
    outputs: Dict[str, torch.Tensor] = {}
    failures: Dict[str, str] = {}
    for name, fn in calls.items():
        try:
            g, y = capture_cuda_graph(fn)
            graphs[name] = g
            outputs[name] = y
        except Exception as exc:
            failures[name] = repr(exc)
    if not graphs:
        return {k: {"error": v} for k, v in failures.items()}
    replay_calls = {name: g.replay for name, g in graphs.items()}
    res = interleaved_time(replay_calls, warmup=warmup, rounds=rounds, calls_per_round=calls_per_round, seed=seed)
    for name, err in failures.items():
        res[name] = {"error": err}
    del graphs, outputs
    return res

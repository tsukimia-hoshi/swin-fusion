"""Unified sublayer characterization cohorts across L4, T4, A100-40G.

Cohorts:
  1) attention_perf: 4 shapes x B={1,4} x shift={0,1} (covers tab:crossattn + tab:shiftscope)
  2) ffn_perf: N=65536, C={64,128,256,512}, r={2,4} (covers fig:ffnspeed)
  3) l4_efficiency (L4 only): matched N=65536 attention C={64,128,256,512} (covers fig:efficiency)
  4) l4_route_scan (L4 only): 23-point width/head/window sweep (covers fig:sweeps)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import bench_common as bc
import ln_swin_attention_residual_block as attn_mod
import ln_ffn_residual_block as ffn_mod


ATTN_PERF_SHAPES = [
    ("h1w8_c48", 256, 256, 48, 1, 8),
    ("head10_c80_w16", 64, 64, 80, 8, 16),
    ("h8w8_c384", 64, 64, 384, 8, 8),
    ("h8w16_c384", 64, 64, 384, 8, 16),
]

ROUTE_SCAN_23 = [
    ("headnum_h1_hd48_w16", 128, 128, 48, 1, 16, "headnum", 1),
    ("headnum_h2_hd48_w16", 128, 128, 96, 2, 16, "headnum", 2),
    ("headnum_h4_hd48_w16", 128, 128, 192, 4, 16, "headnum", 4),
    ("headnum_h8_hd48_w16", 128, 128, 384, 8, 16, "headnum", 8),
    ("headdim_h4_hd16_w16", 128, 128, 64, 4, 16, "headdim", 16),
    ("headdim_h4_hd32_w16", 128, 128, 128, 4, 16, "headdim", 32),
    ("headdim_h4_hd48_w16", 128, 128, 192, 4, 16, "headdim", 48),
    ("headdim_h4_hd64_w16", 128, 128, 256, 4, 16, "headdim", 64),
    ("window_h4_hd32_w8", 128, 128, 128, 4, 8, "window", 8),
    ("window_h4_hd32_w16", 128, 128, 128, 4, 16, "window", 16),
    ("window_h4_hd32_w32", 128, 128, 128, 4, 32, "window", 32),
    ("headnum_h1_hd48_w8", 128, 128, 48, 1, 8, "headnum_w8", 1),
    ("headnum_h2_hd48_w8", 128, 128, 96, 2, 8, "headnum_w8", 2),
    ("headnum_h4_hd48_w8", 128, 128, 192, 4, 8, "headnum_w8", 4),
    ("headnum_h8_hd48_w8", 128, 128, 384, 8, 8, "headnum_w8", 8),
    ("headdim_h4_hd16_w8", 128, 128, 64, 4, 8, "headdim_w8", 16),
    ("headdim_h4_hd32_w8", 128, 128, 128, 4, 8, "headdim_w8", 32),
    ("headdim_h4_hd48_w8", 128, 128, 192, 4, 8, "headdim_w8", 48),
    ("headdim_h4_hd64_w8", 128, 128, 256, 4, 8, "headdim_w8", 64),
    ("headdim_h4_hd96_w8", 128, 128, 384, 4, 8, "headdim_w8", 96),
    ("window_h4_hd48_w8", 128, 128, 192, 4, 8, "window_hd48", 8),
    ("window_h4_hd48_w16", 128, 128, 192, 4, 16, "window_hd48", 16),
    ("window_h4_hd48_w32", 128, 128, 192, 4, 32, "window_hd48", 32),
]


@torch.inference_mode()
def bench_attn_cell(
    name: str, B: int, H: int, W: int, C: int, h: int, w: int,
    shifts: List[int], *, warmup: int, rounds: int, calls_per_round: int, seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    base = attn_mod.FusedShiftedSwinWindowAttention(
        C, norm1=nn.LayerNorm(C, device="cuda", dtype=torch.float16),
        window_size=w, num_heads=h, quadrant=1, dtype=torch.float16,
        device="cuda", enable_tilelang=True, use_shift_window=False,
    ).eval()
    state = base.state_dict()
    x = torch.randn((B, H, W, C), device="cuda", dtype=torch.float16)

    qmods: List[tuple[str, int, Any]] = []
    for q in (1, 2, 3, 4):
        m = attn_mod.FusedShiftedSwinWindowAttention(
            C, norm1=nn.LayerNorm(C, device="cuda", dtype=torch.float16),
            window_size=w, num_heads=h, quadrant=q, dtype=torch.float16,
            device="cuda", enable_tilelang=True, use_shift_window=False,
        ).eval()
        m.load_state_dict(state, strict=True)
        qmods.append((f"q{q}", q, m))

    all_calls: Dict[str, Any] = {}
    variants_meta: Dict[str, Dict[str, Any]] = {}
    owners: List[Any] = [base] + [m for _, _, m in qmods]

    for s_int in shifts:
        shift = bool(s_int)
        ref = base.forward_torch(x, use_shift_window=shift)
        torch.cuda.synchronize()

        def try_add(tag: str, group: str, fn):
            k = f"{tag}/s{s_int}"
            try:
                y = fn()
                torch.cuda.synchronize()
                corr = bc.check_correctness(y, ref, rtol=0.01, atol=0.01)
                variants_meta[k] = {"tag": tag, "group": group, "shift": s_int, "correctness": corr, "status": "ok" if corr["pass"] else "incorrect"}
                if corr["pass"]:
                    all_calls[k] = fn
            except Exception as exc:
                variants_meta[k] = {"tag": tag, "group": group, "shift": s_int, "status": "failed", "error": repr(exc)[:300]}

        raw_ref = bc.make_torch_attn_fn(base, H, W, B, shift, bc.use_sdpa(C // h), torch.float16, x.device)
        comp = bc.compile_ref(raw_ref)
        owners.append(comp)
        try_add("torch_ref", "baseline", lambda c=comp: c(x))
        if variants_meta[f"torch_ref/s{s_int}"]["status"] != "ok":
            raise RuntimeError(f"Reference failed correctness: {variants_meta[f'torch_ref/s{s_int}']}")

        for tag, q, m in qmods:
            out = torch.empty_like(x)
            try_add(tag, f"q{q}", lambda m=m, out=out, shift=shift: m(x, out=out, use_tilelang=True, use_shift_window=shift))

    t_graph = bc.interleaved_time_graphs(all_calls, warmup=warmup, rounds=rounds, calls_per_round=calls_per_round, seed=seed + 1)
    for shift in shifts:
        key = f"torch_ref/s{shift}"
        if t_graph[key].get("ms") is None:
            raise RuntimeError(f"Reference graph capture failed: {key}: {t_graph[key]}")

    for k in all_calls:
        variants_meta[k]["graph_ms"] = t_graph[k].get("ms")
        variants_meta[k]["graph_round_medians_ms"] = t_graph[k].get("round_medians_ms")
        if "error" in t_graph[k]:
            variants_meta[k].update(status="capture_failed", graph_error=t_graph[k]["error"])

    del owners, all_calls, x
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name, "B": B, "H": H, "W": W, "N": B * H * W, "C": C, "h": h, "w": w,
        "shifts": shifts, "variants": variants_meta,
    }


@torch.inference_mode()
def bench_ffn_cell(tokens: int, C: int, r: int, *, warmup: int, rounds: int, calls_per_round: int, seed: int) -> Dict[str, Any]:
    torch.manual_seed(seed)
    base = ffn_mod.FusedLNFFNResidualBlock(
        C, norm2=nn.LayerNorm(C, device="cuda", dtype=torch.float16),
        mlp_ratio=float(r), dtype=torch.float16, device="cuda", enable_tilelang=True,
    ).eval()
    state = base.state_dict()
    x = torch.randn((1, tokens, C), device="cuda", dtype=torch.float16)
    ref = base.forward_torch(x)
    torch.cuda.synchronize()

    calls: Dict[str, Any] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    owners: List[Any] = [base]

    def try_add(tag: str, group: str, fn):
        try:
            y = fn()
            torch.cuda.synchronize()
            corr = bc.check_correctness(y, ref, rtol=0.01, atol=0.01)
            meta[tag] = {"group": group, "correctness": corr, "status": "ok" if corr["pass"] else "incorrect"}
            if corr["pass"]:
                calls[tag] = fn
        except Exception as exc:
            meta[tag] = {"group": group, "status": "failed", "error": repr(exc)[:300]}

    m = ffn_mod.FusedLNFFNResidualBlock(
        C, norm2=nn.LayerNorm(C, device="cuda", dtype=torch.float16),
        mlp_ratio=float(r), dtype=torch.float16, device="cuda", enable_tilelang=True,
    ).eval()
    m.load_state_dict(state, strict=True)
    owners.append(m)
    out = torch.empty_like(x)
    try_add("hsf", "hsf", lambda: m(x, out=out, use_tilelang=True))

    comp = bc.compile_ref(bc.make_torch_ffn_fn(base))
    owners.append(comp)
    try_add("torch_ref", "staged", lambda: comp(x))
    if meta["torch_ref"]["status"] != "ok":
        raise RuntimeError(f"Reference failed correctness: {meta['torch_ref']}")

    t_graph = bc.interleaved_time_graphs(calls, warmup=warmup, rounds=rounds, calls_per_round=calls_per_round, seed=seed + 1)
    if t_graph["torch_ref"].get("ms") is None:
        raise RuntimeError(f"Reference graph capture failed: {t_graph['torch_ref']}")
    for k in calls:
        meta[k]["graph_ms"] = t_graph[k].get("ms")
        meta[k]["graph_round_medians_ms"] = t_graph[k].get("round_medians_ms")
        if "error" in t_graph[k]:
            meta[k].update(status="capture_failed", graph_error=t_graph[k]["error"])

    del owners, calls, x
    gc.collect()
    torch.cuda.empty_cache()
    return {"tokens": tokens, "C": C, "r": r, "variants": meta}


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cohorts", nargs="+", default=["attention_perf", "ffn_perf"])
    ap.add_argument("--l4-extra", action="store_true")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--calls", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261120)
    args = ap.parse_args()

    gpu_tag = bc.detect_gpu_tag()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cohorts = list(args.cohorts)
    if args.l4_extra and gpu_tag == "l4":
        cohorts += ["l4_efficiency", "l4_route_scan"]

    if "attention_perf" in cohorts:
        p = out / f"attention_perf_{gpu_tag}.json"
        data = {"metadata": bc.env_metadata(), "cells": []}
        for B in (1, 4):
            for idx, (name, H, W, C, h, w) in enumerate(ATTN_PERF_SHAPES):
                print(f"[attention_perf] {name} B={B}", flush=True)
                cell = bench_attn_cell(
                    name, B, H, W, C, h, w, shifts=[0, 1],
                    warmup=args.warmup, rounds=args.rounds, calls_per_round=args.calls,
                    seed=args.seed + B * 100 + idx,
                )
                data["cells"].append(cell)
                save_json(p, data)
                best_q = min((v["graph_ms"] for k, v in cell["variants"].items() if k.endswith("/s0") and v.get("group", "").startswith("q") and v.get("graph_ms") is not None), default=None)
                best_b = min((v["graph_ms"] for k, v in cell["variants"].items() if k.endswith("/s0") and v.get("group") == "baseline" and v.get("graph_ms") is not None), default=None)
                print(f"  s0: best_q={best_q}ms vs torch_ref={best_b}ms", flush=True)

    if "ffn_perf" in cohorts:
        p = out / f"ffn_perf_{gpu_tag}.json"
        data = {"metadata": bc.env_metadata(), "cells": []}
        for C in (64, 128, 256, 512):
            for r in (2, 4):
                print(f"[ffn_perf] N=65536 C={C} r={r}", flush=True)
                cell = bench_ffn_cell(
                    65536, C, r, warmup=args.warmup, rounds=args.rounds,
                    calls_per_round=args.calls, seed=args.seed + C * 10 + r,
                )
                data["cells"].append(cell)
                save_json(p, data)
                best_h = min((v["graph_ms"] for v in cell["variants"].values() if v.get("group") == "hsf" and v.get("graph_ms") is not None), default=None)
                best_b = min((v["graph_ms"] for v in cell["variants"].values() if v.get("group") == "baseline" and v.get("graph_ms") is not None), default=None)
                print(f"  HSF={best_h}ms vs torch_ref={best_b}ms", flush=True)

    if "l4_efficiency" in cohorts:
        p = out / "l4_operator_efficiency.json"
        data = {"metadata": bc.env_metadata(), "cells": []}
        for h in (1, 2, 4, 8):
            C = h * 64
            print(f"[l4_efficiency] 256x256 C={C} h={h}", flush=True)
            cell = bench_attn_cell(
                f"matched_c{C}_h{h}", 1, 256, 256, C, h, 8, shifts=[0],
                warmup=args.warmup, rounds=args.rounds, calls_per_round=args.calls,
                seed=args.seed + 500 + h,
            )
            data["cells"].append(cell)
            save_json(p, data)

    if "l4_route_scan" in cohorts:
        p = out / "l4_route_scan_23.json"
        data = {"metadata": bc.env_metadata(), "points": []}
        measured = {}
        for idx, (name, H, W, C, h, w, sweep, val) in enumerate(ROUTE_SCAN_23):
            print(f"[l4_route_scan {idx+1}/23] {name}", flush=True)
            key = (H, W, C, h, w)
            if key not in measured:
                measured[key] = bench_attn_cell(
                    name, 1, H, W, C, h, w, shifts=[0],
                    warmup=10, rounds=5, calls_per_round=20, seed=args.seed + 1000 + idx,
                )
            cell = dict(measured[key], name=name)
            cell["sweep"] = sweep
            cell["value"] = val
            data["points"].append(cell)
            save_json(p, data)

    print(f"[sublayer_cohorts] COMPLETE on {gpu_tag}", flush=True)


if __name__ == "__main__":
    main()

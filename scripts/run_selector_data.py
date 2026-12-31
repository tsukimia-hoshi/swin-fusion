"""Collect comprehensive selector calibration pool + independent validation set on one GPU.

Measures CUDA Graph replay timing for each default route and compiled reference.
Resume-safe JSONL output + summary CSV.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import bench_common as bc
import ln_swin_attention_residual_block as attn_mod
import ln_ffn_residual_block as ffn_mod


def _attn_case(cid: str, split: str, B: int, H: int, W: int, C: int, h: int, w: int) -> Dict[str, Any]:
    return {
        "id": cid, "split": split, "kind": "attention",
        "B": B, "H": H, "W": W, "N": B * H * W, "C": C, "h": h, "w": w, "r": 0,

    }


def _ffn_case(cid: str, split: str, N: int, C: int, r: int) -> Dict[str, Any]:
    return {
        "id": cid, "split": split, "kind": "ffn",
        "B": 1, "H": 1, "W": N, "N": N, "C": C, "h": 0, "w": 0, "r": r,

    }


def build_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    # 1) Core 5 calibration shapes (exact match to selector/calibration/manifest.json)
    cases += [
        _attn_case("cal5_attn_B4_64x64_C80_h8_w16", "cal_core5", 4, 64, 64, 80, 8, 16),
        _attn_case("cal5_attn_B1_128x256_C48_h1_w8", "cal_core5", 1, 128, 256, 48, 1, 8),
        _attn_case("cal5_attn_B1_256x256_C48_h1_w8", "cal_core5", 1, 256, 256, 48, 1, 8),
        _ffn_case("cal5_ffn_N65536_C128_r2", "cal_core5", 65536, 128, 2),
        _ffn_case("cal5_ffn_N65536_C512_r2", "cal_core5", 65536, 512, 2),
    ]

    # 2) Extended calibration pool (old calibration_r1 + calibration_scale_r1, disjoint from val18!)
    cases += [
        _attn_case("calext_attn_B1_32x64_C48_h1_w8", "cal_pool", 1, 32, 64, 48, 1, 8),
        _attn_case("calext_attn_B1_32x64_C96_h2_w8", "cal_pool", 1, 32, 64, 96, 2, 8),
        _attn_case("calext_attn_B1_32x64_C192_h4_w8", "cal_pool", 1, 32, 64, 192, 4, 8),
        _attn_case("calext_attn_B1_32x64_C384_h8_w8", "cal_pool", 1, 32, 64, 384, 8, 8),
        _attn_case("calext_attn_B1_128x256_C192_h4_w8", "cal_pool", 1, 128, 256, 192, 4, 8),
        _attn_case("calext_attn_B1_128x256_C384_h8_w8", "cal_pool", 1, 128, 256, 384, 8, 8),
        _attn_case("calext_attn_B1_128x128_C128_h4_w16", "cal_pool", 1, 128, 128, 128, 4, 16),
        _attn_case("calext_attn_B1_64x64_C256_h4_w8", "cal_pool", 1, 64, 64, 256, 4, 8),
        _ffn_case("calext_ffn_N2048_C64_r4", "cal_pool", 2048, 64, 4),
        _ffn_case("calext_ffn_N8192_C64_r2", "cal_pool", 8192, 64, 2),
        _ffn_case("calext_ffn_N2048_C128_r4", "cal_pool", 2048, 128, 4),
        _ffn_case("calext_ffn_N8192_C128_r2", "cal_pool", 8192, 128, 2),
        _ffn_case("calext_ffn_N32768_C128_r2", "cal_pool", 32768, 128, 2),
        _ffn_case("calext_ffn_N8192_C192_r4", "cal_pool", 8192, 192, 4),
        _ffn_case("calext_ffn_N2048_C256_r4", "cal_pool", 2048, 256, 4),
        _ffn_case("calext_ffn_N8192_C256_r2", "cal_pool", 8192, 256, 2),
        _ffn_case("calext_ffn_N8192_C512_r4", "cal_pool", 8192, 512, 4),
        _ffn_case("calext_ffn_N32768_C512_r4", "cal_pool", 32768, 512, 4),
    ]

    # 3) Exact 18 independent validation shapes (match selector/validation/manifest.json)
    cases += [
        _attn_case("val18_attn_B1_N4096_C96_h3_w8", "val18", 1, 64, 64, 96, 3, 8),
        _attn_case("val18_attn_B1_N1024_C192_h6_w8", "val18", 1, 32, 32, 192, 6, 8),
        _attn_case("val18_attn_B1_N256_C384_h12_w8", "val18", 1, 16, 16, 384, 12, 8),
        _attn_case("val18_attn_B1_N64_C768_h24_w8", "val18", 1, 8, 8, 768, 24, 8),
        _attn_case("val18_attn_B4_N16384_C96_h3_w8", "val18", 4, 64, 64, 96, 3, 8),
        _attn_case("val18_attn_B4_N4096_C192_h6_w8", "val18", 4, 32, 32, 192, 6, 8),
        _attn_case("val18_attn_B4_N1024_C384_h12_w8", "val18", 4, 16, 16, 384, 12, 8),
        _attn_case("val18_attn_B1_N16384_C96_h3_w8", "val18", 1, 128, 128, 96, 3, 8),
        _attn_case("val18_attn_B1_N4096_C128_h4_w16", "val18", 1, 64, 64, 128, 4, 16),
        _attn_case("val18_attn_B1_N1024_C256_h8_w16", "val18", 1, 32, 32, 256, 8, 16),
        _ffn_case("val18_ffn_N4096_C96_r4", "val18", 4096, 96, 4),
        _ffn_case("val18_ffn_N1024_C192_r4", "val18", 1024, 192, 4),
        _ffn_case("val18_ffn_N256_C384_r4", "val18", 256, 384, 4),
        _ffn_case("val18_ffn_N64_C768_r4", "val18", 64, 768, 4),
        _ffn_case("val18_ffn_N16384_C96_r4", "val18", 16384, 96, 4),
        _ffn_case("val18_ffn_N4096_C192_r4", "val18", 4096, 192, 4),
        _ffn_case("val18_ffn_N4096_C128_r4", "val18", 4096, 128, 4),
        _ffn_case("val18_ffn_N1024_C256_r4", "val18", 1024, 256, 4),
    ]

    # 4) Extra unseen validation shapes (SwinIR-S, SwinIR-M, irregular d_h=20)
    cases += [
        _attn_case("valext_swinir_s_attn_128", "val_ext", 1, 128, 128, 60, 6, 8),
        _attn_case("valext_swinir_m_attn_128", "val_ext", 1, 128, 128, 180, 6, 8),
        _attn_case("valext_c80_h4_w8_64", "val_ext", 1, 64, 64, 80, 4, 8),
        _ffn_case("valext_swinir_s_ffn_16384", "val_ext", 16384, 60, 2),
        _ffn_case("valext_swinir_m_ffn_16384", "val_ext", 16384, 180, 2),
    ]
    return cases


@torch.inference_mode()
def measure_case(c: Dict[str, Any], index: int, *, warmup: int, rounds: int, calls_per_round: int, seed: int) -> Dict[str, Any]:
    started = time.perf_counter()
    torch.manual_seed(seed + index)
    is_attn = c["kind"] == "attention"
    if is_attn:
        base = attn_mod.FusedShiftedSwinWindowAttention(
            c["C"], norm1=nn.LayerNorm(c["C"], device="cuda", dtype=torch.float16),
            window_size=c["w"], num_heads=c["h"], quadrant=1,
            dtype=torch.float16, device="cuda", enable_tilelang=True, use_shift_window=False,
        ).eval()
        x = torch.randn((c["B"], c["H"], c["W"], c["C"]), device="cuda", dtype=torch.float16)
    else:
        base = ffn_mod.FusedLNFFNResidualBlock(
            c["C"], norm2=nn.LayerNorm(c["C"], device="cuda", dtype=torch.float16),
            mlp_ratio=float(c["r"]), dtype=torch.float16, device="cuda", enable_tilelang=True,
        ).eval()
        x = torch.randn((1, c["N"], c["C"]), device="cuda", dtype=torch.float16)

    reference = base.forward_torch(x)
    torch.cuda.synchronize()
    state = base.state_dict()

    variants: Dict[str, Dict[str, Any]] = {}
    calls: Dict[str, Any] = {}
    owners: List[Any] = []

    def register(name: str, route: str, config: Any, build):
        row: Dict[str, Any] = {"route": route, "config": config, "status": "pending"}
        variants[name] = row
        try:
            fn, out_fn, owner = build()
            owners.append(owner)
            y = out_fn()
            torch.cuda.synchronize()
            corr = bc.check_correctness(y, reference, rtol=0.01, atol=0.01)
            row["correctness"] = corr
            if not corr["pass"]:
                row["status"] = "incorrect"
                return
            calls[name] = fn
            row["status"] = "ok"
        except Exception as exc:
            text = str(exc).lower()
            row.update(
                status="failed",
                error=repr(exc)[:400],
                resource_infeasible=any(s in text for s in ("shared memory", "shared_memory", "too many resources", "outofresources")),
            )
            if any(s in text for s in ("illegal memory access", "device-side assert")):
                raise

    # TileLang candidates
    for route in (("q1", "q2", "q3", "q4") if is_attn else ("hsf",)):
        if is_attn:
            blk = attn_mod.FusedShiftedSwinWindowAttention(
                c["C"], norm1=nn.LayerNorm(c["C"], device="cuda", dtype=torch.float16),
                window_size=c["w"], num_heads=c["h"], quadrant=int(route[-1]),
                dtype=torch.float16, device="cuda", enable_tilelang=True,
                use_shift_window=False,
            ).eval()
        else:
            blk = ffn_mod.FusedLNFFNResidualBlock(
                c["C"], norm2=nn.LayerNorm(c["C"], device="cuda", dtype=torch.float16),
                mlp_ratio=float(c["r"]), dtype=torch.float16, device="cuda",
                enable_tilelang=True,
            ).eval()
        blk.load_state_dict(state, strict=True)
        cfg = asdict(blk.tilelang_cfg)
        tag = route + "_" + "_".join(f"{k}{v}" for k, v in cfg.items() if k.startswith("BLOCK_"))
        out = torch.empty_like(x)
        def build_tl(blk=blk, out=out):
            fn = lambda: blk(x, out=out, use_tilelang=True)
            return fn, fn, blk
        register(tag, route, cfg, build_tl)

    # One compiled reference per operator.
    if is_attn:
        raw_ref = bc.make_torch_attn_fn(base, c["H"], c["W"], c["B"], False, bc.use_sdpa(c["C"] // c["h"]), torch.float16, x.device)
        ref_route = "baseline"
    else:
        raw_ref = bc.make_torch_ffn_fn(base)
        ref_route = "staged"

    def build_ref():
        comp = bc.compile_ref(raw_ref)
        fn = lambda: comp(x)
        return fn, fn, comp

    register("torch_ref", ref_route, {"implementation": "torch_ref"}, build_ref)
    if variants["torch_ref"]["status"] != "ok":
        raise RuntimeError(f"Reference failed correctness: {variants['torch_ref']}")

    t_graph = bc.interleaved_time_graphs(calls, warmup=warmup, rounds=rounds, calls_per_round=calls_per_round, seed=seed + index * 100)
    if t_graph["torch_ref"].get("ms") is None:
        raise RuntimeError(f"Reference graph capture failed: {t_graph['torch_ref']}")
    for name in calls:
        result = t_graph[name]
        variants[name]["graph_ms"] = result.get("ms")
        variants[name]["graph_round_medians_ms"] = result.get("round_medians_ms")
        if "error" in result:
            variants[name]["status"] = "capture_failed"
            variants[name]["graph_error"] = result["error"]

    strategies_graph = {
        row["route"]: {"ms": row["graph_ms"], "cfg": name, "config": row["config"]}
        for name, row in variants.items()
        if row.get("status") == "ok" and row.get("graph_ms") is not None
    }

    res = {
        "protocol": "graph_default_ref_v1",
        "case": c,
        "status": "ok",
        "strategies_graph": strategies_graph,
        "variants": variants,
        "wall_seconds": time.perf_counter() - started,
        "measured_at_utc": bc.utc_now(),
    }
    gsummary_str = {k: round(v["ms"], 4) for k, v in strategies_graph.items()}
    print(f"  {c['id']} | graph={gsummary_str} ({res['wall_seconds']:.1f}s)", flush=True)
    del owners, calls, x, base
    return res


def export_csv(rows: List[Dict[str, Any]], out_csv: Path, gpu_tag: str, field_key: str) -> None:
    fields = ["gpu", "split", "id", "kind", "B", "N", "C", "h", "w", "r", "route", "ms", "cfg"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            c = r["case"]
            for route, info in sorted(r[field_key].items()):
                w.writerow({
                    "gpu": gpu_tag, "split": c["split"], "id": c["id"], "kind": c["kind"],
                    "B": c["B"], "N": c["N"], "C": c["C"], "h": c["h"], "w": c["w"], "r": c["r"],
                    "route": route, "ms": info["ms"], "cfg": info["cfg"],
                })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--splits", nargs="*", default=None)
    args = ap.parse_args()

    gpu_tag = bc.detect_gpu_tag()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / f"selector_{gpu_tag}.jsonl"
    meta_path = args.output_dir / f"selector_{gpu_tag}.metadata.json"
    metadata = bc.env_metadata()
    if meta_path.exists():
        saved_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved_metadata.get("kernel_sha256") != metadata["kernel_sha256"]:
            raise ValueError("Kernel hashes changed; choose a new output directory")
    elif jsonl_path.exists() and jsonl_path.stat().st_size:
        raise ValueError("Selector metadata missing; choose a new output directory")
    else:
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    results: List[Dict[str, Any]] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("protocol") != "graph_default_ref_v1":
                    raise ValueError("Existing selector data uses a different protocol; choose a new output directory")
                results.append(row)
        results = list({r["case"]["id"]: r for r in results}.values())
    done_ids = {r["case"]["id"] for r in results}

    cases = build_cases()
    if args.splits:
        cases = [c for c in cases if c["split"] in args.splits]

    print(f"[selector] GPU={gpu_tag}, total={len(cases)}, already_done={len(done_ids)}", flush=True)
    with jsonl_path.open("a", encoding="utf-8") as stream:
        for idx, c in enumerate(cases):
            if c["id"] in done_ids:
                continue
            print(f"[{idx + 1}/{len(cases)}] {c['id']} ({c['split']})", flush=True)
            res = measure_case(c, idx, warmup=args.warmup, rounds=args.rounds, calls_per_round=args.calls, seed=args.seed)
            stream.write(json.dumps(res) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            results = [r for r in results if r["case"]["id"] != c["id"]] + [res]
            export_csv(results, args.output_dir / f"selector_{gpu_tag}_graph.csv", gpu_tag, "strategies_graph")
            gc.collect()
            torch.cuda.empty_cache()
    print(f"[selector] COMPLETE: {len(results)} cases on {gpu_tag}", flush=True)


if __name__ == "__main__":
    main()

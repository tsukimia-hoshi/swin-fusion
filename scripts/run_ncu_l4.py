"""L4 Nsight Compute profiler driver for tab:attnprofile and tab:ffnprofile."""
from __future__ import annotations

import argparse
import csv
import ctypes
import io
import json
import shutil
import subprocess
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

METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "smsp__inst_executed_op_local_ld.sum",
    "smsp__inst_executed_op_local_st.sum",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__grid_size",
    "launch__block_size",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__occupancy_limit_blocks",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_elapsed",
]


@torch.inference_mode()
def run_worker(kind: str, spec_json: str) -> None:
    s = json.loads(spec_json)
    torch.manual_seed(20261120)
    if kind == "attention":
        x = torch.randn(1, s["H"], s["W"], s["C"], device="cuda", dtype=torch.float16)
        m = attn_mod.FusedShiftedSwinWindowAttention(
            s["C"], norm1=nn.LayerNorm(s["C"], device="cuda", dtype=torch.float16),
            window_size=s["w"], num_heads=s["h"], quadrant=s["q"],
            dtype=torch.float16, device="cuda", enable_tilelang=True, use_shift_window=False,
        ).eval()
        out = torch.empty_like(x)
        fn = lambda: m(x, out=out, use_tilelang=True, use_shift_window=False)
    else:
        x = torch.randn(1, s["N"], s["C"], device="cuda", dtype=torch.float16)
        m = ffn_mod.FusedLNFFNResidualBlock(
            s["C"], norm2=nn.LayerNorm(s["C"], device="cuda", dtype=torch.float16),
            mlp_ratio=float(s["r"]), dtype=torch.float16, device="cuda", enable_tilelang=True,
        ).eval()
        out = torch.empty_like(x)
        fn = lambda: m(x, out=out, use_tilelang=True)

    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaProfilerStart()
    fn()
    cudart.cudaProfilerStop()
    torch.cuda.synchronize()


def find_ncu() -> str:
    for cand in ("/usr/local/cuda-13.0/bin/ncu", "/usr/local/cuda/bin/ncu", shutil.which("ncu") or ""):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("ncu binary not found")


def parse_ncu_csv(text: str) -> List[Dict[str, Any]]:
    lines = text.splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        if line.startswith('"ID","Process ID"') or line.startswith("ID,Process ID"):
            start_idx = i
            break
    if start_idx is None:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[start_idx:])))
    kernels: Dict[str, Dict[str, Any]] = {}
    for row in reader:
        kid = row.get("ID", "0")
        kname = row.get("Kernel Name", "")
        mname = row.get("Metric Name", "")
        mval = row.get("Metric Value", "")
        munit = row.get("Metric Unit", "")
        if kid not in kernels:
            kernels[kid] = {"id": kid, "kernel_name": kname, "metrics": {}}
        try:
            val = float(mval.replace(",", ""))
        except Exception:
            val = mval
        kernels[kid]["metrics"][mname] = {"value": val, "unit": munit}
    return list(kernels.values())


def run_ncu_case(ncu_bin: str, kind: str, spec: Dict[str, Any], raw_csv_path: Path) -> Dict[str, Any]:
    cmd = [
        ncu_bin,
        "--profile-from-start", "off",
        "--csv",
        "--metrics", ",".join(METRICS),
        sys.executable, str(Path(__file__).resolve()),
        "--worker-kind", kind,
        "--worker-spec", json.dumps(spec),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    raw_csv_path.write_text(proc.stdout + "\n---STDERR---\n" + proc.stderr, encoding="utf-8")
    kernels = parse_ncu_csv(proc.stdout)
    return {
        "kind": kind,
        "spec": spec,
        "returncode": proc.returncode,
        "num_kernels": len(kernels),
        "kernels": kernels,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--paper-set", action="store_true",
                    help="Profile all paper table entries; default: refresh the changed C384 Q3/Q4 entries.")
    ap.add_argument("--worker-kind", choices=["attention", "ffn"], default=None)
    ap.add_argument("--worker-spec", default=None)
    args = ap.parse_args()

    if args.worker_kind:
        run_worker(args.worker_kind, args.worker_spec)
        return

    assert args.output_dir is not None
    ncu_bin = find_ncu()
    raw_dir = args.output_dir / "ncu_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / ("paper_profiles.json" if args.paper_set else "updated_attention_profiles.json")

    results: Dict[str, Any] = {"metadata": bc.env_metadata(), "ncu_bin": ncu_bin, "attention": [], "ffn": []}

    attn_cases = [
        {"name": f"w8_h4_c{C}_q{q}", "H": 128, "W": 128, "C": C, "h": 4, "w": 8, "q": q}
        for C, q in ([(128, 1), (128, 4), (384, 3), (384, 4)] if args.paper_set else [(384, 3), (384, 4)])
    ]
    for s in attn_cases:
        print(f"[ncu-attn] {s['name']}", flush=True)
        res = run_ncu_case(ncu_bin, "attention", s, raw_dir / f"attn_{s['name']}.csv")
        results["attention"].append(res)
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if res["returncode"] or not res["num_kernels"]:
            raise RuntimeError(f"NCU did not collect {s['name']}: see {raw_dir}")
        print(f"  rc={res['returncode']}, kernels={res['num_kernels']}", flush=True)

    ffn_cases = [
        {"name": f"ffn_c{C}_r{r}", "N": 65536, "C": C, "r": r}
        for C, r in ([(48, 4), (192, 4), (256, 4), (384, 4), (512, 2), (512, 4), (768, 2)] if args.paper_set else [])
    ]
    for s in ffn_cases:
        print(f"[ncu-ffn] {s['name']}", flush=True)
        res = run_ncu_case(ncu_bin, "ffn", s, raw_dir / f"ffn_{s['name']}.csv")
        results["ffn"].append(res)
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if res["returncode"] or not res["num_kernels"]:
            raise RuntimeError(f"NCU did not collect {s['name']}: see {raw_dir}")
        print(f"  rc={res['returncode']}, kernels={res['num_kernels']}", flush=True)

    print("[ncu] COMPLETE", flush=True)


if __name__ == "__main__":
    main()

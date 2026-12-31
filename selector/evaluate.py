"""Score cross-GPU selector predictions on existing CUDA Graph measurements."""

import argparse
import json
import math
from pathlib import Path

from . import model
from .calibrate import identity


def evaluate(datasets, params, splits, select=model.select):
    rows = []
    for gpu, records in datasets.items():
        for record in records:
            c = record["case"]
            if c["split"] not in splits:
                continue
            kind = c["kind"]
            x = {k: c[k] for k in ("B", "N", "C", "h", "w", "r")}
            variants = {v["route"]: v for v in record["variants"].values() if v["route"] in model.ROUTES[kind]}
            measured = {
                k: v["graph_ms"]
                for k, v in variants.items()
                if v["status"] == "ok" and v["correctness"]["pass"] and v["correctness"]["finite"]
                and math.isfinite(v["graph_ms"]) and v["graph_ms"] > 0
            }
            if not measured:
                raise ValueError(f'{gpu}/{c["id"]}: no eligible measured route')
            answer = select(kind, gpu, x, params[gpu])
            choice = answer["selected"]
            best = min(measured.values())
            ms = measured.get(choice)
            rows.append({
                "gpu": gpu, "id": c["id"], "split": c["split"], "kind": kind, "shape": x,
                "selected": choice,
                "selected_status": variants.get(choice, {}).get("status", "not_selected"),
                "selected_error": variants.get(choice, {}).get("error"),
                "predicted_ms": {k: v * 1e3 if math.isfinite(v) else None for k, v in answer["predicted"].items()},
                "measured_ms": measured, "best_ms": best, "selected_ms": ms,
                "regret": ms / best if ms is not None else None,
            })
    return rows


def summarize(rows):
    scored = [r for r in rows if r["regret"] is not None]
    ratios = [r["regret"] for r in scored]
    return {
        "cases": len(rows), "scored": len(scored), "unavailable": len(rows) - len(scored),
        "top1": sum(v == 1 for v in ratios),
        "within_5_percent": sum(v <= 1.05 for v in ratios),
        "geomean_regret_scored": math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None,
        "max_regret_scored": max(ratios, default=None), "above_20_percent_scored": sum(v > 1.2 for v in ratios),
        "total_time_ratio_scored": sum(r["selected_ms"] for r in scored) / sum(r["best_ms"] for r in scored) if scored else None,
    }


def breakdown(rows):
    return {
        "all": summarize(rows),
        "by_gpu": {g: summarize([r for r in rows if r["gpu"] == g]) for g in sorted({r["gpu"] for r in rows})},
        "by_kind": {k: summarize([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})},
        "by_split": {s: summarize([r for r in rows if r["split"] == s]) for s in sorted({r["split"] for r in rows})},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=("cal_pool", "val18", "val_ext"),
                        default=("val18", "val_ext"))
    args = parser.parse_args()
    p = json.loads(args.parameters.read_text(encoding="utf-8"))
    if p["model"]["sha256"] != identity(Path(model.__file__))["sha256"]:
        raise ValueError("parameters were fit for a different selector model")
    datasets = {}
    for gpu, source in p["measurements"].items():
        path = Path(source["measurements"]["path"])
        if identity(path)["sha256"] != source["measurements"]["sha256"]:
            raise ValueError(f"{gpu}: measurements changed since calibration")
        datasets[gpu] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = evaluate(datasets, p["params"], args.splits)
    result = {"parameters": identity(args.parameters), "summary": breakdown(rows), "rows": rows}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

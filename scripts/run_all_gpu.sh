#!/usr/bin/env bash
set -euo pipefail
BASE="$(cd "$(dirname "$0")/.." && pwd)"
phase=${1:-collect}
case "$phase" in
  collect|selector|sublayer|profile) [[ $# -le 1 ]] || { echo "Unexpected arguments" >&2; exit 2; } ;;
  e2e) [[ $# -eq 2 && -f "$2" ]] || { echo "Usage: $0 e2e SELECTOR_PLAN.json" >&2; exit 2; } ;;
  *) echo "Usage: $0 {collect|selector|sublayer|profile|e2e PLAN.json}" >&2; exit 2 ;;
esac

GPU_TAG=$(PYTHONPATH="$BASE/scripts" python3 -c 'from bench_common import detect_gpu_tag; print(detect_gpu_tag())')
OUT="$BASE/results/graph_default/$GPU_TAG"
scripts="$BASE/scripts"
echo "[$GPU_TAG] phase=$phase output=$OUT"
if [[ "$phase" == collect || "$phase" == selector ]]; then
    python3 -u "$scripts/run_selector_data.py" --output-dir "$OUT/selector"
fi
if [[ "$phase" == collect || "$phase" == sublayer ]]; then
    extra=()
    if [[ "$GPU_TAG" == l4 ]]; then extra+=(--l4-extra); fi
    python3 -u "$scripts/run_sublayer_cohorts.py" --output-dir "$OUT/sublayer" "${extra[@]}"
fi
if [[ "$phase" == profile ]]; then
    [[ "$GPU_TAG" == l4 ]] || { echo 'Profiling cohort requires L4' >&2; exit 2; }
    python3 -u "$scripts/run_ncu_l4.py" --paper-set --output-dir "$OUT/ncu"
fi
if [[ "$phase" == e2e ]]; then
    python3 -u "$scripts/run_e2e_unet.py" --output-dir "$OUT/e2e_unet" --plan "$2" --blocks
    python3 -u "$scripts/run_e2e_swinir.py" --output-dir "$OUT/e2e_swinir" --plan "$2"
fi

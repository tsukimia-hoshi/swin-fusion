# Choosing Kernel Fusion Boundaries for Windowed Vision Transformers on GPUs

This repository contains the attention and feed-forward kernels, the boundary cost model (BCM), the per-GPU network plans and the measurements used in the paper. You can regenerate the comparisons and figures on a CPU. All GPU timings come from the archived measurements.

## Reproduce the results on a CPU

Run these commands from the repository root in a Python 3.10+ environment. We used Python 3.12.3, NumPy 1.26.4 and SciPy 1.13.0 for the analysis.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python measurements.py
python plots.py
python -m selector.evaluate --parameters parameters.json --output validation.json
```

The first analysis script prints the comparisons and times the CPU selector. See `benchmark.txt` for the original run. Only the CPU timing depends on the machine used to run this analysis. The sum of the recorded candidate medians is a measure of GPU work, not the elapsed time of a tuning session.

| Paper result | Where to look |
| --- | --- |
| Fig. 1, throughput by width | `analysis/efficiency.csv` |
| Figs. 2–4 and Table I, kernel organization and selection | `kernel/`, `selector/model.py` |
| Table II, device inputs | `selector/profiles/` |
| Figs. 5–6 and Table III, attention and FFN timings | `analysis/attention.csv`, `analysis/ffn.csv`, `figures/` |
| Tables IV–V, profiling | `analysis/counters.csv`, `results/graph_default/l4/ncu/` |
| Tables VI–VIII, held-out choices and sensitivity | `analysis/validation.csv`, `analysis/policies.csv`, `benchmark.txt` |
| Tables IX–X and the SwinIR-M results | `analysis/unet_blocks.csv`, `analysis/networks.csv`, `plan_*.json` |
| Additional L4 shape sweep | `analysis/l4_sweep.csv` |

The GPU tags are `l4`, `t4` and `a100_40gb`. Each directory in `results/graph_default/<gpu>/` contains the selector records, sublayer measurements and network replays for that device. The network runs use fixed-seed initialization and the same inputs and weights across implementations.

### How to read the comparisons

Attention routes `q1`, `q2`, `q3` and `q4` correspond to $\mathcal{P}_F$, $\mathcal{P}_Q$, $\mathcal{P}_O$ and $\mathcal{P}_S$. The FFN routes `hsf` and `staged` are $\mathcal{F}_H$ and $\mathcal{F}_S$.

For each target GPU, BCM fits two coefficients using three predefined shapes from `cal_core5` on each of the other two GPUs. The width rule uses the 18 development cases in `cal_pool` on each source GPU and fits one channel threshold per sublayer type. The test splits `val18` and `val_ext` give 23 shapes per target GPU. The extra L4 sweep is separate.

For each case we divide the time of the selected route by the fastest feasible candidate time. A ratio of 1 is best. The compiled graph is a separate speed baseline. The fixed pair uses the best single pair across the test set, giving it the benefit of hindsight.

| Policy | Exact choices out of 69 | Geometric mean ratio | More than 20% slower |
| --- | ---: | ---: | ---: |
| Best fixed pair | 31 | 1.114 | 16 |
| Width threshold | 45 | 1.073 | 8 |
| BCM | 54 | 1.026 | 3 |

### Refit the model and export plans (optional, CPU)

```sh
python -m selector.calibrate --l4 results/graph_default/l4/selector/selector_l4.jsonl --t4 results/graph_default/t4/selector/selector_t4.jsonl --a100-40gb results/graph_default/a100_40gb/selector/selector_a100_40gb.jsonl --output refit.json
python -m selector.evaluate --parameters refit.json --output validation.json
python scripts/export_selector_plan.py --parameters refit.json --gpu l4 --output refit_l4.json
```

Use the other GPU tags to export their plans. Compare route assignments with `plan_<gpu>.json`. The fitted files also record input paths and SHA-256 hashes. Preserve the original line endings when checking out files.

## Collect new measurements (optional, GPU)

Use a **separate working copy**: the scripts write to the same paths as the archived results. The inference runs used PyTorch 2.14.1 with CUDA 13.0 and TileLang 0.1.15. These GPU packages are separate from the CPU requirements. The device profiles are supplied; their measurement utilities are in `selector/hwchar.py` and `selector/measure_l2.py` and may require CuPy with NVRTC. Profiling requires Nsight Compute and access to GPU performance counters.

Example for the L4, with the supplied deployment plan:

```sh
bash scripts/run_all_gpu.sh collect
bash scripts/run_all_gpu.sh e2e plan_l4.json
bash scripts/run_all_gpu.sh profile
```

For the T4 and A100, use the matching plan and omit the L4-only profiling step. To evaluate a new collection instead of the supplied data, collect on all three devices, refit and export the corresponding plans before timing the networks.

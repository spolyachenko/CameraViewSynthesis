# Optimization Log

## Setup
- **GPU**: NVIDIA GeForce RTX 2060 (6.0 GB, CC 7.5, AC power)
- **Stack**: `torch 2.15.0+cu132`, CUDA `13.2`
- **Protocol** (`scripts/benchmark.py`): Inference = 3 warmup + 15 test samples; Train = 5 warmup + 50 batches (`bs=1`, `workers=0`); Val = 260 views (mean L1).

## Results

| Step | Change | Preproc | Forward | Infer Total (p95) | Infer VRAM | Train (img/s) | Train VRAM | Val L1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0.0** | Baseline | 1268.40 ms | 109.66 ms | 1378.06 ms (2343.96) | 3535.4 MB | 395.83 ms (2.53) | 2999.8 MB | `0.10611112` |

## Step 0.0 — Baseline (`step_00_baseline.json`)

![Step 0.0 Baseline Flamegraph](flamegraphs/step_00_baseline.svg)

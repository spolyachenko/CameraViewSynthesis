# Camera View Synthesis

A PyTorch-based novel camera view synthesis project that reconstructs dense RGB target camera views from sparse LiDAR point clouds and multi-camera images (`t0`, `t1`).

<p align="center">
  <img src="assets/imgs/Figure_1.png" alt="Camera View Synthesis example 1" width="800">
</p>

<p align="center">
  <img src="assets/imgs/Figure_2.png" alt="Camera View Synthesis example 2" width="800">
</p>

<p align="center">
  <img src="assets/imgs/Figure_3.png" alt="Camera View Synthesis example 3" width="800">
</p>

## Overview

For each sample, the projection pipeline (`cvs.data.projections`) projects ~8.65M LiDAR points (mean across test scenes) into 12 surrounding input camera views (`t0` and `t1` × 6 cameras) to colorize the point cloud, then re-projects it into the target camera pose to produce a **6-channel `512×512` input tensor**:

1. **RGB sampled projection** (`ch 0..2`)
2. **Validity mask** (`ch 3`)
3. **Inverse depth map** (`ch 4`)
4. **LiDAR intensity map** (`ch 5`)

`CustomUNet(depth=4, input_dim=6)` (`cvs.models.unet`) reconstructs a dense 3-channel RGB image trained with L1 loss.

## Project Structure

```text
CameraViewSynthesis/
├── pyproject.toml           # Editable package definition (`cvs`)
├── src/cvs/
│   ├── config.py            # Centralized paths and constants
│   ├── data/                # LiDAR projection backends & dataset/splits
│   ├── models/              # CustomUNet & checkpoint loading
│   ├── engine/              # Training/validation loops & inference/visualization
│   ├── kernels/             # Custom C++/CUDA projection kernels
│   └── deploy/              # ONNX export & zero-copy TensorRT inference
├── scripts/
│   ├── benchmark.py         # Unified inference/train/val benchmark & diffing CLI
│   ├── build_engines.py     # Export ONNX & build FP32/FP16 TensorRT engines
│   ├── train.py             # Training CLI
│   ├── infer.py             # Inference & visualization CLI
│   └── preprocess.py        # Cache builder CLI
├── tests/                   # Unit & numerical-equivalence tests
├── docs/
│   └── OPTIMIZATION_LOG.md  # Step-by-step profiling & optimization log
└── artifacts/               # Git-ignored benchmark JSONs, traces, reference tensors
```

## Setup

Install dependencies and the editable `cvs` package into `.venv`:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-build-isolation --no-deps -e .
```

## Usage

Run unit and numerical-equivalence tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Run the unified benchmark suite (inference stage breakdown, training speed/VRAM, full validation L1):

```bash
.venv/bin/python scripts/benchmark.py --mode all --save artifacts/benchmarks/step_00_baseline.json
```

Build the FP16 TensorRT engine and benchmark end-to-end FP16 inference:

```bash
.venv/bin/python scripts/build_engines.py --precision fp16
.venv/bin/python scripts/benchmark.py --mode inference --backend trt_fp16 \
  --engine artifacts/models/unet_fp16.engine --fp16-preproc --compare artifacts/benchmarks/step_00_baseline.json
```

Capture an Nsight Systems trace:

```bash
nsys profile -o artifacts/traces/step_00_baseline --force-overwrite true \
  .venv/bin/python scripts/benchmark.py --mode inference --num-samples 3 --warmup-samples 1 --nvtx
```

Train or run inference:

```bash
.venv/bin/python scripts/train.py --epochs 30 --batch-size 1
.venv/bin/python scripts/infer.py --split train --limit 3
```

See [docs/OPTIMIZATION_LOG.md](docs/OPTIMIZATION_LOG.md) for detailed profiling breakdowns and optimization progress.

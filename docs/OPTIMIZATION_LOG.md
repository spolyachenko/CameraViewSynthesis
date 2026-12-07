# Optimization Log

## Setup
- **GPU**: NVIDIA GeForce RTX 2060 (6.0 GB, CC 7.5, AC power)
- **Stack**: `torch 2.15.0+cu132`, CUDA `13.2`
- **Protocol** (`scripts/benchmark.py`): Inference = 3 warmup + 15 test samples; Train = 5 warmup + 50 batches (`bs=1`, `workers=0`); Val = 260 views (mean L1).

## Results

| Step | Change | Preproc (mean / median) | Forward | Infer Total (p95) | Infer VRAM | Train (img/s) | Train VRAM | Val L1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0** | Baseline | 1268.40 / 1053.45 ms | 109.66 ms | 1378.06 ms (2343.96) | 3535.4 MB | 395.83 ms (2.53) | 2999.8 MB | `0.10611112` |
| **1.1** | LiDAR I/O & H2D (`lidar.npy` via `mmap_mode="c"` + zero-copy GPU allocs) | 377.43 / 283.53 ms (**3.36x**) | 113.15 ms | 490.58 ms (780.67) (**2.81x**) | 3527.6 MB | — | — | `0.10611112` |
| **1.2** | Image pipeline (concurrent `torchcodec` JPEG decode + `uint8` image H2D) | 354.11 / 248.07 ms (**3.58x**) | 113.20 ms | 467.31 ms (742.36) (**2.95x**) | 3527.6 MB | — | — | `0.10611112` |
| **1.3** | PyTorch GPU & SoA layout (direct GPU fills, 1x `nonzero` + `int32` IDs, `uint8` colors/intensity, SoA `xyz` + `addmm`, reused pool) | **169.33** / **163.14 ms** (**7.49x**) | 108.45 ms | **277.78 ms** (**351.63**) (**4.96x**) | **1518.3 MB** (**2.33x**) | — | — | `0.10611112` |

![Step-by-Step Inference Latency Reduction](progress.svg)

## Step 0 — Baseline (`step_00_baseline.json`)

![Step 0 Baseline Flamegraph](flamegraphs/step_0_baseline.svg)

## Step 1.1 — LiDAR I/O & H2D (`step_1_3_npy_mmap.json`)

- **Bottleneck**: `load_lidar` (`643.84 ms`) spent on single-threaded CPU deflate decompression of `lidar.npz` (~8.65M pts avg, up to 12.9M), plus `h2d_lidar` (`240.07 ms`) copying arrays on CPU and sending 104 MB of zero-filled `colors` + 35 MB of `ones` over PCIe.
- **Changes** (`src/cvs/data/projections.py::read_lidar`, `lidar_to_device`):
  - Pre-unpacked LiDAR clouds into `Cached_images/<sample>/` and loaded via `np.load(..., mmap_mode="c")` to skip deflate decompression and user-space `read()` buffer copies.
  - Transferred directly via `torch.from_numpy(...).to(device)` and allocated `points` and `colors` on GPU.
- **Effect**: `load_lidar + h2d_lidar` dropped `883.91` → `41.34 ms` (**21.4x** warm page cache); preproc `1268.40` → `377.43 ms` (**3.36x**); total inference `1378.06` → `490.58 ms` (**2.81x**).

![Step 1.1 Flamegraph](flamegraphs/step_1_1_lidar_io.svg)

## Step 1.2 — Image Decoding & `uint8` H2D (`step_1_5_async_decode.json`)

- **Bottleneck**: Sequential `torchvision.io.decode_image` (`35.65 ms`) plus CPU `uint8 → float32` conversion (`47.41 ms`, 4x PCIe traffic: 80 MB vs 20 MB across 12 cameras).
- **Changes** (`src/cvs/data/projections.py::decode_camera_image`, `assign_colors`, `build_lidar_projections`):
  - Switched to bitwise-identical `torchcodec.decoders.decode_image(..., mode="RGB")` dispatched concurrently on a 6-thread pool before LiDAR H2D/projection so CPU decoding overlaps with GPU work.
  - Transferred raw `uint8` images via `.to(device, non_blocking=True)` and moved `.float().div_(255.0)` to GPU.
- **Effect**: `decode_images` dropped `35.65` → `6.54 ms` (**5.5x**), `assign_colors` dropped `47.41` → `23.85 ms` (**2.0x**); preproc `377.43` → `354.11 ms` (median `283.53` → `248.07 ms`); total inference `490.58` → `467.31 ms` (**2.95x** vs 0).

![Step 1.2 Flamegraph](flamegraphs/step_1_2_image_pipeline.svg)

## Step 1.3 — PyTorch GPU & SoA Layout (`step_1_3_pytorch_gpu.json`)

- **Bottleneck**: `depth_maps` (`139.55 ms`) and `project` (`84.91 ms`) were dominated by CPU→GPU `torch.full/zeros` allocations, 4x redundant `nonzero` GPU→CPU syncs per camera, `int64` point IDs, `float32` `colors`/`intensity`, and `einsum`'s `(6, N, 3)` workspace + unused `precomp` retention (~2 GB VRAM churn).
- **Changes** (`src/cvs/data/projections.py`, `scripts/benchmark.py`):
  - Repacked cached LiDAR into SoA `(3, N)` `float32` `xyz_soa.npy` + `(N,)` `uint8` `intensity.npy` (19% less H2D, zero GPU transpose); kept `colors` as `uint8` (normalizing target view only).
  - Replaced `einsum` with batched contiguous cuBLAS `torch.addmm(t, R, xyz_T)` + in-place `div_(z)` and freed `(z, x, y)` + skipped unused `precomp` during inference.
  - Allocated depth/index/output buffers directly with `device=device`, computed `pointcloud_ids` and `valid_pixels` via a single `nonzero` per camera, and switched point IDs to `int32`.
  - Passed a caller-owned reusable `ThreadPoolExecutor` into `build_lidar_projections` (eliminating per-sample thread spawn/join).
- **Effect**:
  - `depth_maps`: `139.55` → `70.38 ms` (**2.0x**); `project`: `84.91` → `36.46 ms` (**2.3x**); `h2d_lidar`: `42.35` → `31.47 ms`; `assign_colors`: `23.85` → `16.19 ms`; `decode_images`: `6.54` → `0.32 ms`; `construct_view`: `5.68` → `1.31 ms`.
  - Preproc: `354.11` → **`169.33 ms`** (**7.49x** vs 0); total inference: `467.31` → **`277.78 ms`** (**4.96x** vs 0, p95 `351.63 ms` = **6.67x**).
  - Peak VRAM: `3527.6` → **`1518.3 MB`** (**2.33x** lower, `-2,017 MB` vs 0).
  - Equivalence: 99.80% exact pixels within `1e-5`, projection `mean_abs = 4.5e-5`, U-Net output `mean_abs = 8.7e-5`.
- **Rejected trial**: `@torch.compile(dynamic=True)` on the visibility mask cut `depth_maps` `-11 ms` in isolation, but Dynamo guard/GIL overhead regressed end-to-end preproc by `+32–44 ms` — reverted.

![Step 1.3 Flamegraph](flamegraphs/step_1_3_pytorch_gpu.svg)

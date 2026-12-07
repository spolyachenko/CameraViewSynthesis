# Optimization Log

## Setup
- **GPU**: NVIDIA GeForce RTX 2060 (6.0 GB, CC 7.5, AC power)
- **Stack**: `torch 2.15.0+cu132`, CUDA `13.2`
- **Protocol** (`scripts/benchmark.py`): Inference = 3 warmup + 15 test samples; Train = 5 warmup + 50 batches (`bs=1`, `workers=0`); Val = 260 views (mean L1).

## Results

| Step | Change | Preproc (mean / median) | Forward | Infer Total (p95) | Infer VRAM | Train (img/s) | Train VRAM | Val L1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0** | Baseline | 1268.40 / 1053.45 ms | 109.66 ms | 1378.06 ms (2343.96) | 3535.4 MB | 395.83 ms (2.53) | 2999.8 MB | `0.10611112` |
| **1.1** | Uncompressed `(N, 4)` `lidar.npy` in `Cached_images` (plain `np.load`) | 711.61 / 556.05 ms (**1.78x**) | 110.61 ms | 822.22 ms (1428.71) (**1.68x**) | 3527.8 MB | — | — | `0.10611112` |
| **1.2** | Zero-copy `from_numpy` H2D + GPU-side `points`/`colors` allocation | 420.45 / 316.13 ms (**3.02x**) | 112.16 ms | 532.61 ms (862.82) (**2.59x**) | 3527.6 MB | — | — | `0.10611112` |
| **1.3** | Copy-on-write `mmap_mode="c"` for `lidar.npy` | 377.43 / 283.53 ms (**3.36x**) | 113.15 ms | 490.58 ms (780.67) (**2.81x**) | 3527.6 MB | — | — | `0.10611112` |

![Step-by-Step Inference Latency Reduction](progress.svg)

## Step 0 — Baseline (`step_00_baseline.json`)

![Step 0 Baseline Flamegraph](flamegraphs/step_0_baseline.svg)

## Step 1.1 — Uncompressed `lidar.npy` (`step_1_1_uncompressed_npy.json`)

- **Bottleneck**: `load_lidar` took `643.84 ms` (50.8% of preproc) on single-threaded CPU deflate decompression of `lidar.npz` (~8.65M pts avg, up to 12.9M).
- **Change** (`src/cvs/data/projections.py::read_lidar`): Pre-unpacked `[x, y, z, intensity]` into contiguous `(N, 4)` `float32` `Cached_images/<sample>/lidar.npy` and loaded with plain `np.load(..., allow_pickle=False)` (falling back to `lidar.npz` if uncached).
- **Effect**: `load_lidar` dropped `643.84 ms` → `43.80 ms` (**14.7x**); `h2d_lidar` stayed unchanged at `238.83 ms`. Total inference dropped `1378.06` → `822.22 ms` (**1.68x**).

![Step 1.1 Flamegraph](flamegraphs/step_1_1_uncompressed_npy.svg)

## Step 1.2 — Zero-Copy H2D & GPU Allocations (`step_1_2_gpu_lidar_alloc.json`)

- **Bottleneck**: `h2d_lidar` took `238.83 ms` (33.6% of preproc) copying arrays on CPU (`torch.tensor`, `torch.ones`, `torch.cat`, `torch.zeros_like`) and transferring 104 MB of zeros (`colors`) + 35 MB of ones over PCIe.
- **Change** (`src/cvs/data/projections.py::lidar_to_device`): Transferred the packed `(N, 4)` array directly via `torch.from_numpy(...).to(device)`, cloned column 3 to `intensity`, overwrote column 3 with `1.0` in-place on GPU to form `points`, and allocated `colors` directly on GPU (`torch.zeros(..., device=device)`).
- **Effect**: `h2d_lidar` dropped `238.83 ms` → `35.61 ms` (**6.7x**); preproc dropped `711.61` → `420.45 ms` (**1.69x** vs 1.1, **3.02x** vs 0); total inference dropped `822.22` → `532.61 ms` (**1.54x** vs 1.1, **2.59x** vs 0).

![Step 1.2 Flamegraph](flamegraphs/step_1_2_gpu_lidar_alloc.svg)

## Step 1.3 — Memory-Mapped `lidar.npy` (`step_1_3_npy_mmap.json`)

- **Bottleneck**: Plain `np.load` still spent `35.01 ms` allocating a ~138 MB heap buffer and copying from the OS page cache into user RAM before H2D.
- **Change** (`src/cvs/data/projections.py::read_lidar`): Switched to `np.load(cached_npy, mmap_mode="c", allow_pickle=False)` so CUDA copies directly from mapped page-cache memory without an intermediate user-space buffer copy.
- **Effect**: `load_lidar` dropped `35.01` → `1.73 ms` (`load_lidar + h2d_lidar`: `70.62` → `41.34 ms`, warm page cache); preproc dropped `420.45` → `377.43 ms` (`-43.0 ms`, **1.11x** vs 1.2, **3.36x** vs 0); total inference dropped `532.61` → `490.58 ms` (**2.81x** vs 0, p95 `780.67 ms`). Golden reference equivalence `< 1e-5`.

![Step 1.3 Flamegraph](flamegraphs/step_1_3_npy_mmap.svg)

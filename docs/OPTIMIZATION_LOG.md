# Optimization Log

## Hardware & Theoretical Limits

Measured on **RTX 2060 6 GB (mobile, AC power, WSL2)** with `torch 2.15.0+cu132` (3 warmup + 15 test samples; validation over 260 views).

| Resource | Measured Ceiling | Per-Sample Workload (mean `8.65M` pts, 12 RGB cams) | Theoretical Floor |
|---|---:|---|---:|
| PCIe CPU→GPU (pinned) | `6.76 GB/s` | `132.5 MB` FP32 (`80.6 MB` FP16: `51.9` xyz + `8.7` intensity + `20.0` RGB) | **`19.6 ms`** (`11.9 ms` FP16) |
| Host RAM copy (to pinned) | `7.78 GB/s` (1T) | `112.5 MB` FP32 (`60.6 MB` FP16) point cloud + intensity | **`14.5 ms`** (`7.8 ms` FP16) |
| CPU JPEG decode (4 cores) | `4 cores` | 12 JPEGs (`2.25 MB` compressed → `20.0 MB` RGB in pinned RAM) | **`14.8 ms`** (`10.8 ms` decode-only) |
| GPU Memory Bandwidth | `221.1 GB/s` (`264` spec) | `~282 MB` FP32 / `~230 MB` FP16 fused projection (`8.33 GB` unfused PyTorch) | **`1.28 ms`** / **`1.04 ms`** (`37.7 ms` unfused) |
| GPU Compute (FP32) | `5.12 TFLOP/s` (`5.18` spec) | Projection: `2.25 GFLOP` · U-Net forward: `445.8 GFLOP` (`4.80 GB` traffic) | **`0.44 ms`** · **`87.1 ms`** |
| GPU Compute (FP16 Tensor Core) | `21.30 TFLOP/s` (`41.5` spec) | U-Net forward: `445.8 GFLOP` (`2.40 GB` weights + activations) | **`20.9 ms`** (`10.9 ms` DRAM) |

## Summary

| Step | Focus | Preproc (median) | Forward | Total (p95) | GPU Mem | Val L1 |
|---|---|---:|---:|---:|---:|---:|
| **0** | Baseline | 1268.4 (1053.5) ms | 109.7 ms | 1378.1 (2344.0) ms | 3535 MB | `0.106111` |
| **1** | Host / Python Preprocessing | 169.3 (163.1) ms (**7.49x**) | 108.5 ms | 277.8 (351.6) ms (**4.96x**) | 1518 MB (**2.33x**) | `0.106111` |
| **2** | Custom CUDA Kernels & Pipelining | **54.1** (**52.6**) ms (**23.45x**) | 110.9 ms | 165.0 (178.2) ms (**8.35x**) | **651 MB** (**5.43x**) | `0.106111` |
| **3** | Model Forward (Pure FP32 — Zero-Copy TensorRT) | 63.7 (63.0) ms | 96.1 ms (`90.4` peak) (**1.14x**) | 159.8 (191.0) ms (**8.62x**) | `1072 MB` TRT (`153 MB` Torch) | `0.106111` |
| **4** | End-to-End FP16 (Zero-Copy TensorRT + FP16 Preproc) | **33.8** (**32.9**) ms (**37.49x**) | **32.7 ms** (`30.1` peak) (**3.36x**) | **66.5** (**72.4**) ms (**20.72x**) | **`406 MB` TRT** (`168 MB` Torch) | **`0.106122`** |

*(Baseline Train: `395.8 ms/batch`, `2.53 img/s`, `3000 MB` GPU memory)*

![Step-by-Step Inference Latency Reduction](progress.svg)

---

## Step 0 — Baseline

Running the U-Net forward pass takes `109.7 ms` — already at **79% of the FP32 compute ceiling** (`87.1 ms` floor) and less than 8% of total latency (`1378.1 ms`). The other `92%` (`1268.4 ms`) is preprocessing, roughly **65x slower than the `19.6 ms` PCIe transfer floor**.

![Step 0 Baseline](flamegraphs/step_0_baseline.svg)

---

## Step 1 — Host / Python Preprocessing

### Loading the Point Cloud and Copying It to the GPU

Loading the LiDAR point cloud (`643.8 ms`) and transferring it to the GPU (`240.1 ms`) take **`883.9 ms`** — **43x above the `20.5 ms` PCIe floor** for `138.4 MB` of `float32` coordinates and intensities.

Looking at [projections.py](../src/cvs/data/projections.py), every sample decompresses a zipped `.npz` archive on one CPU thread, copies the arrays into fresh tensors, and uploads `139 MB` of zero-filled color buffers and constant ones that could be created directly on the GPU.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td>

```python
loaded = np.load(path / "lidar.npz")
inten_np = loaded["intensity"]
intensity = torch.tensor(inten_np).to(dev)
xyz = torch.tensor(loaded["xyz"])
colors = torch.zeros_like(xyz).to(dev)
ones = torch.ones((xyz.size(0), 1))
points = torch.cat([xyz, ones], 1).to(dev)
```

</td>
<td>

```python
xyz_np = np.load(cache / "xyz.npy", mmap_mode="c")
inten_np = np.load(cache / "intensity.npy", mmap_mode="c")
intensity = torch.from_numpy(inten_np).to(dev)
xyz = torch.from_numpy(xyz_np).to(dev)
colors = torch.zeros_like(xyz, device=dev)
ones = torch.ones((xyz.size(0), 1), device=dev)
points = torch.cat([xyz, ones], 1)
```

</td>
</tr>
</table>

Pre-unpacking clouds into memory-mapped `.npy` files and allocating empty buffers on the GPU cut loading and transfer from **`883.9 → 41.3 ms` (21.4x)** — now within `~2x` of the raw PCIe floor — dropping preprocessing to **`377.4 ms` (3.36x)** and total latency to **`490.6 ms`**.

![LiDAR Loading and Transfer](flamegraphs/step_1_1_lidar_io.svg)

### Parallel JPEG Decoding and 8-Bit Image Transfers

Decoding the 12 camera JPEGs (`35.7 ms`) and transferring them to color the point cloud (`47.4 ms`) now take **`83.1 ms`**. Because 12 decoded RGB images are only `20.0 MB` as 8-bit pixels, the PCIe transfer floor is **`3.0 ms`** — yet the pipeline converts them to `float32` on the CPU (`80.0 MB`, `11.8 ms` floor) and decodes sequentially.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td>

```python
# Sequential decode after LiDAR work
imgs = [
    torchvision.io.decode_image(p)
    for p in img_paths
]
# float32 on CPU (80 MB over PCIe)
for im in imgs:
    gpu = im.float().to(dev) / 255.0
```

</td>
<td>

```python
# Parallel decode overlapped with LiDAR work
futs = [
    pool.submit(decode_image, p, mode="RGB")
    for p in img_paths
]
# Raw uint8 (20 MB over PCIe), cast on GPU
for fut in futs:
    gpu = fut.result().to(dev, non_blocking=True)
```

</td>
</tr>
</table>

Concurrent decoding with `torchcodec` and 8-bit GPU transfers cut decoding from **`35.7 → 6.5 ms` (5.5x)** and colorization from **`47.4 → 23.9 ms` (2.0x)**, bringing preprocessing down to **`354.1 ms`** (median `248.1 ms`).

![Parallel JPEG Decoding](flamegraphs/step_1_2_image_pipeline.svg)

### Memory Layout and PyTorch Projection Cleanup

Projecting `8.65M` points into 13 cameras (`84.9 ms`) and resolving nearest-point depth maps (`139.6 ms`) now take **`224.5 ms`**, with peak GPU memory at `3528 MB`. Yet the projection math is only **`2.25 GFLOP`** (`0.44 ms` compute floor) over `~282 MB` of essential data (`1.28 ms` memory floor) — meaning PyTorch is running **175x slower than the hardware limit**.

Looking at [projections.py](../src/cvs/data/projections.py), `torch.einsum` allocates large `(6, N, 3)` temporary workspaces, depth buffers are created on CPU before copying to GPU, each camera triggers 4 `torch.nonzero` GPU-to-CPU syncs with `int64` point indices, and integer colors/intensities are stored as 4-byte floats instead of single bytes.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td>

```python
# (N, 3) float32 xyz, float32 colors
colors = torch.zeros((N, 3), device=dev)
proj = torch.einsum("bij,nj->bni", P, pts)
zbuf = torch.full((H * W,), inf).to(dev)
ids = torch.full((H * W,), N, int64).to(dev)
```

</td>
<td>

```python
# Transposed (3, N) float32 xyz, uint8 colors
colors = torch.zeros((N, 3), dtype=uint8, device=dev)
proj = torch.addmm(t, R, xyz_T)
zbuf = torch.full((H * W,), inf, device=dev)
ids = torch.full((H * W,), N, int32, device=dev)
```

</td>
</tr>
</table>

Switching to a contiguous `(3, N)` coordinate layout with batched matrix multiplies, GPU-side allocations, `int32` indices, and `uint8` attributes cut projection and depth sorting from **`224.5 → 106.8 ms` (2.1x)**, preprocessing to **`169.3 ms` (7.49x)**, total latency to **`277.8 ms` (4.96x)**, and GPU memory from **`3528 → 1518 MB` (2.33x)**.

![Memory Layout and PyTorch Cleanup](flamegraphs/step_1_3_pytorch_gpu.svg)

### Why Move to Custom CUDA Kernels

Point-cloud loading (`10.6 ms`) and transfer (`31.5 ms`) now take **`42.0 ms`**. Because memory-mapped `.npy` files are not page-locked, CUDA must copy `112.5 MB` through pinned staging RAM (`14.5 ms` at `7.78 GB/s`) before the `16.6 ms` PCIe DMA (`112.5 MB / 6.76 GB/s`), giving a **`31.1 ms` serial floor** (or **`16.6 ms`** if fully chunk-overlapped — at most `~11–25 ms` recoverable here). By contrast, projection (`36.5 ms`) and depth sorting (`70.4 ms`) take **`106.8 ms`** (63% of preprocessing): PyTorch's unfused operators stream `~8.33 GB` of intermediate GPU tensors (**`37.7 ms`** floor even at `100%` of the `221.1 GB/s` memory ceiling) versus **`1.28 ms`** for a single fused pass (`~282 MB`). Closing that `~100 ms` gap requires a custom CUDA kernel first (which also lets us overlap chunked transfers afterward).

<details>
<summary>Tried &amp; Ruled Out</summary>

- `@torch.compile(dynamic=True)` on visibility masks (`+32–44 ms` end-to-end Dynamo overhead)
- Per-camera `addmm` (lower GPU memory, `+13.6 ms` from re-reading coordinates 13×)
- GPU JPEG decoding via `torchvision.io.decode_jpeg(..., device="cuda")` (`37.4 ms` vs `0.4 ms` exposed CPU decode)
- `cudaHostRegister` on memory-mapped `.npy` files (unsupported on WSL2)
- 6-worker JPEG decode pool (CPU contention with main thread vs 3 workers)

</details>

---

## Step 2 — Custom CUDA Kernels & Pipelining

### Fused Projection, Colorization, and View-Building Kernels

To eliminate the `8.33 GB` of intermediate tensor traffic and 26 `torch.nonzero` GPU-to-CPU synchronizations, [lidar_proj.cu](../src/cvs/kernels/lidar_proj.cu) fuses projection and depth sorting into a single pass over the coordinates (`~282 MB` total traffic, `8.0 FLOP/byte`): each point `(px, py, pz)` is loaded once into GPU registers across all 13 cameras, projected relative to the camera center (`KR @ (p - cam_pos)` to prevent `float32` precision loss), and written to a packed 64-bit depth buffer via `atomicMin`, followed by fused colorization and view-assembly kernels.

<table>
<tr><th>Before (PyTorch)</th><th>After (Fused CUDA)</th></tr>
<tr>
<td>

```python
# Project (writes 1.66 GB intermediate)
proj = torch.addmm(t, R, xyz_T)
x, y = proj[:, 0] / z, proj[:, 1] / z
# Depth sort (9x masks + 26x nonzero syncs)
zbuf.scatter_reduce_(0, idx, z, "amin")
ids.scatter_reduce_(0, idx, cand, "amin")
```

</td>
<td>

```cpp
// Project in registers (1x load, 13 cameras)
float z = kr[6]*dx + kr[7]*dy + kr[8]*dz;
int u = (kr[0]*dx + kr[1]*dy + kr[2]*dz) / z;
// Packed (depth, point_id) nearest-point update
uint64_t p = ((uint64_t)__float_as_uint(z) << 32) | id;
if (p < zbuf[pix]) atomicMin(&zbuf[pix], p);
```

</td>
</tr>
</table>

Fusing projection and depth sorting cut that stage from **`106.8 → 6.5 ms` (16.5x)** (`44 GB/s` effective under scattered atomic writes), dropping preprocessing to **`59.2 ms` (21.41x)**, total latency to **`169.9 ms` (8.11x)**, and peak GPU memory to **`651 MB` (5.43x)** with `>99.95%` exact raw pixel match to `float64` geometry.

![Fused CUDA Kernels](flamegraphs/step_2_1_cuda_kernel.svg)

### Overlapping Transfers and Kernel Execution on Multiple Streams

With the GPU kernel down to `6.5 ms`, four steps still run back-to-back: reading the point cloud (`9.6 ms`), copying it to the GPU (`29.0 ms`), running the projection kernel (`6.5 ms`), and uploading the 12 decoded images one by one to color points (`10.3 ms`).

For a `132.5 MB` FP32 payload (`103.8` xyz + `8.7` intensity + `20.0` RGB), the hard hardware ceilings are **`19.6 ms`** on PCIe (`132.5 MB / 6.76 GB/s`) and **`19.0 ms`** on 4 CPU cores (`(59 CPU-ms JPEGs + 14.5 CPU-ms point-cloud copy + 2.5 CPU-ms setup) / 4`), with `~6.5 ms` of GPU projection hidden behind transfers if streamed in chunks. Streaming `1M`-point chunks through reusable page-locked (pinned) host buffers on a second CUDA stream lets PCIe transfers overlap the projection kernel, while all 12 images upload in one batched copy into a single colorization launch.

<table>
<tr><th>Before (Serial)</th><th>After (Overlapped Streams)</th></tr>
<tr>
<td>

```python
# 1. Copy entire cloud, then project
xyz_T = torch.from_numpy(xyz_np).to(dev)


zbuf = ext.project_zbuffers(xyz_T, ...)

# 2. Upload and colorize 12 cameras one by one
for i, fut in enumerate(img_futs):
    img = fut.result().to(dev)
    ext.colorize_from_zbuf(zbuf, off, img, colors)
```

</td>
<td>

```python
# 1. Stream 1M chunks: copy_stream || compute_stream
for k, st in enumerate(range(0, n_pts, chunk)):
    np.copyto(pinned[slot], xyz_np[:, st:en])
    with stream(copy_s): gpu[slot].copy_(pinned[slot])
    ext.project_zbuffers_into(gpu[slot], ..., zbuf, st)

# 2. Upload all 12 images at once, 1 batched launch
gpu_imgs.copy_(pinned_imgs, non_blocking=True)
ext.colorize_all_from_zbuf(
    zbuf, offs, gpu_imgs, byte_offs, npix, colors)
```

</td>
</tr>
</table>

Overlapping transfers hid 97% of the projection kernel behind PCIe copies (`6.5 → 0.18 ms` exposed) and cut image colorization from **`10.3 → 7.6 ms`**, bringing preprocessing to **`54.1 ms` (median `52.6 ms`, 23.45x vs baseline)** and total inference to **`165.0 ms` (p95 `178.2 ms`, 8.35x)**.

![Overlapped Multi-Stream Pipeline](flamegraphs/step_2_2_pipelined_cuda.svg)

### Why Move to Model Forward

Preprocessing is down to **`54.1 ms`** (`median 52.6 ms`), with `97%` of the `6.5 ms` projection kernel hidden behind transfers (`0.18 ms` exposed). Against the three FP32 preprocessing hardware floors — **`19.6 ms`** PCIe DMA (`132.5 MB / 6.76 GB/s`), **`19.0 ms`** ideal 4-core CPU work (`76 CPU-ms / 4`), and **`8.5 ms`** GPU kernels — the remaining overhead comes from `mmap` page faults, CPU core contention between host copies and JPEG workers, and serialized image upload after the point cloud. Keeping coordinates in FP32 caps any further preprocessing win to `~15–20 ms`, whereas the U-Net forward pass (**`110.9 ms`**, `67%` of total latency) sits `23.8 ms` above its FP32 compute ceiling (**`87.1 ms`** = `445.8 GFLOP / 5.12 TFLOP/s`) and **`90.0 ms`** above its FP16 Tensor Core ceiling (**`20.9 ms`** = `445.8 GFLOP / 21.30 TFLOP/s`).

<details>
<summary>Tried &amp; Ruled Out</summary>

- 1-shot multi-threaded `mmap` copy + single PCIe transfer (`60.0 ms` vs `54.1 ms` chunked; `mmap_sem` contention and serialized copy/DMA)
- Alternative chunk sizes (`0.5M`, `0.75M`, `2M`, `3M`, `4.5M` points — all slower than `1.0M` across 15 samples)
- Persistent GPU scratch buffers in `ProjectionWorkspace` (`+148 MB` peak GPU memory during U-Net forward)
- `--fmad=false` for `P @ [p, 1]` `float32` cancellation (only `89% → 91%` vs `>99.95%` from `KR @ (p - cam_pos)`)
- Fusing `Resize(512, 512)` into the target view kernel (only `0.31 ms` total)

</details>

---

## Step 3 — Model Forward (Pure FP32)

### Removing Layout Permutes and Enabling cuDNN Autotuning

Profiling the `110.9 ms` FP32 forward pass shows convolutions take `~72 ms` (`67%`) while memory-bound operations (`GroupNorm`, `GELU`, channel scaling, concatenations, residual adds) take `~36 ms` (`33%`), sitting `23.8 ms` above the `87.1 ms` FP32 compute ceiling (`445.8 GFLOP / 5.12 TFLOP/s`).

Looking at [unet.py](../src/cvs/models/unet.py), every residual block transposes its entire 4D activation tensor to channels-last and back just to multiply by the 1D `gamma` vector (`(self.gamma * x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)`), forcing non-vectorized elementwise kernels, while cuDNN runs default heuristics instead of autotuning for our fixed `[1, 6, 512, 512]` shape.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td>

```python
if self.gamma is not None:
    x = (self.gamma * x.permute(0, 2, 3, 1))
    x = x.permute(0, 3, 1, 2)

with torch.no_grad():
    out = model(x)
```

</td>
<td>

```python
if self.gamma is not None:
    x = x * self.gamma.view(1, -1, 1, 1)


torch.backends.cudnn.benchmark = True
with torch.inference_mode():
    out = model(x)
```

</td>
</tr>
</table>

Replacing the double transpose with contiguous channel broadcasting and enabling cuDNN autotuning cut forward latency from **`110.9 → 100.7 ms` (`-10.2 ms`, `4.43 TFLOP/s`, 86.5% of the FP32 ceiling)** with zero numerical change (`mean_abs = 0.0`).

![PyTorch FP32 Eager Micro-Fixes](flamegraphs/step_3_1_fp32_eager.svg)

### Zero-Copy TensorRT 11.5 FP32 Engine

Even at `100.7 ms`, PyTorch still launches separate GPU kernels for each convolution, `GroupNorm`, `GELU`, `gamma` scale, and residual addition across all 9 residual blocks (`13.6 ms` above the `87.1 ms` FP32 ceiling).

Exporting `CustomUNet` to a static strongly-typed ONNX graph and compiling it with TensorRT 11.5 ([export_trt.py](../src/cvs/deploy/export_trt.py), [trt_runner.py](../src/cvs/deploy/trt_runner.py)) fuses those elementwise epilogues and selects optimal Turing FP32 kernels, while binding PyTorch's CUDA tensor pointer directly via `set_tensor_address` and `execute_async_v3` avoids any CPU copy.

<table>
<tr><th>Before (PyTorch Eager)</th><th>After (Zero-Copy TensorRT 11.5 FP32)</th></tr>
<tr>
<td>

```python
# Separate PyTorch kernel launches per layer
out = model(x)



```

</td>
<td>

```python
# Direct GPU pointer binding, fused TensorRT plan
ctx.set_tensor_address(in_name, x.data_ptr())
ctx.set_tensor_address(out_name, out_buf.data_ptr())
ctx.execute_async_v3(stream.cuda_stream)
```

</td>
</tr>
</table>

Zero-copy TensorRT FP32 cut forward latency to **`96.1 ms` sustained (`90.4 ms` peak boost, `4.64–4.93 TFLOP/s` — 91–96% of the RTX 2060's `5.12 TFLOP/s` FP32 ceiling)** with exact numerical agreement (`mean_abs = 2e-7`, 260-view Val L1 identical to 8 decimal places: **`0.10611112`**).

![Zero-Copy TensorRT 11.5 FP32](flamegraphs/step_3_3_trt_fp32.svg)

### Reaching the FP32 Hardware Ceiling

Both GPU stages have now reached their precision-preserving FP32 limits on this RTX 2060: custom CUDA projection jumped `16.5x` (`106.8 → 6.5 ms`, 97% hidden behind transfers), and TensorRT FP32 pushed `CustomUNet` to **91–96% of the empirical FP32 compute roof (`4.64–4.93` vs `5.12 TFLOP/s`, leaving only `3.3–9.0 ms` above the `87.1 ms` floor)**. Breaking past `87.1 ms` requires switching to half precision (`float16`), which lowers both floors at once: **`4.16x`** higher U-Net compute ceiling on FP16 Tensor Cores (**`21.30 TFLOP/s`**, **`20.9 ms`** compute floor, `2.40 GB` traffic = `10.9 ms` DRAM floor) and **`2x`** smaller LiDAR coordinates in preprocessing (`103.8 → 51.9 MB`, cutting the PCIe floor from **`19.6 → 11.9 ms`**).

<details>
<summary>Tried &amp; Ruled Out (Pure FP32)</summary>

- `channels_last` memory format in FP32 (`118.9 ms` vs `108.3 ms` — slower on Turing FP32 Winograd/GroupNorm kernels)
- `torch.compile(mode="reduce-overhead")` in FP32 (`101.5 ms` vs `100.7 ms` eager — cut PyTorch activation VRAM `651 → 287 MB`, but did not beat cuDNN FP32 conv latency)

</details>

---

## Step 4 — End-to-End FP16 Inference

### Exact Power-of-2 Rescaling for Overflow-Free FP16

Running naive half precision (`torch.autocast` or `.half()`) immediately outputs **`NaN`**. Tracing every layer across 16 samples shows why: each residual block's learned channel scale (`gamma`, initialized at `1e-6`) allowed intermediate outputs in 6 deep blocks to reach **`515,686`** — overflowing `float16`'s maximum finite value (`65,504`).

Because convolutions are linear and `GroupNorm` is scale-invariant across positive factors (32 groups over 1,024 concatenated channels never cross the 512 | 512 skip boundary), dividing the overflowing weights by a power of 2 ($s = 16$) keeps every convolution below `32,230 < 65,504` on FP16 Tensor Cores with zero retraining ([unet.py](../src/cvs/models/unet.py)). Propagating that $1/16$ factor through the 3 bottleneck blocks lets **all 17 `GroupNorm` layers, all 4 concatenations, all skip paths, and all block boundaries stay in pure FP16**; only the 5 deepest second convolutions promote briefly to FP32 before `GELU` and `gamma`.

<table>
<tr><th>Before (Overflowing Naive FP16)</th><th>After (Scale-Invariant All-FP16)</th></tr>
<tr>
<td>

```python
# Deep conv2 peaks at 515,686 -> inf -> NaN
h = self.gelu(self.conv1(self.norm(x)))
h = self.gelu(self.conv2(h))
if self.gamma is not None:
    h = h * self.gamma.view(1, -1, 1, 1)
return self.skip(x) + h
```

</td>
<td>

```python
# Pure FP16 norm/conv1/skip; W2/16 -> FP32 x16 on 5 deep blocks
h = self.gelu(self.conv1(self.norm(x)))
h = self.gelu(self.conv2(h).float() * 16.0)
if self.gamma is not None:
    h = h * self.gamma
return self.skip(x) + h.half()
```

</td>
</tr>
</table>

In PyTorch eager mode (`channels_last` + cuDNN autotuning), forward dropped **`96.1 → 60.2 ms` (`1.60x` vs TRT FP32)** with `471 MB` GPU memory and zero `NaN` (`mean_abs = 0.00017` vs FP32). Adding `torch.compile(mode="reduce-overhead")` fused elementwise epilogues into CUDA Graphs, cutting forward further to **`39.4 ms` (`median 39.1 ms`, `218 MB` GPU memory)**.

![PyTorch Eager Scaled FP16](flamegraphs/step_4_1_fp16_eager.svg)

### Native Strongly-Typed TensorRT 11.5 FP16 Engine

Compiling `FP16CustomUNet` with TensorRT 11.5 (`STRONGLY_TYPED`) initially dropped forward to **`37.5 ms`** (`91.7 ms` total) using the legacy ONNX exporter (`opset 19`, `dynamo=False`), which decomposed every `GroupNorm` into `Reshape + InstanceNormalization + Shape` and every `GELU` into separate math ops (`158` TensorRT layers).

Switching to PyTorch's Dynamo ONNX exporter (`opset 21`, `dynamo=True`, pure FP16 inputs/outputs) emits a clean 112-node graph with **17 native `GroupNormalization` and 18 native `Gelu` ops** ([export_trt.py](../src/cvs/deploy/export_trt.py)), shrinking the compiled engine to **`69.5 MB`** (vs `593 MB` FP32) and eliminating FP32↔FP16 casts around normalization and skip connections.

<table>
<tr><th>Before (Legacy ONNX Export, opset 19)</th><th>After (Dynamo Native ONNX, opset 21, FP16 I/O)</th></tr>
<tr>
<td>

```python
# Decomposed GroupNorm + FP32 boundary casts
export_model = prepare_fp16_model(model, fp16_io=False)
torch.onnx.export(
    export_model, (dummy_fp32,), onnx_path,
    opset_version=19, dynamo=False,
)
```

</td>
<td>

```python
# Native GroupNormalization + Gelu, pure FP16 I/O
export_model = prepare_fp16_model(model, fp16_io=True)
torch.onnx.export(
    export_model, (dummy_fp16,), onnx_path,
    opset_version=21, dynamo=True, external_data=False,
)
```

</td>
</tr>
</table>

Forward dropped from **`37.5 → 32.7 ms` sustained (`30.1 ms` peak AC boost — `13.6–14.8 TFLOP/s`, `64–70%` of the RTX 2060's `21.3 TFLOP/s` FP16 Tensor Core ceiling, `3.36–3.64x` vs baseline)**, cutting TensorRT GPU memory from **`1072 → 406 MB`** with full 260-view validation L1 at **`0.106122`** (vs `0.106111` FP32 baseline, `+0.000011`, `14.2 s` vs `38.1 s`).

![Zero-Copy TensorRT 11.5 FP16 (Legacy Export)](flamegraphs/step_4_3_trt_fp16.svg)

### Half-Precision Preprocessing, Packed Color Buffers, and 4-Camera Wave Pipelining

With U-Net forward down to `~30–33 ms`, preprocessing (`54.2 ms`) became `62%` of total latency again — bottlenecked by copying `103.8 MB` of `float32` point coordinates through host RAM and over PCIe (`19.6 ms` DMA floor).

Because LiDAR coordinates sit within `±100 m` of the vehicle once centered on the scene median, storing coordinates relative to that `float64` scene origin in `2.0M`-point chunked-contiguous `float16` cuts the coordinate payload in half (**`103.8 → 51.9 MB`**, lowering the total PCIe floor from **`19.6 → 11.9 ms`** for `80.6 MB`) while preserving geometry accuracy (verified across 15 training scenes: `0.16266` vs `0.16292` FP32 target L1).

In parallel, we upgraded [lidar_proj.cu](../src/cvs/kernels/lidar_proj.cu) and [projections.py](../src/cvs/data/projections.py) to match the FP16 pipeline end-to-end:
- **Fused FP16 CUDA kernels**: templated projection over `float16` chunks with an algebraic division-free frustum test before `1/z` (skipping ~80% of slow reciprocals), packed 32-bit `RGBX` point colors (one aligned 4-byte write/read instead of three scattered byte accesses), and direct `float16` `[6, H, W]` target view output so zero casts enter TensorRT.
- **Contention-free host threading and 4-camera waves**: replaced `torch.Tensor.copy_` inside the 4 JPEG decode workers with `np.copyto` (eliminating PyTorch OpenMP thread thrashing: `18.7 → 14.8 ms` on 12 images), moved intensity host copy off the decode pool onto the idle main thread during image DMA, and pipelined image uploads and colorization in **3 waves of 4 cameras** matching the 4-core CPU pool.

<table>
<tr><th>Before (FP32 Coords + 3-Byte Colors + 2x6 Waves)</th><th>After (Chunked FP16 Coords + Packed RGBX + 3x4 Waves)</th></tr>
<tr>
<td>

```python
# 103.8 MB float32 coords + torch.copy_ in workers
xyz_np = np.load("xyz_soa.npy", mmap_mode="r")
dst.copy_(decode_image(path).reshape(-1))

# Wait for 6 images, upload, colorize (3 byte writes/pt)
for fut in img_futures[:6]: fut.result()
gpu_imgs[:t0_b].copy_(pinned[:t0_b], non_blocking=True)
ext.colorize_all_from_zbuf(..., colors_3xN)
raw = ext.construct_view_from_zbuf(..., out_fp16=False)
```

</td>
<td>

```python
# 51.9 MB median-centered float16 coords + np.copyto
xyz_np = np.load("xyz_f16_chunks.npy", mmap_mode="r")
np.copyto(dst_np, decode_image(path).numpy().reshape(-1))

# 3 waves of 4 images (4 cores), packed uint32 RGBX
for w_idx, w_st in enumerate((0, 4, 8)):
    for fut in img_futures[w_st : w_st + 4]: fut.result()
    gpu_imgs[b0:b1].copy_(pinned[b0:b1], non_blocking=True)
    ext.colorize_all_from_zbuf(..., colors_rgbx)
raw = ext.construct_view_from_zbuf(..., out_fp16=True)
```

</td>
</tr>
</table>

Preprocessing dropped from **`54.2 → 33.8 ms` (`median 32.9 ms`, `p95 39.3 ms` — `1.60x` faster than Step 2 CUDA, `37.49x` faster than baseline)**, bringing end-to-end single-sample inference to **`66.5 ms` (`median 65.6 ms`, `p95 72.4 ms` — `15.0 FPS`, `20.72x` faster than baseline `1378.1 ms`, `32.39x` faster at p95)**.

![End-to-End FP16 Pipeline](flamegraphs/step_4_4_fp16_e2e.svg)

### GPU Roofline & Hardware Limit Analysis

Both stages are now bounded by the physical hardware ceilings of this 4-core CPU and mobile RTX 2060:

- **Preprocessing (`33.8 ms` mean, `32.9 ms` median)** vs three independent resource floors (`8.65M` pts, `80.6 MB` payload, 12 JPEGs):
  - **PCIe transfer floor**: **`11.9 ms`** (`51.9 MB` FP16 coords = `7.68 ms` + `20.0 MB` RGB = `2.96 ms` + `8.7 MB` intensity = `1.28 ms` at `6.76 GB/s`).
  - **4-core CPU floor**: **`17.3 ms`** ideal (`~59 CPU-ms` for 12 JPEG decodes + pinned copies + `7.8 CPU-ms` for `60.6 MB` point-cloud/intensity copy at `7.78 GB/s` + `2.5 CPU-ms` metadata/camera setup = `69.3 CPU-ms / 4 cores`).
  - **GPU kernel floor**: **`8.5 ms`** (`0.5 ms` resets + `6.3 ms` projection at `~37 GB/s` effective under scattered 64-bit `atomicMin` over a `57.9 MB` z-buffer `19x` larger than L2 + `1.2 ms` colorization + `0.5 ms` target assembly & resize).
  - **Gap (`33.8` vs `17.3 ms` ideal)**: `mmap` setup (`4.3 ms`), main-thread coordinate copying sharing 4 cores with 4 JPEG workers (`19.0 ms` chunked stream), and the exposed final wave of image DMA + colorization + target view (`9.8 ms`) account for the full `33.8 ms` (`1.95x` ideal zero-overhead 4-core CPU floor). Pushing much lower requires pre-decoded images on disk (removing the `59 CPU-ms` JPEG budget) or more CPU cores.
- **U-Net Forward (`32.7 ms` sustained / `30.1 ms` peak AC boost)** vs FP16 Tensor Core ceilings (`445.8 GFLOP`, `2.40 GB` weights + activations):
  - **FP16 compute floor**: **`20.9 ms`** (`445.8 GFLOP / 21.30 TFLOP/s`), strictly compute-bound above the **`10.9 ms`** DRAM floor (`2.40 GB / 221.1 GB/s`; arithmetic intensity `185.8` vs Turing's `96.3 FLOP/byte` FP16 ridge point).
  - **Gap (`9.2–11.8 ms` above `20.9 ms`)**: TensorRT layer profiling attributes `~67%` (`~20–22 ms`) to pure cuDNN/CASK FP16 convolutions (already at the `20.9 ms` floor), `~3.0 ms` (`8.3%`) to the unaligned `7×7` `head` (`64→3`, scalar FP16 because `3` output channels cannot use Tensor Cores), and `~7–8 ms` to 17 `GroupNorm`s, `Reformatting` around the `512×512` final decoder norm (`~1.4 ms`), and the 5 unavoidable FP32 `conv2` rescaling blocks preventing FP16 overflow.
  - **Takeaway**: On the roofline below, `CustomUNet` reaches **`13.6–14.8 TFLOP/s` (`64–70%` of the empirical FP16 roof)**. Breaking well below `~30 ms` requires **INT8 quantization** (`~42 TOP/s` Turing Tensor Cores, `~10.5 ms` compute floor) or architecture changes.

![RTX 2060 GPU Roofline](roofline.svg)

<details>
<summary>Tried &amp; Ruled Out (FP16)</summary>

- Naive `torch.autocast(fp16)` and `.half()` (`NaN` from `515,686` LayerScale activation peaks in 6 deep blocks exceeding `65,504` FP16 max)
- Removing `conv2_scale=16.0` on `expanding_blocks[1]` (`NaN` on 260-view validation; safely removed only on `expanding_blocks[2]`)
- `GELU(approximate="tanh")` in TensorRT 11.5 (`17%` slower than native ONNX exact `Gelu` due to lost `Conv + PWN(Gelu)` fusion)
- Channel-padding `head` (`64→4`, `64→8` + slice) and `stem` (`6→8`) for Tensor Core alignment (slower `3.69–3.71 ms` vs `3.60 ms` unpadded)
- TensorRT `builder_optimization_level = 4/5` (4–11+ min builds, mobile GPU thermal throttle to P8, no gain over `opt_level=3`)
- CUDA Graph capture around `ZeroCopyTensorRTPredictor` (`33.32` vs `33.31 ms` direct; `execute_async_v3` launch overhead is `<0.05 ms`)
- Batched GPU JPEG decoding via `libnvjpeg` (`nvjpegDecodeBatched`: `31.4 ms` on Turing RTX 2060 — no hardware NVDEC JPEG engine — vs `14.8 ms` 4-core CPU `torchvision`)
- `PIL` 4-thread JPEG decode (`36.9 ms` vs `14.8 ms` `torchvision`)
- Full-cloud `84 MB` pinned staging buffer + 4-thread parallel copy (evicted `Cached_images/` OS page cache on 7.5 GB WSL2 VM)
- Starting JPEG decodes before `read_lidar` (worker contention slowed `mmap`/`madvise` by `+2.2 ms`)

</details>

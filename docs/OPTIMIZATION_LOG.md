# Optimization Log

## Hardware & Theoretical Limits

Measured on **RTX 2060 6 GB (mobile, AC power, WSL2)** with `torch 2.15.0+cu132` (3 warmup + 15 test samples; validation over 260 views).

| Resource | Measured Ceiling | Per-Sample Workload (mean `8.65M` pts, 12 RGB cams) | Theoretical Floor |
|---|---:|---|---:|
| PCIe CPU→GPU (pinned) | `6.76 GB/s` | `132.5 MB` minimal payload (`103.8` xyz + `8.7` intensity + `20.0` RGB) | **`19.6 ms`** |
| Host RAM copy (fresh `mmap`) | `~6–7 GB/s` | `103.8 MB` point cloud across unmapped files (minor page faults) | **`~15–18 ms`** |
| GPU Memory Bandwidth | `221.1 GB/s` (`264` spec) | `~282 MB` fused projection pass (`8.33 GB` unfused PyTorch) | **`1.28 ms`** (`37.6 ms` unfused) |
| GPU Compute (FP32) | `5.12 TFLOP/s` (`5.18` spec) | Projection: `2.25 GFLOP` · U-Net forward: `445.8 GFLOP` | **`0.44 ms`** · **`87.1 ms`** |
| GPU Compute (FP16 Tensor Core) | `21.30 TFLOP/s` (`41.5` spec) | U-Net forward: `445.8 GFLOP` (`4.80 GB` weights + activations) | **`20.9 ms`** |

## Summary

| Step | Focus | Preproc (median) | Forward | Total (p95) | GPU Mem | Val L1 |
|---|---|---:|---:|---:|---:|---:|
| **0** | Baseline | 1268.4 (1053.5) ms | 109.7 ms | 1378.1 (2344.0) ms | 3535 MB | `0.106111` |
| **1** | Host / Python Preprocessing | 169.3 (163.1) ms (**7.49x**) | 108.5 ms | 277.8 (351.6) ms (**4.96x**) | 1518 MB (**2.33x**) | `0.106111` |
| **2** | Custom CUDA Kernels & Pipelining | **54.1** (**52.6**) ms (**23.45x**) | 110.9 ms | 165.0 (178.2) ms (**8.35x**) | **651 MB** (**5.43x**) | `0.106111` |
| **3** | Model Forward (Pure FP32 — Zero-Copy TensorRT) | 63.7 (63.0) ms | **96.1 ms** (`90.4` peak) (**1.15x**) | **159.8** (191.0) ms (**8.62x**) | `1072 MB` TRT (`153 MB` Torch) | `0.106111` |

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

Point-cloud loading and transfer now take `42.0 ms`. Because unmapped `.npy` files are not page-locked, CUDA must first fault and copy `112.5 MB` through pinned staging RAM (`~15–18 ms`) before the `16.6 ms` PCIe DMA (`~32–35 ms` serial floor) — leaving at most `~10–15 ms` to recover via chunked overlap. By contrast, projection (`36.5 ms`) and depth sorting (`70.4 ms`) take **`106.8 ms`** (63% of preprocessing): PyTorch's unfused operators stream `~8.33 GB` of intermediate GPU tensors (`37.6 ms` floor even at `100%` of the `221 GB/s` memory ceiling) versus **`1.28 ms`** for a single fused pass (`~282 MB`). Closing that `~100 ms` gap requires a custom CUDA kernel first (which also lets us overlap chunked transfers afterward).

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

For a `132.5 MB` lossless payload (`103.8` xyz + `8.7` intensity + `20.0` RGB), moving data across unmapped files (`~15–18 ms` host copy/page faults) and `6.76 GB/s` PCIe (`19.6 ms` DMA floor) puts the overlapped single-sample floor around **`~35–45 ms`**. Streaming `1M`-point chunks through reusable page-locked (pinned) host buffers on a second CUDA stream lets PCIe transfers overlap the projection kernel, while all 12 images upload in one batched copy into a single colorization launch.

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

Preprocessing is down to **`54.1 ms`** (`median 52.6 ms`), with `97%` of the `6.5 ms` projection kernel hidden behind moving `132.5 MB` through host memory (`~15–18 ms` across unmapped files) and PCIe (`19.6 ms` DMA floor). The U-Net forward pass (`110.9 ms`, 67% of remaining latency) now dominates — sitting at **79% of the FP32 compute ceiling (`87.1 ms` floor)** with a **4x lower floor (`20.9 ms`)** on FP16 Tensor Cores.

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

The roofline plot below confirms both GPU stages have now hit their precision-preserving limits on this RTX 2060: custom CUDA projection jumped `16.5x` up and right (`0.27 → 8.0 FLOP/byte`, `106.8 → 6.5 ms`, 97% hidden behind transfers), and TensorRT FP32 pushed `CustomUNet` to **91–96% of the empirical FP32 roof (`5.12 TFLOP/s`, `87.1 ms` floor)**. Going faster from here requires either **reducing precision** (FP16 Tensor Cores at `21.3 TFLOP/s` / `20.9 ms` floor, or INT8 Tensor Cores) or **compact point-cloud encoding** (`uint24` / `fp16` in preprocessing).

![RTX 2060 GPU Roofline](roofline.svg)

<details>
<summary>Tried &amp; Ruled Out (Pure FP32)</summary>

- `channels_last` memory format in FP32 (`118.9 ms` vs `108.3 ms` — slower on Turing FP32 Winograd/GroupNorm kernels)
- `torch.compile(mode="reduce-overhead")` in FP32 (`101.5 ms` vs `100.7 ms` eager — cut PyTorch activation VRAM `651 → 287 MB`, but did not beat cuDNN FP32 conv latency)

</details>

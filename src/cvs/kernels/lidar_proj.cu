#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>

namespace {

constexpr unsigned long long kEmptyZBuf = 0xFFFFFFFFFFFFFFFFULL;
constexpr int kMaxCams = 16;

template <typename CoordT> __device__ __forceinline__ float load_coord(const CoordT* ptr, int32_t idx);

template <> __device__ __forceinline__ float load_coord<float>(const float* ptr, int32_t idx) { return ptr[idx]; }

template <> __device__ __forceinline__ float load_coord<__half>(const __half* ptr, int32_t idx) {
    return __half2float(ptr[idx]);
}

template <typename CoordT>
__global__ __launch_bounds__(256) void project_zbuffer_kernel_impl(
    const CoordT* __restrict__ xs,
    const CoordT* __restrict__ ys,
    const CoordT* __restrict__ zs,
    const float* __restrict__ P_all,     // (C, 12): [KR (0..8), cam_pos_rel (9..11)]
    const int32_t* __restrict__ widths,  // (C,)
    const int32_t* __restrict__ heights, // (C,)
    const int32_t* __restrict__ offsets, // (C,)
    unsigned long long* __restrict__ zbuf,
    int32_t N,
    uint32_t point_offset,
    int32_t C) {
    __shared__ float sP[kMaxCams * 12];
    __shared__ int32_t sW[kMaxCams];
    __shared__ int32_t sH[kMaxCams];
    __shared__ int32_t sOff[kMaxCams];

    if (threadIdx.x < C * 12) {
        sP[threadIdx.x] = P_all[threadIdx.x];
    }
    if (threadIdx.x < C) {
        sW[threadIdx.x] = widths[threadIdx.x];
        sH[threadIdx.x] = heights[threadIdx.x];
        sOff[threadIdx.x] = offsets[threadIdx.x];
    }
    __syncthreads();

    const int32_t start = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

    for (int32_t idx = start; idx < N; idx += stride) {
        const float px = load_coord(xs, idx);
        const float py = load_coord(ys, idx);
        const float pz = load_coord(zs, idx);
        const uint32_t global_idx = point_offset + static_cast<uint32_t>(idx);

#pragma unroll 1
        for (int c = 0; c < C; ++c) {
            const float* P = sP + c * 12;
            const float dx = px - P[9];
            const float dy = py - P[10];
            const float dz = pz - P[11];

            const float z = P[6] * dx + P[7] * dy + P[8] * dz;
            if (!(z > 0.0f)) continue;

            // Algebraic frustum check before 1/z skips ~80% of slow FP reciprocals
            const int32_t w = sW[c];
            const float num_u = P[0] * dx + P[1] * dy + P[2] * dz;
            if (!(num_u >= 0.0f && num_u < static_cast<float>(w) * z)) continue;

            const int32_t h = sH[c];
            const float num_v = P[3] * dx + P[4] * dy + P[5] * dz;
            if (!(num_v >= 0.0f && num_v < static_cast<float>(h) * z)) continue;

            const float inv_z = 1.0f / z;
            const int32_t xi = min(static_cast<int32_t>(num_u * inv_z), w - 1);
            const int32_t yi = min(static_cast<int32_t>(num_v * inv_z), h - 1);
            const int32_t pix = sOff[c] + yi * w + xi;

            const unsigned long long depth_bits = static_cast<unsigned long long>(__float_as_uint(z)) << 32;
            const unsigned long long packed = depth_bits | static_cast<unsigned long long>(global_idx);

            if (packed < zbuf[pix]) {
                atomicMin(&zbuf[pix], packed);
            }
        }
    }
}

__global__
__launch_bounds__(256) void colorize_from_zbuf_kernel(const unsigned long long* __restrict__ zbuf_cam,
                                                      const uint8_t* __restrict__ img, // (3, H, W) contiguous uint8
                                                      uint32_t* __restrict__ colors,   // (N,) packed RGBX uint32
                                                      int32_t num_pixels) {
    const int32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;

    const unsigned long long val = zbuf_cam[pix];
    if (val == kEmptyZBuf) return;

    const uint32_t pid = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
    const uint32_t r = static_cast<uint32_t>(img[pix]);
    const uint32_t g = static_cast<uint32_t>(img[pix + num_pixels]);
    const uint32_t b = static_cast<uint32_t>(img[pix + 2 * num_pixels]);
    colors[pid] = r | (g << 8) | (b << 16);
}

template <typename OutT> __device__ __forceinline__ OutT cast_out(float v);

template <> __device__ __forceinline__ float cast_out<float>(float v) { return v; }

template <> __device__ __forceinline__ __half cast_out<__half>(float v) { return __float2half_rn(v); }

template <typename OutT>
__global__
__launch_bounds__(256) void construct_view_kernel_impl(const unsigned long long* __restrict__ zbuf_cam,
                                                       const uint32_t* __restrict__ colors,   // (N,) packed RGBX uint32
                                                       const uint8_t* __restrict__ intensity, // (N,) contiguous uint8
                                                       OutT* __restrict__ out, // (6, H, W) contiguous float32/float16
                                                       int32_t num_pixels) {
    const int32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;

    const unsigned long long val = zbuf_cam[pix];
    if (val == kEmptyZBuf) {
        const OutT zero = cast_out<OutT>(0.0f);
        out[0 * num_pixels + pix] = zero;
        out[1 * num_pixels + pix] = zero;
        out[2 * num_pixels + pix] = zero;
        out[3 * num_pixels + pix] = zero;
        out[4 * num_pixels + pix] = zero;
        out[5 * num_pixels + pix] = zero;
        return;
    }

    const uint32_t pid = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
    const float depth = __uint_as_float(static_cast<uint32_t>(val >> 32));
    const uint32_t rgb = colors[pid];
    constexpr float kInv255 = 1.0f / 255.0f;

    out[0 * num_pixels + pix] = cast_out<OutT>(static_cast<float>(rgb & 0xFFU) * kInv255);
    out[1 * num_pixels + pix] = cast_out<OutT>(static_cast<float>((rgb >> 8) & 0xFFU) * kInv255);
    out[2 * num_pixels + pix] = cast_out<OutT>(static_cast<float>((rgb >> 16) & 0xFFU) * kInv255);
    out[3 * num_pixels + pix] = cast_out<OutT>(1.0f);
    out[4 * num_pixels + pix] = cast_out<OutT>(1.0f / (depth + 1e-6f));
    out[5 * num_pixels + pix] = cast_out<OutT>(static_cast<float>(intensity[pid]) * kInv255);
}

} // namespace

void reset_zbuf(torch::Tensor& zbuf) {
    TORCH_CHECK(zbuf.is_cuda() && zbuf.is_contiguous() && zbuf.dtype() == torch::kInt64,
                "zbuf must be contiguous CUDA int64");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemsetAsync(zbuf.data_ptr<int64_t>(), 0xFF, zbuf.nbytes(), stream));
}

void project_zbuffers_into(const torch::Tensor& xyz_soa, // (3, N) float32 or float16 CUDA (row-contiguous)
                           const torch::Tensor& P_all,   // (C, 3, 4) float32 CUDA
                           const torch::Tensor& widths,  // (C,) int32 CUDA
                           const torch::Tensor& heights, // (C,) int32 CUDA
                           const torch::Tensor& offsets, // (C,) int32 CUDA
                           torch::Tensor& zbuf,          // (total_pixels,) int64 CUDA
                           int64_t point_offset) {
    TORCH_CHECK(xyz_soa.is_cuda() && xyz_soa.dim() == 2 && xyz_soa.size(0) == 3 && xyz_soa.stride(1) == 1,
                "xyz_soa must be row-contiguous CUDA float32/float16 of shape (3, N)");
    TORCH_CHECK(P_all.is_cuda() && P_all.is_contiguous() && P_all.dim() == 3 && P_all.size(1) == 3 &&
                    P_all.size(2) == 4,
                "P_all must be contiguous CUDA float32 of shape (C, 3, 4)");
    TORCH_CHECK(zbuf.is_cuda() && zbuf.is_contiguous() && zbuf.dtype() == torch::kInt64,
                "zbuf must be contiguous CUDA int64");

    const int32_t C = static_cast<int32_t>(P_all.size(0));
    TORCH_CHECK(C > 0 && C <= kMaxCams, "C must be in [1, 16]");

    const int32_t N = static_cast<int32_t>(xyz_soa.size(1));
    const int64_t row_stride = xyz_soa.stride(0);
    auto* zbuf_ptr = reinterpret_cast<unsigned long long*>(zbuf.data_ptr<int64_t>());

    constexpr int threads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((static_cast<int64_t>(N) + threads - 1) / threads, 4096));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    if (xyz_soa.dtype() == torch::kFloat16) {
        const auto* base = reinterpret_cast<const __half*>(xyz_soa.data_ptr<at::Half>());
        project_zbuffer_kernel_impl<__half><<<blocks, threads, 0, stream>>>(base,
                                                                            base + row_stride,
                                                                            base + 2 * row_stride,
                                                                            P_all.data_ptr<float>(),
                                                                            widths.data_ptr<int32_t>(),
                                                                            heights.data_ptr<int32_t>(),
                                                                            offsets.data_ptr<int32_t>(),
                                                                            zbuf_ptr,
                                                                            N,
                                                                            static_cast<uint32_t>(point_offset),
                                                                            C);
    } else {
        TORCH_CHECK(xyz_soa.dtype() == torch::kFloat32, "xyz_soa must be float32 or float16");
        const float* base = xyz_soa.data_ptr<float>();
        project_zbuffer_kernel_impl<float><<<blocks, threads, 0, stream>>>(base,
                                                                           base + row_stride,
                                                                           base + 2 * row_stride,
                                                                           P_all.data_ptr<float>(),
                                                                           widths.data_ptr<int32_t>(),
                                                                           heights.data_ptr<int32_t>(),
                                                                           offsets.data_ptr<int32_t>(),
                                                                           zbuf_ptr,
                                                                           N,
                                                                           static_cast<uint32_t>(point_offset),
                                                                           C);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor project_zbuffers(const torch::Tensor& xyz_soa,
                               const torch::Tensor& P_all,
                               const torch::Tensor& widths,
                               const torch::Tensor& heights,
                               const torch::Tensor& offsets,
                               int64_t total_pixels) {
    auto zbuf = torch::empty({total_pixels}, xyz_soa.options().dtype(torch::kInt64));
    reset_zbuf(zbuf);
    project_zbuffers_into(xyz_soa, P_all, widths, heights, offsets, zbuf, 0);
    return zbuf;
}

void colorize_from_zbuf(const torch::Tensor& zbuf, int64_t offset, const torch::Tensor& img, torch::Tensor& colors) {
    TORCH_CHECK(zbuf.is_cuda() && img.is_cuda() && colors.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(img.is_contiguous() && img.dtype() == torch::kUInt8 && img.dim() == 3 && img.size(0) == 3,
                "img must be contiguous CUDA uint8 of shape (3, H, W)");
    TORCH_CHECK(colors.is_contiguous() && colors.dtype() == torch::kInt32,
                "colors must be contiguous CUDA int32 (packed RGBX)");

    const auto* zbuf_ptr = reinterpret_cast<const unsigned long long*>(zbuf.data_ptr<int64_t>());
    auto* colors_ptr = reinterpret_cast<uint32_t*>(colors.data_ptr<int32_t>());
    const int32_t num_pixels = static_cast<int32_t>(img.size(1) * img.size(2));
    constexpr int threads = 256;
    const int blocks = (num_pixels + threads - 1) / threads;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    colorize_from_zbuf_kernel<<<blocks, threads, 0, stream>>>(
        zbuf_ptr + offset, img.data_ptr<uint8_t>(), colors_ptr, num_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void colorize_all_from_zbuf(const torch::Tensor& zbuf,
                            const std::vector<int64_t>& zbuf_offsets,
                            const torch::Tensor& imgs_flat,
                            const std::vector<int64_t>& img_byte_offsets,
                            const std::vector<int32_t>& img_pixels,
                            torch::Tensor& colors) {
    TORCH_CHECK(zbuf.is_cuda() && imgs_flat.is_cuda() && colors.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(imgs_flat.is_contiguous() && imgs_flat.dtype() == torch::kUInt8,
                "imgs_flat must be contiguous CUDA uint8");
    TORCH_CHECK(colors.is_contiguous() && colors.dtype() == torch::kInt32,
                "colors must be contiguous CUDA int32 (packed RGBX)");

    const size_t n_cams = zbuf_offsets.size();
    TORCH_CHECK(img_byte_offsets.size() == n_cams && img_pixels.size() == n_cams, "Mismatched camera vectors");

    const auto* zbuf_ptr = reinterpret_cast<const unsigned long long*>(zbuf.data_ptr<int64_t>());
    const auto* imgs_ptr = imgs_flat.data_ptr<uint8_t>();
    auto* colors_ptr = reinterpret_cast<uint32_t*>(colors.data_ptr<int32_t>());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    constexpr int threads = 256;

    for (size_t c = 0; c < n_cams; ++c) {
        const int32_t npix = img_pixels[c];
        const int blocks = (npix + threads - 1) / threads;
        colorize_from_zbuf_kernel<<<blocks, threads, 0, stream>>>(
            zbuf_ptr + zbuf_offsets[c], imgs_ptr + img_byte_offsets[c], colors_ptr, npix);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor construct_view_from_zbuf(const torch::Tensor& zbuf,
                                       int64_t offset,
                                       int64_t h,
                                       int64_t w,
                                       const torch::Tensor& colors,
                                       const torch::Tensor& intensity,
                                       bool out_fp16 = false) {
    TORCH_CHECK(zbuf.is_cuda() && colors.is_cuda() && intensity.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(colors.is_contiguous() && colors.dtype() == torch::kInt32,
                "colors must be contiguous CUDA int32 (packed RGBX)");
    TORCH_CHECK(intensity.is_contiguous() && intensity.dtype() == torch::kUInt8,
                "intensity must be contiguous CUDA uint8");

    const auto* zbuf_ptr = reinterpret_cast<const unsigned long long*>(zbuf.data_ptr<int64_t>());
    const auto* colors_ptr = reinterpret_cast<const uint32_t*>(colors.data_ptr<int32_t>());
    const int32_t num_pixels = static_cast<int32_t>(h * w);
    constexpr int threads = 256;
    const int blocks = (num_pixels + threads - 1) / threads;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    if (out_fp16) {
        auto out = torch::empty({6, h, w}, zbuf.options().dtype(torch::kFloat16));
        construct_view_kernel_impl<__half>
            <<<blocks, threads, 0, stream>>>(zbuf_ptr + offset,
                                             colors_ptr,
                                             intensity.data_ptr<uint8_t>(),
                                             reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                                             num_pixels);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }

    auto out = torch::empty({6, h, w}, zbuf.options().dtype(torch::kFloat32));
    construct_view_kernel_impl<float><<<blocks, threads, 0, stream>>>(
        zbuf_ptr + offset, colors_ptr, intensity.data_ptr<uint8_t>(), out.data_ptr<float>(), num_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reset_zbuf", &reset_zbuf, "Reset z-buffer via cudaMemsetAsync(0xFF)");
    m.def("project_zbuffers_into", &project_zbuffers_into, "Project chunk of fp32/fp16 SoA points into z-buffer");
    m.def("project_zbuffers", &project_zbuffers, "Fused multi-camera LiDAR projection + packed atomicMin z-buffer");
    m.def("colorize_from_zbuf", &colorize_from_zbuf, "Pixel-parallel packed RGBX color scatter from z-buffer");
    m.def("colorize_all_from_zbuf", &colorize_all_from_zbuf, "Batched sequential packed RGBX color scatter");
    m.def("construct_view_from_zbuf",
          &construct_view_from_zbuf,
          "Single-pass 6-channel fp32/fp16 view construction from z-buffer",
          py::arg("zbuf"),
          py::arg("offset"),
          py::arg("h"),
          py::arg("w"),
          py::arg("colors"),
          py::arg("intensity"),
          py::arg("out_fp16") = false);
}

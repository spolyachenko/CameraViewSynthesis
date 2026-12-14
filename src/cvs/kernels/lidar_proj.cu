#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>

namespace {

constexpr unsigned long long kEmptyZBuf = 0xFFFFFFFFFFFFFFFFULL;
constexpr int kMaxCams = 16;

__global__ void project_zbuffer_kernel(
    const float* __restrict__ xs,
    const float* __restrict__ ys,
    const float* __restrict__ zs,
    const float* __restrict__ P_all,      // (C, 12): [KR (0..8), cam_pos (9..11)]
    const int32_t* __restrict__ widths,   // (C,)
    const int32_t* __restrict__ heights,  // (C,)
    const int32_t* __restrict__ offsets,  // (C,)
    unsigned long long* __restrict__ zbuf,
    int64_t N,
    int64_t point_offset,
    int32_t C
) {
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

    const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = start; idx < N; idx += stride) {
        const float px = xs[idx];
        const float py = ys[idx];
        const float pz = zs[idx];
        const uint32_t global_idx = static_cast<uint32_t>(point_offset + idx);

        #pragma unroll 1
        for (int c = 0; c < C; ++c) {
            const float* P = sP + c * 12;
            const float dx = px - P[9];
            const float dy = py - P[10];
            const float dz = pz - P[11];

            const float z = P[6] * dx + P[7] * dy + P[8] * dz;
            if (!(z > 0.0f)) continue;

            const float inv_z = 1.0f / z;
            const int32_t w = sW[c];
            const float u = (P[0] * dx + P[1] * dy + P[2] * dz) * inv_z;
            if (!(u >= 0.0f && u < static_cast<float>(w))) continue;

            const int32_t h = sH[c];
            const float v = (P[3] * dx + P[4] * dy + P[5] * dz) * inv_z;
            if (!(v >= 0.0f && v < static_cast<float>(h))) continue;

            const int32_t xi = static_cast<int32_t>(u);
            const int32_t yi = static_cast<int32_t>(v);
            const int64_t pix = static_cast<int64_t>(sOff[c]) + static_cast<int64_t>(yi) * w + xi;

            const unsigned long long depth_bits = static_cast<unsigned long long>(__float_as_uint(z)) << 32;
            const unsigned long long packed = depth_bits | static_cast<unsigned long long>(global_idx);

            if (packed < zbuf[pix]) {
                atomicMin(&zbuf[pix], packed);
            }
        }
    }
}

__global__ void colorize_from_zbuf_kernel(
    const unsigned long long* __restrict__ zbuf_cam,
    const uint8_t* __restrict__ img,  // (3, H, W) contiguous uint8
    uint8_t* __restrict__ colors,     // (N, 3) contiguous uint8
    int32_t num_pixels
) {
    const int32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;

    const unsigned long long val = zbuf_cam[pix];
    if (val == kEmptyZBuf) return;

    const uint32_t pid = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
    const int64_t c_off = static_cast<int64_t>(pid) * 3;
    colors[c_off + 0] = img[pix];
    colors[c_off + 1] = img[pix + num_pixels];
    colors[c_off + 2] = img[pix + 2 * num_pixels];
}

__global__ void construct_view_kernel(
    const unsigned long long* __restrict__ zbuf_cam,
    const uint8_t* __restrict__ colors,     // (N, 3) contiguous uint8
    const uint8_t* __restrict__ intensity,  // (N,) contiguous uint8
    float* __restrict__ out,                // (6, H, W) contiguous float32
    int32_t num_pixels
) {
    const int32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;

    const unsigned long long val = zbuf_cam[pix];
    if (val == kEmptyZBuf) {
        out[0 * num_pixels + pix] = 0.0f;
        out[1 * num_pixels + pix] = 0.0f;
        out[2 * num_pixels + pix] = 0.0f;
        out[3 * num_pixels + pix] = 0.0f;
        out[4 * num_pixels + pix] = 0.0f;
        out[5 * num_pixels + pix] = 0.0f;
        return;
    }

    const uint32_t pid = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
    const float depth = __uint_as_float(static_cast<uint32_t>(val >> 32));
    const int64_t c_off = static_cast<int64_t>(pid) * 3;
    constexpr float kInv255 = 1.0f / 255.0f;

    out[0 * num_pixels + pix] = static_cast<float>(colors[c_off + 0]) * kInv255;
    out[1 * num_pixels + pix] = static_cast<float>(colors[c_off + 1]) * kInv255;
    out[2 * num_pixels + pix] = static_cast<float>(colors[c_off + 2]) * kInv255;
    out[3 * num_pixels + pix] = 1.0f;
    out[4 * num_pixels + pix] = 1.0f / (depth + 1e-6f);
    out[5 * num_pixels + pix] = static_cast<float>(intensity[pid]) * kInv255;
}

}  // namespace

void reset_zbuf(torch::Tensor& zbuf) {
    TORCH_CHECK(zbuf.is_cuda() && zbuf.is_contiguous() && zbuf.dtype() == torch::kInt64,
                "zbuf must be contiguous CUDA int64");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemsetAsync(zbuf.data_ptr<int64_t>(), 0xFF, zbuf.nbytes(), stream));
}

void project_zbuffers_into(
    const torch::Tensor& xyz_soa,  // (3, N) float32 CUDA (row-contiguous)
    const torch::Tensor& P_all,    // (C, 3, 4) float32 CUDA
    const torch::Tensor& widths,   // (C,) int32 CUDA
    const torch::Tensor& heights,  // (C,) int32 CUDA
    const torch::Tensor& offsets,  // (C,) int32 CUDA
    torch::Tensor& zbuf,           // (total_pixels,) int64 CUDA
    int64_t point_offset
) {
    TORCH_CHECK(xyz_soa.is_cuda() && xyz_soa.dim() == 2 && xyz_soa.size(0) == 3 && xyz_soa.stride(1) == 1,
                "xyz_soa must be row-contiguous CUDA float32 of shape (3, N)");
    TORCH_CHECK(P_all.is_cuda() && P_all.is_contiguous() && P_all.dim() == 3 && P_all.size(1) == 3 && P_all.size(2) == 4,
                "P_all must be contiguous CUDA float32 of shape (C, 3, 4)");
    TORCH_CHECK(zbuf.is_cuda() && zbuf.is_contiguous() && zbuf.dtype() == torch::kInt64,
                "zbuf must be contiguous CUDA int64");

    const int32_t C = static_cast<int32_t>(P_all.size(0));
    TORCH_CHECK(C > 0 && C <= kMaxCams, "C must be in [1, 16]");

    const int64_t N = xyz_soa.size(1);
    const int64_t row_stride = xyz_soa.stride(0);
    const float* base = xyz_soa.data_ptr<float>();
    auto* zbuf_ptr = reinterpret_cast<unsigned long long*>(zbuf.data_ptr<int64_t>());

    constexpr int threads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((N + threads - 1) / threads, 4096));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    project_zbuffer_kernel<<<blocks, threads, 0, stream>>>(
        base,
        base + row_stride,
        base + 2 * row_stride,
        P_all.data_ptr<float>(),
        widths.data_ptr<int32_t>(),
        heights.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        zbuf_ptr,
        N,
        point_offset,
        C
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor project_zbuffers(
    const torch::Tensor& xyz_soa,
    const torch::Tensor& P_all,
    const torch::Tensor& widths,
    const torch::Tensor& heights,
    const torch::Tensor& offsets,
    int64_t total_pixels
) {
    auto zbuf = torch::empty({total_pixels}, xyz_soa.options().dtype(torch::kInt64));
    reset_zbuf(zbuf);
    project_zbuffers_into(xyz_soa, P_all, widths, heights, offsets, zbuf, 0);
    return zbuf;
}

void colorize_from_zbuf(
    const torch::Tensor& zbuf,
    int64_t offset,
    const torch::Tensor& img,
    torch::Tensor& colors
) {
    TORCH_CHECK(zbuf.is_cuda() && img.is_cuda() && colors.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(img.is_contiguous() && img.dtype() == torch::kUInt8 && img.dim() == 3 && img.size(0) == 3,
                "img must be contiguous CUDA uint8 of shape (3, H, W)");
    TORCH_CHECK(colors.is_contiguous() && colors.dtype() == torch::kUInt8,
                "colors must be contiguous CUDA uint8");

    const auto* zbuf_ptr = reinterpret_cast<const unsigned long long*>(zbuf.data_ptr<int64_t>());
    const int32_t num_pixels = static_cast<int32_t>(img.size(1) * img.size(2));
    constexpr int threads = 256;
    const int blocks = (num_pixels + threads - 1) / threads;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    colorize_from_zbuf_kernel<<<blocks, threads, 0, stream>>>(
        zbuf_ptr + offset,
        img.data_ptr<uint8_t>(),
        colors.data_ptr<uint8_t>(),
        num_pixels
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void colorize_all_from_zbuf(
    const torch::Tensor& zbuf,
    const std::vector<int64_t>& zbuf_offsets,
    const torch::Tensor& imgs_flat,
    const std::vector<int64_t>& img_byte_offsets,
    const std::vector<int32_t>& img_pixels,
    torch::Tensor& colors
) {
    TORCH_CHECK(zbuf.is_cuda() && imgs_flat.is_cuda() && colors.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(imgs_flat.is_contiguous() && imgs_flat.dtype() == torch::kUInt8,
                "imgs_flat must be contiguous CUDA uint8");
    TORCH_CHECK(colors.is_contiguous() && colors.dtype() == torch::kUInt8,
                "colors must be contiguous CUDA uint8");

    const size_t n_cams = zbuf_offsets.size();
    TORCH_CHECK(img_byte_offsets.size() == n_cams && img_pixels.size() == n_cams, "Mismatched camera vectors");

    const auto* zbuf_ptr = reinterpret_cast<const unsigned long long*>(zbuf.data_ptr<int64_t>());
    const auto* imgs_ptr = imgs_flat.data_ptr<uint8_t>();
    auto* colors_ptr = colors.data_ptr<uint8_t>();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    constexpr int threads = 256;

    for (size_t c = 0; c < n_cams; ++c) {
        const int32_t npix = img_pixels[c];
        const int blocks = (npix + threads - 1) / threads;
        colorize_from_zbuf_kernel<<<blocks, threads, 0, stream>>>(
            zbuf_ptr + zbuf_offsets[c],
            imgs_ptr + img_byte_offsets[c],
            colors_ptr,
            npix
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor construct_view_from_zbuf(
    const torch::Tensor& zbuf,
    int64_t offset,
    int64_t h,
    int64_t w,
    const torch::Tensor& colors,
    const torch::Tensor& intensity
) {
    TORCH_CHECK(zbuf.is_cuda() && colors.is_cuda() && intensity.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(intensity.is_contiguous() && intensity.dtype() == torch::kUInt8,
                "intensity must be contiguous CUDA uint8");

    auto out = torch::empty({6, h, w}, zbuf.options().dtype(torch::kFloat32));
    const auto* zbuf_ptr = reinterpret_cast<const unsigned long long*>(zbuf.data_ptr<int64_t>());
    const int32_t num_pixels = static_cast<int32_t>(h * w);
    constexpr int threads = 256;
    const int blocks = (num_pixels + threads - 1) / threads;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    construct_view_kernel<<<blocks, threads, 0, stream>>>(
        zbuf_ptr + offset,
        colors.data_ptr<uint8_t>(),
        intensity.data_ptr<uint8_t>(),
        out.data_ptr<float>(),
        num_pixels
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reset_zbuf", &reset_zbuf, "Reset z-buffer via cudaMemsetAsync(0xFF)");
    m.def("project_zbuffers_into", &project_zbuffers_into, "Project chunk of SoA points into existing z-buffer");
    m.def("project_zbuffers", &project_zbuffers, "Fused multi-camera LiDAR projection + packed atomicMin z-buffer");
    m.def("colorize_from_zbuf", &colorize_from_zbuf, "Pixel-parallel uint8 color scatter from z-buffer");
    m.def("colorize_all_from_zbuf", &colorize_all_from_zbuf, "Batched sequential pixel-parallel uint8 color scatter");
    m.def("construct_view_from_zbuf", &construct_view_from_zbuf, "Single-pass 6-channel view construction from z-buffer");
}

// SPDX-License-Identifier: Apache-2.0
// Custom SM121 (NVIDIA GB10) streaming hyper-connection mix CUDA kernels for Qwen4-35B-A3B.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace {

__device__ __forceinline__ uint4 ld_stream_v4(const void* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint4 ld_cached_v4(const void* ptr) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
}

template <typename T>
__device__ __forceinline__ float2 unpack2(uint32_t v);

template <>
__device__ __forceinline__ float2 unpack2<__nv_bfloat16>(uint32_t v) {
    __nv_bfloat162 h;
    *reinterpret_cast<uint32_t*>(&h) = v;
    return __bfloat1622float2(h);
}

template <>
__device__ __forceinline__ float2 unpack2<__half>(uint32_t v) {
    __half2 h;
    *reinterpret_cast<uint32_t*>(&h) = v;
    return __half22float2(h);
}

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// Stage 1: t_act[m, n] = silu(dot(x[m, :], w_down[n, :]) * inv_hc)
// Grid: (cdiv(lowrank, 4), 1), Block: (128, 1) -> 4 warps/CTA, 1 warp per output row n.
// K must be a multiple of 8.
template <typename T, int ROWS_CAP>
__global__ __launch_bounds__(128) void hc_mix_down_sm121_kernel(
    const T* __restrict__ x,       // [rows, K]
    const T* __restrict__ w_down,  // [lowrank, K]
    T* __restrict__ t_act,         // [rows, lowrank]
    int rows,
    int K,
    int lowrank,
    float inv_hc
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= lowrank) return;

    float acc[ROWS_CAP];
#pragma unroll
    for (int m = 0; m < ROWS_CAP; ++m) acc[m] = 0.0f;

    const T* w_row = w_down + static_cast<int64_t>(n) * K;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = ld_stream_v4(w_row + k);
        const float2 w0 = unpack2<T>(wv.x);
        const float2 w1 = unpack2<T>(wv.y);
        const float2 w2 = unpack2<T>(wv.z);
        const float2 w3 = unpack2<T>(wv.w);

#pragma unroll
        for (int m = 0; m < ROWS_CAP; ++m) {
            if (m < rows) {
                const uint4 xv = ld_cached_v4(x + static_cast<int64_t>(m) * K + k);
                const float2 x0 = unpack2<T>(xv.x);
                const float2 x1 = unpack2<T>(xv.y);
                const float2 x2 = unpack2<T>(xv.z);
                const float2 x3 = unpack2<T>(xv.w);
                acc[m] += x0.x * w0.x + x0.y * w0.y
                        + x1.x * w1.x + x1.y * w1.y
                        + x2.x * w2.x + x2.y * w2.y
                        + x3.x * w3.x + x3.y * w3.y;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < ROWS_CAP; ++m) {
        if (m < rows) {
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                float a = s * inv_hc;
                float silu_a = a / (1.0f + __expf(-a));
                t_act[static_cast<int64_t>(m) * lowrank + n] = from_float<T>(silu_a);
            }
        }
    }
}

// Stage 2 (specialized fast path for HC == 4, lowrank % 8 == 0, HS % 2 == 0):
// Each CTA has 8 warps = 256 threads handling 2 output columns j_base + {0, 1}.
// Warps 0..3 compute branches g=0..3 for col 0; warps 4..7 compute branches g=0..3 for col 1.
// For lowrank <= 256 (Qwen4: lowrank=256), t_act[m, 0..255] sits in 1 uint4 register per thread!
template <typename T, int ROWS_CAP>
__global__ __launch_bounds__(256) void hc_mix_up_combine_sm121_kernel(
    const T* __restrict__ t_act,  // [rows, lowrank]
    const T* __restrict__ w_up,   // [4 * hs, lowrank]
    const T* __restrict__ x,      // [rows, 4 * hs]
    T* __restrict__ out,          // [rows, hs]
    int rows,
    int lowrank,
    int hs,
    float inv_hc
) {
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int col_local = warp_id >> 2;    // 0 or 1
    const int g = warp_id & 3;             // branch 0..3
    const int j = blockIdx.x * 2 + col_local;

    __shared__ float smem_branch[2][4][ROWS_CAP];

    if (j < hs) {
        float acc[ROWS_CAP];
#pragma unroll
        for (int m = 0; m < ROWS_CAP; ++m) acc[m] = 0.0f;

        const T* w_row = w_up + (static_cast<int64_t>(g) * hs + j) * lowrank;
        for (int r = lane * 8; r < lowrank; r += 256) {
            const uint4 wv = ld_stream_v4(w_row + r);
            const float2 w0 = unpack2<T>(wv.x);
            const float2 w1 = unpack2<T>(wv.y);
            const float2 w2 = unpack2<T>(wv.z);
            const float2 w3 = unpack2<T>(wv.w);

#pragma unroll
            for (int m = 0; m < ROWS_CAP; ++m) {
                if (m < rows) {
                    const uint4 tv = ld_cached_v4(t_act + static_cast<int64_t>(m) * lowrank + r);
                    const float2 t0 = unpack2<T>(tv.x);
                    const float2 t1 = unpack2<T>(tv.y);
                    const float2 t2 = unpack2<T>(tv.z);
                    const float2 t3 = unpack2<T>(tv.w);
                    acc[m] += t0.x * w0.x + t0.y * w0.y
                            + t1.x * w1.x + t1.y * w1.y
                            + t2.x * w2.x + t2.y * w2.y
                            + t3.x * w3.x + t3.y * w3.y;
                }
            }
        }

#pragma unroll
        for (int m = 0; m < ROWS_CAP; ++m) {
            if (m < rows) {
                float s = warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    float gate = 1.0f / (1.0f + __expf(-s));
                    float xv = to_float<T>(__ldg(x + static_cast<int64_t>(m) * (4 * hs) + static_cast<int64_t>(g) * hs + j));
                    smem_branch[col_local][g][m] = gate * xv;
                }
            }
        }
    }

    __syncthreads();

    // Threads 0..(2*rows - 1) reduce across the 4 branches and write out[m, j]
    const int total_out = 2 * rows;
    if (threadIdx.x < total_out) {
        const int cl = threadIdx.x / rows;
        const int m = threadIdx.x % rows;
        const int jj = blockIdx.x * 2 + cl;
        if (jj < hs) {
            float sum = smem_branch[cl][0][m]
                      + smem_branch[cl][1][m]
                      + smem_branch[cl][2][m]
                      + smem_branch[cl][3][m];
            out[static_cast<int64_t>(m) * hs + jj] = from_float<T>(sum * inv_hc);
        }
    }
}

template <typename T, int ROWS_CAP>
void launch_typed_cap(
    const T* x,
    const T* w_down,
    const T* w_up,
    T* t_act,
    T* out,
    int rows,
    int K,
    int lowrank,
    int hs,
    float inv_hc,
    cudaStream_t stream
) {
    dim3 grid1((lowrank + 3) / 4);
    dim3 block1(128);
    hc_mix_down_sm121_kernel<T, ROWS_CAP><<<grid1, block1, 0, stream>>>(
        x, w_down, t_act, rows, K, lowrank, inv_hc
    );
    dim3 grid2((hs + 1) / 2);
    dim3 block2(256);
    hc_mix_up_combine_sm121_kernel<T, ROWS_CAP><<<grid2, block2, 0, stream>>>(
        t_act, w_up, x, out, rows, lowrank, hs, inv_hc
    );
}

template <typename T>
void launch_typed(
    const T* x,
    const T* w_down,
    const T* w_up,
    T* t_act,
    T* out,
    int rows,
    int K,
    int lowrank,
    int hs,
    float inv_hc,
    cudaStream_t stream
) {
    if (rows <= 1) {
        launch_typed_cap<T, 1>(x, w_down, w_up, t_act, out, rows, K, lowrank, hs, inv_hc, stream);
    } else if (rows <= 4) {
        launch_typed_cap<T, 4>(x, w_down, w_up, t_act, out, rows, K, lowrank, hs, inv_hc, stream);
    } else if (rows <= 8) {
        launch_typed_cap<T, 8>(x, w_down, w_up, t_act, out, rows, K, lowrank, hs, inv_hc, stream);
    } else {
        launch_typed_cap<T, 16>(x, w_down, w_up, t_act, out, rows, K, lowrank, hs, inv_hc, stream);
    }
}

}  // namespace

void hc_mix_sm121_forward(
    torch::Tensor x,
    torch::Tensor w_down,
    torch::Tensor w_up,
    torch::Tensor t_act,
    torch::Tensor out,
    int64_t hc,
    int64_t hs
) {
    TORCH_CHECK(x.is_cuda() && w_down.is_cuda() && w_up.is_cuda() && t_act.is_cuda() && out.is_cuda(),
                "hc_mix_sm121_forward requires CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && w_down.is_contiguous() && w_up.is_contiguous() && t_act.is_contiguous() && out.is_contiguous(),
                "hc_mix_sm121_forward requires contiguous tensors");
    TORCH_CHECK(x.dim() == 2 && w_down.dim() == 2 && w_up.dim() == 2 && t_act.dim() == 2 && out.dim() == 2,
                "hc_mix_sm121_forward requires 2D tensors");
    TORCH_CHECK(w_down.scalar_type() == x.scalar_type() && w_up.scalar_type() == x.scalar_type()
                && t_act.scalar_type() == x.scalar_type() && out.scalar_type() == x.scalar_type(),
                "hc_mix_sm121_forward requires matching tensor dtypes");
    const int rows = static_cast<int>(x.size(0));
    if (rows == 0) return;
    TORCH_CHECK(rows <= 16, "hc_mix_sm121_forward supports rows <= 16, got ", rows);
    TORCH_CHECK(hc == 4, "hc_mix_sm121_forward supports hc == 4, got ", hc);
    const int K = static_cast<int>(x.size(1));
    const int lowrank = static_cast<int>(w_down.size(0));
    TORCH_CHECK(K == hc * hs && K % 8 == 0 && lowrank % 8 == 0,
                "hc_mix_sm121_forward requires K == 4*hs and K,lowrank divisible by 8");
    TORCH_CHECK(w_down.size(1) == K && w_up.size(0) == K && w_up.size(1) == lowrank,
                "hc_mix_sm121_forward weight shape mismatch");
    TORCH_CHECK(t_act.size(0) >= rows && t_act.size(1) == lowrank && out.size(0) == rows && out.size(1) == hs,
                "hc_mix_sm121_forward output/scratch shape mismatch");
    const float inv_hc = 1.0f / static_cast<float>(hc);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    if (x.scalar_type() == torch::kBFloat16) {
        launch_typed<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(t_act.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            rows, K, lowrank, static_cast<int>(hs), inv_hc, stream
        );
    } else if (x.scalar_type() == torch::kHalf) {
        launch_typed<__half>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            reinterpret_cast<const __half*>(w_down.data_ptr()),
            reinterpret_cast<const __half*>(w_up.data_ptr()),
            reinterpret_cast<__half*>(t_act.data_ptr()),
            reinterpret_cast<__half*>(out.data_ptr()),
            rows, K, lowrank, static_cast<int>(hs), inv_hc, stream
        );
    } else {
        TORCH_CHECK(false, "hc_mix_sm121_forward supports only bfloat16 and float16");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &hc_mix_sm121_forward, "SM121 streaming fused_hc_mix forward");
}

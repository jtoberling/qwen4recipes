// SPDX-License-Identifier: Apache-2.0
// Custom SM121 (NVIDIA GB10) CUDA kernels for Qwen4-35B-A3B.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

__device__ __forceinline__ uint2 ld_cached_v2(const void* ptr) {
    return __ldg(reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t v) {
    __nv_bfloat162 h;
    *reinterpret_cast<uint32_t*>(&h) = v;
    return __bfloat1622float2(h);
}

__device__ __forceinline__ uint32_t f2_to_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// ============================================================================
// 1. Exact Lossless BF16 Small-M GEMM: out[M, N] = x[M, K] @ w[N, K]^T
// ============================================================================

// Fast Path A: Very small N (e.g., in_proj_ba N=32, K=2048) with 1 CTA per output row,
// 256 threads/CTA (8 warps). For K=2048, each thread loads exactly ONE uint4 (8 bf16) -> zero loop!
// Handles arbitrary M in tiles of ROWS_TILE (1, 4, or 8) via grid.y so M=1..64 all run at full SM util.
template <int ROWS_TILE>
__global__ __launch_bounds__(256) void bf16_gemm_cta_per_row_kernel(
    const __nv_bfloat16* __restrict__ x,  // [M, K]
    const __nv_bfloat16* __restrict__ w,  // [N, K]
    __nv_bfloat16* __restrict__ out,      // [M, N]
    int M,
    int N,
    int K
) {
    const int n = blockIdx.x;
    const int m_base = blockIdx.y * ROWS_TILE;
    if (n >= N || m_base >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc[ROWS_TILE];
#pragma unroll
    for (int i = 0; i < ROWS_TILE; ++i) acc[i] = 0.0f;

    const __nv_bfloat16* w_row = w + static_cast<int64_t>(n) * K;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        const uint4 wv = ld_cached_v4(w_row + k);
        const float2 w0 = bf16x2_to_f2(wv.x);
        const float2 w1 = bf16x2_to_f2(wv.y);
        const float2 w2 = bf16x2_to_f2(wv.z);
        const float2 w3 = bf16x2_to_f2(wv.w);

#pragma unroll
        for (int i = 0; i < ROWS_TILE; ++i) {
            const int m = m_base + i;
            if (m < M) {
                const uint4 xv = ld_cached_v4(x + static_cast<int64_t>(m) * K + k);
                const float2 x0 = bf16x2_to_f2(xv.x);
                const float2 x1 = bf16x2_to_f2(xv.y);
                const float2 x2 = bf16x2_to_f2(xv.z);
                const float2 x3 = bf16x2_to_f2(xv.w);
                acc[i] += x0.x * w0.x + x0.y * w0.y
                        + x1.x * w1.x + x1.y * w1.y
                        + x2.x * w2.x + x2.y * w2.y
                        + x3.x * w3.x + x3.y * w3.y;
            }
        }
    }

    __shared__ float smem[8][ROWS_TILE];
#pragma unroll
    for (int i = 0; i < ROWS_TILE; ++i) {
        float s = warp_reduce_sum(acc[i]);
        if (lane == 0) smem[warp_id][i] = s;
    }
    __syncthreads();

    if (tid < ROWS_TILE) {
        const int m = m_base + tid;
        if (m < M) {
            float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]
                        + smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid];
            out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(total);
        }
    }
}

// Fast Path B: Medium/Large N (N >= 128, K % 8 == 0):
// 4 warps/CTA (128 threads), 1 warp per output row n, streaming L1-bypass loads on w
// so weights never evict x from L1/L2, full multi-row reuse across ROWS_TILE.
template <int ROWS_TILE>
__global__ __launch_bounds__(128) void bf16_gemm_warp_per_row_kernel(
    const __nv_bfloat16* __restrict__ x,  // [M, K]
    const __nv_bfloat16* __restrict__ w,  // [N, K]
    __nv_bfloat16* __restrict__ out,      // [M, N]
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    const int m_base = blockIdx.y * ROWS_TILE;
    if (n >= N || m_base >= M) return;

    float acc[ROWS_TILE];
#pragma unroll
    for (int i = 0; i < ROWS_TILE; ++i) acc[i] = 0.0f;

    const __nv_bfloat16* w_row = w + static_cast<int64_t>(n) * K;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = ld_stream_v4(w_row + k);
        const float2 w0 = bf16x2_to_f2(wv.x);
        const float2 w1 = bf16x2_to_f2(wv.y);
        const float2 w2 = bf16x2_to_f2(wv.z);
        const float2 w3 = bf16x2_to_f2(wv.w);

#pragma unroll
        for (int i = 0; i < ROWS_TILE; ++i) {
            const int m = m_base + i;
            if (m < M) {
                const uint4 xv = ld_cached_v4(x + static_cast<int64_t>(m) * K + k);
                const float2 x0 = bf16x2_to_f2(xv.x);
                const float2 x1 = bf16x2_to_f2(xv.y);
                const float2 x2 = bf16x2_to_f2(xv.z);
                const float2 x3 = bf16x2_to_f2(xv.w);
                acc[i] += x0.x * w0.x + x0.y * w0.y
                        + x1.x * w1.x + x1.y * w1.y
                        + x2.x * w2.x + x2.y * w2.y
                        + x3.x * w3.x + x3.y * w3.y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < ROWS_TILE; ++i) {
        const int m = m_base + i;
        if (m < M) {
            float s = warp_reduce_sum(acc[i]);
            if (lane == 0) {
                out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(s);
            }
        }
    }
}

// Fast Path C: Medium N with 2 warps per output row (256 threads/CTA, 4 rows/CTA)
// Better SM occupancy for N=256 (64 CTAs of 8 warps) when K=2048.
template <int ROWS_TILE>
__global__ __launch_bounds__(256) void bf16_gemm_2warp_per_row_kernel(
    const __nv_bfloat16* __restrict__ x,  // [M, K]
    const __nv_bfloat16* __restrict__ w,  // [N, K]
    __nv_bfloat16* __restrict__ out,      // [M, N]
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int row_local = warp_id >> 1;    // 0..3
    const int k_half = warp_id & 1;        // 0..1
    const int n = blockIdx.x * 4 + row_local;
    const int m_base = blockIdx.y * ROWS_TILE;

    __shared__ float smem[4][2][ROWS_TILE];

    if (n < N && m_base < M) {
        float acc[ROWS_TILE];
#pragma unroll
        for (int i = 0; i < ROWS_TILE; ++i) acc[i] = 0.0f;

        const __nv_bfloat16* w_row = w + static_cast<int64_t>(n) * K;
        for (int k = (k_half * 32 + lane) * 8; k < K; k += 512) {
            const uint4 wv = ld_stream_v4(w_row + k);
            const float2 w0 = bf16x2_to_f2(wv.x);
            const float2 w1 = bf16x2_to_f2(wv.y);
            const float2 w2 = bf16x2_to_f2(wv.z);
            const float2 w3 = bf16x2_to_f2(wv.w);

#pragma unroll
            for (int i = 0; i < ROWS_TILE; ++i) {
                const int m = m_base + i;
                if (m < M) {
                    const uint4 xv = ld_cached_v4(x + static_cast<int64_t>(m) * K + k);
                    const float2 x0 = bf16x2_to_f2(xv.x);
                    const float2 x1 = bf16x2_to_f2(xv.y);
                    const float2 x2 = bf16x2_to_f2(xv.z);
                    const float2 x3 = bf16x2_to_f2(xv.w);
                    acc[i] += x0.x * w0.x + x0.y * w0.y
                            + x1.x * w1.x + x1.y * w1.y
                            + x2.x * w2.x + x2.y * w2.y
                            + x3.x * w3.x + x3.y * w3.y;
                }
            }
        }

#pragma unroll
        for (int i = 0; i < ROWS_TILE; ++i) {
            float s = warp_reduce_sum(acc[i]);
            if (lane == 0) smem[row_local][k_half][i] = s;
        }
    }
    __syncthreads();

    if (k_half == 0 && lane < ROWS_TILE && n < N) {
        const int m = m_base + lane;
        if (m < M) {
            float total = smem[row_local][0][lane] + smem[row_local][1][lane];
            out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(total);
        }
    }
}

// ============================================================================
// 2. Exact Lossless FP32-Accumulated Vectorized BF16 Gated RMSNorm (D = 128)
//    Matches layernorm_gated.rms_norm_ref(x, w, None, z, eps, None, True, True, act)
//    act_mode: 0 = sigmoid (Qwen4), 1 = swish/silu
//    Supports 2D contiguous x[R, 128] and either 2D contiguous z[R, 128] or
//    3D strided z[B, H, 128] (with z_stride_d == 1).
// ============================================================================
template <int ACT_MODE>
__global__ __launch_bounds__(256) void gated_rmsnorm_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,       // [R, 128] (or row stride x_row_stride)
    const __nv_bfloat16* __restrict__ z,       // [B, H, 128] with strides (z_s0, z_s1, 1)
    const __nv_bfloat16* __restrict__ weight,  // [128]
    __nv_bfloat16* __restrict__ out,           // [R, 128]
    int64_t R,
    int64_t x_row_stride,
    int64_t z_s0,
    int64_t z_s1,
    int H,
    float eps
) {
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;     // 0..31 -> 4 bf16 elements per lane = 128
    const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    if (r >= R) return;

    const int64_t x_off = r * x_row_stride + lane * 4;
    const int64_t z_off = (H > 0)
        ? ((r / H) * z_s0 + (r % H) * z_s1 + lane * 4)
        : (r * z_s1 + lane * 4);

    const uint2 xv = ld_cached_v2(x + x_off);
    const uint2 zv = ld_cached_v2(z + z_off);
    const uint2 wv = ld_cached_v2(weight + lane * 4);

    const float2 x0 = bf16x2_to_f2(xv.x);
    const float2 x1 = bf16x2_to_f2(xv.y);
    const float2 z0 = bf16x2_to_f2(zv.x);
    const float2 z1 = bf16x2_to_f2(zv.y);
    const float2 w0 = bf16x2_to_f2(wv.x);
    const float2 w1 = bf16x2_to_f2(wv.y);

    float ss = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    ss = warp_reduce_sum(ss);
    const float rstd = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);

    float y0x = x0.x * rstd * w0.x;
    float y0y = x0.y * rstd * w0.y;
    float y1x = x1.x * rstd * w1.x;
    float y1y = x1.y * rstd * w1.y;

    if constexpr (ACT_MODE == 0) {
        // sigmoid(z)
        y0x *= 1.0f / (1.0f + expf(-z0.x));
        y0y *= 1.0f / (1.0f + expf(-z0.y));
        y1x *= 1.0f / (1.0f + expf(-z1.x));
        y1y *= 1.0f / (1.0f + expf(-z1.y));
    } else {
        // swish / silu(z) = z * sigmoid(z)
        y0x *= z0.x / (1.0f + expf(-z0.x));
        y0y *= z0.y / (1.0f + expf(-z0.y));
        y1x *= z1.x / (1.0f + expf(-z1.x));
        y1y *= z1.y / (1.0f + expf(-z1.y));
    }

    uint2 out_v;
    out_v.x = f2_to_bf16x2(y0x, y0y);
    out_v.y = f2_to_bf16x2(y1x, y1y);
    *reinterpret_cast<uint2*>(out + r * 128 + lane * 4) = out_v;
}

// ============================================================================
// 3. Exact Lossless Fused HC Combine + Grouped Gemma RMSNorm (+ Optional
//    Precomputed Gates / Next-Block Gate Precomputation) for H=2048, HC=4
//    1 CTA (256 threads = 8 warps) per token row; each thread processes 1 uint4
//    (8 BF16 elements) per branch -> 256 * 8 = 2048 elements = zero inner loop!
// ============================================================================
template <bool HAS_PRECOMPUTED_GATES, bool COMPUTE_NEXT_GATES>
__global__ __launch_bounds__(256) void hc_combine_and_norm_h2048_hc4_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_output,        // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,            // [M, 8192]
    const __nv_bfloat16* __restrict__ normed_residual,     // [M, 8192] (unused if HAS_PRECOMPUTED_GATES)
    const __nv_bfloat16* __restrict__ inject_weight,       // [4, 8192] (unused if HAS_PRECOMPUTED_GATES)
    const __nv_bfloat16* __restrict__ norm_weight,         // [8192]
    const float* __restrict__ precomputed_gates,           // [M, 4] (used if HAS_PRECOMPUTED_GATES)
    const __nv_bfloat16* __restrict__ next_inject_weight,  // [4, 8192] (used if COMPUTE_NEXT_GATES)
    __nv_bfloat16* __restrict__ out_combined,              // [M, 8192]
    __nv_bfloat16* __restrict__ out_normalized,            // [M, 8192]
    float* __restrict__ out_next_gates,                    // [M, 4] (used if COMPUTE_NEXT_GATES)
    int M,
    float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem[8][4];
    __shared__ float s_gates[4];
    __shared__ float s_inv_rms;

    if constexpr (HAS_PRECOMPUTED_GATES) {
        if (tid < 4) {
            s_gates[tid] = precomputed_gates[static_cast<int64_t>(m) * 4 + tid];
        }
        __syncthreads();
    } else {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const __nv_bfloat16* norm_row = normed_residual + static_cast<int64_t>(m) * 8192;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int off = c * 2048 + tid * 8;
            const uint4 nv = ld_stream_v4(norm_row + off);
            const float2 n0 = bf16x2_to_f2(nv.x);
            const float2 n1 = bf16x2_to_f2(nv.y);
            const float2 n2 = bf16x2_to_f2(nv.z);
            const float2 n3 = bf16x2_to_f2(nv.w);

            const uint4 w0v = ld_cached_v4(inject_weight + 0 * 8192 + off);
            const float2 w00 = bf16x2_to_f2(w0v.x), w01 = bf16x2_to_f2(w0v.y),
                         w02 = bf16x2_to_f2(w0v.z), w03 = bf16x2_to_f2(w0v.w);
            d0 += n0.x * w00.x + n0.y * w00.y + n1.x * w01.x + n1.y * w01.y
                + n2.x * w02.x + n2.y * w02.y + n3.x * w03.x + n3.y * w03.y;

            const uint4 w1v = ld_cached_v4(inject_weight + 1 * 8192 + off);
            const float2 w10 = bf16x2_to_f2(w1v.x), w11 = bf16x2_to_f2(w1v.y),
                         w12 = bf16x2_to_f2(w1v.z), w13 = bf16x2_to_f2(w1v.w);
            d1 += n0.x * w10.x + n0.y * w10.y + n1.x * w11.x + n1.y * w11.y
                + n2.x * w12.x + n2.y * w12.y + n3.x * w13.x + n3.y * w13.y;

            const uint4 w2v = ld_cached_v4(inject_weight + 2 * 8192 + off);
            const float2 w20 = bf16x2_to_f2(w2v.x), w21 = bf16x2_to_f2(w2v.y),
                         w22 = bf16x2_to_f2(w2v.z), w23 = bf16x2_to_f2(w2v.w);
            d2 += n0.x * w20.x + n0.y * w20.y + n1.x * w21.x + n1.y * w21.y
                + n2.x * w22.x + n2.y * w22.y + n3.x * w23.x + n3.y * w23.y;

            const uint4 w3v = ld_cached_v4(inject_weight + 3 * 8192 + off);
            const float2 w30 = bf16x2_to_f2(w3v.x), w31 = bf16x2_to_f2(w3v.y),
                         w32 = bf16x2_to_f2(w3v.z), w33 = bf16x2_to_f2(w3v.w);
            d3 += n0.x * w30.x + n0.y * w30.y + n1.x * w31.x + n1.y * w31.y
                + n2.x * w32.x + n2.y * w32.y + n3.x * w33.x + n3.y * w33.y;
        }
        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2);
        d3 = warp_reduce_sum(d3);
        if (lane == 0) {
            smem[warp_id][0] = d0;
            smem[warp_id][1] = d1;
            smem[warp_id][2] = d2;
            smem[warp_id][3] = d3;
        }
        __syncthreads();
        if (tid < 4) {
            float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]
                        + smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid];
            s_gates[tid] = 2.0f / (1.0f + expf(-total * 0.25f));
        }
        __syncthreads();
    }

    const uint4 bv = ld_cached_v4(block_output + static_cast<int64_t>(m) * 2048 + tid * 8);
    const float2 b0 = bf16x2_to_f2(bv.x);
    const float2 b1 = bf16x2_to_f2(bv.y);
    const float2 b2 = bf16x2_to_f2(bv.z);
    const float2 b3 = bf16x2_to_f2(bv.w);

    float nd0 = 0.0f, nd1 = 0.0f, nd2 = 0.0f, nd3 = 0.0f;

    const __nv_bfloat16* res_row = residual + static_cast<int64_t>(m) * 8192;
    __nv_bfloat16* comb_row = out_combined + static_cast<int64_t>(m) * 8192;
    __nv_bfloat16* outn_row = out_normalized + static_cast<int64_t>(m) * 8192;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float gate = s_gates[c];
        const int off = c * 2048 + tid * 8;
        const uint4 rv = ld_stream_v4(res_row + off);
        const float2 r0 = bf16x2_to_f2(rv.x);
        const float2 r1 = bf16x2_to_f2(rv.y);
        const float2 r2 = bf16x2_to_f2(rv.z);
        const float2 r3 = bf16x2_to_f2(rv.w);

        // Round combined to BF16 before storing & normalizing (matches stock hc_combine + grouped_gemma_rmsnorm)
        uint4 comb_v;
        comb_v.x = f2_to_bf16x2(r0.x + gate * b0.x, r0.y + gate * b0.y);
        comb_v.y = f2_to_bf16x2(r1.x + gate * b1.x, r1.y + gate * b1.y);
        comb_v.z = f2_to_bf16x2(r2.x + gate * b2.x, r2.y + gate * b2.y);
        comb_v.w = f2_to_bf16x2(r3.x + gate * b3.x, r3.y + gate * b3.y);
        *reinterpret_cast<uint4*>(comb_row + off) = comb_v;

        const float2 c0 = bf16x2_to_f2(comb_v.x);
        const float2 c1 = bf16x2_to_f2(comb_v.y);
        const float2 c2 = bf16x2_to_f2(comb_v.z);
        const float2 c3 = bf16x2_to_f2(comb_v.w);

        float ss = c0.x * c0.x + c0.y * c0.y + c1.x * c1.x + c1.y * c1.y
                 + c2.x * c2.x + c2.y * c2.y + c3.x * c3.x + c3.y * c3.y;
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id][0] = ss;
        __syncthreads();
        if (tid == 0) {
            float total_ss = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0]
                           + smem[4][0] + smem[5][0] + smem[6][0] + smem[7][0];
            s_inv_rms = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;

        const uint4 nw = ld_cached_v4(norm_weight + off);
        const float2 w0 = bf16x2_to_f2(nw.x);
        const float2 w1 = bf16x2_to_f2(nw.y);
        const float2 w2 = bf16x2_to_f2(nw.z);
        const float2 w3 = bf16x2_to_f2(nw.w);

        uint4 norm_v;
        norm_v.x = f2_to_bf16x2(c0.x * inv_rms * (1.0f + w0.x), c0.y * inv_rms * (1.0f + w0.y));
        norm_v.y = f2_to_bf16x2(c1.x * inv_rms * (1.0f + w1.x), c1.y * inv_rms * (1.0f + w1.y));
        norm_v.z = f2_to_bf16x2(c2.x * inv_rms * (1.0f + w2.x), c2.y * inv_rms * (1.0f + w2.y));
        norm_v.w = f2_to_bf16x2(c3.x * inv_rms * (1.0f + w3.x), c3.y * inv_rms * (1.0f + w3.y));
        *reinterpret_cast<uint4*>(outn_row + off) = norm_v;

        if constexpr (COMPUTE_NEXT_GATES) {
            const float2 n0 = bf16x2_to_f2(norm_v.x);
            const float2 n1 = bf16x2_to_f2(norm_v.y);
            const float2 n2 = bf16x2_to_f2(norm_v.z);
            const float2 n3 = bf16x2_to_f2(norm_v.w);

            const uint4 nw0v = ld_cached_v4(next_inject_weight + 0 * 8192 + off);
            const float2 nw00 = bf16x2_to_f2(nw0v.x), nw01 = bf16x2_to_f2(nw0v.y),
                         nw02 = bf16x2_to_f2(nw0v.z), nw03 = bf16x2_to_f2(nw0v.w);
            nd0 += n0.x * nw00.x + n0.y * nw00.y + n1.x * nw01.x + n1.y * nw01.y
                 + n2.x * nw02.x + n2.y * nw02.y + n3.x * nw03.x + n3.y * nw03.y;

            const uint4 nw1v = ld_cached_v4(next_inject_weight + 1 * 8192 + off);
            const float2 nw10 = bf16x2_to_f2(nw1v.x), nw11 = bf16x2_to_f2(nw1v.y),
                         nw12 = bf16x2_to_f2(nw1v.z), nw13 = bf16x2_to_f2(nw1v.w);
            nd1 += n0.x * nw10.x + n0.y * nw10.y + n1.x * nw11.x + n1.y * nw11.y
                 + n2.x * nw12.x + n2.y * nw12.y + n3.x * nw13.x + n3.y * nw13.y;

            const uint4 nw2v = ld_cached_v4(next_inject_weight + 2 * 8192 + off);
            const float2 nw20 = bf16x2_to_f2(nw2v.x), nw21 = bf16x2_to_f2(nw2v.y),
                         nw22 = bf16x2_to_f2(nw2v.z), nw23 = bf16x2_to_f2(nw2v.w);
            nd2 += n0.x * nw20.x + n0.y * nw20.y + n1.x * nw21.x + n1.y * nw21.y
                 + n2.x * nw22.x + n2.y * nw22.y + n3.x * nw23.x + n3.y * nw23.y;

            const uint4 nw3v = ld_cached_v4(next_inject_weight + 3 * 8192 + off);
            const float2 nw30 = bf16x2_to_f2(nw3v.x), nw31 = bf16x2_to_f2(nw3v.y),
                         nw32 = bf16x2_to_f2(nw3v.z), nw33 = bf16x2_to_f2(nw3v.w);
            nd3 += n0.x * nw30.x + n0.y * nw30.y + n1.x * nw31.x + n1.y * nw31.y
                 + n2.x * nw32.x + n2.y * nw32.y + n3.x * nw33.x + n3.y * nw33.y;
        }
    }

    if constexpr (COMPUTE_NEXT_GATES) {
        nd0 = warp_reduce_sum(nd0);
        nd1 = warp_reduce_sum(nd1);
        nd2 = warp_reduce_sum(nd2);
        nd3 = warp_reduce_sum(nd3);
        if (lane == 0) {
            smem[warp_id][0] = nd0;
            smem[warp_id][1] = nd1;
            smem[warp_id][2] = nd2;
            smem[warp_id][3] = nd3;
        }
        __syncthreads();
        if (tid < 4) {
            float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]
                        + smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid];
            out_next_gates[static_cast<int64_t>(m) * 4 + tid] = 2.0f / (1.0f + expf(-total * 0.25f));
        }
    }
}

// ============================================================================
// 4. Fused GDN Gated RMSNorm (D=128) + Per-Token FP8 E4M3 Quantization
//    Replaces Triton's 1-warp _layer_norm_fwd_1pass_kernel (quant_heads=16/32)
//    with 16 warps (512 threads) per token and zero wasted output allocations.
//    Matches layernorm_gated.py bit-for-bit:
//      y = bf16(rmsnorm(x) * w * act(z))
//      scale = max(max_abs(y over all H*128 elements of token), 1e-10) / 448.0
//      q = fp8_e4m3(clamp(y / scale, -448.0, 448.0))
// ============================================================================
template <int HEADS_PER_WARP, int ACT_MODE>
__global__ __launch_bounds__(512) void gated_rmsnorm_fp8_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T * H, 128]
    const __nv_bfloat16* __restrict__ z,      // [T * H, 128] or 3D [T, H, 128]
    const __nv_bfloat16* __restrict__ w,      // [128]
    __nv_fp8_e4m3* __restrict__ out_q,        // [T, H * 128]
    float* __restrict__ out_s,                // [T, 1]
    int T,
    int H,
    int64_t x_row_stride,
    int64_t z_s0,
    int64_t z_s1,
    bool z_is_3d,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..15
    const int lane = tid & 31;      // 0..31 -> 4 elements per thread (128 total)

    // Load 4 weight elements per thread (cached across all warps)
    const uint2 wv = ld_cached_v2(w + lane * 4);
    const float2 w0 = bf16x2_to_f2(wv.x);
    const float2 w1 = bf16x2_to_f2(wv.y);

    float ys[HEADS_PER_WARP][4];
    float local_amax = 0.0f;

#pragma unroll
    for (int hh = 0; hh < HEADS_PER_WARP; ++hh) {
        const int h = warp_id + hh * 16;
        const int64_t r = static_cast<int64_t>(t) * H + h;
        const __nv_bfloat16* xp = x + r * x_row_stride + lane * 4;
        const __nv_bfloat16* zp = z_is_3d
            ? (z + static_cast<int64_t>(t) * z_s0 + static_cast<int64_t>(h) * z_s1 + lane * 4)
            : (z + r * z_s1 + lane * 4);

        const uint2 xv = *reinterpret_cast<const uint2*>(xp);
        const uint2 zv = *reinterpret_cast<const uint2*>(zp);
        const float2 x0 = bf16x2_to_f2(xv.x);
        const float2 x1 = bf16x2_to_f2(xv.y);
        const float2 z0 = bf16x2_to_f2(zv.x);
        const float2 z1 = bf16x2_to_f2(zv.y);

        float ss = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
        ss = warp_reduce_sum(ss);
        const float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);

        auto apply_gate = [](float v, float gv) -> float {
            float sig = 1.0f / (1.0f + __expf(-gv));
            if constexpr (ACT_MODE == 0) {
                return v * (gv * sig);
            } else {
                return v * sig;
            }
        };

        // Match layernorm_gated.py: round intermediate y to bf16 before FP8 amax & quant
        float r0 = __bfloat162float(__float2bfloat16_rn(apply_gate(x0.x * rstd * w0.x, z0.x)));
        float r1 = __bfloat162float(__float2bfloat16_rn(apply_gate(x0.y * rstd * w0.y, z0.y)));
        float r2 = __bfloat162float(__float2bfloat16_rn(apply_gate(x1.x * rstd * w1.x, z1.x)));
        float r3 = __bfloat162float(__float2bfloat16_rn(apply_gate(x1.y * rstd * w1.y, z1.y)));

        ys[hh][0] = r0;
        ys[hh][1] = r1;
        ys[hh][2] = r2;
        ys[hh][3] = r3;

        float am = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        local_amax = fmaxf(local_amax, am);
    }

    local_amax = warp_reduce_max(local_amax);
    __shared__ float s_amax[16];
    __shared__ float s_inv_scale;
    if (lane == 0) s_amax[warp_id] = local_amax;
    __syncthreads();

    if (tid == 0) {
        float tok_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) tok_max = fmaxf(tok_max, s_amax[i]);
        float scale = fmaxf(tok_max, 1e-10f) * (1.0f / 448.0f);
        out_s[t] = scale;
        s_inv_scale = 1.0f / scale;
    }
    __syncthreads();

    const float inv_s = s_inv_scale;
    uint8_t* q_tok = reinterpret_cast<uint8_t*>(out_q) + static_cast<int64_t>(t) * H * 128;

#pragma unroll
    for (int hh = 0; hh < HEADS_PER_WARP; ++hh) {
        const int h = warp_id + hh * 16;
        auto to_fp8 = [inv_s](float v) -> uint8_t {
            float sc = fminf(fmaxf(v * inv_s, -448.0f), 448.0f);
            __nv_fp8_e4m3 qv(sc);
            return *reinterpret_cast<uint8_t*>(&qv);
        };
        uint32_t packed =
            static_cast<uint32_t>(to_fp8(ys[hh][0]))
            | (static_cast<uint32_t>(to_fp8(ys[hh][1])) << 8)
            | (static_cast<uint32_t>(to_fp8(ys[hh][2])) << 16)
            | (static_cast<uint32_t>(to_fp8(ys[hh][3])) << 24);
        *reinterpret_cast<uint32_t*>(q_tok + h * 128 + lane * 4) = packed;
    }
}

// ============================================================================
// 5. Multi-CTA Small-M Fused HC Combine + Grouped Gemma RMSNorm + Next-Gate
//    Launches dim3(M, 4) = 4 CTAs per token (32 CTAs at M=8) so GB10 SMs stay
//    busy during M=1..32 decode/target-verify. Uses lock-free [M, 4, 4] partial
//    gate dot-products (zero atomics, zero memset).
// ============================================================================
template <bool HAS_PRE_PARTIALS, bool COMPUTE_NEXT_PARTIALS>
__global__ __launch_bounds__(256) void hc_combine_and_norm_smallm_h2048_hc4_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_output,        // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,            // [M, 8192]
    const __nv_bfloat16* __restrict__ normed_residual,     // [M, 8192] (only if !HAS_PRE_PARTIALS)
    const __nv_bfloat16* __restrict__ inject_w,            // [4, 8192] (only if !HAS_PRE_PARTIALS)
    const __nv_bfloat16* __restrict__ norm_w,              // [8192]
    const float* __restrict__ pre_gate_partials,           // [M, 4, 4] (if HAS_PRE_PARTIALS)
    const __nv_bfloat16* __restrict__ next_inject_w,       // [4, 8192] (if COMPUTE_NEXT_PARTIALS)
    __nv_bfloat16* __restrict__ out_combined,              // [M, 8192]
    __nv_bfloat16* __restrict__ out_normalized,            // [M, 8192]
    float* __restrict__ out_next_gate_partials,            // [M, 4, 4] (if COMPUTE_NEXT_PARTIALS)
    int M,
    float eps
) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;  // stream 0..3
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem[8][4];
    __shared__ float s_gate;
    __shared__ float s_inv_rms;

    if constexpr (HAS_PRE_PARTIALS) {
        if (tid == 0) {
            const float* pp = pre_gate_partials + static_cast<int64_t>(m) * 16;
            // Sum partials from all 4 source streams s=0..3 for gate index c
            float dot = pp[0 * 4 + c] + pp[1 * 4 + c] + pp[2 * 4 + c] + pp[3 * 4 + c];
            s_gate = 2.0f / (1.0f + __expf(-dot * 0.25f));
        }
        __syncthreads();
    } else {
        // Compute dot(normed_residual[m, :], inject_w[c, :]) over all 8192 elements
        const __nv_bfloat16* nr_row = normed_residual + static_cast<int64_t>(m) * 8192;
        const __nv_bfloat16* iw_row = inject_w + static_cast<int64_t>(c) * 8192;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int off = s * 2048 + tid * 8;
            const uint4 nv = ld_cached_v4(nr_row + off);
            const uint4 wv = ld_cached_v4(iw_row + off);
            const float2 n0 = bf16x2_to_f2(nv.x), n1 = bf16x2_to_f2(nv.y),
                         n2 = bf16x2_to_f2(nv.z), n3 = bf16x2_to_f2(nv.w);
            const float2 w0 = bf16x2_to_f2(wv.x), w1 = bf16x2_to_f2(wv.y),
                         w2 = bf16x2_to_f2(wv.z), w3 = bf16x2_to_f2(wv.w);
            acc = fmaf(n0.x, w0.x, acc); acc = fmaf(n0.y, w0.y, acc);
            acc = fmaf(n1.x, w1.x, acc); acc = fmaf(n1.y, w1.y, acc);
            acc = fmaf(n2.x, w2.x, acc); acc = fmaf(n2.y, w2.y, acc);
            acc = fmaf(n3.x, w3.x, acc); acc = fmaf(n3.y, w3.y, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) smem[warp_id][0] = acc;
        __syncthreads();
        if (tid == 0) {
            float dot = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0]
                      + smem[4][0] + smem[5][0] + smem[6][0] + smem[7][0];
            s_gate = 2.0f / (1.0f + __expf(-dot * 0.25f));
        }
        __syncthreads();
    }

    const float g = s_gate;
    const int d_off = tid * 8;
    const int s_off = c * 2048 + d_off;

    const uint4 bv = ld_cached_v4(block_output + static_cast<int64_t>(m) * 2048 + d_off);
    const uint4 rv = ld_cached_v4(residual + static_cast<int64_t>(m) * 8192 + s_off);
    const float2 b0 = bf16x2_to_f2(bv.x), b1 = bf16x2_to_f2(bv.y),
                 b2 = bf16x2_to_f2(bv.z), b3 = bf16x2_to_f2(bv.w);
    const float2 r0 = bf16x2_to_f2(rv.x), r1 = bf16x2_to_f2(rv.y),
                 r2 = bf16x2_to_f2(rv.z), r3 = bf16x2_to_f2(rv.w);

    float c0 = fmaf(g, b0.x, r0.x), c1 = fmaf(g, b0.y, r0.y);
    float c2 = fmaf(g, b1.x, r1.x), c3 = fmaf(g, b1.y, r1.y);
    float c4 = fmaf(g, b2.x, r2.x), c5 = fmaf(g, b2.y, r2.y);
    float c6 = fmaf(g, b3.x, r3.x), c7 = fmaf(g, b3.y, r3.y);

    uint4 cv;
    cv.x = f2_to_bf16x2(c0, c1); cv.y = f2_to_bf16x2(c2, c3);
    cv.z = f2_to_bf16x2(c4, c5); cv.w = f2_to_bf16x2(c6, c7);
    *reinterpret_cast<uint4*>(out_combined + static_cast<int64_t>(m) * 8192 + s_off) = cv;

    // Round combined values to bf16 before RMSNorm to match exact unfused combine->norm semantics
    const float2 rc0 = bf16x2_to_f2(cv.x), rc1 = bf16x2_to_f2(cv.y),
                 rc2 = bf16x2_to_f2(cv.z), rc3 = bf16x2_to_f2(cv.w);
    float ss = rc0.x*rc0.x + rc0.y*rc0.y + rc1.x*rc1.x + rc1.y*rc1.y
             + rc2.x*rc2.x + rc2.y*rc2.y + rc3.x*rc3.x + rc3.y*rc3.y;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id][0] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0]
                  + smem[4][0] + smem[5][0] + smem[6][0] + smem[7][0];
        s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const uint4 nwv = ld_cached_v4(norm_w + s_off);
    const float2 nw0 = bf16x2_to_f2(nwv.x), nw1 = bf16x2_to_f2(nwv.y),
                 nw2 = bf16x2_to_f2(nwv.z), nw3 = bf16x2_to_f2(nwv.w);

    uint4 nv;
    nv.x = f2_to_bf16x2(rc0.x * inv_rms * (1.0f + nw0.x), rc0.y * inv_rms * (1.0f + nw0.y));
    nv.y = f2_to_bf16x2(rc1.x * inv_rms * (1.0f + nw1.x), rc1.y * inv_rms * (1.0f + nw1.y));
    nv.z = f2_to_bf16x2(rc2.x * inv_rms * (1.0f + nw2.x), rc2.y * inv_rms * (1.0f + nw2.y));
    nv.w = f2_to_bf16x2(rc3.x * inv_rms * (1.0f + nw3.x), rc3.y * inv_rms * (1.0f + nw3.y));
    *reinterpret_cast<uint4*>(out_normalized + static_cast<int64_t>(m) * 8192 + s_off) = nv;

    if constexpr (COMPUTE_NEXT_PARTIALS) {
        const float2 rn0 = bf16x2_to_f2(nv.x), rn1 = bf16x2_to_f2(nv.y),
                     rn2 = bf16x2_to_f2(nv.z), rn3 = bf16x2_to_f2(nv.w);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        auto dot8 = [&](const __nv_bfloat16* wptr) -> float {
            const uint4 wv = ld_cached_v4(wptr);
            const float2 w0 = bf16x2_to_f2(wv.x), w1 = bf16x2_to_f2(wv.y),
                         w2 = bf16x2_to_f2(wv.z), w3 = bf16x2_to_f2(wv.w);
            return rn0.x*w0.x + rn0.y*w0.y + rn1.x*w1.x + rn1.y*w1.y
                 + rn2.x*w2.x + rn2.y*w2.y + rn3.x*w3.x + rn3.y*w3.y;
        };
        p0 = warp_reduce_sum(dot8(next_inject_w + 0 * 8192 + s_off));
        p1 = warp_reduce_sum(dot8(next_inject_w + 1 * 8192 + s_off));
        p2 = warp_reduce_sum(dot8(next_inject_w + 2 * 8192 + s_off));
        p3 = warp_reduce_sum(dot8(next_inject_w + 3 * 8192 + s_off));
        if (lane == 0) {
            smem[warp_id][0] = p0;
            smem[warp_id][1] = p1;
            smem[warp_id][2] = p2;
            smem[warp_id][3] = p3;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]
                      + smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid];
            out_next_gate_partials[static_cast<int64_t>(m) * 16 + c * 4 + tid] = sum;
        }
    }
}

// ============================================================================
// 6. Vectorized SM121 HC Mix Epilogue (L2-resident prefill tile epilogue):
//    out[m, d] = 0.25 * sum_{c=0..3} sigmoid(up[m, c*2048 + d]) * normed[m, c*2048 + d]
// ============================================================================
__global__ __launch_bounds__(256) void hc_sigmoid_mul_mean_h2048_hc4_bf16_kernel(
    const __nv_bfloat16* __restrict__ up,       // [M, 8192]
    const __nv_bfloat16* __restrict__ normed,   // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int d_off = threadIdx.x * 8;  // 256 * 8 = 2048
    const __nv_bfloat16* u_row = up + static_cast<int64_t>(m) * 8192 + d_off;
    const __nv_bfloat16* n_row = normed + static_cast<int64_t>(m) * 8192 + d_off;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f,
          a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 uv = *reinterpret_cast<const uint4*>(u_row + c * 2048);
        const uint4 nv = ld_stream_v4(n_row + c * 2048);
        const float2 u0 = bf16x2_to_f2(uv.x), u1 = bf16x2_to_f2(uv.y),
                     u2 = bf16x2_to_f2(uv.z), u3 = bf16x2_to_f2(uv.w);
        const float2 n0 = bf16x2_to_f2(nv.x), n1 = bf16x2_to_f2(nv.y),
                     n2 = bf16x2_to_f2(nv.z), n3 = bf16x2_to_f2(nv.w);
        a0 += (1.0f / (1.0f + __expf(-u0.x))) * n0.x;
        a1 += (1.0f / (1.0f + __expf(-u0.y))) * n0.y;
        a2 += (1.0f / (1.0f + __expf(-u1.x))) * n1.x;
        a3 += (1.0f / (1.0f + __expf(-u1.y))) * n1.y;
        a4 += (1.0f / (1.0f + __expf(-u2.x))) * n2.x;
        a5 += (1.0f / (1.0f + __expf(-u2.y))) * n2.y;
        a6 += (1.0f / (1.0f + __expf(-u3.x))) * n3.x;
        a7 += (1.0f / (1.0f + __expf(-u3.y))) * n3.y;
    }

    uint4 ov;
    ov.x = f2_to_bf16x2(a0 * 0.25f, a1 * 0.25f);
    ov.y = f2_to_bf16x2(a2 * 0.25f, a3 * 0.25f);
    ov.z = f2_to_bf16x2(a4 * 0.25f, a5 * 0.25f);
    ov.w = f2_to_bf16x2(a6 * 0.25f, a7 * 0.25f);
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * 2048 + d_off) = ov;
}

}  // namespace

torch::Tensor small_bf16_gemm(torch::Tensor x, torch::Tensor w, int64_t mode) {
    // x: [M, K] bf16 contiguous, w: [N, K] bf16 contiguous
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "small_bf16_gemm requires CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "small_bf16_gemm requires contiguous tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16,
                "small_bf16_gemm requires bfloat16 tensors");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && (x.size(1) % 8 == 0),
                "small_bf16_gemm requires 2D [M,K] and [N,K] with K % 8 == 0");
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w.size(0));
    auto out = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0) return out;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    // mode 0 = auto, 1 = cta_per_row, 2 = warp_per_row, 3 = 2warp_per_row
    int use_mode = static_cast<int>(mode);
    if (use_mode == 0) {
        if (N <= 64) {
            use_mode = 1;
        } else if (N <= 256 && K >= 1024) {
            use_mode = 3;
        } else {
            use_mode = 2;
        }
    }

    if (use_mode == 1) {
        if (M <= 1) {
            dim3 grid(N, 1);
            bf16_gemm_cta_per_row_kernel<1><<<grid, 256, 0, stream>>>(xp, wp, op, M, N, K);
        } else if (M <= 4) {
            dim3 grid(N, 1);
            bf16_gemm_cta_per_row_kernel<4><<<grid, 256, 0, stream>>>(xp, wp, op, M, N, K);
        } else {
            dim3 grid(N, (M + 7) / 8);
            bf16_gemm_cta_per_row_kernel<8><<<grid, 256, 0, stream>>>(xp, wp, op, M, N, K);
        }
    } else if (use_mode == 3) {
        if (M <= 1) {
            dim3 grid((N + 3) / 4, 1);
            bf16_gemm_2warp_per_row_kernel<1><<<grid, 256, 0, stream>>>(xp, wp, op, M, N, K);
        } else if (M <= 4) {
            dim3 grid((N + 3) / 4, 1);
            bf16_gemm_2warp_per_row_kernel<4><<<grid, 256, 0, stream>>>(xp, wp, op, M, N, K);
        } else {
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            bf16_gemm_2warp_per_row_kernel<8><<<grid, 256, 0, stream>>>(xp, wp, op, M, N, K);
        }
    } else {
        if (M <= 1) {
            dim3 grid((N + 3) / 4, 1);
            bf16_gemm_warp_per_row_kernel<1><<<grid, 128, 0, stream>>>(xp, wp, op, M, N, K);
        } else if (M <= 4) {
            dim3 grid((N + 3) / 4, 1);
            bf16_gemm_warp_per_row_kernel<4><<<grid, 128, 0, stream>>>(xp, wp, op, M, N, K);
        } else {
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            bf16_gemm_warp_per_row_kernel<8><<<grid, 128, 0, stream>>>(xp, wp, op, M, N, K);
        }
    }
    return out;
}

torch::Tensor gated_rmsnorm_d128_bf16(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor weight,
    double eps,
    int64_t act_mode
) {
    // x: 2D [R, 128] or 3D contiguous [B, H, 128]
    // z: same flattened rows R, last dim 128 with stride(-1) == 1
    TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda(), "gated_rmsnorm_d128_bf16 requires CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && z.scalar_type() == torch::kBFloat16 && weight.scalar_type() == torch::kBFloat16,
                "gated_rmsnorm_d128_bf16 requires bfloat16 tensors");
    TORCH_CHECK((x.dim() == 2 || (x.dim() == 3 && x.is_contiguous())) && x.size(-1) == 128 && x.stride(-1) == 1,
                "gated_rmsnorm_d128_bf16 requires x shape [..., 128] with stride(-1)==1");
    TORCH_CHECK((z.dim() == 2 || z.dim() == 3) && z.size(-1) == 128 && z.stride(-1) == 1 && z.numel() == x.numel(),
                "gated_rmsnorm_d128_bf16 requires matching 2D/3D z with stride(-1)==1");
    TORCH_CHECK(weight.is_contiguous() && weight.numel() == 128, "gated_rmsnorm_d128_bf16 requires contiguous weight[128]");
    const int64_t R = x.numel() / 128;
    auto out = torch::empty(x.sizes(), x.options());
    if (R == 0) return out;

    int64_t x_row_stride = (x.dim() == 2) ? x.stride(0) : 128;
    TORCH_CHECK(x_row_stride % 4 == 0, "gated_rmsnorm_d128_bf16 requires x row stride % 4 == 0");
    int64_t z_s0 = 0;
    int64_t z_s1 = 128;
    int H = 0;
    if (z.dim() == 3) {
        H = static_cast<int>(z.size(1));
        z_s0 = z.stride(0);
        z_s1 = z.stride(1);
        TORCH_CHECK(z_s0 % 4 == 0 && z_s1 % 4 == 0, "gated_rmsnorm_d128_bf16 requires 4-aligned z strides");
    } else {
        z_s1 = z.stride(0);
        TORCH_CHECK(z_s1 % 4 == 0, "gated_rmsnorm_d128_bf16 requires 4-aligned z row stride");
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* zp = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    dim3 grid(static_cast<unsigned int>((R + 7) / 8));
    dim3 block(256);
    if (act_mode == 0) {
        gated_rmsnorm_d128_bf16_kernel<0><<<grid, block, 0, stream>>>(
            xp, zp, wp, op, R, x_row_stride, z_s0, z_s1, H, static_cast<float>(eps)
        );
    } else {
        gated_rmsnorm_d128_bf16_kernel<1><<<grid, block, 0, stream>>>(
            xp, zp, wp, op, R, x_row_stride, z_s0, z_s1, H, static_cast<float>(eps)
        );
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hc_combine_and_norm_h2048_hc4_bf16(
    torch::Tensor block_output,
    torch::Tensor residual,
    torch::Tensor normed_residual,
    torch::Tensor inject_weight,
    torch::Tensor norm_weight,
    double eps,
    c10::optional<torch::Tensor> precomputed_gates,
    c10::optional<torch::Tensor> next_inject_weight
) {
    TORCH_CHECK(block_output.is_cuda() && residual.is_cuda() && normed_residual.is_cuda()
                && inject_weight.is_cuda() && norm_weight.is_cuda(),
                "hc_combine_and_norm_h2048_hc4_bf16 requires CUDA tensors");
    TORCH_CHECK(block_output.is_contiguous() && residual.is_contiguous() && normed_residual.is_contiguous()
                && inject_weight.is_contiguous() && norm_weight.is_contiguous(),
                "hc_combine_and_norm_h2048_hc4_bf16 requires contiguous tensors");
    TORCH_CHECK(block_output.scalar_type() == torch::kBFloat16 && residual.scalar_type() == torch::kBFloat16
                && normed_residual.scalar_type() == torch::kBFloat16 && inject_weight.scalar_type() == torch::kBFloat16
                && norm_weight.scalar_type() == torch::kBFloat16,
                "hc_combine_and_norm_h2048_hc4_bf16 requires bfloat16 tensors");
    TORCH_CHECK(block_output.dim() == 2 && block_output.size(1) == 2048
                && residual.dim() == 2 && residual.size(0) == block_output.size(0) && residual.size(1) == 8192
                && normed_residual.sizes() == residual.sizes()
                && inject_weight.dim() == 2 && inject_weight.size(0) == 4 && inject_weight.size(1) == 8192
                && norm_weight.numel() == 8192,
                "hc_combine_and_norm_h2048_hc4_bf16 shape mismatch");
    const int M = static_cast<int>(block_output.size(0));
    auto out_combined = torch::empty_like(residual);
    auto out_normalized = torch::empty_like(residual);
    const bool has_pre = precomputed_gates.has_value() && precomputed_gates.value().numel() > 0;
    const bool comp_next = next_inject_weight.has_value() && next_inject_weight.value().numel() > 0;
    torch::Tensor out_next_gates = comp_next
        ? torch::empty({M, 4}, residual.options().dtype(torch::kFloat32))
        : torch::empty({0}, residual.options().dtype(torch::kFloat32));
    if (M == 0) {
        return std::make_tuple(out_combined, out_normalized, out_next_gates);
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.device().index()).stream();
    const auto* bp = reinterpret_cast<const __nv_bfloat16*>(block_output.data_ptr());
    const auto* rp = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr());
    const auto* np = reinterpret_cast<const __nv_bfloat16*>(normed_residual.data_ptr());
    const auto* iwp = reinterpret_cast<const __nv_bfloat16*>(inject_weight.data_ptr());
    const auto* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    const float* pgp = has_pre ? precomputed_gates.value().data_ptr<float>() : nullptr;
    const auto* niwp = comp_next ? reinterpret_cast<const __nv_bfloat16*>(next_inject_weight.value().data_ptr()) : nullptr;
    auto* ocp = reinterpret_cast<__nv_bfloat16*>(out_combined.data_ptr());
    auto* onp = reinterpret_cast<__nv_bfloat16*>(out_normalized.data_ptr());
    float* ongp = comp_next ? out_next_gates.data_ptr<float>() : nullptr;

    dim3 grid(static_cast<unsigned int>(M));
    dim3 block(256);
    const float feps = static_cast<float>(eps);
    if (has_pre && comp_next) {
        hc_combine_and_norm_h2048_hc4_bf16_kernel<true, true><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    } else if (has_pre && !comp_next) {
        hc_combine_and_norm_h2048_hc4_bf16_kernel<true, false><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    } else if (!has_pre && comp_next) {
        hc_combine_and_norm_h2048_hc4_bf16_kernel<false, true><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    } else {
        hc_combine_and_norm_h2048_hc4_bf16_kernel<false, false><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    }
    return std::make_tuple(out_combined, out_normalized, out_next_gates);
}

std::tuple<torch::Tensor, torch::Tensor> gated_rmsnorm_fp8_d128_bf16(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor weight,
    double eps,
    int64_t quant_heads,
    int64_t act_mode
) {
    TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda(), "gated_rmsnorm_fp8_d128_bf16 requires CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && z.scalar_type() == torch::kBFloat16 && weight.scalar_type() == torch::kBFloat16,
                "gated_rmsnorm_fp8_d128_bf16 requires bfloat16 tensors");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 128 && x.stride(1) == 1 && (x.stride(0) % 4 == 0),
                "gated_rmsnorm_fp8_d128_bf16 requires 2D x[M,128] with 4-aligned row stride");
    TORCH_CHECK((z.dim() == 2 || z.dim() == 3) && z.size(-1) == 128 && z.stride(-1) == 1 && z.numel() == x.numel(),
                "gated_rmsnorm_fp8_d128_bf16 requires matching 2D/3D z with stride(-1)==1");
    TORCH_CHECK(weight.is_contiguous() && weight.numel() == 128, "gated_rmsnorm_fp8_d128_bf16 requires contiguous weight[128]");
    const int64_t M_rows = x.size(0);
    const int H = static_cast<int>(quant_heads);
    TORCH_CHECK(H == 16 || H == 32, "gated_rmsnorm_fp8_d128_bf16 supports quant_heads in {16, 32}, got ", H);
    TORCH_CHECK(M_rows % H == 0, "gated_rmsnorm_fp8_d128_bf16 requires x.size(0) divisible by quant_heads");
    const int T = static_cast<int>(M_rows / H);
    auto out_q = torch::empty({T, H * 128}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto out_s = torch::empty({T, 1}, x.options().dtype(torch::kFloat32));
    if (T == 0) return std::make_tuple(out_q, out_s);

    const int64_t x_row_stride = x.stride(0);
    const bool z_is_3d = (z.dim() == 3);
    const int64_t z_s0 = z_is_3d ? z.stride(0) : 0;
    const int64_t z_s1 = z_is_3d ? z.stride(1) : z.stride(0);
    TORCH_CHECK((!z_is_3d || z_s0 % 4 == 0) && (z_s1 % 4 == 0), "gated_rmsnorm_fp8_d128_bf16 requires 4-aligned z strides");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* zp = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    auto* qp = reinterpret_cast<__nv_fp8_e4m3*>(out_q.data_ptr());
    float* sp = out_s.data_ptr<float>();

    dim3 grid(static_cast<unsigned int>(T));
    dim3 block(512);
    const float feps = static_cast<float>(eps);
    if (H == 16) {
        if (act_mode == 0) {
            gated_rmsnorm_fp8_d128_bf16_kernel<1, 0><<<grid, block, 0, stream>>>(
                xp, zp, wp, qp, sp, T, H, x_row_stride, z_s0, z_s1, z_is_3d, feps);
        } else {
            gated_rmsnorm_fp8_d128_bf16_kernel<1, 1><<<grid, block, 0, stream>>>(
                xp, zp, wp, qp, sp, T, H, x_row_stride, z_s0, z_s1, z_is_3d, feps);
        }
    } else if (H == 32) {
        if (act_mode == 0) {
            gated_rmsnorm_fp8_d128_bf16_kernel<2, 0><<<grid, block, 0, stream>>>(
                xp, zp, wp, qp, sp, T, H, x_row_stride, z_s0, z_s1, z_is_3d, feps);
        } else {
            gated_rmsnorm_fp8_d128_bf16_kernel<2, 1><<<grid, block, 0, stream>>>(
                xp, zp, wp, qp, sp, T, H, x_row_stride, z_s0, z_s1, z_is_3d, feps);
        }
    } else {
        TORCH_CHECK(false, "gated_rmsnorm_fp8_d128_bf16 supports quant_heads in {16, 32}, got ", H);
    }
    return std::make_tuple(out_q, out_s);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hc_combine_and_norm_smallm_h2048_hc4_bf16(
    torch::Tensor block_output,
    torch::Tensor residual,
    torch::Tensor normed_residual,
    torch::Tensor inject_weight,
    torch::Tensor norm_weight,
    double eps,
    c10::optional<torch::Tensor> precomputed_partials,
    c10::optional<torch::Tensor> next_inject_weight
) {
    TORCH_CHECK(block_output.is_cuda() && residual.is_cuda() && normed_residual.is_cuda()
                && inject_weight.is_cuda() && norm_weight.is_cuda(),
                "hc_combine_and_norm_smallm requires CUDA tensors");
    TORCH_CHECK(block_output.is_contiguous() && residual.is_contiguous() && normed_residual.is_contiguous()
                && inject_weight.is_contiguous() && norm_weight.is_contiguous(),
                "hc_combine_and_norm_smallm requires contiguous tensors");
    TORCH_CHECK(block_output.scalar_type() == torch::kBFloat16 && residual.scalar_type() == torch::kBFloat16
                && normed_residual.scalar_type() == torch::kBFloat16 && inject_weight.scalar_type() == torch::kBFloat16
                && norm_weight.scalar_type() == torch::kBFloat16,
                "hc_combine_and_norm_smallm requires bfloat16 tensors");
    TORCH_CHECK(block_output.dim() == 2 && block_output.size(1) == 2048
                && residual.dim() == 2 && residual.size(0) == block_output.size(0) && residual.size(1) == 8192
                && normed_residual.sizes() == residual.sizes()
                && inject_weight.dim() == 2 && inject_weight.size(0) == 4 && inject_weight.size(1) == 8192
                && norm_weight.numel() == 8192,
                "hc_combine_and_norm_smallm shape mismatch");
    const int M = static_cast<int>(block_output.size(0));
    auto out_combined = torch::empty_like(residual);
    auto out_normalized = torch::empty_like(residual);
    const bool has_pre = precomputed_partials.has_value() && precomputed_partials.value().numel() > 0;
    const bool comp_next = next_inject_weight.has_value() && next_inject_weight.value().numel() > 0;
    torch::Tensor out_next_partials = comp_next
        ? torch::empty({M, 4, 4}, residual.options().dtype(torch::kFloat32))
        : torch::empty({0}, residual.options().dtype(torch::kFloat32));
    if (M == 0) {
        return std::make_tuple(out_combined, out_normalized, out_next_partials);
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.device().index()).stream();
    const auto* bp = reinterpret_cast<const __nv_bfloat16*>(block_output.data_ptr());
    const auto* rp = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr());
    const auto* np = reinterpret_cast<const __nv_bfloat16*>(normed_residual.data_ptr());
    const auto* iwp = reinterpret_cast<const __nv_bfloat16*>(inject_weight.data_ptr());
    const auto* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    const float* pgp = has_pre ? precomputed_partials.value().data_ptr<float>() : nullptr;
    const auto* niwp = comp_next ? reinterpret_cast<const __nv_bfloat16*>(next_inject_weight.value().data_ptr()) : nullptr;
    auto* ocp = reinterpret_cast<__nv_bfloat16*>(out_combined.data_ptr());
    auto* onp = reinterpret_cast<__nv_bfloat16*>(out_normalized.data_ptr());
    float* ongp = comp_next ? out_next_partials.data_ptr<float>() : nullptr;

    dim3 grid(static_cast<unsigned int>(M), 4);
    dim3 block(256);
    const float feps = static_cast<float>(eps);
    if (has_pre && comp_next) {
        hc_combine_and_norm_smallm_h2048_hc4_bf16_kernel<true, true><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    } else if (has_pre && !comp_next) {
        hc_combine_and_norm_smallm_h2048_hc4_bf16_kernel<true, false><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    } else if (!has_pre && comp_next) {
        hc_combine_and_norm_smallm_h2048_hc4_bf16_kernel<false, true><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    } else {
        hc_combine_and_norm_smallm_h2048_hc4_bf16_kernel<false, false><<<grid, block, 0, stream>>>(
            bp, rp, np, iwp, nwp, pgp, niwp, ocp, onp, ongp, M, feps);
    }
    return std::make_tuple(out_combined, out_normalized, out_next_partials);
}

torch::Tensor hc_sigmoid_mul_mean_h2048_hc4_bf16(
    torch::Tensor up,
    torch::Tensor normed,
    c10::optional<torch::Tensor> out_opt
) {
    TORCH_CHECK(up.is_cuda() && normed.is_cuda() && up.is_contiguous() && normed.is_contiguous(),
                "hc_sigmoid_mul_mean requires contiguous CUDA tensors");
    TORCH_CHECK(up.scalar_type() == torch::kBFloat16 && normed.scalar_type() == torch::kBFloat16
                && up.dim() == 2 && up.size(1) == 8192 && normed.sizes() == up.sizes(),
                "hc_sigmoid_mul_mean shape/dtype mismatch");
    const int M = static_cast<int>(up.size(0));
    torch::Tensor out = (out_opt.has_value() && out_opt.value().numel() > 0)
        ? out_opt.value()
        : torch::empty({M, 2048}, up.options());
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16
                && out.dim() == 2 && out.size(0) == M && out.size(1) == 2048,
                "hc_sigmoid_mul_mean out tensor shape/dtype mismatch");
    if (M == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(up.device().index()).stream();
    hc_sigmoid_mul_mean_h2048_hc4_bf16_kernel<<<dim3(static_cast<unsigned int>(M)), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("small_bf16_gemm", &small_bf16_gemm, "SM121 exact lossless BF16 small-M GEMM");
    m.def("gated_rmsnorm_d128_bf16", &gated_rmsnorm_d128_bf16, "SM121 exact lossless BF16 gated RMSNorm (D=128)");
    m.def("gated_rmsnorm_fp8_d128_bf16", &gated_rmsnorm_fp8_d128_bf16,
          "SM121 exact lossless 16-warp GDN gated RMSNorm + per-token FP8 E4M3 quant (D=128)");
    m.def("hc_combine_and_norm_h2048_hc4_bf16", &hc_combine_and_norm_h2048_hc4_bf16,
          "SM121 exact lossless fused HC combine + grouped Gemma RMSNorm (H=2048, HC=4)");
    m.def("hc_combine_and_norm_smallm_h2048_hc4_bf16", &hc_combine_and_norm_smallm_h2048_hc4_bf16,
          "SM121 exact lossless 4-CTA/row small-M fused HC combine + grouped Gemma RMSNorm (H=2048, HC=4)");
    m.def("hc_sigmoid_mul_mean_h2048_hc4_bf16", &hc_sigmoid_mul_mean_h2048_hc4_bf16,
          "SM121 exact lossless vectorized HC mix sigmoid*normed mean epilogue (H=2048, HC=4)");
}

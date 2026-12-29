// MXFP8 linears y[r, n] = sum_k x[r, k] * (W[n, k] * scale[n, k/32]) with unquantized BF16
// activations, plus the load-time BF16 -> MXFP8 converters. Weights are E4M3FN with one
// UE8M0 scale per 32 columns, matching crates/bare-model/src/nemochonk_mxfp8.rs.
#pragma once

#include "nemochonk_common.cuh"
#include "nemochonk_dense.cuh"

#ifndef NC_MS
#define NC_MS 40
#endif

// One warp owns 4 weight rows. Lane l walks scale blocks l + 32 j, dequantizes 32 E4M3
// values, and dots them with R activation rows. The K walk and warp_sum order are fixed, so
// a row's result does not depend on B.
template <int R>
__device__ __forceinline__ void mxfp8_gemv_rows4(const bf16* __restrict__ x, long long ldx,
                                                 const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, void* y,
                                                 long long ldy, int r0, int nr, int n0, int N, int K, int mode,
                                                 float clamp) {
    if (R == 1) nr = 1;
    float acc[4][R] = {};
    const int lane = threadIdx.x & 31;
    const int nblocks = K >> 5;
    for (int s = lane; s < nblocks; s += 32) {
        uint4 w[4][2];
        float scale[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (n0 + i < N) {
                const uint8_t* row = W + (long long)(n0 + i) * K + (s << 5);
                w[i][0] = __ldg(reinterpret_cast<const uint4*>(row));
                w[i][1] = __ldg(reinterpret_cast<const uint4*>(row) + 1);
                scale[i] = ue8m0_to_f32(__ldg(S + (long long)(n0 + i) * nblocks + s));
            } else {
                w[i][0] = make_uint4(0, 0, 0, 0);
                w[i][1] = make_uint4(0, 0, 0, 0);
                scale[i] = 0.0f;
            }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float wf[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t bits0 = g == 0 ? w[i][0].x : g == 1 ? w[i][0].z : g == 2 ? w[i][1].x : w[i][1].z;
                const uint32_t bits1 = g == 0 ? w[i][0].y : g == 1 ? w[i][0].w : g == 2 ? w[i][1].y : w[i][1].w;
                float lo[4], hi[4];
                e4m3x4_to_f32(bits0, lo);
                e4m3x4_to_f32(bits1, hi);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    wf[i][c] = lo[c] * scale[i];
                    wf[i][c + 4] = hi[c] * scale[i];
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= nr) continue;
                float xf[8];
                load8(x + (r0 + r) * ldx + (s << 5) + (g << 3), xf);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[i][r] = fmaf(wf[i][c], xf[c], acc[i][r]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= nr || n0 + i >= N) continue;
            const float v = warp_sum(acc[i][r]);
            if ((threadIdx.x & 31) == 0) dense_store(y, (r0 + r) * ldy + n0 + i, v, mode, clamp);
        }
}

template <int R>
__device__ __forceinline__ void mxfp8_gemv(const bf16* __restrict__ x, long long ldx, const uint8_t* __restrict__ W,
                                          const uint8_t* __restrict__ S, void* y, long long ldy, int B, int N, int K,
                                          int mode, float clamp) {
    const int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4;
    const int r0 = blockIdx.y * R;
    if (n0 >= N || r0 >= B) return;
    mxfp8_gemv_rows4<R>(x, ldx, W, S, y, ldy, r0, min(R, B - r0), n0, N, K, mode, clamp);
}

// Decode MXFP8 linears. K is a multiple of 32, ldx of 8.
// grid (ceil(N / (block / 8)), ceil(B / R)), block 64, 128 or 256.
#define NC_MXFP8_GEMV(R, SM_BLOCKS)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256, SM_BLOCKS) nemochonk_mxfp8_gemv_r##R(                             \
        const bf16* __restrict__ x, long long ldx, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,       \
        void* y, long long ldy, int B, int N, int K, int mode, float clamp) {                                           \
        mxfp8_gemv<R>(x, ldx, W, S, y, ldy, B, N, K, mode, clamp);                                                     \
    }
NC_MXFP8_GEMV(1, 3)
NC_MXFP8_GEMV(4, 2)
NC_MXFP8_GEMV(8, 2)
#undef NC_MXFP8_GEMV

// Prefill MXFP8 linear: 64 x 128 tiles, K in steps of 32. Weights dequantize into the same
// BF16 shared layout as nemochonk_dense_gemm_mma, then mma_bf16. When the remaining rows
// are at most 32, all 8 warps split N (wn = warp * 16, wm = 0) and keep the same K order.
// K is a multiple of 32, ldx of 8. grid (ceil(N / 128), ceil(B / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp8_gemm_mma(
    const bf16* __restrict__ x, long long ldx, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, void* y,
    long long ldy, int B, int N, int K, int mode, float clamp) {
    __shared__ __align__(16) bf16 As[2][NC_MM * NC_MS];
    __shared__ __align__(16) bf16 Ws[2][NC_MN * NC_MS];
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const int m0 = (cta % (int)gridDim.y) * NC_MM, n0 = (cta / (int)gridDim.y) * NC_MN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int short_m = (B - m0) <= 32;
    const int wm = short_m ? 0 : (warp >> 2) * 32;
    const int wn = short_m ? warp * 16 : (warp & 3) * 32;
    const int tr = tid >> 2, tc = (tid & 3) * 8;
    const int nblocks = K >> 5;

    uint4 a;
    uint2 w8[2];
    float wscale[2];
    auto fetch = [&](int k) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        a = m0 + tr < B ? *reinterpret_cast<const uint4*>(x + (m0 + tr) * ldx + k + tc) : zero;
        const int kb = k >> 5;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + tr + 64 * i;
            if (n < N) {
                w8[i] = __ldg(reinterpret_cast<const uint2*>(W + (long long)n * K + k + tc));
                wscale[i] = ue8m0_to_f32(__ldg(S + (long long)n * nblocks + kb));
            } else {
                w8[i] = make_uint2(0, 0);
                wscale[i] = 0.0f;
            }
        }
    };
    auto stage = [&](int buf) {
        *reinterpret_cast<uint4*>(&As[buf][tr * NC_MS + tc]) = a;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float lo[4], hi[4];
            e4m3x4_to_f32(w8[i].x, lo);
            e4m3x4_to_f32(w8[i].y, hi);
            alignas(16) bf16 packed[8];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                packed[c] = f2bf(lo[c] * wscale[i]);
                packed[c + 4] = f2bf(hi[c] * wscale[i]);
            }
            *reinterpret_cast<uint4*>(&Ws[buf][(tr + 64 * i) * NC_MS + tc]) = *reinterpret_cast<uint4*>(packed);
        }
    };

    float acc[2][4][4] = {};
    fetch(0);
    stage(0);
    __syncthreads();
    const int steps = K / NC_MK;
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        if (s + 1 < steps) fetch((s + 1) * NC_MK);
#pragma unroll
        for (int k = 0; k < NC_MK; k += 16) {
            uint32_t af[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                ldmatrix_x4(af[i], &As[buf][(wm + i * 16 + (lane & 15)) * NC_MS + k + (lane >> 4) * 8]);
            if (short_m) {
                uint32_t wf[4];
                ldmatrix_x4(wf, &Ws[buf][(wn + (lane & 7) + (lane >> 4) * 8) * NC_MS + k + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) mma_bf16(acc[i][j], af[i], wf[(j & 1) * 2], wf[(j & 1) * 2 + 1]);
            } else {
                uint32_t wf[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    ldmatrix_x4(wf[j], &Ws[buf][(wn + j * 16 + (lane & 7) + (lane >> 4) * 8) * NC_MS + k +
                                                ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma_bf16(acc[i][j], af[i], wf[j >> 1][(j & 1) * 2], wf[j >> 1][(j & 1) * 2 + 1]);
            }
        }
        if (s + 1 < steps) stage(buf ^ 1);
        __syncthreads();
    }
    const int n_j = short_m ? 2 : 4;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= n_j) continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = m0 + wm + i * 16 + (e >> 1) * 8 + (lane >> 2);
                const int n = n0 + wn + j * 8 + (lane & 3) * 2 + (e & 1);
                if (r < B && n < N) dense_store(y, r * ldy + n, acc[i][j][e], mode, clamp);
            }
        }
}

// OCP MX / wide-residual E8M0, matching nemochonk_mxfp8::e8m0_from_amax.
__device__ __forceinline__ uint8_t mxfp8_e8m0_from_amax(float amax) {
    const uint32_t bits = __float_as_uint(amax / 448.0f);
    const uint32_t mant = bits & 0x007FFFFFu;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t round_up = (mant != 0u && (exp != 0u || mant > 0x00400000u)) ? 1u : 0u;
    const uint32_t e = exp + round_up;
    return (uint8_t)(e < 254u ? e : 254u);
}

// BF16 [N, K] * qscale [N, K/32] -> E4M3FN + UE8M0. grid (N, 1), block 256. K % 32 == 0.
extern "C" __global__ void __launch_bounds__(256) nemochonk_quantize_bf16_to_mxfp8_scaled(
    const bf16* __restrict__ src, const float* __restrict__ qscale, uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0, int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblocks = K >> 5;
    const bf16* src_row = src + (long long)row * K;
    uint8_t* dst_row = dst_e4m3 + (long long)row * K;
    uint8_t* scale_row = dst_ue8m0 + (long long)row * nblocks;
    const float* qs_row = qscale + (long long)row * nblocks;
    for (int b = warp; b < nblocks; b += (int)(blockDim.x >> 5)) {
        const float qs = __ldg(qs_row + b);
        const uint32_t bits = __float_as_uint(qs);
        const uint32_t exp = (bits >> 23) & 0xFFu;
        const bool legal = (bits & 0x807FFFFFu) == 0u && exp >= 1u && exp <= 254u;
        const float inv = legal ? 1.0f / qs : 0.0f;
        const float v = bf(__ldg(src_row + (b << 5) + lane));
        dst_row[(b << 5) + lane] = legal ? f32_to_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)) : 0;
        if (lane == 0) scale_row[b] = legal ? (uint8_t)exp : 0;
    }
}

// Dynamic 1x32 MXFP8 of BF16 [N, K]. grid (N, 1), block 256. K % 32 == 0.
extern "C" __global__ void __launch_bounds__(256) nemochonk_quantize_bf16_to_mxfp8_dynamic(
    const bf16* __restrict__ src, uint8_t* __restrict__ dst_e4m3, uint8_t* __restrict__ dst_ue8m0, int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblocks = K >> 5;
    const bf16* src_row = src + (long long)row * K;
    uint8_t* dst_row = dst_e4m3 + (long long)row * K;
    uint8_t* scale_row = dst_ue8m0 + (long long)row * nblocks;
    for (int b = warp; b < nblocks; b += (int)(blockDim.x >> 5)) {
        const float v = bf(__ldg(src_row + (b << 5) + lane));
        const uint8_t e8m0 = mxfp8_e8m0_from_amax(warp_max(fabsf(v)));
        const float scale = ue8m0_to_f32(e8m0);
        const float inv = 1.0f / scale;
        dst_row[(b << 5) + lane] = f32_to_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f));
        if (lane == 0) scale_row[b] = e8m0;
    }
}

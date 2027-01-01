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

// =======================================================================================
// Opt-in BARE FAST native sm_121a W8A8 MXFP8 prefill (m16n8k32, UE8M0 block_scale 1X).
// Kept separate from nemochonk_mxfp8_gemm_mma so EXACT and decode/verify stay untouched.
// =======================================================================================
#define NC_F8_BM 128
#define NC_F8_BN 128
#define NC_F8_ROWB 64 // 64 E4M3 bytes = two m16n8k32 steps per stage
#define NC_F8_STAGES 2

// Byte offset of 16-byte chunk c (0..3) of row r in a [rows][64 B] tile (bank-conflict free).
__device__ __forceinline__ int nc_f8_off(int r, int c) { return r * NC_F8_ROWB + ((c ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void nc_mma_mxfp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                             uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    __trap();
#endif
}

// Vectorized dynamic 1x32 MXFP8 activation quantizer supporting arbitrary ldx % 8 == 0.
// 4 consecutive lanes quantize one 32-element block using uint4 (8 BF16) loads.
// grid (M, 1), block 256. K % 32 == 0, ldx % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) nemochonk_quantize_act_mxfp8_bf16(
    const bf16* __restrict__ src, long long ldx, uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0, int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int nblocks = K >> 5;
    const int block_idx_base = tid >> 2;
    const int sub = tid & 3; // 0..3 -> 8 BF16 values within a 32-element block
    const bf16* src_row = src + (long long)row * ldx;
    uint8_t* dst_row = dst_e4m3 + (long long)row * K;
    uint8_t* scale_row = dst_ue8m0 + (long long)row * nblocks;
    for (int b = block_idx_base; b < nblocks; b += 64) {
        float f[8];
        load8(src_row + (b << 5) + (sub << 3), f);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
        const unsigned mask = 0xFu << (tid & 28);
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        const uint8_t e8m0 = mxfp8_e8m0_from_amax(amax);
        const float scale = ue8m0_to_f32(e8m0);
        const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
        uint32_t out_w[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float v0 = fminf(fmaxf(f[4 * i] * inv, -448.0f), 448.0f);
            const float v1 = fminf(fmaxf(f[4 * i + 1] * inv, -448.0f), 448.0f);
            const float v2 = fminf(fmaxf(f[4 * i + 2] * inv, -448.0f), 448.0f);
            const float v3 = fminf(fmaxf(f[4 * i + 3] * inv, -448.0f), 448.0f);
            const uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
            const uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
            out_w[i] = (lo & 0xFFFFu) | (hi << 16);
        }
        *reinterpret_cast<uint2*>(dst_row + (b << 5) + (sub << 3)) = make_uint2(out_w[0], out_w[1]);
        if (sub == 0) scale_row[b] = e8m0;
    }
}

// Native sm_121a W8A8 MXFP8 prefill GEMM: 128 x 128 tile, K in stages of 64 (2 x m16n8k32).
// Static shared memory: 2 * (128*64 + 128*64 + 256*2) = 33,792 B (fits 2 CTAs/SM on GB10).
// K % 64 == 0. grid (ceil(N / 128), ceil(B / 128)), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) nemochonk_mxfp8_gemm_w8a8_mma(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ ws, void* y, long long ldy, int B, int N, int K, int mode, float clamp) {
    __shared__ __align__(16) uint8_t As[NC_F8_STAGES][NC_F8_BM * NC_F8_ROWB];
    __shared__ __align__(16) uint8_t Ws[NC_F8_STAGES][NC_F8_BN * NC_F8_ROWB];
    __shared__ __align__(16) uint8_t Ss[NC_F8_STAGES][(NC_F8_BM + NC_F8_BN) * 2];

    // Row tiles sharing a weight tile run consecutively for L2 reuse.
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const int m0 = (cta % (int)gridDim.y) * NC_F8_BM;
    const int n0 = (cta / (int)gridDim.y) * NC_F8_BN;
    const int live_m = B - m0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp & 1) * 64;
    const int wn = (warp >> 1) * 32;
    const int spr = K >> 5;
    const int nk = K / NC_F8_ROWB;

    auto issue = [&](int stage, int kb) {
        const int k0 = kb * NC_F8_ROWB;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 2, c = idx & 3;
            const bool a_in = (m0 + r) < B;
            const uint8_t* a_src = a_in ? aq + (long long)(m0 + r) * K + k0 + (c << 4) : aq;
            nc_cp_async16(&As[stage][nc_f8_off(r, c)], a_src, a_in ? 16 : 0);
            const bool b_in = (n0 + r) < N;
            const uint8_t* b_src = b_in ? W + (long long)(n0 + r) * K + k0 + (c << 4) : W;
            nc_cp_async16(&Ws[stage][nc_f8_off(r, c)], b_src, b_in ? 16 : 0);
        }
        // Two UE8M0 scale bytes per row per 64-column stage (256 threads cover 128 A + 128 B rows).
        const uint16_t a_sc = (m0 + (tid & 127) < B && tid < 128)
                                  ? __ldg(reinterpret_cast<const uint16_t*>(as + (long long)(m0 + tid) * spr + kb * 2))
                                  : 0;
        const uint16_t b_sc = (tid >= 128 && n0 + (tid - 128) < N)
                                  ? __ldg(reinterpret_cast<const uint16_t*>(
                                        ws + (long long)(n0 + (tid - 128)) * spr + kb * 2))
                                  : 0;
        *reinterpret_cast<uint16_t*>(&Ss[stage][tid * 2]) = tid < 128 ? a_sc : b_sc;
    };

    float acc[4][4][4] = {};
    issue(0, 0);
    nc_cp_async_commit();

    const int ld_row = lane & 15;
    const int ld_chk = lane >> 4;
    const int gid = lane >> 2;
    const int tq = lane & 3;
    const int sa_row = gid + (tq & 1) * 8;
    const int my_mi = min(max((live_m - wm + 15) / 16, 0), 4);

    for (int kb = 0; kb < nk; ++kb) {
        nc_cp_async_wait<0>();
        __syncthreads();
        const int next = kb + 1;
        if (next < nk) issue(next & 1, next);
        nc_cp_async_commit();

        const int st = kb & 1;
        if (my_mi == 0) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t bf[2][4];
            ldmatrix_x4(bf[0], &Ws[st][nc_f8_off(wn + ld_row, 2 * j + ld_chk)]);
            ldmatrix_x4(bf[1], &Ws[st][nc_f8_off(wn + 16 + ld_row, 2 * j + ld_chk)]);
            uint32_t sb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) sb[ni] = Ss[st][(NC_F8_BM + wn + ni * 8 + gid) * 2 + j];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi >= my_mi) continue;
                const int arow0 = wm + mi * 16;
                uint32_t af[4];
                ldmatrix_x4(af, &As[st][nc_f8_off(arow0 + ld_row, 2 * j + ld_chk)]);
                const uint32_t sa = Ss[st][(arow0 + sa_row) * 2 + j];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    nc_mma_mxfp8(acc[mi][ni], af, bf[ni >> 1][ni & 1], bf[ni >> 1][2 + (ni & 1)], sa, sb[ni]);
            }
        }
    }
    nc_cp_async_wait<0>();

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (mi >= my_mi) continue;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r = m0 + wm + mi * 16 + gid + hh * 8;
            if (r >= B) continue;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n = n0 + wn + ni * 8 + tq * 2;
                if (n < N) dense_store(y, (long long)r * ldy + n, acc[mi][ni][2 * hh], mode, clamp);
                if (n + 1 < N) dense_store(y, (long long)r * ldy + n + 1, acc[mi][ni][2 * hh + 1], mode, clamp);
            }
        }
    }
}

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    return __nv_bfloat16_raw(b).x;
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw2) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// Per-row BF16 -> FP8 E4M3 quantization on GPU:
// Grid: (n, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void quantize_bf16_to_fp8_rowwise(
    const uint16_t* __restrict__ w_bf16,
    int n,
    int k,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ row_scales
) {
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const uint16_t* src = w_bf16 + (size_t)row * k;
    uint8_t* dst = w_fp8 + (size_t)row * k;

    float local_max = 0.0f;
    for (int j = tid; j < k; j += blockDim.x) {
        float v = fabsf(bf16_to_f32(src[j]));
        local_max = fmaxf(local_max, v);
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float smem_max[4];
    if (lane == 0) smem_max[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
        float sc = (m > 0.0f) ? (m / 448.0f) : 1.0f;
        row_scales[row] = sc;
        smem_max[0] = (m > 0.0f) ? (448.0f / m) : 0.0f;
    }
    __syncthreads();

    float inv_scale = smem_max[0];
    for (int j = tid; j < k; j += blockDim.x) {
        float v = bf16_to_f32(src[j]) * inv_scale;
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        dst[j] = static_cast<uint8_t>(q);
    }
}

// =======================================================================================
// Row-wise FP8 (E4M3, f32 row scale) dense linears:
//   y[t, n] = scale[n] * sum_k x[t, k] * w[n, k]
// `_bf16` outputs round to BF16; `_f32` outputs keep the full-precision f32 value (the
// logits feed a softcap downstream, so they are deliberately *not* BF16-rounded).
// =======================================================================================

// 16 E4M3 bytes -> 16 floats (exact, via half2).
__device__ __forceinline__ void fp8x16_to_f32(const uint4 u, float (&f)[16]) {
    const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 lo = fp8x2_to_f32x2(static_cast<uint16_t>(wd[i] & 0xFFFFu));
        const float2 hi = fp8x2_to_f32x2(static_cast<uint16_t>(wd[i] >> 16));
        f[4 * i + 0] = lo.x;
        f[4 * i + 1] = lo.y;
        f[4 * i + 2] = hi.x;
        f[4 * i + 3] = hi.y;
    }
}

__device__ __forceinline__ void bf16x8_to_f32(const uint4 u, float* f) {
    const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(wd[i] << 16);
        f[2 * i + 1] = __uint_as_float(wd[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Lane-strided dots of R E4M3 weight rows against up to MT BF16 activation rows.
// Lane l owns the 16-element chunks k0 = 16 l + 512 j. Every product is accumulated with
// one fmaf, in ascending k inside a chunk and ascending j across chunks, followed by a
// fixed xor butterfly, so the result for (weight row, token row) does not depend on how
// many other token rows share the call (M = 1 == row r of M = 8, 0 ULP).
// Chunks are processed in groups of FP8_GEMV_U whose weight loads are all issued up front.
// VEC (K % 16 == 0 and 16-byte aligned x / w, uniform per launch): `uint4` loads of 16
// E4M3 weights and 2 x 8 BF16 activations per chunk. Otherwise every element is loaded on
// its own. Both modes perform the identical fmaf sequence; the partial trailing chunk
// (K % 16 != 0) simply skips the missing elements.
#define FP8_GEMV_U 4

template <int MT, int R>
__device__ __forceinline__ void chunk_fma(const float (&wf)[R][16], const uint16_t* __restrict__ x, long long ldx,
                                          int kc, int nt, float (&acc)[R][MT]) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < nt) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (long long)t * ldx + kc);
            float xf[16];
            bf16x8_to_f32(__ldg(xp), xf);
            bf16x8_to_f32(__ldg(xp + 1), xf + 8);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[r][t] = fmaf(wf[r][i], xf[i], acc[r][t]);
        }
    }
}

template <int MT, int R, bool VEC>
__device__ __forceinline__ void warp_dot_fp8(const uint8_t* const (&w)[R], int nrow, const uint16_t* __restrict__ x,
                                             long long ldx, int nt, int K, float (&acc)[R][MT]) {
    constexpr int U = FP8_GEMV_U;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;

    for (int kb = lane * 16; kb < K; kb += 512 * U) {
        uint4 wv[U][R];
        if (VEC) {
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    wv[u][r] = (r < nrow && kb + 512 * u + 16 <= K)
                                   ? __ldg(reinterpret_cast<const uint4*>(w[r] + kb + 512 * u))
                                   : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kc = kb + 512 * u;
            if (kc >= K) break;
            if (VEC && kc + 16 <= K) {
                float wf[R][16];
#pragma unroll
                for (int r = 0; r < R; ++r) fp8x16_to_f32(wv[u][r], wf[r]);
                chunk_fma<MT, R>(wf, x, ldx, kc, nt, acc);
            } else {
                const int len = min(16, K - kc);
                for (int i = 0; i < len; ++i) {
                    float wf[R];
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        wf[r] = r < nrow ? fp8x2_to_f32x2((uint16_t)__ldg(w[r] + kc + i)).x : 0.0f;
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < nt) {
                            const float xv = bf16_to_f32(__ldg(x + (long long)t * ldx + kc + i));
#pragma unroll
                            for (int r = 0; r < R; ++r) acc[r][t] = fmaf(wf[r], xv, acc[r][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t)
            if (t < nt) acc[r][t] = warp_allreduce_sum(acc[r][t]);
}

template <typename OutT>
__device__ __forceinline__ void store_out(OutT* out, long long idx, float v);
template <>
__device__ __forceinline__ void store_out<float>(float* out, long long idx, float v) {
    out[idx] = v;
}
template <>
__device__ __forceinline__ void store_out<uint16_t>(uint16_t* out, long long idx, float v) {
    out[idx] = f32_to_bf16(v);
}

template <typename OutT>
__device__ __forceinline__ void store_pair(OutT* out, long long idx, float v0, float v1);
template <>
__device__ __forceinline__ void store_pair<float>(float* out, long long idx, float v0, float v1) {
    *reinterpret_cast<float2*>(out + idx) = make_float2(v0, v1);
}
template <>
__device__ __forceinline__ void store_pair<uint16_t>(uint16_t* out, long long idx, float v0, float v1) {
    *reinterpret_cast<uint32_t*>(out + idx) = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
}

// Skinny / decode / verify linear (any M, in passes of 8 token rows). One warp per output
// row n, 8 output rows per CTA. grid (ceil(N / 8), ceil(M / 8)), block 256.
// `vec` is uniform per launch (K % 16 == 0 and 16-byte aligned x / w).
template <typename OutT>
__device__ __forceinline__ void linear_fp8_gemv_impl(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                     const float* __restrict__ row_scales, int m_tokens, int k, int n,
                                                     OutT* __restrict__ out) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t0 = blockIdx.y * 8;
    if (row >= n || t0 >= m_tokens) return;
    const int nt = min(8, m_tokens - t0);
    const uint16_t* xb = x + (long long)t0 * k;
    const uint8_t* const wr[1] = {w + (long long)row * k};
    float acc[1][8];
    const bool vec = (k & 15) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) == 0;
    if (vec)
        warp_dot_fp8<8, 1, true>(wr, 1, xb, k, nt, k, acc);
    else
        warp_dot_fp8<8, 1, false>(wr, 1, xb, k, nt, k, acc);
    const float sc = __ldg(row_scales + row);
    const int lane = threadIdx.x & 31;
    // Lane t stores token row t (all lanes hold the reduced totals).
#pragma unroll
    for (int t = 0; t < 8; ++t)
        if (lane == t && t < nt) store_out<OutT>(out, (long long)(t0 + t) * n + row, acc[0][t] * sc);
}

extern "C" __global__ void __launch_bounds__(256) linear_fp8_batched_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    linear_fp8_gemv_impl<uint16_t>(x, w, row_scales, m_tokens, k, n, out);
}

extern "C" __global__ void __launch_bounds__(256) linear_fp8_batched_f32(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    linear_fp8_gemv_impl<float>(x, w, row_scales, m_tokens, k, n, out);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two E4M3 bytes -> packed BF16x2 (exact: every E4M3 value is representable in BF16).
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint16_t raw2) {
    const float2 f = fp8x2_to_f32x2(raw2);
    return (__float_as_uint(f.x) >> 16) | (__float_as_uint(f.y) & 0xFFFF0000u);
}

// ---------------------------------------------------------------------------------------
// Prefill linear on BF16 tensor cores (M > 8, K % 32 == 0, 16-byte aligned x / w):
// mma.sync.m16n8k16 bf16 -> f32. CTA tile 128 x 128 x 32, 8 warps of 64 x 32, and a
// FG2_STAGES-deep cp.async pipeline for both the BF16 activations and the raw E4M3 weight
// bytes. Each thread cp.asyncs exactly one 16-byte E4M3 chunk per stage and widens that
// same chunk to BF16 (exact: every E4M3 value is a BF16 value) into a double-buffered
// swizzled tile, so the only cross-thread hand-off is one barrier per k-step; the widening
// of step k + 1 overlaps the tensor-core work of step k. The f32 row scale is applied in
// the epilogue; every load and store is guarded (gm < M, gn < N), so any M and odd N work.
// ceil(M / 128) * ceil(N / 128) CTAs on a 1-D grid, rasterized in groups of FG2_GROUP_M
// token tiles for L2 weight reuse. Dynamic shared memory FG2_SMEM_BYTES (64 KiB).
// (Measured on GB10 against a 64 x 128 register-prefetch double-buffered variant: equal
// or faster on every Inkling / DFlash2 prefill shape, up to 1.2x on K = 9216.)
// ---------------------------------------------------------------------------------------
#define FG2_BM 128
#define FG2_BN 128
#define FG2_BK 32
#define FG2_STAGES 4
#define FG2_GROUP_M 8
#define FG2_A_ELEMS (FG2_BM * FG2_BK)
#define FG2_B_ELEMS (FG2_BN * FG2_BK)
#define FG2_W_BYTES (FG2_BN * FG2_BK)
#define FG2_SMEM_BYTES (FG2_STAGES * (FG2_A_ELEMS * 2 + FG2_W_BYTES) + 2 * FG2_B_ELEMS * 2)

// Unpadded 32-element bf16 rows with the 16-byte chunk XOR-swizzled by (row >> 1) & 3:
// conflict-free for both the cp.async / widening stores and the ldmatrix reads.
__device__ __forceinline__ int swz32(int r, int c) { return r * 32 + ((c ^ ((r >> 1) & 3)) << 3); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <typename OutT>
__device__ __forceinline__ void fp8_gemm_mma_impl(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                     const float* __restrict__ row_scales, int M, int K, int N,
                                                     OutT* __restrict__ out) {
    extern __shared__ __align__(128) uint8_t fg2_smem[];
    uint16_t* As = reinterpret_cast<uint16_t*>(fg2_smem);                        // [STAGES][BM * BK]
    uint8_t* Ws = fg2_smem + FG2_STAGES * FG2_A_ELEMS * 2;                      // [STAGES][BN * BK]
    uint16_t* Bs = reinterpret_cast<uint16_t*>(Ws + FG2_STAGES * FG2_W_BYTES); // [2][BN * BK]

    const int num_m = (M + FG2_BM - 1) / FG2_BM;
    const int num_n = (N + FG2_BN - 1) / FG2_BN;
    const int pid = blockIdx.x;
    const int per_group = FG2_GROUP_M * num_n;
    const int first_m = (pid / per_group) * FG2_GROUP_M;
    const int gsz = min(num_m - first_m, FG2_GROUP_M);
    const int in_group = pid % per_group;
    const int m0 = (first_m + in_group % gsz) * FG2_BM;
    const int n0 = (in_group / gsz) * FG2_BN;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = (warp & 1) * 64, wn = (warp >> 1) * 32;

    // A: 128 rows x 4 chunks of 8 bf16 -> 2 chunks per thread. W: 128 rows x 2 chunks of 16 B.
    const uint16_t* asrc[2];
    int asz[2], aoff[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 2, c = idx & 3;
        const bool v = m0 + r < M;
        asrc[i] = v ? x + (long long)(m0 + r) * K + c * 8 : x;
        asz[i] = v ? 16 : 0;
        aoff[i] = swz32(r, c);
    }
    const int w_r = tid >> 1, w_c = (tid & 1) * 16;
    const bool wv = n0 + w_r < N;
    const uint8_t* wsrc = wv ? w + (long long)(n0 + w_r) * K + w_c : w;
    const int wsz = wv ? 16 : 0;
    const int woff = w_r * FG2_BK + w_c;
    const int boff0 = swz32(w_r, 2 * (tid & 1)), boff1 = swz32(w_r, 2 * (tid & 1) + 1);

    auto issue = [&](int stage, int kt) {
        const int k0 = kt * FG2_BK;
        uint16_t* a = As + stage * FG2_A_ELEMS;
#pragma unroll
        for (int i = 0; i < 2; ++i) cp_async16(a + aoff[i], asrc[i] + (asz[i] ? k0 : 0), asz[i]);
        cp_async16(Ws + stage * FG2_W_BYTES + woff, wsrc + (wsz ? k0 : 0), wsz);
    };
    // Widen this thread's own 16 E4M3 bytes of `stage` into BF16 buffer `buf` (exact).
    auto widen = [&](int stage, int buf) {
        const uint4 rb = *reinterpret_cast<const uint4*>(Ws + stage * FG2_W_BYTES + woff);
        const uint32_t wd[4] = {rb.x, rb.y, rb.z, rb.w};
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[2 * i] = fp8x2_to_bf16x2(static_cast<uint16_t>(wd[i] & 0xFFFFu));
            p[2 * i + 1] = fp8x2_to_bf16x2(static_cast<uint16_t>(wd[i] >> 16));
        }
        uint16_t* b = Bs + buf * FG2_B_ELEMS;
        *reinterpret_cast<uint4*>(b + boff0) = make_uint4(p[0], p[1], p[2], p[3]);
        *reinterpret_cast<uint4*>(b + boff1) = make_uint4(p[4], p[5], p[6], p[7]);
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int nk = K / FG2_BK;
#pragma unroll
    for (int s = 0; s < FG2_STAGES - 1; ++s) {
        if (s < nk) issue(s, s);
        cp_async_commit();
    }
    cp_async_wait<FG2_STAGES - 2>();
    widen(0, 0);
    __syncthreads();

    const int a_row = wm + (lane & 15), a_chk = lane >> 4;
    const int b_row = wn + ((lane >> 4) << 3) + (lane & 7), b_chk = (lane >> 3) & 1;
    for (int kt = 0; kt < nk; ++kt) {
        // Slot (kt - 1) % STAGES was fully consumed before the previous barrier.
        const int nt = kt + FG2_STAGES - 1;
        if (nt < nk) issue(nt % FG2_STAGES, nt);
        cp_async_commit();

        const uint16_t* a = As + (kt % FG2_STAGES) * FG2_A_ELEMS;
        const uint16_t* b = Bs + (kt & 1) * FG2_B_ELEMS;
#pragma unroll
        for (int j = 0; j < FG2_BK / 16; ++j) {
            uint32_t bf[4][2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t r[4];
                ldmatrix_x4(r, b + swz32(b_row + p * 16, 2 * j + b_chk));
                bf[2 * p][0] = r[0];
                bf[2 * p][1] = r[1];
                bf[2 * p + 1][0] = r[2];
                bf[2 * p + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t af[4];
                ldmatrix_x4(af, a + swz32(a_row + mi * 16, 2 * j + a_chk));
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma_bf16_16816(acc[mi][ni], af, bf[ni][0], bf[ni][1]);
            }
        }
        // Own copies of stage kt + 1 have landed -> widen them for the next k-step while
        // the tensor cores drain (buffer (kt + 1) & 1 was last read before the previous
        // barrier).
        cp_async_wait<FG2_STAGES - 2>();
        if (kt + 1 < nk) widen((kt + 1) % FG2_STAGES, (kt + 1) & 1);
        __syncthreads();
    }
    cp_async_wait<0>();

    const int gid = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = n0 + wn + ni * 8 + tq * 2;
        const float s0 = col < N ? __ldg(row_scales + col) : 0.0f;
        const float s1 = col + 1 < N ? __ldg(row_scales + col + 1) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm + mi * 16 + gid + h * 8;
                if (r >= M) continue;
                const long long o = (long long)r * N + col;
                const float v0 = acc[mi][ni][2 * h] * s0, v1 = acc[mi][ni][2 * h + 1] * s1;
                if (col + 1 < N && (N & 1) == 0) {
                    store_pair<OutT>(out, o, v0, v1);  // o even: aligned pair
                } else {
                    if (col < N) store_out<OutT>(out, o, v0);
                    if (col + 1 < N) store_out<OutT>(out, o + 1, v1);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) fp8_gemm_mma_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    fp8_gemm_mma_impl<uint16_t>(x, w, row_scales, m_tokens, k, n, out);
}

extern "C" __global__ void __launch_bounds__(256) fp8_gemm_mma_f32(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    fp8_gemm_mma_impl<float>(x, w, row_scales, m_tokens, k, n, out);
}

#define GEMM_MAX_SEGS 8

struct GemmSegsFp8Desc {
    unsigned long long w[GEMM_MAX_SEGS];
    unsigned long long s[GEMM_MAX_SEGS];
    unsigned long long o[GEMM_MAX_SEGS];
    int n[GEMM_MAX_SEGS];
    int xsel[GEMM_MAX_SEGS];
    int start[GEMM_MAX_SEGS];
    int count;
};

__device__ __forceinline__ const uint16_t* gemm_pick_x(
    const uint16_t* x0,
    const uint16_t* x1,
    const uint16_t* x2,
    int sel
) {
    return (sel == 0) ? x0 : ((sel == 1) ? x1 : x2);
}

// Segmented decode / verify linear: up to 8 [n_s, K] E4M3 matrices in one launch, each
// reading one of three activation sources. Global rows are padded to even per segment
// (`GemmSegsFp8Desc::add`). Each warp owns R consecutive padded rows; 8 warps per CTA.
// grid ceil(total_padded_rows / (8 R)), block 256. Same lane order as the GEMV above, so
// MT = 1 == row 0 of MT = 8 (0 ULP).
template <int MT, int R>
__device__ __forceinline__ void linear_seg_fp8_impl(
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2,
    int k,
    const GemmSegsFp8Desc& segs
) {
    const int g = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    int s_idx = 0;
#pragma unroll
    for (int i = 1; i < GEMM_MAX_SEGS; ++i) {
        if (i < segs.count && g >= segs.start[i]) s_idx = i;
    }
    const int local0 = g - segs.start[s_idx];
    const int n = segs.n[s_idx];
    if (local0 >= n) return;
    const int nrow = min(R, n - local0);

    const uint16_t* x = gemm_pick_x(x0, x1, x2, segs.xsel[s_idx]);
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(segs.w[s_idx]);
    const float* scbase = reinterpret_cast<const float*>(segs.s[s_idx]);
    uint16_t* obase = reinterpret_cast<uint16_t*>(segs.o[s_idx]);

    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = wbase + (long long)(local0 + min(r, nrow - 1)) * k;
    float acc[R][MT];
    const bool vec = (k & 15) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wbase)) & 15) == 0;
    if (vec)
        warp_dot_fp8<MT, R, true>(wr, nrow, x, k, MT, k, acc);
    else
        warp_dot_fp8<MT, R, false>(wr, nrow, x, k, MT, k, acc);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nrow) {
            const float sc = __ldg(scbase + local0 + r);
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (lane == r * MT + t) obase[(long long)t * n + local0 + r] = f32_to_bf16(acc[r][t] * sc);
        }
    }
}

// Rows per warp, tuned with cuEvents on Inkling's 8-segment descriptor (N_total 7968,
// K 2304): 2 beats 1 slightly at M = 1 and M = 8. Must match `SEG_ROWS_PER_WARP`.
#define FP8_SEG_R 2

#define DEFINE_LINEAR_SEG_FP8(NAME, MT)                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(                           \
        const uint16_t* __restrict__ x0,                                              \
        const uint16_t* __restrict__ x1,                                              \
        const uint16_t* __restrict__ x2,                                              \
        int k,                                                                        \
        GemmSegsFp8Desc segs                                                          \
    ) {                                                                               \
        linear_seg_fp8_impl<MT, FP8_SEG_R>(x0, x1, x2, k, segs);                      \
    }

DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m1, 1)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m3, 3)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m4, 4)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m5, 5)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m6, 6)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m7, 7)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m8, 8)

// =======================================================================================
// Opt-in FAST W8A8 prefill linear: dynamically quantized E4M3 activations against the same
// rowwise E4M3 weights. Lower activation precision than the BF16 kernels above, so nothing
// launches it unless the caller asks for `Fp8GemmMode::FastW8A8`.
// =======================================================================================

__device__ __forceinline__ void w8a8_load8(const uint16_t* p, float (&f)[8]) {
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(p), f);
}
__device__ __forceinline__ void w8a8_load8(const float* p, float (&f)[8]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float4 v = reinterpret_cast<const float4*>(p)[i];
        f[4 * i] = v.x;
        f[4 * i + 1] = v.y;
        f[4 * i + 2] = v.z;
        f[4 * i + 3] = v.w;
    }
}

// Per-row dynamic activation quantizer: scale = absmax / 448, code = e4m3_rn(x / scale).
// A row whose absmax is below 1e-30 (448 / absmax would overflow) quantizes to zero codes.
// A row holding NaN or Inf gets zero codes and a NaN scale, so its outputs are NaN instead of
// silently finite. Rows are independent. K % 64 == 0, rows 16-byte aligned.
// grid (M), block 128.
template <typename InT>
__device__ __forceinline__ void w8a8_quantize_rows(const InT* __restrict__ x, long long ldx, int k,
                                                   uint8_t* __restrict__ q, float* __restrict__ scales) {
    __shared__ float red[4];
    const int row = blockIdx.x, tid = threadIdx.x;
    const InT* src = x + (long long)row * ldx;
    uint8_t* dst = q + (long long)row * k;
    float amax = 0.0f;
    for (int j = tid * 8; j < k; j += 128 * 8) {
        float v[8];
        w8a8_load8(src + j, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = fabsf(v[i]);
            amax = fmaxf(amax, a <= 3.402823466e38f ? a : INFINITY);  // NaN compares false
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if ((tid & 31) == 0) red[tid >> 5] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const bool finite = amax <= 3.402823466e38f, live = finite && amax >= 1e-30f;
    const float inv = live ? 448.0f / amax : 0.0f;
    if (tid == 0) scales[row] = live ? amax / 448.0f : (finite ? 1.0f : NAN);
    for (int j = tid * 8; j < k; j += 128 * 8) {
        uint32_t w[2] = {0, 0};
        if (live) {
            float v[8];
            w8a8_load8(src + j, v);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                w[i >> 2] |= (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(v[i] * inv, __NV_SATFINITE, __NV_E4M3)
                             << (8 * (i & 3));
        }
        *reinterpret_cast<uint2*>(dst + j) = make_uint2(w[0], w[1]);
    }
}

extern "C" __global__ void __launch_bounds__(128) fp8_quantize_activations_bf16(
    const uint16_t* __restrict__ x, long long ldx, int k, uint8_t* __restrict__ q, float* __restrict__ scales) {
    w8a8_quantize_rows(x, ldx, k, q, scales);
}

extern "C" __global__ void __launch_bounds__(128) fp8_quantize_activations_f32(
    const float* __restrict__ x, long long ldx, int k, uint8_t* __restrict__ q, float* __restrict__ scales) {
    w8a8_quantize_rows(x, ldx, k, q, scales);
}

__device__ __forceinline__ void mma_e4m3_16832(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#define W8_BM 128
#define W8_BN 128
#define W8_BK 64
#define W8_STAGES 4
#define W8_TILE_BYTES (W8_BM * W8_BK)
// Both operands, every stage: 64 KiB of dynamic shared memory (`W8A8_SMEM` on the host).
#define W8_SMEM_BYTES (W8_STAGES * 2 * W8_TILE_BYTES)

// Byte offset of 16-byte chunk c of 64-byte row r, XOR-swizzled by (row >> 1) & 3:
// conflict-free for both the cp.async stores and the ldmatrix reads.
__device__ __forceinline__ int w8a8_swz(int r, int c) { return r * W8_BK + ((c ^ ((r >> 1) & 3)) << 4); }

// One 128 x 128 output tile at (m0, n0) of
//   y[r, n] = xs[r] * ws[n] * sum_k xq[r, k] w[n, k]
// on E4M3 tensor cores (mma.sync m16n8k32, FP32 accumulation, fixed K order, so a row does not
// depend on M). 8 warps of 64 x 32 and a W8_STAGES-deep cp.async pipeline. Out-of-range rows
// are zero-filled and never stored. K % 64 == 0, xq / w 16-byte aligned, block 256.
template <typename Store>
__device__ __forceinline__ void w8a8_tile(const uint8_t* __restrict__ xq, const float* __restrict__ xs,
                                          const uint8_t* __restrict__ w, const float* __restrict__ ws, int M, int K,
                                          int N, int m0, int n0, Store store) {
    extern __shared__ __align__(128) uint8_t w8_smem[];
    uint8_t* As = w8_smem;                              // [STAGES][BM * BK]
    uint8_t* Bs = w8_smem + W8_STAGES * W8_TILE_BYTES;  // [STAGES][BN * BK]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = (warp & 1) * 64, wn = (warp >> 1) * 32;

    // 128 rows x 4 chunks per operand: two chunks of each per thread.
    const uint8_t *asrc[2], *bsrc[2];
    int asz[2], bsz[2], off[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 2, c = idx & 3;
        const bool av = m0 + r < M, bv = n0 + r < N;
        asrc[i] = av ? xq + (long long)(m0 + r) * K + c * 16 : xq;
        bsrc[i] = bv ? w + (long long)(n0 + r) * K + c * 16 : w;
        asz[i] = av ? 16 : 0;
        bsz[i] = bv ? 16 : 0;
        off[i] = w8a8_swz(r, c);
    }
    auto issue = [&](int stage, int kt) {
        const int k0 = kt * W8_BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(As + stage * W8_TILE_BYTES + off[i], asrc[i] + (asz[i] ? k0 : 0), asz[i]);
            cp_async16(Bs + stage * W8_TILE_BYTES + off[i], bsrc[i] + (bsz[i] ? k0 : 0), bsz[i]);
        }
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int nk = K / W8_BK;
#pragma unroll
    for (int s = 0; s < W8_STAGES - 1; ++s) {
        if (s < nk) issue(s, s);
        cp_async_commit();
    }
    const int a_row = wm + (lane & 15), a_chk = lane >> 4;
    const int b_row = wn + ((lane >> 4) << 3) + (lane & 7), b_chk = (lane >> 3) & 1;
    for (int kt = 0; kt < nk; ++kt) {
        // Stage kt has landed for every thread once all of them pass the barrier, and slot
        // (kt - 1) % STAGES was fully read before it, so it can be refilled.
        cp_async_wait<W8_STAGES - 2>();
        __syncthreads();
        const int nt = kt + W8_STAGES - 1;
        if (nt < nk) issue(nt % W8_STAGES, nt);
        cp_async_commit();

        const uint8_t* a = As + (kt % W8_STAGES) * W8_TILE_BYTES;
        const uint8_t* b = Bs + (kt % W8_STAGES) * W8_TILE_BYTES;
#pragma unroll
        for (int j = 0; j < W8_BK / 32; ++j) {
            uint32_t bf[4][2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t r[4];
                ldmatrix_x4(r, b + w8a8_swz(b_row + p * 16, 2 * j + b_chk));
                bf[2 * p][0] = r[0];
                bf[2 * p][1] = r[1];
                bf[2 * p + 1][0] = r[2];
                bf[2 * p + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t af[4];
                ldmatrix_x4(af, a + w8a8_swz(a_row + mi * 16, 2 * j + a_chk));
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma_e4m3_16832(acc[mi][ni], af, bf[ni][0], bf[ni][1]);
            }
        }
    }
    cp_async_wait<0>();

    const int gid = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + wm + mi * 16 + gid + h * 8;
            if (r >= M) continue;
            const float as = __ldg(xs + r);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + wn + ni * 8 + tq * 2 + c;
                    if (n < N) store(r, n, acc[mi][ni][2 * h + c] * __ldg(ws + n) * as);
                }
            }
        }
    }
}

// ceil(M / 128) * ceil(N / 128) CTAs on a 1-D grid, in the L2-friendly order of `fp8_gemm_mma_impl`.
template <typename OutT>
__device__ __forceinline__ void fp8_gemm_w8a8_impl(const uint8_t* __restrict__ xq, const float* __restrict__ xs,
                                                   const uint8_t* __restrict__ w, const float* __restrict__ row_scales,
                                                   int M, int K, int N, OutT* __restrict__ out) {
    const int num_m = (M + W8_BM - 1) / W8_BM, num_n = (N + W8_BN - 1) / W8_BN;
    const int per_group = FG2_GROUP_M * num_n;
    const int first_m = (blockIdx.x / per_group) * FG2_GROUP_M;
    const int gsz = min(num_m - first_m, FG2_GROUP_M);
    const int in_group = blockIdx.x % per_group;
    w8a8_tile(xq, xs, w, row_scales, M, K, N, (first_m + in_group % gsz) * W8_BM, (in_group / gsz) * W8_BN,
              [=](int r, int n, float v) { store_out<OutT>(out, (long long)r * N + n, v); });
}

extern "C" __global__ void __launch_bounds__(256) fp8_gemm_w8a8_mma_bf16(
    const uint8_t* __restrict__ xq, const float* __restrict__ xs, const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales, int m_tokens, int k, int n, uint16_t* __restrict__ out) {
    fp8_gemm_w8a8_impl<uint16_t>(xq, xs, w, row_scales, m_tokens, k, n, out);
}

extern "C" __global__ void __launch_bounds__(256) fp8_gemm_w8a8_mma_f32(
    const uint8_t* __restrict__ xq, const float* __restrict__ xs, const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales, int m_tokens, int k, int n, float* __restrict__ out) {
    fp8_gemm_w8a8_impl<float>(xq, xs, w, row_scales, m_tokens, k, n, out);
}

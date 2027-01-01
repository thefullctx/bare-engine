// BF16 linears y[r, n] = sum_k x[r, k] W[n, k] with FP32 accumulation.
//
// Both kernels take the same output modes. The GEMV sums each row in a fixed lane order,
// so a row's result does not depend on how many rows share the launch.
#pragma once

#include "nemochonk_common.cuh"

#define NC_OUT_BF16 0
#define NC_OUT_F32 1           // unrounded FP32: router logits, LM head
#define NC_OUT_CLAMPED_RELU2 2 // clamped_relu2(bf16(y)) as BF16: the first MLP matrix

__device__ __forceinline__ void dense_store(void* y, long long at, float v, int mode, float clamp) {
    if (mode == NC_OUT_F32)
        static_cast<float*>(y)[at] = v;
    else
        static_cast<bf16*>(y)[at] = mode == NC_OUT_CLAMPED_RELU2 ? clamped_relu2(rbf(v), clamp) : f2bf(v);
}

// One warp owns 4 weight rows, lane l the columns [8 l, 8 l + 8) + 256 j. Four 16-byte
// weight loads are in flight per lane.
template <int R>
__device__ __forceinline__ void gemv_rows4(const bf16* __restrict__ x, long long ldx, const bf16* __restrict__ W,
                                           void* y, long long ldy, int r0, int nr, int n0, int N, int K, int mode,
                                           float clamp) {
    // Known at compile time, a single row needs no branch around its loads.
    if (R == 1) nr = 1;
    float acc[4][R] = {};
    for (int k = (threadIdx.x & 31) * 8; k < K; k += 256) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[i] = n0 + i < N ? __ldg(reinterpret_cast<const uint4*>(W + (long long)(n0 + i) * K + k))
                              : make_uint4(0, 0, 0, 0);
        float wf[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) unpack8(w[i], wf[i]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= nr) continue;
            float xf[8];
            load8(x + (r0 + r) * ldx + k, xf);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[i][r] = fmaf(wf[i][c], xf[c], acc[i][r]);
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
__device__ __forceinline__ void gemv(const bf16* __restrict__ x, long long ldx, const bf16* __restrict__ W, void* y,
                                     long long ldy, int B, int N, int K, int mode, float clamp) {
    const int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4;
    const int r0 = blockIdx.y * R;
    if (n0 >= N || r0 >= B) return;
    gemv_rows4<R>(x, ldx, W, y, ldy, r0, min(R, B - r0), n0, N, K, mode, clamp);
}

// Decode linears for up to 1, 4 and 8 rows per block, with the same result for a row. They are
// separate kernels because a kernel reserves the registers of its widest path: one that also
// handles 8 rows fits half as many blocks on an SM. K and ldx are multiples of 8.
// grid (ceil(N / (block / 8)), ceil(B / R)), block 64, 128 or 256.
#define NC_GEMV(R, SM_BLOCKS)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256, SM_BLOCKS) nemochonk_dense_gemv_r##R(                         \
        const bf16* __restrict__ x, long long ldx, const bf16* __restrict__ W, void* y, long long ldy, int B, int N, \
        int K, int mode, float clamp) {                                                                             \
        gemv<R>(x, ldx, W, y, ldy, B, N, K, mode, clamp);                                                           \
    }
NC_GEMV(1, 4)
NC_GEMV(4, 3)
NC_GEMV(8, 2)
#undef NC_GEMV

// D (16 x 8 fp32) += A (16 x 16 bf16) * B (16 x 8 bf16).
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// Prefill linear on tensor cores: a block computes a 64 x 128 tile over K in steps of 32.
// Tiles travel through a 3-stage cp.async pipeline into XOR-swizzled shared memory
// (32 BF16 = 64 B per row). When the live M tile is at most 32 rows, all 8 warps split N
// and each computes a 32 x 16 part; otherwise a warp owns a 32 x 32 part.
#define NC_MM 64
#define NC_MN 128
#define NC_MK 32
#define NC_STAGES 3

// 16-byte chunk c of row r, XOR-swizzled so ldmatrix.x4 is bank-conflict free.
__device__ __forceinline__ int nc_swz(int r, int c) { return r * NC_MK + ((((c >> 3) ^ ((r >> 1) & 3)) << 3)); }

__device__ __forceinline__ void nc_cp_async16(void* smem, const void* gmem, int src_bytes) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void nc_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void nc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// K is a multiple of 32, ldx of 8. grid (ceil(N / 128), ceil(B / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_dense_gemm_mma(const bf16* __restrict__ x, long long ldx, const bf16* __restrict__ W, void* y,
                             long long ldy, int B, int N, int K, int mode, float clamp) {
    __shared__ __align__(16) bf16 As[NC_STAGES][NC_MM * NC_MK];
    __shared__ __align__(16) bf16 Ws[NC_STAGES][NC_MN * NC_MK];
    // Row tiles that share a weight tile run together, so the weights hit in L2.
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const int m0 = (cta % (int)gridDim.y) * NC_MM, n0 = (cta / (int)gridDim.y) * NC_MN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tr = tid >> 2, tc = (tid & 3) * 8;
    const int live_m = B - m0;
    const bool short_m = live_m <= 32;
    const int a_rows = short_m ? 32 : NC_MM;
    const int steps = K / NC_MK;

    auto issue = [&](int stage, int k0) {
        if (tr < a_rows) {
            const bool inb = m0 + tr < B;
            const bf16* src = inb ? x + (m0 + tr) * ldx + k0 + tc : x;
            nc_cp_async16(&As[stage][nc_swz(tr, tc)], src, inb ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + tr + 64 * i;
            const bool inb = n < N;
            const bf16* src = inb ? W + (long long)n * K + k0 + tc : W;
            nc_cp_async16(&Ws[stage][nc_swz(tr + 64 * i, tc)], src, inb ? 16 : 0);
        }
    };

#pragma unroll
    for (int s = 0; s < NC_STAGES; ++s) {
        if (s < steps) issue(s, s * NC_MK);
        nc_cp_async_commit();
    }

    if (short_m) {
        // 8 warps split N: warp w owns columns [16 w, 16 w + 16) of the 32 live rows.
        const int wn = warp * 16;
        float acc[2][2][4] = {};
        for (int s = 0; s < steps; ++s) {
            nc_cp_async_wait<NC_STAGES - 1>();
            __syncthreads();
            const int buf = s % NC_STAGES;
#pragma unroll
            for (int k = 0; k < NC_MK; k += 16) {
                uint32_t af[2][4], wf[4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    ldmatrix_x4(af[i], &As[buf][nc_swz(i * 16 + (lane & 15), k + (lane >> 4) * 8)]);
                ldmatrix_x4(wf, &Ws[buf][nc_swz(wn + (lane & 7) + (lane >> 4) * 8, k + ((lane >> 3) & 1) * 8)]);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) mma_bf16(acc[i][j], af[i], wf[(j & 1) * 2], wf[(j & 1) * 2 + 1]);
            }
            __syncthreads();
            const int next = s + NC_STAGES;
            if (next < steps) issue(next % NC_STAGES, next * NC_MK);
            nc_cp_async_commit();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = m0 + i * 16 + (e >> 1) * 8 + (lane >> 2);
                    const int n = n0 + wn + j * 8 + (lane & 3) * 2 + (e & 1);
                    if (r < B && n < N) dense_store(y, r * ldy + n, acc[i][j][e], mode, clamp);
                }
    } else {
        const int wm = (warp >> 2) * 32, wn = (warp & 3) * 32;
        float acc[2][4][4] = {};
        for (int s = 0; s < steps; ++s) {
            nc_cp_async_wait<NC_STAGES - 1>();
            __syncthreads();
            const int buf = s % NC_STAGES;
#pragma unroll
            for (int k = 0; k < NC_MK; k += 16) {
                uint32_t af[2][4], wf[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    ldmatrix_x4(af[i], &As[buf][nc_swz(wm + i * 16 + (lane & 15), k + (lane >> 4) * 8)]);
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    ldmatrix_x4(wf[j], &Ws[buf][nc_swz(wn + j * 16 + (lane & 7) + (lane >> 4) * 8,
                                                      k + ((lane >> 3) & 1) * 8)]);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma_bf16(acc[i][j], af[i], wf[j >> 1][(j & 1) * 2], wf[j >> 1][(j & 1) * 2 + 1]);
            }
            __syncthreads();
            const int next = s + NC_STAGES;
            if (next < steps) issue(next % NC_STAGES, next * NC_MK);
            nc_cp_async_commit();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = m0 + wm + i * 16 + (e >> 1) * 8 + (lane >> 2);
                    const int n = n0 + wn + j * 8 + (lane & 3) * 2 + (e & 1);
                    if (r < B && n < N) dense_store(y, r * ldy + n, acc[i][j][e], mode, clamp);
                }
    }
}

// {id, max} of one logits row; the lowest index wins ties. With `ids` the row is a shortlist and
// the winner's ids[index] is written, so ascending ids keep the lowest token. Blocks merge their results in
// `scratch` (u64 best, u32 blocks done), which starts zeroed; the last block writes `out` and
// zeroes it again. grid ceil(V / 4096), block 256.
struct NcArgmax {
    int id;
    float value;
};
struct NcArgmaxScratch {
    unsigned long long best;
    unsigned int done, pad;
};

extern "C" __global__ void nemochonk_argmax_f32(const float* __restrict__ logits, int V, NcArgmaxScratch* scratch,
                                                NcArgmax* out, const int* ids) {
    __shared__ unsigned long long red[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int base = blockIdx.x * 4096, end = min(base + 4096, V);
    unsigned long long best = 0;
    for (int i = base + threadIdx.x; i < end; i += blockDim.x) {
        const float v = logits[i];
        if (isnan(v)) continue;
        const unsigned long long key = ((unsigned long long)order_key(v) << 32) | (uint32_t)~i;
        best = key > best ? key : best;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        best = other > best ? other : best;
    }
    if (lane == 0) red[warp] = best;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) best = red[w] > best ? red[w] : best;
    atomicMax(&scratch->best, best);
    __threadfence();
    if (atomicAdd(&scratch->done, 1u) + 1u != gridDim.x) return;
    __threadfence();
    best = *const_cast<volatile unsigned long long*>(&scratch->best);
    const int id = best ? (int)~(uint32_t)best : 0;
    out->id = ids ? ids[id] : id;
    out->value = logits[id];
    scratch->best = 0;
    scratch->done = 0;
}

// Per-row teacher-forced negative log-likelihood (FP64 log-sum-exp) and greedy argmax (lowest
// index wins ties). `logits [rows, V]` FP32, `targets [rows]` u32, `out [rows]` NcRowNll.
// grid (rows, 1), block 256.
struct NcRowNll {
    float nll;
    unsigned int top1_id;
    float max_logit;
    float target_logit;
};

extern "C" __global__ void __launch_bounds__(256) nemochonk_row_nll_top1_f32(
    const float* __restrict__ logits, const unsigned int* __restrict__ targets, NcRowNll* __restrict__ out, int rows,
    int V) {
    __shared__ unsigned long long red_best[8];
    __shared__ double red_sum[8];
    __shared__ unsigned int s_top1;
    __shared__ float s_max;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* rlog = logits + (long long)row * V;

    unsigned long long best = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = rlog[i];
        if (isnan(v)) continue;
        const unsigned long long key = ((unsigned long long)order_key(v) << 32) | (uint32_t)~i;
        best = key > best ? key : best;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        best = other > best ? other : best;
    }
    if (lane == 0) red_best[warp] = best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long b = red_best[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) b = red_best[w] > b ? red_best[w] : b;
        const unsigned int id = b ? ~(uint32_t)b : 0u;
        s_top1 = id;
        s_max = rlog[id];
    }
    __syncthreads();

    const float max_f = s_max;
    const double max_d = (double)max_f;
    double sum = 0.0;
    for (int i = tid; i < V; i += 256) {
        const float v = rlog[i];
        if (!isnan(v)) sum += exp((double)v - max_d);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane == 0) red_sum[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += red_sum[w];
        const unsigned int tgt = targets[row];
        const float tgt_logit = tgt < (unsigned int)V ? rlog[tgt] : -INFINITY;
        const float nll = (total > 0.0 && isfinite(tgt_logit) && isfinite(max_f))
                              ? (float)(max_d + log(total) - (double)tgt_logit)
                              : INFINITY;
        out[row] = {nll, s_top1, max_f, tgt_logit};
    }
}

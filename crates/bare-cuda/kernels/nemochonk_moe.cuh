// Shortcut-MoE: router and MXFP4 routed experts.
//
// A "pair" is one routed expert of one token, numbered token * topk + rank. An expert
// matrix [rows, K] is stored as E2M1 nibbles [E, rows, K / 2], even column in the low nibble,
// with UE8M0 scales [E, rows, K / 32]: 16 bytes of nibbles share one scale byte.
//
// A single token runs each pair on its own. Several tokens first sort their pairs by expert into
// jobs, so that an expert row is read once for all of its tokens. Decode and verify passes use
// jobs of up to 8 pairs, which give the same bits as single pairs. Prefill passes use jobs of up
// to 64 on tensor cores, which sum in another order.
#pragma once

#include <cuda_fp4.h>
#include "nemochonk_common.cuh"
#include "nemochonk_dense.cuh"

#define NC_MAX_EXPERTS 1024
#define NC_JOB_PAIRS 8
#define NC_PREFILL_JOB_PAIRS 64
#define NC_SMALL_ALIGN 128

// scores = sigmoid(logits); picks the topk largest scores + biases, best first, the lowest
// id on ties; weights = scores[id] / sum * routed_scale. E <= 1024. grid B, block 256.
extern "C" __global__ void nemochonk_router_topk_sigmoid_bias(const float* __restrict__ logits,
                                                              const float* __restrict__ biases, int* __restrict__ ids,
                                                              float* __restrict__ weights, int B, int E, int topk,
                                                              float routed_scale, int* error_flag) {
    __shared__ uint32_t keys[NC_MAX_EXPERTS];
    __shared__ float picked[NC_MAX_EXPERTS];
    const int t = blockIdx.x;
    if (t >= B) return;
    const float* row = logits + (long long)t * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) keys[e] = order_key(sigmoid_f(row[e]) + biases[e]);
    __syncthreads();
    // An expert's rank is the number of experts that beat it.
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const uint32_t key = keys[e];
        int rank = 0;
        for (int other = 0; other < E; ++other) rank += keys[other] > key || (keys[other] == key && other < e);
        if (rank < topk) {
            ids[(long long)t * topk + rank] = e;
            picked[rank] = sigmoid_f(row[e]);
        }
    }
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < topk; ++i) total += picked[i];
    if (total <= 0.0f || !isfinite(total)) {
        // Sticky across all rows and MoE layers in this pass.
        if (threadIdx.x == 0 && error_flag != nullptr) atomicExch(error_flag, 1);
        for (int i = threadIdx.x; i < topk; i += blockDim.x)
            weights[(long long)t * topk + i] = 0.0f;
        return;
    }
    for (int i = threadIdx.x; i < topk; i += blockDim.x)
        weights[(long long)t * topk + i] = picked[i] / total * routed_scale;
}

// Pairs `order[start .. start + count)` all use `expert`.
struct NcJob {
    int expert, start, count, pad;
};

// moe_align for P <= NC_SMALL_ALIGN: each pair finds its own place, instead of one thread
// walking all experts.
__device__ __forceinline__ void align_small(const int* __restrict__ ids, int P, int* __restrict__ order,
                                            NcJob* __restrict__ jobs, int* __restrict__ n_jobs, int* expert,
                                            int* opens, int job_pairs) {
    const int p = threadIdx.x;
    if (p < P) expert[p] = ids[p];
    __syncthreads();
    int at = 0, rank = 0, same = 0;
    if (p < P) {
        const int e = expert[p];
        for (int q = 0; q < P; ++q) {
            const int other = expert[q];
            at += other < e || (other == e && q < p);
            rank += other == e && q < p;
            same += other == e;
        }
        order[at] = p;
        opens[at] = rank % job_pairs == 0;
    }
    __syncthreads();
    if (p >= P) return;
    int job = 0, total = 0;
    for (int q = 0; q < P; ++q) {
        job += q < at ? opens[q] : 0;
        total += opens[q];
    }
    if (rank % job_pairs == 0) jobs[job] = {expert[p], at, min(job_pairs, same - rank), 0};
    if (p == 0) *n_jobs = total;
}

// Sorts P pairs by expert and cuts each expert's pairs into jobs of up to `job_pairs`. Writes at
// most min(P, E + P / job_pairs) jobs.
__device__ __forceinline__ void align_pairs(const int* __restrict__ ids, int P, int E, int* __restrict__ order,
                                            NcJob* __restrict__ jobs, int* __restrict__ n_jobs, int job_pairs) {
    __shared__ int count[NC_MAX_EXPERTS], cursor[NC_MAX_EXPERTS];
    if (P <= NC_SMALL_ALIGN) {
        align_small(ids, P, order, jobs, n_jobs, count, cursor, job_pairs);
        return;
    }
    count[threadIdx.x] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&count[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int start = 0, n = 0;
        for (int e = 0; e < E; ++e) {
            const int c = count[e];
            cursor[e] = start;
            for (int i = 0; i < c; i += job_pairs) jobs[n++] = {e, start + i, min(job_pairs, c - i), 0};
            start += c;
        }
        *n_jobs = n;
    }
    __syncthreads();
    // The order within an expert varies between runs. It does not affect any result.
    for (int p = threadIdx.x; p < P; p += blockDim.x) order[atomicAdd(&cursor[ids[p]], 1)] = p;
}

// Jobs for the scalar expert kernels. grid 1, block 1024.
extern "C" __global__ void __launch_bounds__(1024)
    nemochonk_moe_align(const int* __restrict__ ids, int P, int E, int* __restrict__ order, NcJob* __restrict__ jobs,
                        int* __restrict__ n_jobs) {
    align_pairs(ids, P, E, order, jobs, n_jobs, NC_JOB_PAIRS);
}

// Jobs of up to `job_pairs` pairs: NC_PREFILL_JOB_PAIRS for the tensor-core expert kernels.
// grid 1, block 1024.
extern "C" __global__ void __launch_bounds__(1024)
    nemochonk_moe_align_n(const int* __restrict__ ids, int P, int E, int* __restrict__ order,
                          NcJob* __restrict__ jobs, int* __restrict__ n_jobs, int job_pairs) {
    align_pairs(ids, P, E, order, jobs, n_jobs, job_pairs);
}

// 8 E2M1 nibbles times a power-of-two scale. The magnitude bits, read as the top bits of an
// FP32 number, are the value times 2^-126, subnormals included.
__device__ __forceinline__ void e2m1x8_to_f32(uint32_t bits, float scale, float (&f)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = bits >> (4 * i);
        f[i] = __uint_as_float(((code & 8u) << 28) | ((code & 7u) << 22)) * 0x1p126f * scale;
    }
}

// Dot products of 4 rows of one expert matrix with nr <= R activations on one warp. Lane l
// owns the scale blocks l + 32 j of each row.
template <int R>
__device__ __forceinline__ void mxfp4_dots(const uint8_t* packed, const uint8_t* scales, int row0, int rows, int K,
                                           const bf16* const (&x)[R], int nr, float (&acc)[4][R]) {
    // Known at compile time, a single activation row needs no branch around its loads.
    if (R == 1) nr = 1;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[i][r] = 0.0f;
    for (int s = threadIdx.x & 31; s < K / 32; s += 32) {
        uint32_t w[4][4] = {};
        float scale[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i >= rows) continue;
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(packed + (long long)(row0 + i) * (K / 2)) + s);
            w[i][0] = u.x, w[i][1] = u.y, w[i][2] = u.z, w[i][3] = u.w;
            scale[i] = ue8m0_to_f32(__ldg(scales + (long long)(row0 + i) * (K / 32) + s));
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float wf[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i) e2m1x8_to_f32(w[i][g], scale[i], wf[i]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= nr) continue;
                float xf[8];
                load8(x[r] + s * 32 + g * 8, xf);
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
        for (int r = 0; r < R; ++r)
            if (r < nr) acc[i][r] = warp_sum(acc[i][r]);
}

// First matrix of 4 on this warp: rows [32 blockIdx.x + 4 warp, + 4).
__device__ __forceinline__ int expert_row0() { return blockIdx.x * 32 + (threadIdx.x >> 5) * 4; }

// Runs one job. Activation of pair p is x[p / x_div]; output row p is y[p], [rows] BF16, with
// clamped_relu2 applied when clamp > 0.
template <int R>
__device__ __forceinline__ void mxfp4_job(const bf16* x, int x_div, const uint8_t* packed, const uint8_t* scales,
                                          const NcJob job, const int* order, bf16* y, int rows, int K, float clamp) {
    const int row0 = expert_row0(), count = R == 1 ? 1 : job.count;
    if (row0 >= rows) return;
    int pair[R];
    const bf16* xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        pair[r] = r < count ? (order ? order[job.start + r] : job.start) : 0;
        xr[r] = x + (long long)(pair[r] / x_div) * K;
    }
    float acc[4][R];
    mxfp4_dots<R>(packed + (long long)job.expert * rows * (K / 2), scales + (long long)job.expert * rows * (K / 32),
                  row0, rows, K, xr, count, acc);
    if ((threadIdx.x & 31) != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (r < count && row0 + i < rows)
                y[(long long)pair[r] * rows + row0 + i] =
                    clamp > 0.0f ? clamped_relu2(rbf(acc[i][r]), clamp) : f2bf(acc[i][r]);
}

// Runs the job of this grid row, which has at most R pairs.
template <int R>
__device__ __forceinline__ void mxfp4_jobs(const bf16* x, int x_div, const int* ids, const NcJob* jobs,
                                           const int* n_jobs, const int* order, const uint8_t* packed,
                                           const uint8_t* scales, bf16* y, int rows, int K, float clamp) {
    const int j = blockIdx.y;
    if (R == 1) {
        mxfp4_job<1>(x, x_div, packed, scales, {ids[j], j, 1, 0}, nullptr, y, rows, K, clamp);
        return;
    }
    if (j >= *n_jobs) return;
    const NcJob job = jobs[j];
    if (job.count == 1)
        mxfp4_job<1>(x, x_div, packed, scales, job, order, y, rows, K, clamp);
    else
        mxfp4_job<R>(x, x_div, packed, scales, job, order, y, rows, K, clamp);
}

// The two expert matrices. R = 1 runs one pair per grid row and ignores the job arguments;
// R = 4 and 8 run jobs of up to that many pairs. As with the GEMV, each size is a kernel of its
// own to keep the registers of the larger ones out of the smaller. SM_BLOCKS is the most blocks
// per SM whose registers suffice without spilling the accumulators.
// grid (ceil(rows / 32), pairs or jobs), block 256.
//
// w1_act: h[pair] = clamped_relu2(bf16(W1_expert x[token])), [pairs, H].
// w2: y[pair] = bf16(W2_expert h[pair]), [pairs, D].
#define NC_MXFP4_MOE(R, SM_BLOCKS)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, SM_BLOCKS) nemochonk_mxfp4_moe_w1_act_r##R(                   \
        const bf16* x, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order,                      \
        const uint8_t* packed, const uint8_t* scales, bf16* h, int topk, int H, int D, float clamp) {               \
        mxfp4_jobs<R>(x, topk, ids, jobs, n_jobs, order, packed, scales, h, H, D, clamp);                           \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(256, SM_BLOCKS) nemochonk_mxfp4_moe_w2_r##R(                       \
        const bf16* h, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order,                      \
        const uint8_t* packed, const uint8_t* scales, bf16* y, int D, int H) {                                      \
        mxfp4_jobs<R>(h, 1, ids, jobs, n_jobs, order, packed, scales, y, D, H, 0.0f);                               \
    }
NC_MXFP4_MOE(1, 3)
NC_MXFP4_MOE(4, 2)
NC_MXFP4_MOE(8, 2)
#undef NC_MXFP4_MOE

// Prefill experts on tensor cores: a block multiplies a job of up to 64 pairs by 64 expert rows,
// over K in steps of 32, which is one scale block. A warp owns 32 pairs x 16 rows. An MXFP4
// value has 2 significant bits and the exponent range of BF16, so the weights widen to BF16
// exactly; the activations are BF16 already and the sums are FP32.
#define NC_TR 64
#define NC_TK 32
#define NC_TS 40 // row stride of the shared tiles, free of bank conflicts as in the dense GEMM

// Same contract as mxfp4_jobs. K is a multiple of 32 and `rows` is even. Tiles of 16 pairs that
// a job does not fill are skipped. Every job takes this path, however small, so a pair's bits do
// not depend on the pairs that share its job.
__device__ __forceinline__ void mxfp4_job_tc(const bf16* x, int x_div, const NcJob* jobs, const int* n_jobs,
                                             const int* order, const uint8_t* packed, const uint8_t* scales, bf16* y,
                                             int rows, int K, float clamp) {
    __shared__ __align__(16) bf16 As[2][NC_PREFILL_JOB_PAIRS * NC_TS];
    __shared__ __align__(16) bf16 Ws[2][NC_TR * NC_TS];
    const int j = blockIdx.y, n0 = blockIdx.x * NC_TR;
    if (n0 >= rows || j >= *n_jobs) return;
    const NcJob job = jobs[j];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * 32, wn = (warp & 3) * 16;
    // A thread stages 8 columns of one activation row and of one weight row.
    const int tr = tid >> 2, tc = tid & 3;
    const bool has_x = tr < job.count, has_w = n0 + tr < rows;
    const bf16* xr = has_x ? x + (long long)(order[job.start + tr] / x_div) * K + tc * 8 : nullptr;
    const long long wrow = (long long)job.expert * rows + n0 + tr;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(packed + wrow * (K / 2)) + tc;
    const uint8_t* sr = scales + wrow * (K / 32);

    uint4 a;
    uint32_t w;
    float scale;
    auto fetch = [&](int s) {
        a = has_x ? *reinterpret_cast<const uint4*>(xr + s * NC_TK) : make_uint4(0, 0, 0, 0);
        w = has_w ? __ldg(wr + s * 4) : 0u;
        scale = has_w ? ue8m0_to_f32(__ldg(sr + s)) : 0.0f;
    };
    auto stage = [&](int buf) {
        *reinterpret_cast<uint4*>(&As[buf][tr * NC_TS + tc * 8]) = a;
        float f[8];
        e2m1x8_to_f32(w, scale, f);
        // The low halves of the FP32 values are zero: their high halves are the BF16 values.
        auto pair = [&](int i) { return __byte_perm(__float_as_uint(f[i]), __float_as_uint(f[i + 1]), 0x7632); };
        *reinterpret_cast<uint4*>(&Ws[buf][tr * NC_TS + tc * 8]) = make_uint4(pair(0), pair(2), pair(4), pair(6));
    };

    float acc[2][2][4] = {};
    fetch(0);
    stage(0);
    __syncthreads();
    const int steps = K / NC_TK;
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        if (s + 1 < steps) fetch(s + 1);
        if (wm < job.count) {
#pragma unroll
            for (int k = 0; k < NC_TK; k += 16) {
                uint32_t wf[4];
                ldmatrix_x4(wf, &Ws[buf][(wn + (lane & 7) + (lane >> 4) * 8) * NC_TS + k + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (wm + i * 16 >= job.count) continue;
                    uint32_t af[4];
                    ldmatrix_x4(af, &As[buf][(wm + i * 16 + (lane & 15)) * NC_TS + k + (lane >> 4) * 8]);
#pragma unroll
                    for (int c = 0; c < 2; ++c) mma_bf16(acc[i][c], af, wf[c * 2], wf[c * 2 + 1]);
                }
            }
        }
        if (s + 1 < steps) stage(buf ^ 1);
        __syncthreads();
    }
    auto round = [&](float v) -> uint32_t { return clamp > 0.0f ? clamped_relu2(rbf(v), clamp) : f2bf(v); };
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = wm + i * 16 + half * 8 + (lane >> 2);
            if (r >= job.count) continue;
            bf16* yr = y + (long long)order[job.start + r] * rows;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0 + wn + c * 8 + (lane & 3) * 2;
                if (n < rows)
                    *reinterpret_cast<uint32_t*>(yr + n) =
                        round(acc[i][c][half * 2]) | (round(acc[i][c][half * 2 + 1]) << 16);
            }
        }
}

// Arguments as in the _r4 and _r8 kernels, with jobs from nemochonk_moe_align_n.
// grid (ceil(rows / 64), jobs), block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp4_moe_w1_act_tc(
    const bf16* x, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order, const uint8_t* packed,
    const uint8_t* scales, bf16* h, int topk, int H, int D, float clamp) {
    mxfp4_job_tc(x, topk, jobs, n_jobs, order, packed, scales, h, H, D, clamp);
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp4_moe_w2_tc(
    const bf16* h, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order, const uint8_t* packed,
    const uint8_t* scales, bf16* y, int D, int H) {
    mxfp4_job_tc(h, 1, jobs, n_jobs, order, packed, scales, y, D, H, 0.0f);
}

// out[t] = bf16(sum_i weight_i * y[t, i]), [B, D]. grid B, block 256.
extern "C" __global__ void nemochonk_moe_reduce_bf16(const bf16* __restrict__ y, const float* __restrict__ weights,
                                                     bf16* __restrict__ out, int B, int topk, int D) {
    const int t = blockIdx.x;
    if (t >= B) return;
    for (int c = threadIdx.x * 8; c < D; c += blockDim.x * 8) {
        float sum[8] = {};
        for (int i = 0; i < topk; ++i) {
            const long long pair = (long long)t * topk + i;
            const float w = weights[pair];
            float f[8];
            load8(y + pair * D + c, f);
#pragma unroll
            for (int e = 0; e < 8; ++e) sum[e] = fmaf(w, f[e], sum[e]);
        }
        store8(out + (long long)t * D + c, sum);
    }
}

// =======================================================================================
// Opt-in BARE FAST native sm_121a W4A4 MXFP4 MoE prefill (m16n8k64, UE8M0 block_scale 2X).
// W1 fuses the MXFP4 quantization of pair_hidden directly in registers across the 4 lanes
// holding each 32-column block, cutting pair_hidden DRAM traffic from 64 B to 17 B per 32 vals.
// Kept separate from nemochonk_mxfp4_moe_w1_act_tc / w2_tc so EXACT stays untouched.
// =======================================================================================
#define NC_W4_BM 64
#define NC_W4_BN 128
#define NC_W4_ROWB 64 // 64 bytes = 128 E2M1 nibbles = two m16n8k64 steps per stage
#define NC_W4_STAGES 2

__device__ __forceinline__ int nc_w4_off(int r, int c) { return r * NC_W4_ROWB + ((c ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void nc_mma_mxfp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                             uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    __trap();
#endif
}

// Smallest power-of-two UE8M0 scale >= amax / 6.0 (0 for 0), capped at 254 (2^127).
__device__ __forceinline__ uint8_t mxfp4_e8m0_from_amax(float amax) {
    const uint32_t bits = __float_as_uint(amax / 6.0f);
    const uint32_t mant = bits & 0x007FFFFFu;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t round_up = (mant != 0u && (exp != 0u || mant > 0x00400000u)) ? 1u : 0u;
    const uint32_t e = exp + round_up;
    return (uint8_t)(e < 254u ? e : 254u);
}

// Dynamic 1x32 MXFP4 quantizer for BF16 [M, K]. K % 32 == 0, ldx % 8 == 0.
// grid (M, 1), block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_quantize_act_mxfp4_bf16(
    const bf16* __restrict__ src, long long ldx, uint8_t* __restrict__ dst_e2m1,
    uint8_t* __restrict__ dst_ue8m0, int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int nblocks = K >> 5;
    const int sub = tid & 3;
    const unsigned mask = 0xFu << (tid & 28);
    const bf16* src_row = src + (long long)row * ldx;
    uint8_t* dst_row = dst_e2m1 + (long long)row * (K >> 1);
    uint8_t* scale_row = dst_ue8m0 + (long long)row * nblocks;
    for (int b = tid >> 2; b < nblocks; b += 64) {
        float f[8];
        load8(src_row + (b << 5) + (sub << 3), f);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        const uint8_t e8m0 = mxfp4_e8m0_from_amax(amax);
        const float scale = ue8m0_to_f32(e8m0);
        const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
        uint32_t word = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = make_float2(f[2 * i] * inv, f[2 * i + 1] * inv);
            const uint8_t q = (uint8_t)__nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
            word |= (uint32_t)q << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(dst_row + (b << 4) + (sub << 2)) = word;
        if (sub == 0) scale_row[b] = e8m0;
    }
}

// K % 128 == 0. grid (ceil(rows / 128), jobs), block 256.
// Static smem: 2 * (64*64 + 128*64 + 192*4) = 26,112 B (<= 48 KiB).
template <bool FUSE_MXFP4>
__device__ __forceinline__ void mxfp4_job_w4a4_tc(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s, int x_div,
    const NcJob* __restrict__ jobs, const int* __restrict__ n_jobs, const int* __restrict__ order,
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    uint8_t* __restrict__ y_q_or_bf16, uint8_t* __restrict__ y_s, int rows, int K, float clamp) {
    __shared__ __align__(16) uint8_t As[NC_W4_STAGES][NC_W4_BM * NC_W4_ROWB];
    __shared__ __align__(16) uint8_t Ws[NC_W4_STAGES][NC_W4_BN * NC_W4_ROWB];
    __shared__ __align__(16) uint8_t Ss[NC_W4_STAGES][(NC_W4_BM + NC_W4_BN) * 4];
    const int j = blockIdx.y, n0 = blockIdx.x * NC_W4_BN;
    if (n0 >= rows || j >= *n_jobs) return;
    const NcJob job = jobs[j];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp & 1) * 32;
    const int wn = (warp >> 1) * 32;
    const int row_bytes = K >> 1;
    const int spr = K >> 5;
    const int nk = row_bytes / NC_W4_ROWB;

    auto issue = [&](int stage, int kb) {
        const int k0_b = kb * NC_W4_ROWB;
        {
            const int r = tid >> 2, c = tid & 3;
            const bool a_in = r < job.count;
            const uint8_t* a_src =
                a_in ? x_q + (long long)(order[job.start + r] / x_div) * row_bytes + k0_b + (c << 4) : x_q;
            nc_cp_async16(&As[stage][nc_w4_off(r, c)], a_src, a_in ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 2, c = idx & 3;
            const bool b_in = n0 + r < rows;
            const uint8_t* b_src =
                b_in ? packed + ((long long)job.expert * rows + n0 + r) * row_bytes + k0_b + (c << 4) : packed;
            nc_cp_async16(&Ws[stage][nc_w4_off(r, c)], b_src, b_in ? 16 : 0);
        }
        if (tid < NC_W4_BM) {
            const uint32_t s =
                tid < job.count
                    ? __ldg(reinterpret_cast<const uint32_t*>(
                          x_s + (long long)(order[job.start + tid] / x_div) * spr + kb * 4))
                    : 0u;
            *reinterpret_cast<uint32_t*>(&Ss[stage][tid * 4]) = s;
        } else if (tid < NC_W4_BM + NC_W4_BN) {
            const int br = tid - NC_W4_BM;
            const uint32_t s =
                (n0 + br < rows)
                    ? __ldg(reinterpret_cast<const uint32_t*>(
                          scales + ((long long)job.expert * rows + n0 + br) * spr + kb * 4))
                    : 0u;
            *reinterpret_cast<uint32_t*>(&Ss[stage][tid * 4]) = s;
        }
    };

    float acc[2][4][4] = {};
    issue(0, 0);
    nc_cp_async_commit();

    const int ld_row = lane & 15;
    const int ld_chk = lane >> 4;
    const int gid = lane >> 2;
    const int tq = lane & 3;
    const int sa_row = gid + (tq & 1) * 8;
    const int my_mi = min(max((job.count - wm + 15) / 16, 0), 2);

    for (int kb = 0; kb < nk; ++kb) {
        nc_cp_async_wait<0>();
        __syncthreads();
        const int next = kb + 1;
        if (next < nk) issue(next & 1, next);
        nc_cp_async_commit();

        const int st = kb & 1;
        if (my_mi == 0) continue;
#pragma unroll
        for (int j2 = 0; j2 < 2; ++j2) {
            uint32_t bf[2][4];
            ldmatrix_x4(bf[0], &Ws[st][nc_w4_off(wn + ld_row, 2 * j2 + ld_chk)]);
            ldmatrix_x4(bf[1], &Ws[st][nc_w4_off(wn + 16 + ld_row, 2 * j2 + ld_chk)]);
            uint32_t sb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                sb[ni] = *reinterpret_cast<const uint16_t*>(&Ss[st][(NC_W4_BM + wn + ni * 8 + gid) * 4 + j2 * 2]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (mi >= my_mi) continue;
                const int arow0 = wm + mi * 16;
                uint32_t af[4];
                ldmatrix_x4(af, &As[st][nc_w4_off(arow0 + ld_row, 2 * j2 + ld_chk)]);
                const uint32_t sa = *reinterpret_cast<const uint16_t*>(&Ss[st][(arow0 + sa_row) * 4 + j2 * 2]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    nc_mma_mxfp4(acc[mi][ni], af, bf[ni >> 1][ni & 1], bf[ni >> 1][2 + (ni & 1)], sa, sb[ni]);
            }
        }
    }
    nc_cp_async_wait<0>();

    if (my_mi == 0) return;
    if constexpr (FUSE_MXFP4) {
        const unsigned mask4 = 0xFu << (lane & 28);
        const int out_rb = rows >> 1;
        const int out_sb = rows >> 5;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int r = wm + mi * 16 + gid + hh * 8;
                const bool live_r = r < job.count;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    v[2 * ni] = bf(clamped_relu2(rbf(acc[mi][ni][2 * hh]), clamp));
                    v[2 * ni + 1] = bf(clamped_relu2(rbf(acc[mi][ni][2 * hh + 1]), clamp));
                    amax = fmaxf(amax, fmaxf(fabsf(v[2 * ni]), fabsf(v[2 * ni + 1])));
                }
                // All 4 lanes sharing `gid` hold 32 contiguous columns [n0 + wn, n0 + wn + 32).
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
                if (!live_r) continue;
                const int pair = order[job.start + r];
                const uint8_t e8m0 = mxfp4_e8m0_from_amax(amax);
                const float scale = ue8m0_to_f32(e8m0);
                const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = n0 + wn + ni * 8 + tq * 2;
                    if (col < rows) {
                        const uint8_t q =
                            (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v[2 * ni] * inv, v[2 * ni + 1] * inv),
                                                              __NV_E2M1, cudaRoundNearest);
                        y_q_or_bf16[(long long)pair * out_rb + (col >> 1)] = q;
                    }
                }
                if (tq == 0 && n0 + wn < rows) y_s[(long long)pair * out_sb + ((n0 + wn) >> 5)] = e8m0;
            }
        }
    } else {
        (void)y_s;
        (void)clamp;
        bf16* y = reinterpret_cast<bf16*>(y_q_or_bf16);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (mi >= my_mi) continue;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int r = wm + mi * 16 + gid + hh * 8;
                if (r >= job.count) continue;
                bf16* yr = y + (long long)order[job.start + r] * rows;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = n0 + wn + ni * 8 + tq * 2;
                    if (col < rows)
                        *reinterpret_cast<uint32_t*>(yr + col) =
                            (uint32_t)f2bf(acc[mi][ni][2 * hh]) | ((uint32_t)f2bf(acc[mi][ni][2 * hh + 1]) << 16);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp4_moe_w1_act_w4a4_tc(
    const uint8_t* x_q, const uint8_t* x_s, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order,
    const uint8_t* packed, const uint8_t* scales, uint8_t* h_q, uint8_t* h_s, int topk, int H, int D, float clamp) {
    (void)ids;
    mxfp4_job_w4a4_tc<true>(x_q, x_s, topk, jobs, n_jobs, order, packed, scales, h_q, h_s, H, D, clamp);
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp4_moe_w2_w4a4_tc(
    const uint8_t* h_q, const uint8_t* h_s, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order,
    const uint8_t* packed, const uint8_t* scales, bf16* y, int D, int H) {
    (void)ids;
    mxfp4_job_w4a4_tc<false>(h_q, h_s, 1, jobs, n_jobs, order, packed, scales, reinterpret_cast<uint8_t*>(y), nullptr,
                             D, H, 0.0f);
}

// =======================================================================================
// Wave 8: Sector-aligned K32xRow4 W2 layout (0 B extra VRAM) + ReLU^2 activation-sparse
// W2 block skipping (0 ULP exact: skipped blocks have all 32 BF16 activations == 0.0).
// =======================================================================================
#define NC_MAX_NZ_WORDS 8 // supports K <= 8192 (32 * 32 * 8)

__device__ __forceinline__ const uint8_t* w2_k32_packed_ptr(const uint8_t* base, int e, int row, int s, int rows,
                                                            int steps) {
    const int rg = row >> 2, ri = row & 3;
    return base + (((long long)e * (rows >> 2) + rg) * steps + s) * 64 + ri * 16;
}

__device__ __forceinline__ const uint8_t* w2_k32_scale_ptr(const uint8_t* base, int e, int row, int s, int rows,
                                                           int steps) {
    const int rg = row >> 2, ri = row & 3;
    return base + (((long long)e * (rows >> 2) + rg) * steps + s) * 4 + ri;
}

// Repacks `e_count` experts of W2 from row-major ([e_count, D, K/2] + [e_count, D, K/32]) into
// K32xRow4 ([e_count, D/4, S, 4, 16] + [e_count, D/4, S, 4]) where S = K/32 and D % 4 == 0.
// grid (ceil(S / 32), e_count * (D / 4)), block 128.
extern "C" __global__ void __launch_bounds__(128) nemochonk_repack_moe_w2_k32(
    const uint8_t* __restrict__ src_packed, const uint8_t* __restrict__ src_scales,
    uint8_t* __restrict__ dst_packed, uint8_t* __restrict__ dst_scales, int e_count, int D, int S) {
    const int rg_global = blockIdx.y;
    const int row_groups = D >> 2;
    if (rg_global >= e_count * row_groups) return;
    const int tid = threadIdx.x;
    const int s = blockIdx.x * 32 + (tid >> 2);
    const int ri = tid & 3;
    if (s >= S) return;
    const int e = rg_global / row_groups;
    const int rg = rg_global - e * row_groups;
    const int row = (rg << 2) + ri;
    const long long src_p_off = ((long long)e * D + row) * (S * 16) + s * 16;
    const long long dst_p_off = ((long long)rg_global * S + s) * 64 + ri * 16;
    *reinterpret_cast<uint4*>(dst_packed + dst_p_off) = *reinterpret_cast<const uint4*>(src_packed + src_p_off);
    const long long src_s_off = ((long long)e * D + row) * S + s;
    const long long dst_s_off = ((long long)rg_global * S + s) * 4 + ri;
    dst_scales[dst_s_off] = src_scales[src_s_off];
}

// Builds per-pair 32-column nonzero bitmasks over BF16 `h [P, H]`. A block is marked live iff any
// of its 32 BF16 values has magnitude bits != 0 (handles +0.0 and -0.0 as exact zero).
// `mask_words = (H + 1023) / 1024`. grid (P, 1), block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_moe_nz_mask(
    const bf16* __restrict__ h, uint32_t* __restrict__ nz_mask, int P, int H, int mask_words) {
    const int p = blockIdx.x;
    if (p >= P) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bf16* row = h + (long long)p * H;
    for (int w = warp; w < mask_words; w += 8) {
        const int s = w * 32 + lane;
        const int k0 = s * 32;
        bool nz = false;
        if (k0 < H) {
            const uint4* ptr = reinterpret_cast<const uint4*>(row + k0);
            uint32_t any = 0u;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 u = ptr[c];
                any |= (u.x | u.y | u.z | u.w) & 0x7FFF7FFFu;
            }
            nz = any != 0u;
        }
        const uint32_t word = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0) nz_mask[(long long)p * mask_words + w] = word;
    }
}

template <int R>
__device__ __forceinline__ void mxfp4_dots_w2_k32(const uint8_t* packed, const uint8_t* scales, int row0, int rows,
                                                  int K, const bf16* const (&x)[R], int nr,
                                                  const uint32_t* job_mask, float (&acc)[4][R]) {
    if (R == 1) nr = 1;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[i][r] = 0.0f;
    const int steps = K >> 5;
    const int rg = row0 >> 2;
    for (int s = threadIdx.x & 31; s < steps; s += 32) {
        if (((job_mask[s >> 5] >> (s & 31)) & 1u) == 0u) continue;
        const uint8_t* p_blk = packed + ((long long)rg * steps + s) * 64;
        const uint32_t sc_word = __ldg(reinterpret_cast<const uint32_t*>(scales + ((long long)rg * steps + s) * 4));
        uint32_t w[4][4] = {};
        float scale[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i >= rows) continue;
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(p_blk + i * 16));
            w[i][0] = u.x, w[i][1] = u.y, w[i][2] = u.z, w[i][3] = u.w;
            scale[i] = ue8m0_to_f32((uint8_t)((sc_word >> (8 * i)) & 0xFFu));
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float wf[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i) e2m1x8_to_f32(w[i][g], scale[i], wf[i]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= nr) continue;
                float xf[8];
                load8(x[r] + s * 32 + g * 8, xf);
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
        for (int r = 0; r < R; ++r)
            if (r < nr) acc[i][r] = warp_sum(acc[i][r]);
}

template <int R>
__device__ __forceinline__ void mxfp4_job_w2_k32(const bf16* x, const uint8_t* packed, const uint8_t* scales,
                                                 const NcJob job, const int* order, const uint32_t* job_mask, bf16* y,
                                                 int rows, int K) {
    const int row0 = expert_row0(), count = R == 1 ? 1 : job.count;
    if (row0 >= rows) return;
    int pair[R];
    const bf16* xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        pair[r] = r < count ? (order ? order[job.start + r] : job.start) : 0;
        xr[r] = x + (long long)pair[r] * K;
    }
    float acc[4][R];
    mxfp4_dots_w2_k32<R>(packed + (long long)job.expert * rows * (K / 2),
                         scales + (long long)job.expert * rows * (K / 32), row0, rows, K, xr, count, job_mask, acc);
    if ((threadIdx.x & 31) != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (r < count && row0 + i < rows) y[(long long)pair[r] * rows + row0 + i] = f2bf(acc[i][r]);
}

template <int R>
__device__ __forceinline__ void mxfp4_jobs_w2_k32(const bf16* h, const int* ids, const NcJob* jobs, const int* n_jobs,
                                                  const int* order, const uint8_t* packed, const uint8_t* scales,
                                                  const uint32_t* nz_mask, int mask_words, bf16* y, int D, int H) {
    __shared__ uint32_t job_mask[NC_MAX_NZ_WORDS];
    const int j = blockIdx.y;
    NcJob job;
    if (R == 1) {
        job = {ids[j], j, 1, 0};
    } else {
        if (j >= *n_jobs) return;
        job = jobs[j];
    }
    if (threadIdx.x < mask_words) {
        uint32_t m = 0u;
        if (nz_mask == nullptr) {
            m = 0xFFFFFFFFu;
        } else {
            const int count = (R == 1) ? 1 : job.count;
            for (int r = 0; r < count; ++r) {
                const int pair = order ? order[job.start + r] : job.start;
                m |= nz_mask[(long long)pair * mask_words + threadIdx.x];
            }
        }
        job_mask[threadIdx.x] = m;
    }
    __syncthreads();
    if (R == 1 || job.count == 1)
        mxfp4_job_w2_k32<1>(h, packed, scales, job, (R == 1) ? nullptr : order, job_mask, y, D, H);
    else
        mxfp4_job_w2_k32<R>(h, packed, scales, job, order, job_mask, y, D, H);
}

#define NC_MXFP4_MOE_W2_K32(R, SM_BLOCKS)                                                                           \
    extern "C" __global__ void __launch_bounds__(256, SM_BLOCKS) nemochonk_mxfp4_moe_w2_k32_r##R(                   \
        const bf16* h, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order,                      \
        const uint8_t* packed, const uint8_t* scales, const uint32_t* nz_mask, int mask_words, bf16* y, int D,      \
        int H) {                                                                                                    \
        mxfp4_jobs_w2_k32<R>(h, ids, jobs, n_jobs, order, packed, scales, nz_mask, mask_words, y, D, H);            \
    }
NC_MXFP4_MOE_W2_K32(1, 3)
NC_MXFP4_MOE_W2_K32(4, 2)
NC_MXFP4_MOE_W2_K32(8, 2)
#undef NC_MXFP4_MOE_W2_K32

// Prefill W2 tensor-core kernels reading sector-aligned K32xRow4 layout.
__device__ __forceinline__ void mxfp4_job_tc_k32(const bf16* x, const NcJob* jobs, const int* n_jobs, const int* order,
                                                 const uint8_t* packed, const uint8_t* scales, bf16* y, int rows,
                                                 int K) {
    __shared__ __align__(16) bf16 As[2][NC_PREFILL_JOB_PAIRS * NC_TS];
    __shared__ __align__(16) bf16 Ws[2][NC_TR * NC_TS];
    const int j = blockIdx.y, n0 = blockIdx.x * NC_TR;
    if (n0 >= rows || j >= *n_jobs) return;
    const NcJob job = jobs[j];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * 32, wn = (warp & 3) * 16;
    const int tr = tid >> 2, tc = tid & 3;
    const bool has_x = tr < job.count, has_w = n0 + tr < rows;
    const bf16* xr = has_x ? x + (long long)order[job.start + tr] * K + tc * 8 : nullptr;
    const int steps = K / NC_TK;

    uint4 a;
    uint32_t w;
    float scale;
    auto fetch = [&](int s) {
        a = has_x ? *reinterpret_cast<const uint4*>(xr + s * NC_TK) : make_uint4(0, 0, 0, 0);
        w = has_w ? __ldg(reinterpret_cast<const uint32_t*>(w2_k32_packed_ptr(packed, job.expert, n0 + tr, s, rows,
                                                                              steps)) +
                          tc)
                  : 0u;
        scale = has_w ? ue8m0_to_f32(__ldg(w2_k32_scale_ptr(scales, job.expert, n0 + tr, s, rows, steps))) : 0.0f;
    };
    auto stage = [&](int buf) {
        *reinterpret_cast<uint4*>(&As[buf][tr * NC_TS + tc * 8]) = a;
        float f[8];
        e2m1x8_to_f32(w, scale, f);
        auto pair = [&](int i) { return __byte_perm(__float_as_uint(f[i]), __float_as_uint(f[i + 1]), 0x7632); };
        *reinterpret_cast<uint4*>(&Ws[buf][tr * NC_TS + tc * 8]) = make_uint4(pair(0), pair(2), pair(4), pair(6));
    };

    float acc[2][2][4] = {};
    fetch(0);
    stage(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        if (s + 1 < steps) fetch(s + 1);
        if (wm < job.count) {
#pragma unroll
            for (int k = 0; k < NC_TK; k += 16) {
                uint32_t wf[4];
                ldmatrix_x4(wf, &Ws[buf][(wn + (lane & 7) + (lane >> 4) * 8) * NC_TS + k + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (wm + i * 16 >= job.count) continue;
                    uint32_t af[4];
                    ldmatrix_x4(af, &As[buf][(wm + i * 16 + (lane & 15)) * NC_TS + k + (lane >> 4) * 8]);
#pragma unroll
                    for (int c = 0; c < 2; ++c) mma_bf16(acc[i][c], af, wf[c * 2], wf[c * 2 + 1]);
                }
            }
        }
        if (s + 1 < steps) stage(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = wm + i * 16 + half * 8 + (lane >> 2);
            if (r >= job.count) continue;
            bf16* yr = y + (long long)order[job.start + r] * rows;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0 + wn + c * 8 + (lane & 3) * 2;
                if (n < rows)
                    *reinterpret_cast<uint32_t*>(yr + n) =
                        (uint32_t)f2bf(acc[i][c][half * 2]) | ((uint32_t)f2bf(acc[i][c][half * 2 + 1]) << 16);
            }
        }
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp4_moe_w2_tc_k32(
    const bf16* h, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order, const uint8_t* packed,
    const uint8_t* scales, bf16* y, int D, int H) {
    (void)ids;
    mxfp4_job_tc_k32(h, jobs, n_jobs, order, packed, scales, y, D, H);
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_mxfp4_moe_w2_w4a4_tc_k32(
    const uint8_t* h_q, const uint8_t* h_s, const int* ids, const NcJob* jobs, const int* n_jobs, const int* order,
    const uint8_t* packed, const uint8_t* scales, bf16* y, int D, int H) {
    (void)ids;
    __shared__ __align__(16) uint8_t As[NC_W4_STAGES][NC_W4_BM * NC_W4_ROWB];
    __shared__ __align__(16) uint8_t Ws[NC_W4_STAGES][NC_W4_BN * NC_W4_ROWB];
    __shared__ __align__(16) uint8_t Ss[NC_W4_STAGES][(NC_W4_BM + NC_W4_BN) * 4];
    const int j = blockIdx.y, n0 = blockIdx.x * NC_W4_BN;
    if (n0 >= D || j >= *n_jobs) return;
    const NcJob job = jobs[j];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp & 1) * 32;
    const int wn = (warp >> 1) * 32;
    const int row_bytes = H >> 1;
    const int spr = H >> 5;
    const int nk = row_bytes / NC_W4_ROWB;

    auto issue = [&](int stage, int kb) {
        const int k0_b = kb * NC_W4_ROWB;
        {
            const int r = tid >> 2, c = tid & 3;
            const bool a_in = r < job.count;
            const uint8_t* a_src =
                a_in ? h_q + (long long)order[job.start + r] * row_bytes + k0_b + (c << 4) : h_q;
            nc_cp_async16(&As[stage][nc_w4_off(r, c)], a_src, a_in ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int rg = idx >> 4;
            const int c = (idx >> 2) & 3;
            const int ri = idx & 3;
            const int r = (rg << 2) | ri;
            const bool b_in = n0 + r < D;
            const uint8_t* b_src =
                b_in ? w2_k32_packed_ptr(packed, job.expert, n0 + r, kb * 4 + c, D, spr) : packed;
            nc_cp_async16(&Ws[stage][nc_w4_off(r, c)], b_src, b_in ? 16 : 0);
        }
        if (tid < NC_W4_BM) {
            const uint32_t s =
                tid < job.count
                    ? __ldg(reinterpret_cast<const uint32_t*>(h_s + (long long)order[job.start + tid] * spr + kb * 4))
                    : 0u;
            *reinterpret_cast<uint32_t*>(&Ss[stage][tid * 4]) = s;
        } else if (tid < NC_W4_BM + (NC_W4_BN >> 2)) {
            // One 16-byte load holds 4 steps x 4 rows; transpose it into one 4-step word per row.
            const int rg = tid - NC_W4_BM;
            const int r0 = rg << 2;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (n0 + r0 < D) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    w2_k32_scale_ptr(scales, job.expert, n0 + r0, kb * 4, D, spr)));
            }
            const uint32_t p01_lo = __byte_perm(v.x, v.y, 0x5140);
            const uint32_t p23_lo = __byte_perm(v.z, v.w, 0x5140);
            const uint32_t p01_hi = __byte_perm(v.x, v.y, 0x7362);
            const uint32_t p23_hi = __byte_perm(v.z, v.w, 0x7362);
            uint32_t* s_dst = reinterpret_cast<uint32_t*>(&Ss[stage][(NC_W4_BM + r0) * 4]);
            s_dst[0] = __byte_perm(p01_lo, p23_lo, 0x5410);
            s_dst[1] = __byte_perm(p01_lo, p23_lo, 0x7632);
            s_dst[2] = __byte_perm(p01_hi, p23_hi, 0x5410);
            s_dst[3] = __byte_perm(p01_hi, p23_hi, 0x7632);
        }
    };

    float acc[2][4][4] = {};
    issue(0, 0);
    nc_cp_async_commit();

    const int ld_row = lane & 15;
    const int ld_chk = lane >> 4;
    const int gid = lane >> 2;
    const int tq = lane & 3;
    const int sa_row = gid + (tq & 1) * 8;
    const int my_mi = min(max((job.count - wm + 15) / 16, 0), 2);

    for (int kb = 0; kb < nk; ++kb) {
        nc_cp_async_wait<0>();
        __syncthreads();
        const int next = kb + 1;
        if (next < nk) issue(next & 1, next);
        nc_cp_async_commit();

        const int st = kb & 1;
        if (my_mi == 0) continue;
#pragma unroll
        for (int j2 = 0; j2 < 2; ++j2) {
            uint32_t bf[2][4];
            ldmatrix_x4(bf[0], &Ws[st][nc_w4_off(wn + ld_row, 2 * j2 + ld_chk)]);
            ldmatrix_x4(bf[1], &Ws[st][nc_w4_off(wn + 16 + ld_row, 2 * j2 + ld_chk)]);
            uint32_t sb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                sb[ni] = *reinterpret_cast<const uint16_t*>(&Ss[st][(NC_W4_BM + wn + ni * 8 + gid) * 4 + j2 * 2]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (mi >= my_mi) continue;
                const int arow0 = wm + mi * 16;
                uint32_t af[4];
                ldmatrix_x4(af, &As[st][nc_w4_off(arow0 + ld_row, 2 * j2 + ld_chk)]);
                const uint32_t sa = *reinterpret_cast<const uint16_t*>(&Ss[st][(arow0 + sa_row) * 4 + j2 * 2]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    nc_mma_mxfp4(acc[mi][ni], af, bf[ni >> 1][ni & 1], bf[ni >> 1][2 + (ni & 1)], sa, sb[ni]);
            }
        }
    }
    nc_cp_async_wait<0>();
    if (my_mi == 0) return;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        if (mi >= my_mi) continue;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r = wm + mi * 16 + gid + hh * 8;
            if (r >= job.count) continue;
            bf16* yr = y + (long long)order[job.start + r] * D;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = n0 + wn + ni * 8 + tq * 2;
                if (col < D)
                    *reinterpret_cast<uint32_t*>(yr + col) =
                        (uint32_t)f2bf(acc[mi][ni][2 * hh]) | ((uint32_t)f2bf(acc[mi][ni][2 * hh + 1]) << 16);
            }
        }
    }
}

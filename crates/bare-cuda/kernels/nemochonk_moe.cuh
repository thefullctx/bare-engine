// Shortcut-MoE: router and MXFP4 routed experts.
//
// A "pair" is one routed expert of one token, numbered token * topk + rank. An expert
// matrix [rows, K] is stored as E2M1 nibbles [E, rows, K / 2], even column in the low nibble,
// with UE8M0 scales [E, rows, K / 32]: 16 bytes of nibbles share one scale byte.
//
// A single token runs each pair on its own. Several tokens first sort their pairs by expert into
// jobs of up to 8, so that an expert row is read once for all of its tokens. Both give the same
// bits.
#pragma once

#include "nemochonk_common.cuh"

#define NC_MAX_EXPERTS 1024
#define NC_JOB_PAIRS 8
#define NC_SMALL_ALIGN 128

// scores = sigmoid(logits); picks the topk largest scores + biases, best first, the lowest
// id on ties; weights = scores[id] / sum * routed_scale. E <= 1024. grid B, block 256.
extern "C" __global__ void nemochonk_router_topk_sigmoid_bias(const float* __restrict__ logits,
                                                              const float* __restrict__ biases, int* __restrict__ ids,
                                                              float* __restrict__ weights, int B, int E, int topk,
                                                              float routed_scale) {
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
                                            int* opens) {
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
        opens[at] = rank % NC_JOB_PAIRS == 0;
    }
    __syncthreads();
    if (p >= P) return;
    int job = 0, total = 0;
    for (int q = 0; q < P; ++q) {
        job += q < at ? opens[q] : 0;
        total += opens[q];
    }
    if (rank % NC_JOB_PAIRS == 0) jobs[job] = {expert[p], at, min(NC_JOB_PAIRS, same - rank), 0};
    if (p == 0) *n_jobs = total;
}

// Sorts P pairs by expert and cuts each expert's pairs into jobs. Writes at most
// min(P, E + P / 8) jobs. grid 1, block 1024.
extern "C" __global__ void __launch_bounds__(1024)
    nemochonk_moe_align(const int* __restrict__ ids, int P, int E, int* __restrict__ order, NcJob* __restrict__ jobs,
                        int* __restrict__ n_jobs) {
    __shared__ int count[NC_MAX_EXPERTS], cursor[NC_MAX_EXPERTS];
    if (P <= NC_SMALL_ALIGN) {
        align_small(ids, P, order, jobs, n_jobs, count, cursor);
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
            for (int i = 0; i < c; i += NC_JOB_PAIRS) jobs[n++] = {e, start + i, min(NC_JOB_PAIRS, c - i), 0};
            start += c;
        }
        *n_jobs = n;
    }
    __syncthreads();
    // The order within an expert varies between runs. It does not affect any result.
    for (int p = threadIdx.x; p < P; p += blockDim.x) order[atomicAdd(&cursor[ids[p]], 1)] = p;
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

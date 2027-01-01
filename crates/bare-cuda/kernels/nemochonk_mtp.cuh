// Kernels only the MTP drafter needs. Its layer has one residual stream instead of the wide
// residual; the linears, sparse attention and MoE are the target's.
#pragma once

#include "nemochonk_common.cuh"

// out[r] = [rmsnorm(embeddings[tokens[r]]) * norm_e | rmsnorm(h_prev[r]) * norm_h], [B, 2 dim].
// A zero h_prev row stays zero. grid B, block 256.
extern "C" __global__ void nemochonk_mtp_concat_norm_bf16(const int* __restrict__ tokens,
                                                          const bf16* __restrict__ embeddings,
                                                          const bf16* __restrict__ h_prev,
                                                          const float* __restrict__ norm_e,
                                                          const float* __restrict__ norm_h, bf16* __restrict__ out,
                                                          int B, int dim, float eps) {
    __shared__ float red[64];
    const int r = blockIdx.x;
    if (r >= B) return;
    const bf16* src[2] = {embeddings + (long long)tokens[r] * dim, h_prev + (long long)r * dim};
    const float* norm[2] = {norm_e, norm_h};
    bf16* row = out + (long long)r * 2 * dim;
    float ss[2] = {0.0f, 0.0f}, f[8], g[8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
        for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
            load8(src[p] + c, f);
#pragma unroll
            for (int i = 0; i < 8; ++i) ss[p] = fmaf(f[i], f[i], ss[p]);
        }
    block_sum<2>(ss, red);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float inv = rsqrtf(ss[p] / (float)dim + eps);
        for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
            load8(src[p] + c, f);
            load8(norm[p] + c, g);
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = f[i] * inv * g[i];
            store8(row + p * dim + c, f);
        }
    }
}

// sum = residual + u, with u = update, or bf16(update + extra) unless `extra` is null. Then
// out = bf16(rmsnorm(sum) * w), which reads the unrounded sum, and residual = bf16(sum).
// All [B, dim]. Shared memory: 4 dim bytes. grid B, block 256.
extern "C" __global__ void nemochonk_mtp_single_add_rmsnorm_bf16(bf16* __restrict__ residual,
                                                                 const bf16* __restrict__ update,
                                                                 const bf16* __restrict__ extra,
                                                                 const float* __restrict__ w, bf16* __restrict__ out,
                                                                 int B, int dim, float eps) {
    extern __shared__ __align__(16) float sum[];
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= B) return;
    const long long row = (long long)r * dim;
    float ss[1] = {0.0f}, f[8], g[8];
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(update + row + c, g);
        if (extra) {
            load8(extra + row + c, f);
#pragma unroll
            for (int i = 0; i < 8; ++i) g[i] = rbf(g[i] + f[i]);
        }
        load8(residual + row + c, f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] += g[i];
            sum[c + i] = f[i];
            ss[0] = fmaf(f[i], f[i], ss[0]);
        }
        store8(residual + row + c, f);
    }
    block_sum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / (float)dim + eps);
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(w + c, g);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = sum[c + i] * inv * g[i];
        store8(out + row + c, f);
    }
}

// y[i] = W[ids[i]] . h in FP32 for one hidden state h [K]. Lanes sum in the order of
// the nemochonk_dense_gemv kernels, so a logit equals the full head's bit for bit.
// grid ceil(S / 32), block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_lm_head_shortlist_f32(const bf16* __restrict__ h, const bf16* __restrict__ W,
                                    const uint32_t* __restrict__ ids, float* __restrict__ y, int S, int K) {
    const int lane = threadIdx.x & 31, s0 = blockIdx.x * 32 + (threadIdx.x >> 5) * 4;
    if (s0 >= S) return;
    const bf16* rows[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) rows[i] = s0 + i < S ? W + (long long)ids[s0 + i] * K : nullptr;
    float acc[4] = {};
    for (int k = lane * 8; k < K; k += 256) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[i] = rows[i] ? __ldg(reinterpret_cast<const uint4*>(rows[i] + k)) : make_uint4(0, 0, 0, 0);
        float hf[8];
        load8(h + k, hf);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wf[8];
            unpack8(w[i], wf);
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[i] = fmaf(wf[c], hf[c], acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0 && s0 + i < S) y[s0 + i] = v;
    }
}

// Symmetric Q4 of W [V, K] in groups of 32 columns: q = clamp(rint(w / scale), -7, 7) + 8 with
// scale = bf16(max|w| / 7), and 0 for a group of zeros. packed [V, K / 2] holds element 2j in
// the low nibble of byte j and 2j + 1 in the high one; scales is [V, K / 32]. A warp does one
// group. grid ceil(V * (K / 32) / 8), block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_quantize_lm_head_q4(const bf16* __restrict__ W, uint8_t* __restrict__ packed, bf16* __restrict__ scales,
                                  int V, int K) {
    const int l = threadIdx.x & 31, G = K / 32;
    const long long idx = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= (long long)V * G) return;
    const long long v = idx / G;
    const int g = (int)(idx % G);
    const float w = bf(W[v * K + g * 32 + l]);
    const bf16 sc_bf = f2bf(warp_max(fabsf(w)) / 7.0f);
    const float sc = bf(sc_bf);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const int q = max(-7, min(7, (int)rintf(w * inv))) + 8;
    const int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((l & 1) == 0) packed[v * (K / 2) + g * 16 + (l >> 1)] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
    if (l == 0) scales[idx] = sc_bf;
}

// y[v] = W[v] . h in FP32 for one hidden state h [K], with W from nemochonk_quantize_lm_head_q4.
// A warp takes 4 rows, a lane every 32nd group. Shared memory: 4 K bytes. grid ceil(V / 32),
// block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_lm_head_q4_f32(const bf16* __restrict__ h, const uint8_t* __restrict__ packed,
                             const bf16* __restrict__ scales, float* __restrict__ y, int V, int K) {
    extern __shared__ __align__(16) float hs[];
    for (int k = threadIdx.x * 8; k < K; k += blockDim.x * 8) {
        float f[8];
        load8(h + k, f);
#pragma unroll
        for (int i = 0; i < 8; ++i) hs[k + i] = f[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, v0 = blockIdx.x * 32 + (threadIdx.x >> 5) * 4, G = K / 32;
    if (v0 >= V) return;
    float acc[4] = {};
    for (int g = lane; g < G; g += 32) {
        uint4 p[4];
        float sc[4], dot[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long v = v0 + i;
            const bool live = v < V;
            p[i] = live ? __ldg(reinterpret_cast<const uint4*>(packed + v * (K / 2) + g * 16)) : make_uint4(0, 0, 0, 0);
            sc[i] = live ? bf(__ldg(scales + v * G + g)) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float x = hs[g * 32 + j * 8 + t];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t word = j == 0 ? p[i].x : j == 1 ? p[i].y : j == 2 ? p[i].z : p[i].w;
                    dot[i] = fmaf((float)((int)((word >> (4 * t)) & 0xFu) - 8), x, dot[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(dot[i], sc[i], acc[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0 && v0 + i < V) y[v0 + i] = v;
    }
}

// ------------------------------------------------------------------- top 16 of a logits row
#define NC_TOPK16 16
// Logits per stage 1 block, and the most blocks whose winners one stage 2 block merges.
#define NC_TOPK16_CHUNK 4096
#define NC_TOPK16_MAX_BLOCKS 256

struct NcTopk16Entry {
    uint32_t id;
    float val;
};

// The larger key wins: the higher logit, then the lower token id. NaN ranks as -inf and zeros of
// either sign are equal. No logit has key 0, which stands for "no entry".
__device__ __forceinline__ unsigned long long topk16_key(float v, uint32_t id) {
    return ((unsigned long long)order_key(isnan(v) ? -INFINITY : v) << 32) | (uint32_t)~id;
}

// The inverse of topk16_key; {0, -inf} for "no entry".
__device__ __forceinline__ NcTopk16Entry topk16_entry(unsigned long long key) {
    if (!key) return {0u, -INFINITY};
    const uint32_t hi = (uint32_t)(key >> 32);
    return {~(uint32_t)key, __uint_as_float((hi & 0x80000000u) ? hi ^ 0x80000000u : ~hi)};
}

// The `ranks` largest of the block's distinct keys, 16 per thread, in descending order and
// padded with 0. Thread 0 passes each to `emit(rank, key)`. A round finds the largest key below
// the last one, so nothing has to be sorted or moved. `red` is shared memory.
template <typename Emit>
__device__ __forceinline__ void block_topk(const unsigned long long (&keys)[16], unsigned long long* red, int ranks,
                                           Emit emit) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long last = ~0ull;
    for (int rank = 0; rank < ranks; ++rank) {
        unsigned long long best = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) best = keys[i] < last && keys[i] > best ? keys[i] : best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            best = other > best ? other : best;
        }
        if (lane == 0) red[warp] = best;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 8; ++w) best = red[w] > best ? red[w] : best;
        __syncthreads();
        if (threadIdx.x == 0) emit(rank, best);
        last = best;
    }
}

// Stage 1 of the top 16 of logits [n]: every block writes the keys of its best 16 to
// scratch [blocks, 16]. Token i is ids[i], or i if `ids` is null; ids must be distinct.
// grid ceil(n / 4096), at most 256; block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_topk16_mapped_stage1(const float* __restrict__ logits, int n, const uint32_t* __restrict__ ids,
                                   unsigned long long* __restrict__ scratch) {
    __shared__ unsigned long long red[8];
    const int base = blockIdx.x * NC_TOPK16_CHUNK + threadIdx.x;
    unsigned long long keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = base + j * 256;
        keys[j] = i < n ? topk16_key(logits[i], ids ? ids[i] : (uint32_t)i) : 0ull;
    }
    unsigned long long* out = scratch + blockIdx.x * NC_TOPK16;
    block_topk(keys, red, NC_TOPK16, [=](int rank, unsigned long long key) { out[rank] = key; });
}

// Stage 2 merges the `blocks` rows of `scratch` into out [16], best first. Entries past the
// number of logits are {0, -inf}. grid 1, block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_topk16_mapped_stage2(const unsigned long long* __restrict__ scratch, int blocks,
                                   NcTopk16Entry* __restrict__ out) {
    static_assert(NC_TOPK16_MAX_BLOCKS * NC_TOPK16 == 256 * 16, "one block holds every winner of stage 1");
    __shared__ unsigned long long red[8];
    const int n = blocks * NC_TOPK16;
    unsigned long long keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = threadIdx.x + j * 256;
        keys[j] = i < n ? scratch[i] : 0ull;
    }
    block_topk(keys, red, NC_TOPK16, [=](int rank, unsigned long long key) {
        out[rank] = topk16_entry(key);
    });
}

// ------------------------------------------------------------------- sampled drafts
// What a sampled chain draws with. The host writes it before every chain, so a captured graph
// serves all sampling parameters. Mirrored by `DraftSampler` in nemochonk_kernels.rs.
struct NcDraftSampler {
    unsigned long long seed;
    float temperature, top_p, min_p;
    int top_k;
};

struct NcTokenProb {
    uint32_t id;
    float prob;
};

// Output `index` (from 0) of the SplitMix64 generator whose state is `seed`, as the 24-bit
// uniform in [0, 1) that `Rng::next_f32` makes of it.
__device__ __forceinline__ float splitmix_uniform(unsigned long long seed, int index) {
    unsigned long long z = seed + (unsigned long long)(index + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (float)(uint32_t)(z >> 40) * 0x1p-24f;
}

// Sorts n <= 16 entries in place, stably; `before(a, b)` is a strict order.
template <typename T, typename Before>
__device__ __forceinline__ void insertion_sort(T* v, int n, Before before) {
    for (int i = 1; i < n; ++i) {
        const T x = v[i];
        int j = i;
        for (; j > 0 && before(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}

// `sample_topk_proposal` of nemochonk_mtp.rs without penalties: applies top_k, temperature, min_p
// and top_p to the candidates [16], best first, and draws a token with uniform `step` of the seed.
// The steps, their order and their precision are the host's; the FP32 products and sums must not
// fuse, hence the intrinsics. Writes the distribution to q [16], most likely first and padded with
// {0, 0}, and {token, probability} to `draft`. Without a finite logit all mass is on the first
// candidate. Parameters are finite and min_p is at most 1. grid 1, block 1.
extern "C" __global__ void nemochonk_mtp_sample_topk16(const NcTopk16Entry* __restrict__ best,
                                                       const NcDraftSampler* __restrict__ sampler, int step,
                                                       NcTokenProb* __restrict__ q, NcTokenProb* __restrict__ draft) {
    const NcDraftSampler s = *sampler;
    NcTokenProb p[NC_TOPK16];
    int n = 0;
    // Best first, so the first top_k are the ones to keep: ties already favor the lowest token.
    const int most = s.temperature <= 0.0f ? 1 : s.top_k > 0 && s.top_k < NC_TOPK16 ? s.top_k : NC_TOPK16;
    for (int i = 0; i < NC_TOPK16 && n < most; ++i)
        if (isfinite(best[i].val)) p[n++] = {best[i].id, best[i].val};
    if (n <= 1) {
        p[0] = {n ? p[0].id : best[0].id, 1.0f};
        n = 1;
    } else {
        const float inv_t = 1.0f / fmaxf(s.temperature, 1e-6f), max_v = p[0].prob;
        insertion_sort(p, n, [](const NcTokenProb& a, const NcTokenProb& b) { return a.id < b.id; });
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            p[i].prob = (float)exp((double)__fmul_rn(p[i].prob - max_v, inv_t));
            sum += (double)p[i].prob;
        }
        const float inv_sum = (float)(1.0 / sum);
        float max_p = 0.0f;
        for (int i = 0; i < n; ++i) {
            p[i].prob = __fmul_rn(p[i].prob, inv_sum);
            max_p = fmaxf(max_p, p[i].prob);
        }
        if (s.min_p > 0.0f) {
            const float least = __fmul_rn(s.min_p, max_p);
            float kept = 0.0f;
            for (int i = 0; i < n; ++i) {
                if (p[i].prob < least) p[i].prob = 0.0f;
                kept = __fadd_rn(kept, p[i].prob);
            }
            if (kept > 0.0f) {
                const float inv = 1.0f / kept;
                for (int i = 0; i < n; ++i) p[i].prob = __fmul_rn(p[i].prob, inv);
            }
        }
        // Stable, so that equal probabilities stay in token order.
        insertion_sort(p, n, [](const NcTokenProb& a, const NcTokenProb& b) { return a.prob > b.prob; });
        if (s.top_p < 1.0f) {
            // The best token has at least 1 / 16, so one always passes.
            float covered = 0.0f;
            int keep = 0;
            while (keep < n && p[keep].prob > 1e-7f) {
                covered = __fadd_rn(covered, p[keep++].prob);
                if (covered >= s.top_p) break;
            }
            n = keep;
            const float inv = 1.0f / covered;
            for (int i = 0; i < n; ++i) p[i].prob = __fmul_rn(p[i].prob, inv);
        }
        while (n > 1 && !(p[n - 1].prob > 0.0f)) --n;
        sum = 0.0;
        for (int i = 0; i < n; ++i) sum += (double)p[i].prob;
        for (int i = 0; i < n; ++i) p[i].prob = (float)((double)p[i].prob / sum);
    }
    double left = (double)splitmix_uniform(s.seed, step);
    int chosen = 0;
    for (int i = 0; i < n; ++i) {
        chosen = i;
        left -= (double)p[i].prob;
        if (left < 0.0) break;
    }
    *draft = p[chosen];
    for (int i = 0; i < NC_TOPK16; ++i) q[i] = i < n ? p[i] : NcTokenProb{0u, 0.0f};
}

// ------------------------------------------------------------------- survivors of a verify row
// Most entries a row can report, most ranks of its top-k, and most blocks per row.
#define NC_SURVIVORS 256
#define NC_SURVIVOR_TOPK 64
#define NC_SURVIVOR_BLOCKS 64

// The logits of a row that sampling can choose from. `count` may exceed NC_SURVIVORS: then the row
// overflowed, and only that is known. `max` is the largest finite logit (of the top k, if that was
// asked for), or -inf. The host does not need it.
struct NcSurvivors {
    uint32_t count;
    float max;
    NcTopk16Entry entries[NC_SURVIVORS];
};

// Stage 1 of the top k <= 64 of every row of logits [rows, n]: a block writes the keys of the best
// k of its 4096 logits to scratch [rows, blocks, k]. grid (blocks = ceil(n / 4096), rows), at most
// 64 blocks; block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_survivors_topk_stage1(const float* __restrict__ logits, int n, int k,
                                    unsigned long long* __restrict__ scratch) {
    __shared__ unsigned long long red[8];
    const float* row = logits + (long long)blockIdx.y * n;
    const int base = blockIdx.x * NC_TOPK16_CHUNK + threadIdx.x;
    unsigned long long keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = base + j * 256;
        keys[j] = i < n ? topk16_key(row[i], (uint32_t)i) : 0ull;
    }
    unsigned long long* out = scratch + ((long long)blockIdx.y * gridDim.x + blockIdx.x) * k;
    block_topk(keys, red, k, [=](int rank, unsigned long long key) { out[rank] = key; });
}

// Stage 2 merges them: the survivors of a row are exactly its top k, of which the lowest tokens win
// ties. `blocks` is the grid width of stage 1. grid rows, block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_survivors_topk_stage2(const unsigned long long* __restrict__ scratch, int blocks, int n, int k,
                                    NcSurvivors* __restrict__ out) {
    static_assert(NC_SURVIVOR_BLOCKS * NC_SURVIVOR_TOPK == 256 * 16, "one block holds every winner of stage 1");
    __shared__ unsigned long long red[8];
    const int winners = blocks * k;
    const unsigned long long* row = scratch + (long long)blockIdx.x * winners;
    unsigned long long keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = threadIdx.x + j * 256;
        keys[j] = i < winners ? row[i] : 0ull;
    }
    NcSurvivors* to = out + blockIdx.x;
    float max_v = -INFINITY;
    block_topk(keys, red, k, [&](int rank, unsigned long long key) {
        const NcTopk16Entry e = topk16_entry(key);
        to->entries[rank] = e;
        if (isfinite(e.val)) max_v = fmaxf(max_v, e.val);
    });
    if (threadIdx.x == 0) {
        to->count = (uint32_t)min(k, n);
        to->max = max_v;
    }
}

// Stage 1 of the survivors near the maximum: the largest finite logit of every 4096 of a row goes
// to scratch [rows, blocks], and the row's count to zero. grid (ceil(n / 4096), rows), at most 64
// blocks; block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_survivors_near_stage1(const float* __restrict__ logits, int n, float* __restrict__ scratch,
                                    NcSurvivors* __restrict__ out) {
    __shared__ float red[8];
    const float* row = logits + (long long)blockIdx.y * n;
    const int base = blockIdx.x * NC_TOPK16_CHUNK + threadIdx.x;
    float best = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = base + j * 256;
        const float v = i < n ? row[i] : -INFINITY;
        if (isfinite(v)) best = fmaxf(best, v);
    }
    best = warp_max(best);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x != 0) return;
#pragma unroll
    for (int w = 0; w < 8; ++w) best = fmaxf(best, red[w]);
    scratch[(long long)blockIdx.y * gridDim.x + blockIdx.x] = best;
    if (blockIdx.x == 0) out[blockIdx.y].count = 0;
}

// Stage 2 reports every logit v of a row with max - v <= span, +inf included, in no order. The
// host sorts them and applies the exact threshold, so `span` must not be too small. Same grid.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_survivors_near_stage2(const float* __restrict__ logits, int n, float span,
                                    const float* __restrict__ scratch, NcSurvivors* __restrict__ out) {
    const float* row = logits + (long long)blockIdx.y * n;
    const float* maxima = scratch + (long long)blockIdx.y * gridDim.x;
    NcSurvivors* to = out + blockIdx.y;
    // A lane takes two of the at most 64 maxima.
    const int lane = threadIdx.x & 31;
    float max_v = lane < gridDim.x ? maxima[lane] : -INFINITY;
    if (lane + 32 < gridDim.x) max_v = fmaxf(max_v, maxima[lane + 32]);
    max_v = warp_max(max_v);
    if (blockIdx.x == 0 && threadIdx.x == 0) to->max = max_v;
    const int base = blockIdx.x * NC_TOPK16_CHUNK + threadIdx.x;
    for (int j = 0; j < 16; ++j) {
        const int i = base + j * 256;
        // False for NaN and -inf, also if the maximum is -inf.
        if (i >= n || !(row[i] > -INFINITY && max_v - row[i] <= span)) continue;
        const uint32_t at = atomicAdd(&to->count, 1u);
        if (at < NC_SURVIVORS) to->entries[at] = {(uint32_t)i, row[i]};
    }
}

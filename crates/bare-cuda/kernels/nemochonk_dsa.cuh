// Sparse multi-query attention (one KV head, no RoPE) and its FP8 lightning indexer.
//
// Row r of a launch is the token at position *d_pos + r, so a captured graph replays at any
// position. Cache rows, by absolute position:
//   KV fp8   [K e4m3 (hd) | V e4m3 (hd) | K scales f32 (G) | V scales f32 (G)], G = ceil(hd / 128)
//   KV bf16  [K (hd) | V (hd)]
//   indexer  [K e4m3 (dim) | scale f32]
#pragma once

#include "nemochonk_common.cuh"

__device__ __forceinline__ int kv_groups(int hd) { return (hd + 127) / 128; }
__device__ __forceinline__ long long kv_fp8_row_bytes(int hd) { return 2 * hd + 8 * kv_groups(hd); }

// Quantizes n <= 128 values (a multiple of 4) on one warp and returns the scale.
__device__ __forceinline__ float fp8_write_group(const bf16* src, uint8_t* dst, int n) {
    const int c = (threadIdx.x & 31) * 4;
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f}, inverse;
    if (c < n) load4(src + c, f);
    const float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    const float scale = fp8_scale(warp_max(amax), inverse);
    if (c < n) {
        uint32_t bits = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) bits |= (uint32_t)fp8_quant(f[i], inverse) << (8 * i);
        *reinterpret_cast<uint32_t*>(dst + c) = bits;
    }
    return scale;
}

// One warp per scale group. grid B, block 64 G.
extern "C" __global__ void nemochonk_dsa_kv_write_fp8(const bf16* __restrict__ k, const bf16* __restrict__ v,
                                                      long long ld, uint8_t* __restrict__ cache,
                                                      const int* __restrict__ d_pos, int B, int hd) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, G = kv_groups(hd);
    if (r >= B) return;
    const bool value = g >= G;
    const int c = (value ? g - G : g) * 128;
    uint8_t* row = cache + (*d_pos + r) * kv_fp8_row_bytes(hd);
    const float scale = fp8_write_group((value ? v : k) + r * ld + c, row + (value ? hd : 0) + c, min(128, hd));
    if ((threadIdx.x & 31) == 0) reinterpret_cast<float*>(row + 2 * hd)[g] = scale;
}

// grid B, block 128.
extern "C" __global__ void nemochonk_dsa_kv_write_bf16(const bf16* __restrict__ k, const bf16* __restrict__ v,
                                                       long long ld, bf16* __restrict__ cache,
                                                       const int* __restrict__ d_pos, int B, int hd) {
    const int r = blockIdx.x;
    if (r >= B) return;
    uint4* row = reinterpret_cast<uint4*>(cache + (long long)(*d_pos + r) * 2 * hd);
    for (int i = threadIdx.x; i < hd / 8; i += blockDim.x) {
        row[i] = reinterpret_cast<const uint4*>(k + r * ld)[i];
        row[hd / 8 + i] = reinterpret_cast<const uint4*>(v + r * ld)[i];
    }
}

// grid B, block 32.
extern "C" __global__ void nemochonk_indexer_k_write_fp8(const bf16* __restrict__ k, long long ld,
                                                         uint8_t* __restrict__ cache, const int* __restrict__ d_pos,
                                                         int B, int dim) {
    const int r = blockIdx.x;
    if (r >= B) return;
    uint8_t* row = cache + (long long)(*d_pos + r) * (dim + 4);
    const float scale = fp8_write_group(k + r * ld, row, dim);
    if (threadIdx.x == 0) *reinterpret_cast<float*>(row + dim) = scale;
}

#define NC_IDX_HEADS 4
#define NC_IDX_BLOCK_KEYS 512

// scores[r, j] = scale_j * sum_h w_h max(0, q_h . k_j) for j <= position, with q_h quantized
// like a key and w_h = weights[h] * scale_h * gain. Rows that attend every key are skipped.
// `q`, `weights` and `scores` start at this launch's first row, which is token `row0` of the
// chunk. grid (ceil(max position / 512), B), block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_indexer_score(const bf16* __restrict__ q, long long ldq, const bf16* __restrict__ weights, long long ldw,
                            const uint8_t* __restrict__ keys, const int* __restrict__ d_pos, int row0, int topk,
                            int heads, int dim, float gain, float* __restrict__ scores, long long lds) {
    const int r = blockIdx.y, lane = threadIdx.x & 31, c = lane * 4;
    const int n = *d_pos + row0 + r + 1;
    const int first = blockIdx.x * NC_IDX_BLOCK_KEYS + (threadIdx.x >> 5) * (NC_IDX_BLOCK_KEYS / 8);
    if (n <= topk || first >= n) return;
    float qf[NC_IDX_HEADS][4] = {}, wh[NC_IDX_HEADS] = {};
#pragma unroll
    for (int h = 0; h < NC_IDX_HEADS; ++h) {
        if (h >= heads) continue;
        if (c < dim) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(q + r * ldq + h * dim + c));
            qf[h][0] = __uint_as_float(u.x << 16);
            qf[h][1] = __uint_as_float(u.x & 0xFFFF0000u);
            qf[h][2] = __uint_as_float(u.y << 16);
            qf[h][3] = __uint_as_float(u.y & 0xFFFF0000u);
        }
        const float amax =
            fmaxf(fmaxf(fabsf(qf[h][0]), fabsf(qf[h][1])), fmaxf(fabsf(qf[h][2]), fabsf(qf[h][3])));
        float inverse;
        const float scale = fp8_scale(warp_max(amax), inverse);
        uint32_t bits = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) bits |= (uint32_t)fp8_quant(qf[h][i], inverse) << (8 * i);
        e4m3x4_to_f32(bits, qf[h]);
        wh[h] = bf(__ldg(weights + r * ldw + h)) * scale * gain;
    }
    const int stride = dim + 4, end = min(first + NC_IDX_BLOCK_KEYS / 8, n);
#pragma unroll 4
    for (int j0 = first; j0 < end; j0 += 4) {
        uint32_t kb[4];
        float ks[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* row = keys + (long long)(j0 + i) * stride;
            const bool live = j0 + i < end;
            kb[i] = live && c < dim ? __ldg(reinterpret_cast<const uint32_t*>(row + c)) : 0u;
            ks[i] = live && lane == 0 ? __ldg(reinterpret_cast<const float*>(row + dim)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float kf[4], sum = 0.0f;
            e4m3x4_to_f32(kb[i], kf);
#pragma unroll
            for (int h = 0; h < NC_IDX_HEADS; ++h) {
                if (h >= heads) continue;
                float d = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) d = fmaf(qf[h][e], kf[e], d);
                sum += wh[h] * fmaxf(warp_sum(d), 0.0f);
            }
            if (lane == 0 && j0 + i < end) scores[r * lds + j0 + i] = sum * ks[i];
        }
    }
}

// Tensor-core version of the scores above for 4 heads of 128 channels. A block scores up to 64
// rows against 1024 keys. Each warp keeps 16 quantized rows of every head in registers as MMA
// operands, so the block reads a key from memory once, into shared memory, for all rows and
// heads. Quantization, the order of the heads and the scaling equal the scalar kernel's; only
// the order in which a dot product adds its FP32 terms differs.
#define NC_IDX_TC_HEADS 4
#define NC_IDX_TC_DIM 128
#define NC_IDX_TC_ROWS 64
#define NC_IDX_TC_BLOCK_KEYS 1024
#define NC_IDX_TC_TILE 256     // keys in shared memory
#define NC_IDX_TC_ROW_WORDS 33 // of a cached key and its scale
#define NC_IDX_TC_STRIDE 36    // words per key in shared memory; 4 mod 32 avoids bank conflicts

// c [16, 8] += a [16, 32] . b [32, 8], all E4M3.
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Arguments as in the scalar kernel, for `rows` rows. `keys` is 16-byte aligned.
// grid (ceil(max position / 1024), ceil(rows / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_indexer_score_tc(const bf16* __restrict__ q, long long ldq, const bf16* __restrict__ weights,
                               long long ldw, const uint8_t* __restrict__ keys, const int* __restrict__ d_pos,
                               int row0, int topk, float gain, float* __restrict__ scores, long long lds, int rows) {
    __shared__ uint32_t Ks[NC_IDX_TC_TILE * NC_IDX_TC_STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int top = blockIdx.y * NC_IDX_TC_ROWS, seen = *d_pos + row0 + 1;
    const int limit = seen + min(top + NC_IDX_TC_ROWS, rows) - 1; // most keys a row of this block sees
    const int first = blockIdx.x * NC_IDX_TC_BLOCK_KEYS;
    if (top >= rows || limit <= topk || first >= limit) return;

    // MMA fragments: this lane holds rows r[0] and r[1] = r[0] + 8, and of every 16 channels
    // the 4 from `c0` on. Warps 0-3 score the first half of a key tile, 4-7 the second.
    const int c0 = (lane & 3) * 4;
    const int r[2] = {top + (warp & 3) * 16 + (lane >> 2), top + (warp & 3) * 16 + (lane >> 2) + 8};
    uint32_t a[NC_IDX_TC_HEADS][4][4];
    float wh[NC_IDX_TC_HEADS][2];
#pragma unroll
    for (int h = 0; h < NC_IDX_TC_HEADS; ++h) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const bool live = r[i] < rows;
            const bf16* src = q + r[i] * ldq + h * NC_IDX_TC_DIM + c0;
            float f[8][4] = {}, amax = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                if (live) load4(src + s * 16, f[s]);
#pragma unroll
                for (int e = 0; e < 4; ++e) amax = fmaxf(amax, fabsf(f[s][e]));
            }
            // The 4 lanes of a row hold all of its channels.
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            float inverse;
            const float scale = fp8_scale(amax, inverse);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t bits = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) bits |= (uint32_t)fp8_quant(f[s][e], inverse) << (8 * e);
                a[h][s >> 1][(s & 1) * 2 + i] = bits;
            }
            wh[h][i] = live ? bf(__ldg(weights + r[i] * ldw + h)) * scale * gain : 0.0f;
        }
    }
    int visible[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) visible[i] = r[i] < rows && seen + r[i] > topk ? seen + r[i] : 0;

    const int end = min(first + NC_IDX_TC_BLOCK_KEYS, limit);
    for (int tile = first; tile < end; tile += NC_IDX_TC_TILE) {
        // Four cached keys are 33 aligned 16-byte words. Reads stop at the last visible key.
        const uint4* src = reinterpret_cast<const uint4*>(keys + (long long)tile * (NC_IDX_TC_ROW_WORDS * 4));
        const int words = (min(end - tile, NC_IDX_TC_TILE) * NC_IDX_TC_ROW_WORDS + 3) / 4;
        for (int i0 = tid; i0 < words; i0 += 3 * 256) {
            uint4 v[3];
#pragma unroll
            for (int s = 0; s < 3; ++s)
                if (i0 + s * 256 < words) v[s] = __ldg(src + i0 + s * 256);
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (i0 + s * 256 >= words) continue;
                const uint32_t w[4] = {v[s].x, v[s].y, v[s].z, v[s].w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t at = (i0 + s * 256) * 4 + e, key = at / NC_IDX_TC_ROW_WORDS;
                    if (key < NC_IDX_TC_TILE) Ks[key * NC_IDX_TC_STRIDE + at % NC_IDX_TC_ROW_WORDS] = w[e];
                }
            }
        }
        __syncthreads();
        const int half = (warp >> 2) * (NC_IDX_TC_TILE / 2);
        for (int n0 = half; n0 < half + NC_IDX_TC_TILE / 2 && tile + n0 < end; n0 += 8) {
            const uint32_t* key = Ks + (n0 + (lane >> 2)) * NC_IDX_TC_STRIDE + (lane & 3);
            uint32_t b[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) b[s] = key[s * 4];
            float sum[4] = {};
#pragma unroll
            for (int h = 0; h < NC_IDX_TC_HEADS; ++h) {
                float d[4] = {};
#pragma unroll
                for (int s = 0; s < 4; ++s) mma_e4m3(d, a[h][s], b[2 * s], b[2 * s + 1]);
#pragma unroll
                for (int e = 0; e < 4; ++e) sum[e] = fmaf(wh[h][e >> 1], fmaxf(d[e], 0.0f), sum[e]);
            }
            const int n = n0 + (lane & 3) * 2, j = tile + n;
            const float ks0 = __uint_as_float(Ks[n * NC_IDX_TC_STRIDE + NC_IDX_TC_DIM / 4]);
            const float ks1 = __uint_as_float(Ks[(n + 1) * NC_IDX_TC_STRIDE + NC_IDX_TC_DIM / 4]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* out = scores + r[i] * lds + j;
                const float2 pair = make_float2(sum[2 * i] * ks0, sum[2 * i + 1] * ks1);
                if (j + 1 < visible[i]) *reinterpret_cast<float2*>(out) = pair;
                else if (j < visible[i]) *out = pair.x;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ int warp_sum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Sum over this lane and the ones below it.
__device__ __forceinline__ int warp_scan(int v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int below = __shfl_up_sync(0xFFFFFFFFu, v, o);
        if (lane >= o) v += below;
    }
    return v;
}

#define NC_TOPK_BINS 256
#define NC_TOPK_BANKS 8 // copies of the histogram, by lane

// The `topk` best-scored positions of each row, ascending; the lowest position wins ties.
// Rows with no more than `topk` positions get all of them. A radix search finds the
// topk-th largest key, then one ordered pass collects the winners. `lds` is a multiple of 4.
// grid B, block 1024.
extern "C" __global__ void __launch_bounds__(1024)
    nemochonk_indexer_topk(const float* __restrict__ scores, long long lds, const int* __restrict__ d_pos, int row0,
                           int topk, int* __restrict__ selected) {
    __shared__ int hist[NC_TOPK_BINS * NC_TOPK_BANKS];
    __shared__ uint32_t warp_lo[32], warp_hi[32];
    __shared__ int warp_gt[32], warp_eq[32], bins_above[NC_TOPK_BINS / 32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = *d_pos + row0 + r + 1;
    int* out = selected + (long long)r * topk;
    if (n <= topk) {
        for (int i = tid; i < n; i += 1024) out[i] = i;
        return;
    }
    const float* row = scores + r * lds;
    // Visits this thread's share of the keys, 4 per load.
    auto each_key = [&](auto visit) {
        for (int i = tid * 4; i < n; i += 4096) {
            const float4 v = *reinterpret_cast<const float4*>(row + i);
            visit(order_key(v.x));
            if (i + 1 < n) visit(order_key(v.y));
            if (i + 2 < n) visit(order_key(v.z));
            if (i + 3 < n) visit(order_key(v.w));
        }
    };

    // Scores of one query are close together: skip the leading bits they all share.
    uint32_t lo = 0xFFFFFFFFu, hi = 0u;
    each_key([&](uint32_t key) {
        lo = min(lo, key);
        hi = max(hi, key);
    });
    auto warp_range = [&]() {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, o));
            hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, o));
        }
    };
    warp_range();
    if (lane == 0) {
        warp_lo[warp] = lo;
        warp_hi[warp] = hi;
    }
    for (int i = tid; i < NC_TOPK_BINS * NC_TOPK_BANKS; i += 1024) hist[i] = 0;
    __syncthreads();
    lo = warp_lo[lane];
    hi = warp_hi[lane];
    warp_range();
    // `threshold` agrees with the topk-th largest key above its low `bits` bits, and `need`
    // is that key's rank among the keys that share this prefix.
    int bits = lo == hi ? 0 : 32 - __clz(lo ^ hi), need = topk;
    uint32_t threshold = bits == 32 ? 0u : (hi >> bits) << bits;
    while (bits > 0) {
        const int width = min(bits, 8), shift = bits - width;
        const uint32_t digit = (1u << width) - 1u, prefix = bits == 32 ? 0u : 0xFFFFFFFFu << bits;
        // Close scores fall into few bins. A thread adds a run of equal bins at once, and the
        // lanes of a warp spread over the banks, so few of its atomics meet.
        int bin = 0, run = 0;
        auto flush = [&]() {
            if (run > 0) atomicAdd(&hist[bin * NC_TOPK_BANKS + lane % NC_TOPK_BANKS], run);
        };
        each_key([&](uint32_t key) {
            if ((key ^ threshold) & prefix) return;
            const int b = (key >> shift) & digit;
            if (b != bin) {
                flush();
                bin = b;
                run = 0;
            }
            ++run;
        });
        flush();
        __syncthreads();
        // The first 8 warps rank the bins from the top one down, and clear them.
        const bool ranks = tid < NC_TOPK_BINS;
        bin = NC_TOPK_BINS - 1 - tid;
        int count = 0, above = 0;
        if (ranks) {
#pragma unroll
            for (int b = 0; b < NC_TOPK_BANKS; ++b) {
                count += hist[bin * NC_TOPK_BANKS + b];
                hist[bin * NC_TOPK_BANKS + b] = 0;
            }
            above = warp_scan(count);
            if (lane == 31) bins_above[warp] = above;
            above -= count;
        }
        __syncthreads();
        if (ranks) {
            for (int w = 0; w < warp; ++w) above += bins_above[w];
            if (above < need && need <= above + count) {
                s_prefix = threshold | ((uint32_t)bin << shift);
                s_need = need - above;
            }
        }
        __syncthreads();
        threshold = s_prefix;
        need = s_need;
        bits = shift;
    }

    // Take every key above the threshold and the first `need` keys equal to it. Warps own
    // consecutive ranges of whole 128-key strides, of which a lane reads 4 keys.
    const int share = (n + 4095) / 4096 * 128;
    const int begin = min(warp * share, n), end = min(begin + share, n);
    int gt = 0, eq = 0;
    for (int i = begin + lane * 4; i < end; i += 128) {
        const float4 v = *reinterpret_cast<const float4*>(row + i);
        const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t key = order_key(f[e]);
            gt += i + e < end && key > threshold;
            eq += i + e < end && key == threshold;
        }
    }
    gt = warp_sum(gt);
    eq = warp_sum(eq);
    if (lane == 0) {
        warp_gt[warp] = gt;
        warp_eq[warp] = eq;
    }
    __syncthreads();
    int gt_before = warp_sum(lane < warp ? warp_gt[lane] : 0);
    int eq_before = warp_sum(lane < warp ? warp_eq[lane] : 0);
    for (int i0 = begin; i0 < end; i0 += 128) {
        const int i = i0 + lane * 4;
        bool is_gt[4] = {}, is_eq[4] = {};
        int found = 0; // keys above the threshold, and 65536 times those equal to it
        if (i < end) {
            const float4 v = *reinterpret_cast<const float4*>(row + i);
            const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t key = order_key(f[e]);
                is_gt[e] = i + e < end && key > threshold;
                is_eq[e] = i + e < end && key == threshold;
                found += (is_gt[e] ? 1 : 0) + (is_eq[e] ? 65536 : 0);
            }
        }
        const int upto = warp_scan(found), all = __shfl_sync(0xFFFFFFFFu, upto, 31);
        int g = gt_before + ((upto - found) & 0xFFFF), q = eq_before + ((upto - found) >> 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (is_gt[e] || (is_eq[e] && q < need)) out[g + min(q, need)] = i + e;
            g += is_gt[e];
            q += is_eq[e];
        }
        gt_before += all & 0xFFFF;
        eq_before += all >> 16;
    }
}

// One lane's 8 channels of a cached key and value.
struct KvBits {
    uint4 k, v;
    float ks, vs;
};

template <bool FP8>
__device__ __forceinline__ KvBits kv_load(const uint8_t* cache, int pos, int hd, int c) {
    KvBits b;
    if (FP8) {
        const uint8_t* row = cache + pos * kv_fp8_row_bytes(hd);
        const float* scales = reinterpret_cast<const float*>(row + 2 * hd);
        const uint2 k = *reinterpret_cast<const uint2*>(row + c), v = *reinterpret_cast<const uint2*>(row + hd + c);
        b.k = make_uint4(k.x, k.y, 0, 0);
        b.v = make_uint4(v.x, v.y, 0, 0);
        b.ks = scales[c / 128];
        b.vs = scales[kv_groups(hd) + c / 128];
    } else {
        const uint8_t* row = cache + (long long)pos * 4 * hd;
        b.k = *reinterpret_cast<const uint4*>(row + 2 * c);
        b.v = *reinterpret_cast<const uint4*>(row + 2 * hd + 2 * c);
        b.ks = b.vs = 1.0f;
    }
    return b;
}

template <bool FP8>
__device__ __forceinline__ void kv_decode(const uint4 bits, float scale, float (&f)[8]) {
    if (FP8) {
        e4m3x4_to_f32(bits.x, f);
        e4m3x4_to_f32(bits.y, f + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] *= scale;
    } else {
        unpack8(bits, f);
    }
}

#define NC_ATTN_KEYS 4 // keys per warp and step

// Each warp runs an online softmax over every 8th group of 4 keys; the block then merges
// the 8 partial results. Channels map to lanes, 8 per lane, so hd <= 256.
template <bool FP8>
__device__ __forceinline__ void mqa_attn(const bf16* __restrict__ q, long long ldq, const uint8_t* __restrict__ cache,
                                         const int* __restrict__ selected, int topk, const int* __restrict__ d_pos,
                                         bf16* __restrict__ y, int B, int heads, int hd, float scale) {
    __shared__ float part[8][256], part_max[8], part_sum[8];
    const int h = blockIdx.x, r = blockIdx.y;
    if (h >= heads || r >= B) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = lane * 8;
    const bool on = c < hd;
    const int visible = *d_pos + r + 1, n = min(visible, topk);
    const int* sel = visible > topk ? selected + (long long)r * topk : nullptr;
    float qf[8] = {}, o[8] = {}, top = -INFINITY, sum = 0.0f;
    if (on) load8(q + r * ldq + h * hd + c, qf);
    for (int j0 = warp * NC_ATTN_KEYS; j0 < n; j0 += 8 * NC_ATTN_KEYS) {
        KvBits kv[NC_ATTN_KEYS] = {};
#pragma unroll
        for (int i = 0; i < NC_ATTN_KEYS; ++i)
            if (on && j0 + i < n) kv[i] = kv_load<FP8>(cache, sel ? sel[j0 + i] : j0 + i, hd, c);
        float s[NC_ATTN_KEYS], best = top;
#pragma unroll
        for (int i = 0; i < NC_ATTN_KEYS; ++i) {
            float kf[8], d = 0.0f;
            kv_decode<FP8>(kv[i].k, kv[i].ks, kf);
#pragma unroll
            for (int e = 0; e < 8; ++e) d = fmaf(qf[e], kf[e], d);
            s[i] = j0 + i < n ? warp_sum(d) * scale : -INFINITY;
            best = fmaxf(best, s[i]);
        }
        const float shrink = expf(top - best);
        top = best;
        sum *= shrink;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] *= shrink;
#pragma unroll
        for (int i = 0; i < NC_ATTN_KEYS; ++i) {
            float vf[8];
            kv_decode<FP8>(kv[i].v, kv[i].vs, vf);
            const float p = expf(s[i] - top);
            sum += p;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = fmaf(p, vf[e], o[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) part[warp][c + e] = o[e];
    if (lane == 0) {
        part_max[warp] = top;
        part_sum[warp] = sum;
    }
    __syncthreads();
    top = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) top = fmaxf(top, part_max[w]);
    float total = 0.0f, value = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float f = expf(part_max[w] - top);
        total = fmaf(f, part_sum[w], total);
        value = fmaf(f, part[w][threadIdx.x], value);
    }
    if ((int)threadIdx.x < hd) y[((long long)r * heads + h) * hd + threadIdx.x] = f2bf(value / total);
}

// y[r, h] = bf16(softmax(q_h . K * scale) V) over the selected positions, or over all of
// them while they number at most `topk`. grid (heads, B), block 256.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_dsa_mqa_attn_fp8(const bf16* q, long long ldq, const uint8_t* cache, const int* selected, int topk,
                               const int* d_pos, bf16* y, int B, int heads, int hd, float scale) {
    mqa_attn<true>(q, ldq, cache, selected, topk, d_pos, y, B, heads, hd, scale);
}

extern "C" __global__ void __launch_bounds__(256)
    nemochonk_dsa_mqa_attn_bf16(const bf16* q, long long ldq, const uint8_t* cache, const int* selected, int topk,
                                const int* d_pos, bf16* y, int B, int heads, int hd, float scale) {
    mqa_attn<false>(q, ldq, cache, selected, topk, d_pos, y, B, heads, hd, scale);
}

// Fused 16-head Flash-MQA on tensor cores. One CTA owns every query head of token r and
// reads the shared MQA KV head once. Launch when heads == 16 && hd <= 256 && hd % 16 == 0:
// grid (B, 1), block 256. `mma_bf16` comes from nemochonk_dense.cuh, included first.
#define NC_DSA_HEADS 16
#define NC_DSA_BK 32
#define NC_DSA_HD 256
#define NC_DSA_QS (NC_DSA_HD + 8)
#define NC_DSA_PS 40

__device__ __forceinline__ uint32_t dsa_pack_bf16(bf16 lo, bf16 hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

template <bool FP8>
__device__ __forceinline__ void dsa_store_kv8(bf16* dst, const KvBits& bits, bool value) {
    float f[8];
    kv_decode<FP8>(value ? bits.v : bits.k, value ? bits.vs : bits.ks, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) dst[e] = f2bf(f[e]);
}

template <bool FP8>
__device__ __forceinline__ void mqa_attn_tc(const bf16* __restrict__ q, long long ldq, const uint8_t* __restrict__ cache,
                                            const int* __restrict__ selected, int topk, const int* __restrict__ d_pos,
                                            bf16* __restrict__ y, int B, int heads, int hd, float scale) {
    __shared__ __align__(16) bf16 Qs[NC_DSA_HEADS * NC_DSA_QS];
    __shared__ __align__(16) bf16 KVs[NC_DSA_BK * NC_DSA_QS];
    __shared__ float Ss[NC_DSA_HEADS * NC_DSA_BK];
    __shared__ __align__(16) bf16 Ps[NC_DSA_HEADS * NC_DSA_PS];
    __shared__ float s_max[NC_DSA_HEADS], s_sum[NC_DSA_HEADS], s_alpha[NC_DSA_HEADS];

    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= B) return;
    const int visible = *d_pos + r + 1, n = min(visible, topk);
    const int* sel = visible > topk ? selected + (long long)r * topk : nullptr;
    const int QS = NC_DSA_QS;

    for (int i = tid; i < NC_DSA_HEADS * hd; i += 256) {
        const int h = i / hd, d = i - h * hd;
        Qs[h * QS + d] = q[(long long)r * ldq + h * hd + d];
    }
    if (tid < NC_DSA_HEADS) {
        s_max[tid] = -INFINITY;
        s_sum[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    const int wn = warp * 32;
    float oacc[4][4] = {};
    const int r0 = lane >> 2, k0 = (lane & 3) * 2;

    for (int j0 = 0; j0 < n; j0 += NC_DSA_BK) {
        for (int i = tid; i < NC_DSA_BK * (hd >> 3); i += 256) {
            const int key = i / (hd >> 3), c = (i % (hd >> 3)) * 8;
            bf16* dst = KVs + key * QS + c;
            if (j0 + key < n) {
                const int pos = sel ? sel[j0 + key] : j0 + key;
                dsa_store_kv8<FP8>(dst, kv_load<FP8>(cache, pos, hd, c), false);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) dst[e] = 0;
            }
        }
        __syncthreads();

        if (warp < 4) {
            const int n_base = warp * 8;
            float sacc[4] = {};
            for (int kk = 0; kk < hd; kk += 16) {
                uint32_t af[4];
                af[0] = dsa_pack_bf16(Qs[r0 * QS + kk + k0], Qs[r0 * QS + kk + k0 + 1]);
                af[1] = dsa_pack_bf16(Qs[(r0 + 8) * QS + kk + k0], Qs[(r0 + 8) * QS + kk + k0 + 1]);
                af[2] = dsa_pack_bf16(Qs[r0 * QS + kk + k0 + 8], Qs[r0 * QS + kk + k0 + 9]);
                af[3] = dsa_pack_bf16(Qs[(r0 + 8) * QS + kk + k0 + 8], Qs[(r0 + 8) * QS + kk + k0 + 9]);
                const int key = n_base + r0;
                const uint32_t b0 = dsa_pack_bf16(KVs[key * QS + kk + k0], KVs[key * QS + kk + k0 + 1]);
                const uint32_t b1 = dsa_pack_bf16(KVs[key * QS + kk + k0 + 8], KVs[key * QS + kk + k0 + 9]);
                mma_bf16(sacc, af, b0, b1);
            }
            const int c0 = k0;
            const int key_a = j0 + n_base + c0, key_b = key_a + 1;
            Ss[r0 * NC_DSA_BK + n_base + c0] = key_a < n ? sacc[0] * scale : -INFINITY;
            Ss[r0 * NC_DSA_BK + n_base + c0 + 1] = key_b < n ? sacc[1] * scale : -INFINITY;
            Ss[(r0 + 8) * NC_DSA_BK + n_base + c0] = key_a < n ? sacc[2] * scale : -INFINITY;
            Ss[(r0 + 8) * NC_DSA_BK + n_base + c0 + 1] = key_b < n ? sacc[3] * scale : -INFINITY;
        }
        __syncthreads();

        for (int h = warp; h < NC_DSA_HEADS; h += 8) {
            const float score = Ss[h * NC_DSA_BK + lane];
            const float tile_max = warp_max(score);
            const float m_old = s_max[h];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
            const float p = (j0 + lane < n && m_new != -INFINITY) ? expf(score - m_new) : 0.0f;
            const float tile_sum = warp_sum(p);
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_max[h] = m_new;
                s_sum[h] = s_sum[h] * alpha + tile_sum;
            }
            Ps[h * NC_DSA_PS + lane] = f2bf(p);
        }
        __syncthreads();

        for (int i = tid; i < NC_DSA_BK * (hd >> 3); i += 256) {
            const int key = i / (hd >> 3), c = (i % (hd >> 3)) * 8;
            bf16* dst = KVs + key * QS + c;
            if (j0 + key < n) {
                const int pos = sel ? sel[j0 + key] : j0 + key;
                dsa_store_kv8<FP8>(dst, kv_load<FP8>(cache, pos, hd, c), true);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) dst[e] = 0;
            }
        }
        __syncthreads();

        const float alpha0 = s_alpha[r0], alpha1 = s_alpha[r0 + 8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            oacc[t][0] *= alpha0;
            oacc[t][1] *= alpha0;
            oacc[t][2] *= alpha1;
            oacc[t][3] *= alpha1;
        }
        if (wn < hd) {
#pragma unroll
            for (int kk = 0; kk < NC_DSA_BK; kk += 16) {
                uint32_t pf[4];
                pf[0] = dsa_pack_bf16(Ps[r0 * NC_DSA_PS + kk + k0], Ps[r0 * NC_DSA_PS + kk + k0 + 1]);
                pf[1] = dsa_pack_bf16(Ps[(r0 + 8) * NC_DSA_PS + kk + k0], Ps[(r0 + 8) * NC_DSA_PS + kk + k0 + 1]);
                pf[2] = dsa_pack_bf16(Ps[r0 * NC_DSA_PS + kk + k0 + 8], Ps[r0 * NC_DSA_PS + kk + k0 + 9]);
                pf[3] = dsa_pack_bf16(Ps[(r0 + 8) * NC_DSA_PS + kk + k0 + 8], Ps[(r0 + 8) * NC_DSA_PS + kk + k0 + 9]);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int col = wn + t * 8 + r0;
                    uint32_t b0 = 0, b1 = 0;
                    if (col < hd) {
                        // V is [BK, hd]; B is col-major with N = output channel, K = key.
                        b0 = dsa_pack_bf16(KVs[(kk + k0) * QS + col], KVs[(kk + k0 + 1) * QS + col]);
                        b1 = dsa_pack_bf16(KVs[(kk + k0 + 8) * QS + col], KVs[(kk + k0 + 9) * QS + col]);
                    }
                    mma_bf16(oacc[t], pf, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const float l0 = s_sum[r0], l1 = s_sum[r0 + 8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int d = wn + t * 8 + k0;
        if (d < hd) {
            const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
            const float inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
            y[((long long)r * heads + r0) * hd + d] = f2bf(oacc[t][0] * inv0);
            y[((long long)r * heads + r0) * hd + d + 1] = f2bf(oacc[t][1] * inv0);
            y[((long long)r * heads + r0 + 8) * hd + d] = f2bf(oacc[t][2] * inv1);
            y[((long long)r * heads + r0 + 8) * hd + d + 1] = f2bf(oacc[t][3] * inv1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
    nemochonk_dsa_mqa_attn_fp8_tc(const bf16* __restrict__ q, long long ldq, const uint8_t* __restrict__ cache,
                                  const int* __restrict__ selected, int topk, const int* __restrict__ d_pos,
                                  bf16* __restrict__ y, int B, int heads, int hd, float scale) {
    mqa_attn_tc<true>(q, ldq, cache, selected, topk, d_pos, y, B, heads, hd, scale);
}

extern "C" __global__ void __launch_bounds__(256)
    nemochonk_dsa_mqa_attn_bf16_tc(const bf16* __restrict__ q, long long ldq, const uint8_t* __restrict__ cache,
                                   const int* __restrict__ selected, int topk, const int* __restrict__ d_pos,
                                   bf16* __restrict__ y, int B, int heads, int hd, float scale) {
    mqa_attn_tc<false>(q, ldq, cache, selected, topk, d_pos, y, B, heads, hd, scale);
}

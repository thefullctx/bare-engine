#include <cuda_bf16.h>
#include <cuda_fp4.h>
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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& idx) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_v = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        int32_t other_i = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (other_v > val || (other_v == val && other_i < idx)) {
            val = other_v;
            idx = other_i;
        }
    }
}

// GroupedDynamicCausalConv (kernel_size = 2, causal left-pad by 1 within sequence/block).
// base_kernel: [2, 2, D] BF16 (dim 0: stage 0=prepare / 1=finish, dim 1: tap 0=curr / 1=prev)
// delta_w:     [N, 2, 2, G] BF16 (G = D / group_size)
// x:           [N, D] BF16
// out:         [N, D] BF16
extern "C" __global__ void dflash2_dyn_conv_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ delta_w,
    int N,
    int D,
    int G,
    int group_size,
    int stage
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (d >= D || i >= N) return;

    int g = d / group_size;
    int base_off0 = (stage * 2 + 0) * D + d;
    int base_off1 = (stage * 2 + 1) * D + d;
    int dw_off0 = ((i * 2 + stage) * 2 + 0) * G + g;
    int dw_off1 = ((i * 2 + stage) * 2 + 1) * G + g;

    float w0 = bf16_to_f32(base_kernel[base_off0]) + bf16_to_f32(delta_w[dw_off0]);
    float x0 = bf16_to_f32(x[i * D + d]);
    float acc = w0 * x0;

    if (i > 0) {
        float w1 = bf16_to_f32(base_kernel[base_off1]) + bf16_to_f32(delta_w[dw_off1]);
        float x1 = bf16_to_f32(x[(i - 1) * D + d]);
        acc += w1 * x1;
    }

    out[i * D + d] = f32_to_bf16(acc);
}

// Same 128 chunks as the FP32 selector. Pack the ordered BF16 bits and
// inverted local ID together so one unsigned max implements both comparisons.
extern "C" __global__ void dflash2_topk16_stage1_bf16(
    float *values, int *ids, const uint16_t *head, int vocab, int chunks
) {
    int tid = threadIdx.x, width = (vocab + chunks - 1) / chunks;
    int start = blockIdx.x * width, count = min(width, vocab - start);
    int dst = (blockIdx.y * chunks + blockIdx.x) * 16;
    head += blockIdx.y * vocab;
    unsigned keys[8] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = tid + 256 * i;
        if (j < count) {
            unsigned bits = head[start+j];
            // draft_logits maps every non-finite to +infinity. Both zeros
            // tie, but the winning value must retain its original sign.
            if ((bits & 0x7fff) >= 0x7f80) bits = 0x7f80;
            if (bits == 0x8000) bits = 0;
            unsigned ordered = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
            keys[i] = (ordered << 16) | (0xffff - j);
        }
    }
    __shared__ unsigned winners[8], chosen_ids[16];
    int warp = tid / 32, lane = tid % 32;
    for (int rank = 0; rank < 16; ++rank) {
        unsigned key = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) key = max(key, keys[i]);
        key = __reduce_max_sync(0xffffffff, key);
        if (!lane) winners[warp] = key;
        __syncthreads();
        if (!warp) {
            key = __reduce_max_sync(0xffffffff, lane < 8 ? winners[lane] : 0u);
            if (!lane) {
                chosen_ids[rank] = key;
            }
        }
        __syncthreads();
        unsigned chosen = chosen_ids[rank];
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (keys[i] == chosen) keys[i] = 0;
    }
    if (tid < 16) {
        unsigned key = chosen_ids[tid];
        int id = key ? start + (0xffff - (key & 0xffff)) : INT32_MAX;
        float v = key ? bf16_to_f32(head[id]) : 0;
        ids[dst+tid] = id;
        values[dst+tid] = key ? (isfinite(v) ? v : INFINITY) : -INFINITY;
    }
}

// Stage 1 of exact Top-16 over [M, V] F32 logits.
// Grid: (num_chunks, M, 1), Block: (256, 1, 1).
// Each thread holds up to 16 elements in registers (so num_chunks * 256 * 16 >= V).
// For V = 200057 and num_chunks = 64, 64 * 256 = 16384 threads -> <= 13 elems/thread.
extern "C" __global__ void dflash2_topk16_stage1_f32(
    float* __restrict__ stage1_vals,    // [M, num_chunks, 16]
    int32_t* __restrict__ stage1_ids,   // [M, num_chunks, 16]
    const float* __restrict__ logits,   // [M, V]
    int V,
    int num_chunks
) {
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr int MAX_LOCAL = 16;
    float local_v[MAX_LOCAL];
    int32_t local_i[MAX_LOCAL];

    int chunk_size = (V + num_chunks - 1) / num_chunks;
    int start = chunk * chunk_size;
    int end = start + chunk_size;
    if (end > V) end = V;

    const float* row_ptr = logits + (size_t)row * (size_t)V;
    int count = 0;
    for (int idx = start + tid; idx < end && count < MAX_LOCAL; idx += blockDim.x) {
        local_v[count] = row_ptr[idx];
        local_i[count] = idx;
        count++;
    }
    for (int c = count; c < MAX_LOCAL; ++c) {
        local_v[c] = -INFINITY;
        local_i[c] = INT32_MAX;
    }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;

    int out_base = (row * num_chunks + chunk) * 16;

    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            float v = local_v[c];
            int32_t id = local_i[c];
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                stage1_vals[out_base + k] = wv;
                stage1_ids[out_base + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();

        int32_t target = chosen_id;
        for (int c = 0; c < count; ++c) {
            if (local_i[c] == target) {
                local_v[c] = -INFINITY;
            }
        }
    }
}

// Stage 2 of exact Top-16: reduce [M, num_chunks * 16] -> [M, 16].
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dflash2_topk16_stage2_f32(
    float* __restrict__ top_vals,           // [M, 16]
    int32_t* __restrict__ top_ids,          // [M, 16]
    const float* __restrict__ stage1_vals,  // [M, num_chunks * 16]
    const int32_t* __restrict__ stage1_ids, // [M, num_chunks * 16]
    int num_candidates
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr int MAX_LOCAL = 8;
    float local_v[MAX_LOCAL];
    int32_t local_i[MAX_LOCAL];

    const float* in_v = stage1_vals + (size_t)row * (size_t)num_candidates;
    const int32_t* in_i = stage1_ids + (size_t)row * (size_t)num_candidates;

    int count = 0;
    for (int idx = tid; idx < num_candidates && count < MAX_LOCAL; idx += blockDim.x) {
        local_v[count] = in_v[idx];
        local_i[count] = in_i[idx];
        count++;
    }
    for (int c = count; c < MAX_LOCAL; ++c) {
        local_v[c] = -INFINITY;
        local_i[c] = INT32_MAX;
    }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;

    int out_base = row * 16;

    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            float v = local_v[c];
            int32_t id = local_i[c];
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                top_vals[out_base + k] = wv;
                top_ids[out_base + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();

        int32_t target = chosen_id;
        for (int c = 0; c < count; ++c) {
            if (local_i[c] == target) {
                local_v[c] = -INFINITY;
            }
        }
    }
}

// Top-k can return a sentinel for non-finite logits. Never index a codebook
// with it, including on subsequent steps that consume a rejected proposal.
__device__ __forceinline__ void dflash2_score_step(
    int32_t prev, int p, int vocab,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_vals,
    const uint16_t* __restrict__ h_proj, const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb, float softcap,
    float* smem_q, float* cand_scores
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    bool valid_prev = prev >= 0 && prev < vocab;
    smem_q[tid] = valid_prev ? bf16_to_f32(pred_cb[(size_t)prev * 256 + tid]) *
                              bf16_to_f32(h_proj[(size_t)p * 256 + tid]) : NAN;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        int j = warp + pass * 8;
        int32_t cand = top_ids[p * 16 + j];
        if (cand < 0 || cand >= vocab) {
            if (lane == 0) cand_scores[j] = NAN;
            continue;
        }
        float dot = 0.0f;
        const uint16_t* s_row = succ_cb + (size_t)cand * 256;
        for (int k = 0; k < 8; ++k) {
            int r = lane + k * 32;
            dot += smem_q[r] * bf16_to_f32(s_row[r]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float score = top_vals[p * 16 + j] + dot;
            if (softcap > 0.0f && isfinite(score)) {
                score = softcap * tanhf(score / softcap);
            }
            cand_scores[j] = score;
        }
    }
    __syncthreads();
}

// Sequential CandidateSelector over M = B - 1 draft steps (1 block of 256 threads).
// out_tokens[0] must already contain the anchor token.
// Fills out_tokens[1..M] and optionally out_scores[M, 16] (if out_scores != nullptr).
// Assumes rank R == 256 and top_k <= 16.
extern "C" __global__ void dflash2_select_step_f32(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ out_scores,       // [M, 16] or nullptr
    const int32_t* __restrict__ top_ids,  // [M, 16]
    const float* __restrict__ top_vals,   // [M, 16]
    const uint16_t* __restrict__ h_proj,  // [M, 256] BF16
    const uint16_t* __restrict__ pred_cb, // [V_pad, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V_pad, 256] BF16
    float softcap,
    int M, int vocab
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[256];
    __shared__ float cand_scores[16];
    __shared__ int32_t prev_token;

    if (tid == 0) {
        prev_token = out_tokens[0];
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        dflash2_score_step(prev_token, p, vocab, top_ids, top_vals, h_proj, pred_cb, succ_cb,
                           softcap, smem_q, cand_scores);

        if (warp == 0) {
            float v = (lane < 16) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < 16) ? top_ids[p * 16 + lane] : INT32_MAX;
            if (out_scores != nullptr && lane < 16) out_scores[p * 16 + lane] = v;
            bool invalid = __any_sync(0xFFFFFFFFu, lane < 16 && !isfinite(v));
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                prev_token = invalid ? -1 : id;
                out_tokens[p + 1] = prev_token;
            }
        }
        __syncthreads();
    }
}

// Fill block embeddings [B, D]: row 0 = embed[anchor_token], rows 1..B-1 = embed[mask_token].
extern "C" __global__ void dflash2_mask_embed_fill_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ embed_table,
    int32_t anchor_token,
    int32_t mask_token,
    int B,
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= D || b >= B) return;
    int32_t tok = (b == 0) ? anchor_token : mask_token;
    out[(size_t)b * (size_t)D + d] = embed_table[(size_t)tok * (size_t)D + d];
}

// Keep arithmetic and launch geometry in sync with the DSpark references.
extern "C" __global__ void dflash2_rope_neox_posptr_bf16(
    uint16_t* __restrict__ x,
    const int* __restrict__ position,
    int m_tokens,
    int n_heads,
    int head_dim,
    float rope_theta
) {
    int base_pos = *position;
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_tokens * n_heads * half;
    if (idx >= total) return;

    int t = idx / (n_heads * half);
    int rem = idx % (n_heads * half);
    int h = rem / half;
    int d = rem % half;

    float pos = (float)(base_pos + t);
    float freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
    float angle = pos * freq;
    float c, s;
    sincosf(angle, &s, &c);

    uint16_t* xh = x + ((size_t)t * n_heads + h) * head_dim;
    float x0 = bf16_to_f32(xh[d]);
    float x1 = bf16_to_f32(xh[d + half]);
    xh[d]        = f32_to_bf16(x0 * c - x1 * s);
    xh[d + half] = f32_to_bf16(x1 * c + x0 * s);
}

// One warp per (block token, query head); a CTA holds `blockDim.x / (32 * G)` tokens of one
// KV head and blockIdx.z selects the token group, so G * blk_len may exceed one CTA.
// Context row of position t lives in ring slot `t % kv_cap` (kv_cap <= 0: linear cache).
// The window never exceeds kv_cap, so every attended row is resident and rows are read
// in position order: ring and linear caches give bit-identical partials.
extern "C" __global__ void dflash2_attn_flash_splitk_posptr_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    const int* __restrict__ position,
    int blk_len,
    int num_q_heads,
    int num_kv_heads,
    int window_size,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int kv_cap,
    int per_query_window,
    int causal_block
) {
    int ctx_len = *position;
    int kv_h = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int G = num_q_heads / num_kv_heads;
    int toks_per_cta = (int)(blockDim.x >> 5) / G;
    int g = warp_id % G;
    int t_tok = blockIdx.z * toks_per_cta + warp_id / G;
    // Warps past the block still help stage K/V tiles; they only skip the math.
    bool active = t_tok < blk_len;
    if (!active) t_tok = blk_len - 1;
    int h = kv_h * G + g;
    int kv_dim = num_kv_heads * 128;

    const uint2* qh2 = reinterpret_cast<const uint2*>(
        q + ((size_t)t_tok * num_q_heads + h) * 128);
    uint2 qv = __ldg(&qh2[lane]);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float2 q0 = __bfloat1622float2(qp[0]);
    float2 q1 = __bfloat1622float2(qp[1]);
    float q_reg[4] = {
        q0.x * attn_scale, q0.y * attn_scale,
        q1.x * attn_scale, q1.y * attn_scale
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ctx_start = (window_size > 0 && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    int ctx_count = ctx_len - ctx_start;
    int total_kv = ctx_count + blk_len;
    int chunk = (total_kv + num_splits - 1) / num_splits;
    int t_begin = split * chunk;
    int t_end = min(total_kv, t_begin + chunk);

    float m = -1e30f;
    float l = 0.0f;

    __shared__ uint4 smem_k[16][16];
    __shared__ uint4 smem_v[16][16];

    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16) {
        int tile_len = min(16, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            int kv_idx = t_tile + ti;
            const uint16_t* base_ptr;
            if (kv_idx < ctx_count) {
                int t = ctx_start + kv_idx;
                if (kv_cap > 0) t %= kv_cap;
                base_ptr = (is_v ? v_ctx : k_ctx) + (size_t)t * kv_dim + kv_h * 128;
            } else {
                int b = kv_idx - ctx_count;
                base_ptr = (is_v ? v_blk : k_blk) + (size_t)b * kv_dim + kv_h * 128;
            }
            uint4 val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            if (is_v) smem_v[ti][vi] = val;
            else smem_k[ti][vi] = val;
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            if (causal_block && t_tile + ti > ctx_count + t_tok) continue;
            // Qwen's noncausal local attention uses each query's own sliding window.
            if (per_query_window && window_size > 0 && ctx_len + t_tok - (ctx_start + t_tile + ti) >= window_size) continue;
            const uint2* sm_k2 = reinterpret_cast<const uint2*>(smem_k[ti]);
            uint2 kv = sm_k2[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float2 k0 = __bfloat1622float2(kp[0]);
            float2 k1 = __bfloat1622float2(kp[1]);
            float dot = q_reg[0] * k0.x + q_reg[1] * k0.y + q_reg[2] * k1.x + q_reg[3] * k1.y;
            float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
            float m_new = fmaxf(m, score);
            float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            const uint2* sm_v2 = reinterpret_cast<const uint2*>(smem_v[ti]);
            uint2 vv = sm_v2[lane];
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 v0 = __bfloat1622float2(vp[0]);
            float2 v1 = __bfloat1622float2(vp[1]);
            acc[0] = acc[0] * alpha + p * v0.x;
            acc[1] = acc[1] * alpha + p * v0.y;
            acc[2] = acc[2] * alpha + p * v1.x;
            acc[3] = acc[3] * alpha + p * v1.y;
        }
        __syncthreads();
    }

    if (!active) return;
    size_t part_idx = ((size_t)t_tok * num_q_heads + h) * num_splits + split;
    float4* po = reinterpret_cast<float4*>(part_out + part_idx * 128);
    po[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
}

// out[i] = embed_table[ids[i]] for i < n (raw BF16 rows; targets without an embedding
// RMSNorm). Token ids are read on the device so captured graphs can replay new anchors.
extern "C" __global__ void dflash2_embed_gather_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ embed_table,
    const int32_t* __restrict__ ids,
    int n,
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (d >= D || i >= n) return;
    out[(size_t)i * (size_t)D + d] = embed_table[(size_t)ids[i] * (size_t)D + d];
}

// Launch-time position keeps context writes stream ordered without a host buffer.
extern "C" __global__ void dflash2_write_context_kv_bf16(
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int base_pos,
    int m_tokens,
    int kv_dim,
    int kv_cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    int t = blockIdx.y;
    if (t >= m_tokens) return;
    // A chunk longer than the ring keeps only its last kv_cap rows; earlier rows would
    // share slots with them inside this one launch.
    if (t < m_tokens - kv_cap) return;
    int slot = (base_pos + t) % kv_cap;
    size_t dst = (size_t)slot * kv_dim + i;
    size_t src = (size_t)t * kv_dim + i;
    k_cache[dst] = k[src];
    v_cache[dst] = v[src];
}

__device__ __forceinline__ float dflash2_e4m3(uint8_t bits) {
    auto raw = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
    return __half2float(__low2half(__half2(raw)));
}

// One CTA per vocabulary row, one thread per block of sixteen weights.
extern "C" __global__ void dflash2_quantize_bf16_to_nvfp4(
    const uint16_t* __restrict__ weight,
    int k,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ block_scales,
    float* __restrict__ row_scales
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t* src = weight + (size_t)row * k;
    int groups = k / 16;
    uint2* dst = reinterpret_cast<uint2*>(packed) + (size_t)row * groups;
    uint8_t* scales = block_scales + (size_t)row * groups;
    float peak = 0.0f;
    for (int i = tid; i < k; i += blockDim.x)
        peak = fmaxf(peak, fabsf(bf16_to_f32(src[i])));
    for (int shift = 16; shift; shift >>= 1)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, shift));

    __shared__ float warp_peaks[4];
    __shared__ float inv_row_scale;
    if ((tid & 31) == 0) warp_peaks[tid / 32] = peak;
    __syncthreads();
    if (tid == 0) {
        float row_peak = fmaxf(fmaxf(warp_peaks[0], warp_peaks[1]), fmaxf(warp_peaks[2], warp_peaks[3]));
        float scale = row_peak > 0.0f ? fmaxf(row_peak / (6.0f * 448.0f), 0x1p-126f) : 1.0f;
        inv_row_scale = 1.0f / scale;
        row_scales[row] = scale;
    }
    __syncthreads();

    for (int group = tid; group < groups; group += blockDim.x) {
        float values[16];
        float block_peak = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float value = bf16_to_f32(src[group * 16 + i]) * inv_row_scale;
            values[i] = value;
            block_peak = fmaxf(block_peak, fabsf(value));
        }
        uint8_t bits = __nv_cvt_float_to_fp8(block_peak / 6.0f, __NV_SATFINITE, __NV_E4M3);
        scales[group] = bits;
        float scale = dflash2_e4m3(bits);
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        uint32_t words[2] = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t pair = __nv_cvt_float2_to_fp4x2(
                make_float2(values[2*i] * inv, values[2*i+1] * inv),
                __NV_E2M1, cudaRoundNearest);
            words[i / 4] |= (uint32_t)pair << (8 * (i % 4));
        }
        dst[group] = make_uint2(words[0], words[1]);
    }
}

template <int M>
__device__ __forceinline__ void dflash2_nvfp4_head(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ row_scales,
    int k, int n, float* __restrict__ out
) {
    // Eight warps per CTA, each responsible for one vocabulary row.
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    int groups = k / 16;
    const uint2* wrow = reinterpret_cast<const uint2*>(w) + (size_t)row * groups;
    const uint8_t* scales = block_scales + (size_t)row * groups;
    float accum[M] = {};
    for (int group = lane; group < groups; group += 32) {
        uint2 packed = __ldg(wrow + group);
        float scale = dflash2_e4m3(__ldg(scales + group));
        float2 weights[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t pair = (i < 4 ? packed.x : packed.y) >> (8 * (i % 4));
            auto raw = __nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1);
            weights[i] = __half22float2(__half2(raw));
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)t * k) + group * 2;
            uint4 lo = __ldg(src);
            uint4 hi = __ldg(src + 1);
            const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&lo);
            const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&hi);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 value = __bfloat1622float2(i < 4 ? xp0[i] : xp1[i - 4]);
                dot = fmaf(value.x, weights[i].x, dot);
                dot = fmaf(value.y, weights[i].y, dot);
            }
            accum[t] = fmaf(dot, scale, accum[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < M; ++t) {
        float result = warp_reduce_sum(accum[t]);
        if (lane == 0) out[(size_t)t * n + row] = result * row_scales[row];
    }
}

#define DFLASH2_NVFP4_HEAD(M) \
extern "C" __global__ void dflash2_linear_nvfp4_batched_f32_m##M( \
    const uint16_t* x, const uint8_t* w, const uint8_t* block_scales, \
    const float* row_scales, int k, int n, float* out \
) { \
    dflash2_nvfp4_head<M>(x, w, block_scales, row_scales, k, n, out); \
}
DFLASH2_NVFP4_HEAD(1)
DFLASH2_NVFP4_HEAD(2)
DFLASH2_NVFP4_HEAD(3)
DFLASH2_NVFP4_HEAD(4)
DFLASH2_NVFP4_HEAD(5)
DFLASH2_NVFP4_HEAD(6)
DFLASH2_NVFP4_HEAD(7)
DFLASH2_NVFP4_HEAD(8)
#undef DFLASH2_NVFP4_HEAD

// Tree-drafting selector: the greedy chain of dflash2_select_step_f32 (same tokens and
// scores) plus, for every step p, the runner-up candidate alt[p], the top-1 minus top-2
// score margin, and the greedy successor of alt[p] at step p + 1 (one extra selector pass
// with prev = alt[p]; -1 for the last step).
// tree_out: int32 [0..8) alt, [8..16) alt successor; float [16..24) margin.
extern "C" __global__ void dflash2_select_step_tree_f32(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ out_scores,       // [M, 16] or nullptr
    int32_t* __restrict__ tree_out,       // [24]
    const int32_t* __restrict__ top_ids,  // [M, 16]
    const float* __restrict__ top_vals,   // [M, 16]
    const uint16_t* __restrict__ h_proj,  // [M, 256] BF16
    const uint16_t* __restrict__ pred_cb, // [V_pad, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V_pad, 256] BF16
    float softcap,
    int M, int vocab
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[256];
    __shared__ float cand_scores[16];
    __shared__ int32_t prev_token;
    __shared__ int32_t s_alt[8];

    if (tid == 0) {
        prev_token = out_tokens[0];
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        dflash2_score_step(prev_token, p, vocab, top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap,
                           smem_q, cand_scores);
        if (warp == 0) {
            float v = (lane < 16) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < 16) ? top_ids[p * 16 + lane] : INT32_MAX;
            if (out_scores != nullptr && lane < 16) out_scores[p * 16 + lane] = v;
            bool invalid = __any_sync(0xFFFFFFFFu, lane < 16 && !isfinite(v));
            float bv = v;
            int32_t bi = id;
            warp_reduce_argmax(bv, bi);
            bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            float v2 = (lane < 16 && id != bi) ? v : -INFINITY;
            int32_t i2 = (lane < 16 && id != bi) ? id : INT32_MAX;
            warp_reduce_argmax(v2, i2);
            if (lane == 0) {
                if (invalid || i2 == INT32_MAX) bi = i2 = -1;
                out_tokens[p + 1] = bi;
                prev_token = bi;
                s_alt[p] = i2;
                tree_out[p] = i2;
                reinterpret_cast<float*>(tree_out)[16 + p] = bv - v2;
            }
        }
        __syncthreads();
    }

    for (int p = 0; p + 1 < M; ++p) {
        dflash2_score_step(s_alt[p], p + 1, vocab, top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap,
                           smem_q, cand_scores);
        if (warp == 0) {
            float v = (lane < 16) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < 16) ? top_ids[(p + 1) * 16 + lane] : INT32_MAX;
            bool invalid = __any_sync(0xFFFFFFFFu, lane < 16 && !isfinite(v));
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                tree_out[8 + p] = invalid ? -1 : id;
                if (invalid) out_tokens[p + 1] = -1;
            }
        }
        __syncthreads();
    }
    if (tid == 0 && M >= 1) tree_out[8 + M - 1] = -1;
}

// Sampled selector: like dflash2_select_step_f32, but step p scores its 16 candidates
// conditioned on the token actually *sampled* at step p - 1 (out_tokens[0] = anchor),
// turns the scores into a proposal q with the target's penalties, top_k (< 16),
// temperature and top_p, and samples one candidate with the host uniform u[p].
// io (f32 words): [0..8) uniforms in, [8..136) i32 penalty state per candidate in
// (0 unseen, 1 prompt only, 2 generated), [136..264) q per candidate out (0 = dropped).
// Candidates sampled earlier in this block count as generated. temperature <= 0 gives
// a one-hot q on the penalized argmax.
extern "C" __global__ void dflash2_select_step_sampled_f32(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ io,               // [264]
    const int32_t* __restrict__ top_ids,  // [M, 16]
    const float* __restrict__ top_vals,   // [M, 16]
    const uint16_t* __restrict__ h_proj,  // [M, 256] BF16
    const uint16_t* __restrict__ pred_cb, // [V_pad, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V_pad, 256] BF16
    float softcap,
    int M,
    float temperature,
    float top_p,
    int top_k,
    float presence,
    float repetition,
    int vocab,
    int codebook_rows
) {
    int tid = threadIdx.x;
    __shared__ float smem_q[256];
    __shared__ float cand_scores[16];
    __shared__ int32_t prev_token;

    const float* u = io;
    const int32_t* flags = reinterpret_cast<const int32_t*>(io + 8);
    float* q_out = io + 136;

    if (tid == 0) {
        prev_token = out_tokens[0];
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        // A padded anchor can index the codebook but cannot be proposed.
        dflash2_score_step(prev_token, p, codebook_rows, top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap,
                           smem_q, cand_scores);
        if (tid == 0) {
            float v[16];
            int32_t id[16];
            float prob[16];
            for (int j = 0; j < 16; ++j) {
                id[j] = top_ids[p * 16 + j];
                float s = cand_scores[j];
                if (id[j] < 0 || id[j] >= vocab || isnan(s)) {
                    s = -INFINITY;
                } else {
                    int state = flags[p * 16 + j];
                    for (int t = 1; t <= p; ++t) {
                        if (out_tokens[t] == id[j]) state = 2;
                    }
                    if (state >= 1 && repetition != 1.0f) {
                        s = s > 0.0f ? s / repetition : s * repetition;
                    }
                    if (state == 2) s -= presence;
                }
                v[j] = s;
            }
            int k = (top_k > 0 && top_k < 16) ? top_k : 16;
            bool any = false;
            float max_v = -INFINITY;
            int best = 0;
            for (int j = 0; j < 16; ++j) {
                int rank = 0;
                for (int i = 0; i < 16; ++i) {
                    if (v[i] > v[j] || (v[i] == v[j] && i < j)) ++rank;
                }
                if (rank >= k || !isfinite(v[j])) v[j] = -INFINITY;
                if (isfinite(v[j])) {
                    if (!any || v[j] > max_v) {
                        max_v = v[j];
                        best = j;
                    }
                    any = true;
                }
            }
            if (!any || temperature <= 0.0f) {
                for (int j = 0; j < 16; ++j) prob[j] = j == best ? 1.0f : 0.0f;
            } else {
                float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
                float sum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    prob[j] = isfinite(v[j]) ? expf((v[j] - max_v) * inv_t) : 0.0f;
                    sum += prob[j];
                }
                for (int j = 0; j < 16; ++j) prob[j] /= sum;
                if (top_p < 1.0f) {
                    // Keep the smallest most-likely prefix whose mass reaches top_p.
                    bool keep[16];
                    float kept = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        float before = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            if (prob[i] > prob[j] || (prob[i] == prob[j] && i < j)) before += prob[i];
                        }
                        keep[j] = prob[j] > 0.0f && (j == best || before < top_p);
                        if (keep[j]) kept += prob[j];
                    }
                    for (int j = 0; j < 16; ++j) prob[j] = keep[j] ? prob[j] / kept : 0.0f;
                }
            }
            float cum = 0.0f;
            int chosen = -1;
            int last = best;
            for (int j = 0; j < 16; ++j) {
                if (prob[j] > 0.0f) {
                    last = j;
                    cum += prob[j];
                    if (chosen < 0 && u[p] < cum) chosen = j;
                }
                q_out[p * 16 + j] = prob[j];
            }
            if (chosen < 0) chosen = last;
            out_tokens[p + 1] = id[chosen];
            prev_token = id[chosen];
        }
        __syncthreads();
    }
}

// Gather compact rows for the draft projection. Row width is in 32-bit words.
extern "C" __global__ void dflash2_gather_shortlist_rows(
    uint32_t* __restrict__ dst, const uint32_t* __restrict__ src,
    const uint32_t* __restrict__ ids, int count, int width
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n = uint32_t(count) * uint32_t(width);
    if (i < n) {
        uint32_t row = i / width;
        dst[i] = src[uint64_t(ids[row]) * width + i % width];
    }
}

extern "C" __global__ void dflash2_remap_shortlist_topk(
    int32_t* __restrict__ top_ids, const uint32_t* __restrict__ ids,
    int count, int top_count
) {
    int lane = threadIdx.x;
    if (lane < top_count) {
        int index = top_ids[lane];
        top_ids[lane] = ids[(index >= 0 && index < count) ? index : 0];
    }
}

// Qwen4 DFlash2 follows Qwen3's plain RMSNorm rounding order.
extern "C" __global__ void dflash2_reference_rms(
    const uint16_t* x, const uint16_t* weights, uint16_t* output, int width, float eps
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    __shared__ float sums[8];
    __shared__ float inv;
    x += size_t(blockIdx.x) * width;
    output += size_t(blockIdx.x) * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float value = bf16_to_f32(x[i]);
        sum += value * value;
    }
    sum = warp_reduce_sum(sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = warp_reduce_sum(lane < 8 ? sums[lane] : 0.0f);
        if (!lane) inv = rsqrtf(sum / width + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float normalized = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[i]) * inv));
        output[i] = f32_to_bf16(normalized * bf16_to_f32(weights[i]));
    }
}

extern "C" __global__ void dflash2_reference_swiglu(
    uint16_t* gate, const uint16_t* up, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = bf16_to_f32(gate[i]);
        float silu = bf16_to_f32(f32_to_bf16(v / (1.0f + expf(-v))));
        gate[i] = f32_to_bf16(silu * bf16_to_f32(up[i]));
    }
}

extern "C" __global__ void dflash2_round_head(float* logits, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) logits[i] = bf16_to_f32(f32_to_bf16(logits[i]));
}

extern "C" __global__ void dflash2_reference_rope(
    uint16_t* __restrict__ x,
    const int* __restrict__ position,
    int m_tokens,
    int n_heads,
    int head_dim,
    float rope_theta,
    int fixed_position
) {
    int base_pos = position ? *position : fixed_position;
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_tokens * n_heads * half;
    if (idx >= total) return;

    int t = idx / (n_heads * half);
    int rem = idx % (n_heads * half);
    int h = rem / half;
    int d = rem % half;

    float pos = (float)(base_pos + t);
    float freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
    float angle = pos * freq;
    float c, s;
    sincosf(angle, &s, &c);
    s = bf16_to_f32(f32_to_bf16(s));
    c = bf16_to_f32(f32_to_bf16(c));

    uint16_t* xh = x + ((size_t)t * n_heads + h) * head_dim;
    float x0 = bf16_to_f32(xh[d]);
    float x1 = bf16_to_f32(xh[d + half]);
    xh[d]        = f32_to_bf16(x0 * c - x1 * s);
    xh[d + half] = f32_to_bf16(x1 * c + x0 * s);
}

// K=32 uses 64 chunks of 4096 F32 or 128 chunks of 2048 BF16.
// Both merge paths fit 16 items per thread, including all 4096 BF16 winners.
extern "C" __global__ void dflash2_topk32_stage1_bf16(
    float *values, int *ids, const uint16_t *head, int vocab, int chunks
) {
    int tid = threadIdx.x, width = (vocab + chunks - 1) / chunks;
    int start = blockIdx.x * width, count = min(width, vocab - start);
    int dst = (blockIdx.y * chunks + blockIdx.x) * 32;
    head += blockIdx.y * vocab;
    unsigned keys[8] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = tid + 256 * i;
        if (j < count) {
            unsigned bits = head[start+j];
            // draft_logits maps every non-finite to +infinity. Both zeros
            // tie, but the winning value must retain its original sign.
            if ((bits & 0x7fff) >= 0x7f80) bits = 0x7f80;
            if (bits == 0x8000) bits = 0;
            unsigned ordered = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
            keys[i] = (ordered << 16) | (0xffff - j);
        }
    }
    __shared__ unsigned winners[8], chosen_ids[32];
    int warp = tid / 32, lane = tid % 32;
    for (int rank = 0; rank < 32; ++rank) {
        unsigned key = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) key = max(key, keys[i]);
        key = __reduce_max_sync(0xffffffff, key);
        if (!lane) winners[warp] = key;
        __syncthreads();
        if (!warp) {
            key = __reduce_max_sync(0xffffffff, lane < 8 ? winners[lane] : 0u);
            if (!lane) {
                chosen_ids[rank] = key;
            }
        }
        __syncthreads();
        unsigned chosen = chosen_ids[rank];
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (keys[i] == chosen) keys[i] = 0;
    }
    if (tid < 32) {
        unsigned key = chosen_ids[tid];
        int id = key ? start + (0xffff - (key & 0xffff)) : INT32_MAX;
        float v = key ? bf16_to_f32(head[id]) : 0;
        ids[dst+tid] = id;
        values[dst+tid] = key ? (isfinite(v) ? v : INFINITY) : -INFINITY;
    }
}


template<bool Merge>
__device__ __forceinline__ void top32_reduce(
    float* values, int* ids, const float* input, const int* input_ids, int count, int start
) {
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    float vals[16];
    int tokens[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int j = tid + i * 256;
        float v = j < count ? input[j] : -INFINITY;
        vals[i] = isnan(v) ? INFINITY : v;
        tokens[i] = j < count ? (Merge ? input_ids[j] : start + j) : INT32_MAX;
    }
    __shared__ float scores[8];
    __shared__ int winners[8], selected[32];
    for (int rank = 0; rank < 32; ++rank) {
        float best = -INFINITY;
        int id = INT32_MAX;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best || (vals[i] == best && tokens[i] < id)) {
                best = vals[i];
                id = tokens[i];
            }
        }
        warp_reduce_argmax(best, id);
        if (!lane) {
            scores[warp] = best;
            winners[warp] = id;
        }
        __syncthreads();
        if (!warp) {
            best = lane < 8 ? scores[lane] : -INFINITY;
            id = lane < 8 ? winners[lane] : INT32_MAX;
            warp_reduce_argmax(best, id);
            if (!lane) {
                values[rank] = best;
                ids[rank] = selected[rank] = id;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (tokens[i] == selected[rank]) {
                tokens[i] = INT32_MAX;
                vals[i] = -INFINITY;
            }
        }
    }
}

extern "C" __global__ void dflash2_topk32_stage1_f32(
    float* values, int* ids, const float* logits, int vocab, int chunks
) {
    int width = (vocab + chunks - 1) / chunks;
    int start = min(int(blockIdx.x) * width, vocab);
    int dst = (blockIdx.y * chunks + blockIdx.x) * 32;
    top32_reduce<false>(values + dst, ids + dst, logits + blockIdx.y * vocab + start,
                        nullptr, min(width, vocab - start), start);
}

extern "C" __global__ void dflash2_topk32_stage2_f32(
    float* values, int* ids, const float* scores, const int* tokens, int count
) {
    int row = blockIdx.x;
    top32_reduce<true>(values + row * 32, ids + row * 32, scores + row * count,
                       tokens + row * count, count, 0);
}

template<int K>
__device__ __forceinline__ void score_wide(
    int32_t prev, int p, int vocab,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_vals,
    const uint16_t* __restrict__ h_proj, const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb, float softcap,
    float* smem_q, float* cand_scores
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    bool valid_prev = prev >= 0 && prev < vocab;
    smem_q[tid] = valid_prev ? bf16_to_f32(pred_cb[(size_t)prev * 256 + tid]) *
                              bf16_to_f32(h_proj[(size_t)p * 256 + tid]) : NAN;
    __syncthreads();
    for (int pass = 0; pass < K / 8; ++pass) {
        int j = warp + pass * 8;
        int32_t cand = top_ids[p * K + j];
        if (cand < 0 || cand >= vocab) {
            if (lane == 0) cand_scores[j] = NAN;
            continue;
        }
        float dot = 0.0f;
        const uint16_t* s_row = succ_cb + (size_t)cand * 256;
        for (int k = 0; k < 8; ++k) {
            int r = lane + k * 32;
            dot += smem_q[r] * bf16_to_f32(s_row[r]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float score = top_vals[p * K + j] + dot;
            if (softcap > 0.0f && isfinite(score)) {
                score = softcap * tanhf(score / softcap);
            }
            cand_scores[j] = score;
        }
    }
    __syncthreads();
}

extern "C" __global__ void dflash2_select_step_k32_f32(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ out_scores,       // [M, 32] or nullptr
    const int32_t* __restrict__ top_ids,  // [M, 32]
    const float* __restrict__ top_vals,   // [M, 32]
    const uint16_t* __restrict__ h_proj,  // [M, 256] BF16
    const uint16_t* __restrict__ pred_cb, // [V_pad, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V_pad, 256] BF16
    float softcap,
    int M, int vocab
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[256];
    __shared__ float cand_scores[32];
    __shared__ int32_t prev_token;

    if (tid == 0) {
        prev_token = out_tokens[0];
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        score_wide<32>(prev_token, p, vocab, top_ids, top_vals, h_proj, pred_cb, succ_cb,
                           softcap, smem_q, cand_scores);

        if (warp == 0) {
            float v = cand_scores[lane];
            int32_t id = top_ids[p * 32 + lane];
            if (out_scores != nullptr) out_scores[p * 32 + lane] = v;
            bool invalid = __any_sync(0xFFFFFFFFu, !isfinite(v));
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                prev_token = invalid ? -1 : id;
                out_tokens[p + 1] = prev_token;
            }
        }
        __syncthreads();
    }
}

template<int K>
__device__ __forceinline__ void sample_wide(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ io,               // [16 + 32*K]
    const int32_t* __restrict__ top_ids,  // [M, K]
    const float* __restrict__ top_vals,   // [M, K]
    const uint16_t* __restrict__ h_proj,  // [M, 256] BF16
    const uint16_t* __restrict__ pred_cb, // [V_pad, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V_pad, 256] BF16
    float softcap,
    int M,
    float temperature,
    float top_p,
    int top_k,
    float presence,
    float repetition,
    int vocab,
    int codebook_rows
) {
    int tid = threadIdx.x;
    __shared__ float smem_q[256];
    __shared__ float cand_scores[K];
    __shared__ int32_t prev_token;

    const float* u = io;
    const int32_t* flags = reinterpret_cast<const int32_t*>(io + 16);
    float* q_out = io + 16 + 16 * K;

    if (tid == 0) {
        prev_token = out_tokens[0];
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        // A padded anchor can index the codebook but cannot be proposed.
        score_wide<K>(prev_token, p, codebook_rows, top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap,
                           smem_q, cand_scores);
        if (tid == 0) {
            __shared__ float v[K];
            __shared__ int32_t id[K];
            __shared__ float prob[K];
            for (int j = 0; j < K; ++j) {
                id[j] = top_ids[p * K + j];
                float s = cand_scores[j];
                if (id[j] < 0 || id[j] >= vocab || isnan(s)) {
                    s = -INFINITY;
                } else {
                    int state = flags[p * K + j];
                    for (int t = 1; t <= p; ++t) {
                        if (out_tokens[t] == id[j]) state = 2;
                    }
                    if (state >= 1 && repetition != 1.0f) {
                        s = s > 0.0f ? s / repetition : s * repetition;
                    }
                    if (state == 2) s -= presence;
                }
                v[j] = s;
            }
            int k = (top_k > 0 && top_k < K) ? top_k : K;
            bool any = false;
            float max_v = -INFINITY;
            int best = 0;
            for (int j = 0; j < K; ++j) {
                int rank = 0;
                for (int i = 0; i < K; ++i) {
                    if (v[i] > v[j] || (v[i] == v[j] && i < j)) ++rank;
                }
                if (rank >= k || !isfinite(v[j])) v[j] = -INFINITY;
                if (isfinite(v[j])) {
                    if (!any || v[j] > max_v) {
                        max_v = v[j];
                        best = j;
                    }
                    any = true;
                }
            }
            if (!any || temperature <= 0.0f) {
                for (int j = 0; j < K; ++j) prob[j] = j == best ? 1.0f : 0.0f;
            } else {
                float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
                float sum = 0.0f;
                for (int j = 0; j < K; ++j) {
                    prob[j] = isfinite(v[j]) ? expf((v[j] - max_v) * inv_t) : 0.0f;
                    sum += prob[j];
                }
                for (int j = 0; j < K; ++j) prob[j] /= sum;
                if (top_p < 1.0f) {
                    // Keep the smallest most-likely prefix whose mass reaches top_p.
                    __shared__ bool keep[K];
                    float kept = 0.0f;
                    for (int j = 0; j < K; ++j) {
                        float before = 0.0f;
                        for (int i = 0; i < K; ++i) {
                            if (prob[i] > prob[j] || (prob[i] == prob[j] && i < j)) before += prob[i];
                        }
                        keep[j] = prob[j] > 0.0f && (j == best || before < top_p);
                        if (keep[j]) kept += prob[j];
                    }
                    for (int j = 0; j < K; ++j) prob[j] = keep[j] ? prob[j] / kept : 0.0f;
                }
            }
            float cum = 0.0f;
            int chosen = -1;
            int last = best;
            for (int j = 0; j < K; ++j) {
                if (prob[j] > 0.0f) {
                    last = j;
                    cum += prob[j];
                    if (chosen < 0 && u[p] < cum) chosen = j;
                }
                q_out[p * K + j] = prob[j];
            }
            if (chosen < 0) chosen = last;
            out_tokens[p + 1] = id[chosen];
            prev_token = id[chosen];
        }
        __syncthreads();
    }
}


// Extended layout also supports K=16 checkpoints with more than eight steps.
#define DFLASH2_WIDE_SAMPLE(K) \
extern "C" __global__ void dflash2_select_step_sampled_k##K##_f32( \
    int* tokens, float* io, const int* ids, const float* vals, const uint16_t* h, \
    const uint16_t* pred, const uint16_t* succ, float cap, int m, float temp, \
    float p, int k, float presence, float repetition, int vocab, int rows) { \
    sample_wide<K>(tokens, io, ids, vals, h, pred, succ, cap, m, temp, p, k, \
                   presence, repetition, vocab, rows); \
}
DFLASH2_WIDE_SAMPLE(16)
DFLASH2_WIDE_SAMPLE(32)

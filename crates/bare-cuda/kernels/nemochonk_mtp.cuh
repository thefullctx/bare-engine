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

// NemoChonk-Nano kernels for GB10 (sm_121a): this file holds the wide residual and the norms;
// the headers hold the linears, the Gated DeltaProduct and sparse-attention mixers, the MoE
// and the MTP drafter's extras.
//
// Conventions:
// - Activations and dense weights are BF16. Norm weights, convolution taps, gate logits and
//   router biases are FP32 copies of the checkpoint values, whichever type it stores.
// - Sums accumulate in FP32 and round to BF16 where scripts/nemochonk_oracle.py and
//   nemochonk_ref.rs do.
// - B is the number of tokens (rows) of a launch. Rows never read each other's outputs, except
//   through the recurrent state and the caches.
// - Dimensions come from arguments, so one cubin runs the 95B model and the synthetic ones.
#include "nemochonk_common.cuh"
#include "nemochonk_dense.cuh"
#include "nemochonk_dsa.cuh"
#include "nemochonk_gdp.cuh"
#include "nemochonk_moe.cuh"
#include "nemochonk_mtp.cuh"
#include "nemochonk_fp8.cuh"

#define NC_MAX_STREAMS 4

// streams [B, S, dim]: every stream starts as the token embedding. grid B, block 256.
extern "C" __global__ void nemochonk_wide_init_bf16(const int* __restrict__ tokens, const bf16* __restrict__ embeddings,
                                                    bf16* __restrict__ streams, int B, int S, int dim) {
    const int t = blockIdx.x, n = dim / 8;
    if (t >= B) return;
    const uint4* src = reinterpret_cast<const uint4*>(embeddings + (long long)tokens[t] * dim);
    uint4* dst = reinterpret_cast<uint4*>(streams + (long long)t * S * dim);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint4 v = __ldg(src + i);
        for (int s = 0; s < S; ++s) dst[s * n + i] = v;
    }
}

// Optional write, then one or two normalized reads, of [B, S, dim] streams in one pass:
//   stream_s = bf16((update + extra) * 2 sigmoid(write_s) + stream_s * (1 - max_forget sigmoid(-retention_s)))
//   mix = bf16(sum_s bf16(sigmoid(read_s)) * stream_s);  out = bf16(mix * rsqrt(mean(mix^2) + eps) * norm)
// A null `update`, `extra` or `out_b` skips that part. Rows are `dim` apart. Shared memory:
// 2 dim bytes per read. grid B, block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_wide_write_read_rmsnorm_bf16(
    bf16* __restrict__ streams, int B, int S, int dim, float eps, const bf16* __restrict__ update,
    const bf16* __restrict__ extra, const float* __restrict__ write_logit, const float* __restrict__ retention_logit,
    float max_forget, const float* __restrict__ read_a, const float* __restrict__ norm_a, bf16* __restrict__ out_a,
    const float* __restrict__ read_b, const float* __restrict__ norm_b, bf16* __restrict__ out_b) {
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float red[64];
    const int t = blockIdx.x;
    if (t >= B) return;
    bf16* mixed = reinterpret_cast<bf16*>(smem);
    bf16* token = streams + (long long)t * S * dim;
    const long long row = (long long)t * dim;
    float write[NC_MAX_STREAMS], keep[NC_MAX_STREAMS], fa[NC_MAX_STREAMS], fb[NC_MAX_STREAMS];
#pragma unroll
    for (int s = 0; s < NC_MAX_STREAMS; ++s) {
        const bool live = s < S;
        write[s] = live && update ? 2.0f * sigmoid_f(write_logit[s]) : 0.0f;
        keep[s] = live && update ? fmaf(sigmoid_f(-retention_logit[s]), -max_forget, 1.0f) : 1.0f;
        fa[s] = live ? rbf(sigmoid_f(read_a[s])) : 0.0f;
        fb[s] = live && out_b ? rbf(sigmoid_f(read_b[s])) : 0.0f;
    }
    float ss[2] = {0.0f, 0.0f};
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        float x[NC_MAX_STREAMS][8];
#pragma unroll
        for (int s = 0; s < NC_MAX_STREAMS; ++s)
            if (s < S) load8(token + s * dim + c, x[s]);
        if (update) {
            float u[8];
            load8(update + row + c, u);
            if (extra) {
                float e[8];
                load8(extra + row + c, e);
#pragma unroll
                for (int i = 0; i < 8; ++i) u[i] += e[i];
            }
#pragma unroll
            for (int s = 0; s < NC_MAX_STREAMS; ++s) {
                if (s >= S) continue;
#pragma unroll
                for (int i = 0; i < 8; ++i) x[s][i] = rbf(fmaf(u[i], write[s], x[s][i] * keep[s]));
                store8(token + s * dim + c, x[s]);
            }
        }
        auto mix = [&](const float(&factor)[NC_MAX_STREAMS], bf16* dst, float& sum) {
            float m[8] = {};
#pragma unroll
            for (int s = 0; s < NC_MAX_STREAMS; ++s) {
                if (s >= S) continue;
#pragma unroll
                for (int i = 0; i < 8; ++i) m[i] = fmaf(factor[s], x[s][i], m[i]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                m[i] = rbf(m[i]);
                sum = fmaf(m[i], m[i], sum);
            }
            store8(dst + c, m);
        };
        mix(fa, mixed, ss[0]);
        if (out_b) mix(fb, mixed + dim, ss[1]);
    }
    block_sum<2>(ss, red);
    auto finish = [&](const bf16* src, float sum, const float* norm, bf16* out) {
        const float inv = rsqrtf(sum / (float)dim + eps);
        for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
            float m[8], w[8];
            load8(src + c, m);
            load8(norm + c, w);
#pragma unroll
            for (int i = 0; i < 8; ++i) m[i] = m[i] * inv * w[i];
            store8(out + row + c, m);
        }
    };
    finish(mixed, ss[0], norm_a, out_a);
    if (out_b) finish(mixed + dim, ss[1], norm_b, out_b);
}

// y = bf16(x * rsqrt(mean(x^2) + eps) * w), [B, dim]. grid B, block 256.
extern "C" __global__ void nemochonk_rmsnorm_bf16(const bf16* __restrict__ x, long long ldx, const float* __restrict__ w,
                                                  bf16* __restrict__ y, long long ldy, int B, int dim, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    if (t >= B) return;
    float ss[1] = {0.0f}, f[8], g[8];
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(x + t * ldx + c, f);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[0] = fmaf(f[i], f[i], ss[0]);
    }
    block_sum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / (float)dim + eps);
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(x + t * ldx + c, f);
        load8(w + c, g);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = f[i] * inv * g[i];
        store8(y + t * ldy + c, f);
    }
}

// y = bf16((x - mean) * rsqrt(var + eps) * w + b), [B, dim]. grid B, block 256.
extern "C" __global__ void nemochonk_layernorm_bf16(const bf16* __restrict__ x, long long ldx,
                                                    const float* __restrict__ w, const float* __restrict__ b,
                                                    bf16* __restrict__ y, long long ldy, int B, int dim, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    if (t >= B) return;
    float sum[1] = {0.0f}, ss[1] = {0.0f}, f[8], g[8], h[8];
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(x + t * ldx + c, f);
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[0] += f[i];
    }
    block_sum<1>(sum, red);
    const float mean = sum[0] / (float)dim;
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(x + t * ldx + c, f);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[0] = fmaf(f[i] - mean, f[i] - mean, ss[0]);
    }
    block_sum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / (float)dim + eps);
    for (int c = threadIdx.x * 8; c < dim; c += blockDim.x * 8) {
        load8(x + t * ldx + c, f);
        load8(w + c, g);
        load8(b + c, h);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = fmaf((f[i] - mean) * inv, g[i], h[i]);
        store8(y + t * ldy + c, f);
    }
}

// y = clamped_relu2(x) for n contiguous BF16 values. The engine uses the fused
// NC_OUT_CLAMPED_RELU2 mode of the linears instead. grid ceil(n / 256), block 256.
extern "C" __global__ void nemochonk_clamped_relu2_bf16(const bf16* __restrict__ x, bf16* __restrict__ y, long long n,
                                                        float scale) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = clamped_relu2(bf(x[i]), scale);
}

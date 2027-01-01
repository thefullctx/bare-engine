// Qwen4-35B-A3B (model_type "qwen4_exp") kernels for GB10 (sm_121a).
//
// Numerics follow docs/qwen4-spec.md §4 and scripts/qwen4_oracle.py op by op: every BF16
// rounding point of the oracle is reproduced (F.linear -> bf16, bf16 element-wise ops,
// fp32 where the oracle casts). Reductions run in fp32 in a fixed per-element order.
//
// Row independence: no kernel lets the number of rows in a launch change how a row is
// computed. Rows are processed by a fixed per-row reduction mapping (warp-per-output dots,
// block-per-row norms, per-row MMA tiles whose other rows never feed this row), so row 0
// of an M = 8 launch is bit-identical to an M = 1 launch.
//
// Speculative verify / commit: every stateful kernel (PLE history + conv, DeltaNet conv +
// recurrent state, QSA indexer tail) can run without mutating committed state; a separate
// commit step then advances the state by `accepted_len` rows, given either as a host
// scalar or as a device `const int*` (CUDA-graph safe).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

typedef uint16_t bf16;

// ----------------------------------------------------------------------------- helpers
__device__ __forceinline__ float bf(bf16 bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ bf16 f2bf(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return __nv_bfloat16_raw(b).x;
}

// Value of v after a round trip through BF16 (models a BF16 tensor intermediate).
__device__ __forceinline__ float rbf(float v) { return bf(f2bf(v)); }

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
// torch.nn.functional.softplus(beta = 1, threshold = 20)
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

// Sum of N independent values across the block (blockDim.x multiple of 32, <= 1024).
// `red` needs 32 * N floats. Every thread returns the totals.
template <int N>
__device__ __forceinline__ void block_sum_n(float (&v)[N], float* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * 32 + wid] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += red[i * 32 + w];
        v[i] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return (float)v;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_sat(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// E2M1 code (bit 3 = sign, bits 0..2 index {0, .5, 1, 1.5, 2, 3, 4, 6}).
__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float m = mag[code & 7u];
    return (code & 8u) ? -m : m;
}

// Two floats -> one byte of two E2M1 codes (lo = first), round to nearest even, saturating.
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    float2 v = make_float2(lo, hi);
    return (uint8_t)__nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ void load8(const bf16* p, float (&f)[8]) {
    uint4 u = *reinterpret_cast<const uint4*>(p);
    uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

// Lane-strided dot products of one BF16 weight row against up to R BF16 activation rows.
// Lane l owns elements [k0, k0 + 8) for k0 = 8 l, 8 l + 256, ... (K % 8 == 0, 16-byte
// aligned rows). The per-lane order and the xor-butterfly are fixed, so the result for a
// row does not depend on which other rows share the call. Every lane returns the totals.
template <int R>
__device__ __forceinline__ void warp_dot_rows(const bf16* __restrict__ w, const bf16* __restrict__ x,
                                              long long ldx, int nr, int K, float (&acc)[R]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
        float wf[8];
        load8(w + k0, wf);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                float xf[8];
                load8(x + (long long)r * ldx + k0, xf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], xf[i], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = warp_sum(acc[r]);
}

__device__ __forceinline__ int resolve_n(int n_host, const int* d_n) { return d_n ? __ldg(d_n) : n_host; }

// RoPE inverse frequency for rotary pair i of a `rot`-dim NeoX rotation: the oracle builds
// 1 / theta^(2i/rot) in fp32 (pow rounded to fp32, then an fp32 division).
__device__ __forceinline__ float rope_inv_freq(int i, int rot, float theta) {
    float p = (float)pow((double)theta, (double)(2 * i) / (double)rot);
    return 1.0f / p;
}

// cos / sin as BF16 values (the oracle casts emb.cos() / emb.sin() to BF16).
__device__ __forceinline__ void rope_cs(int pos, int i, int rot, float theta, float& c, float& s) {
    float f = (float)pos * rope_inv_freq(i, rot, theta);
    c = rbf(cosf(f));
    s = rbf(sinf(f));
}

// =======================================================================================
// 4.1 Embedding: x[r] = 4 copies of embed[ids[r]] (hidden 2048 -> residual 8192).
// grid M, block 256.
// =======================================================================================
extern "C" __global__ void qwen4_embed_repeat4_bf16(const int* __restrict__ ids, const bf16* __restrict__ embed,
                                                    bf16* __restrict__ x, int M, int hidden, int streams) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const long long id = __ldg(ids + r);
    const uint4* src = reinterpret_cast<const uint4*>(embed + id * hidden);
    uint4* dst = reinterpret_cast<uint4*>(x + (long long)r * hidden * streams);
    const int n16 = hidden / 8;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
        uint4 v = __ldg(src + i);
        for (int s = 0; s < streams; ++s) dst[s * n16 + i] = v;
    }
}

// =======================================================================================
// 4.2 (1 + w) RMSNorm, grouped: y = bf16((xf * rsqrt(mean_g(xf^2) + eps)) * (1 + w_f32)).
// `w` has `w_len` entries and is indexed by (channel % w_len), so a per-head weight serves
// every head of a row. grid (width / group, M), block min(group, 256).
// =======================================================================================
extern "C" __global__ void qwen4_rmsnorm_1pw_grouped_bf16(const bf16* __restrict__ x, long long x_stride,
                                                          const bf16* __restrict__ w, int w_len,
                                                          bf16* __restrict__ y, long long y_stride, int M,
                                                          int group, float eps) {
    __shared__ float red[32];
    const int r = blockIdx.y, g = blockIdx.x;
    if (r >= M) return;
    const bf16* xr = x + r * x_stride + (long long)g * group;
    bf16* yr = y + r * y_stride + (long long)g * group;
    float ss[1] = {0.0f};
    for (int c = threadIdx.x; c < group; c += blockDim.x) {
        float v = bf(xr[c]);
        ss[0] = fmaf(v, v, ss[0]);
    }
    block_sum_n<1>(ss, red);
    const float inv = rsqrtf(ss[0] / (float)group + eps);
    for (int c = threadIdx.x; c < group; c += blockDim.x) {
        const int wc = (g * group + c) % w_len;
        yr[c] = f2bf((bf(xr[c]) * inv) * (1.0f + bf(w[wc])));
    }
}

// =======================================================================================
// 4.2 Gated RMSNorm (DeltaNet output): n = bf16(xf * rsqrt(mean(xf^2) + eps));
// y = bf16(bf16(w * n) * sigmoid(fp32 z)). Rows are heads of `dim` (128) channels.
// grid rows (= M * heads), block dim.
// =======================================================================================
extern "C" __global__ void qwen4_rmsnorm_gated_sigmoid_bf16(const bf16* __restrict__ x, const bf16* __restrict__ z,
                                                            const bf16* __restrict__ w, bf16* __restrict__ y,
                                                            int rows, int dim, float eps) {
    __shared__ float red[32];
    const long long r = blockIdx.x;
    if (r >= rows) return;
    const int c = threadIdx.x;
    const float v = c < dim ? bf(x[r * dim + c]) : 0.0f;
    float ss[1] = {v * v};
    block_sum_n<1>(ss, red);
    if (c >= dim) return;
    const float n = rbf(v * rsqrtf(ss[0] / (float)dim + eps));
    const float wn = rbf(bf(w[c]) * n);
    y[r * dim + c] = f2bf(wn * sigmoid_f(bf(z[r * dim + c])));
}

// =======================================================================================
// Generic skinny BF16 GEMM, y[r, n] = bf16(sum_k x[r, k] W[n, k]) (F.linear). One warp per
// output column, rows in passes of 8 (grid.y). Row independent. grid (ceil(N / 8),
// ceil(M / 8)), block 256.
// =======================================================================================
extern "C" __global__ void qwen4_gemv_bf16(const bf16* __restrict__ x, long long ldx, const bf16* __restrict__ W,
                                           bf16* __restrict__ y, long long ldy, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8;
    if (n >= N || r0 >= M) return;
    const int nr = min(8, M - r0);
    float acc[8];
    warp_dot_rows<8>(W + (long long)n * K, x + r0 * ldx, ldx, nr, K, acc);
    if ((threadIdx.x & 31) == 0) {
        for (int r = 0; r < nr; ++r) y[(r0 + r) * ldy + n] = f2bf(acc[r]);
    }
}

// =======================================================================================
// 4.3 Hyper-connection mix, part 1: t = bf16(silu(bf16(bf16(normed . down^T) / hc))).
// normed [M, K = 8192], down [N = 256, K].
// Reference / generic fallback: grid (N / 8, ceil(M / 8)), block 256.
// =======================================================================================
extern "C" __global__ void qwen4_hc_down_silu_bf16(const bf16* __restrict__ normed, const bf16* __restrict__ down,
                                                   bf16* __restrict__ t, int M, int N, int K, float inv_hc) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8;
    if (n >= N || r0 >= M) return;
    const int nr = min(8, M - r0);
    float acc[8];
    warp_dot_rows<8>(down + (long long)n * K, normed + (long long)r0 * K, K, nr, K, acc);
    if ((threadIdx.x & 31) == 0) {
        for (int r = 0; r < nr; ++r) {
            float d = rbf(rbf(acc[r]) * inv_hc);
            t[(long long)(r0 + r) * N + n] = f2bf(silu_f(d));
        }
    }
}

__device__ __forceinline__ void unpack8(const uint4 u, float (&f)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

constexpr int HC_DOWN_DEC_WARPS = 2;   // warps per CTA (Rust: HC_DOWN_DEC_WARPS)
constexpr int HC_DOWN_DEC_DEPTH = 16;  // 16-byte weight loads in flight per lane

// Decode / verify fast path (1 <= M <= 8, K % 256 == 0): one warp per (column n, row r),
// warp w = blockIdx.x * HC_DOWN_DEC_WARPS + warp id -> n = w / M, r = w % M; grid
// ceil(N * M / HC_DOWN_DEC_WARPS), block 32 * HC_DOWN_DEC_WARPS.
// Lane l accumulates k0 = 8 l + 256 j (j ascending, i = 0..7) into one fp32 chain and the warp
// reduces it with warp_sum, exactly the per-output order of v0 (which ran the M chains of a
// column in one warp). Giving each chain its own warp keeps the per-warp instruction stream
// short (v0 slowed down ~linearly in M), and HC_DOWN_DEC_DEPTH loads per lane keep enough
// bytes in flight; the M - 1 re-reads of a weight row hit L2. Byte-identical to
// qwen4_hc_down_silu_decode_v0_bf16 (kbench: qwen4_hc_decode_kernels_match_v0_bitexact).
extern "C" __global__ void qwen4_hc_down_silu_decode_bf16(
    const bf16* __restrict__ normed, const bf16* __restrict__ down,
    bf16* __restrict__ t, int M, int N, int K, float inv_hc) {
    if (M <= 0 || M > 8) return;
    const int w = blockIdx.x * HC_DOWN_DEC_WARPS + (threadIdx.x >> 5);
    const int n = w / M, r = w % M;
    if (n >= N) return;
    const int lane = threadIdx.x & 31;
    const int kv = K >> 3;  // 16-byte vectors per row
    const uint4* wn = reinterpret_cast<const uint4*>(down + (long long)n * K) + lane;
    const uint4* xr = reinterpret_cast<const uint4*>(normed + (long long)r * K) + lane;
    float acc = 0.0f;
    int v0 = 0;
    for (; v0 + 32 * HC_DOWN_DEC_DEPTH <= kv; v0 += 32 * HC_DOWN_DEC_DEPTH) {
        uint4 wv[HC_DOWN_DEC_DEPTH];
#pragma unroll
        for (int u = 0; u < HC_DOWN_DEC_DEPTH; ++u) wv[u] = __ldg(wn + v0 + 32 * u);
#pragma unroll
        for (int u = 0; u < HC_DOWN_DEC_DEPTH; ++u) {
            float wf[8], xf[8];
            unpack8(wv[u], wf);
            unpack8(xr[v0 + 32 * u], xf);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(wf[i], xf[i], acc);
        }
    }
    for (; v0 < kv; v0 += 32) {
        float wf[8], xf[8];
        unpack8(__ldg(wn + v0), wf);
        unpack8(xr[v0], xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(wf[i], xf[i], acc);
    }
    const float sum = warp_sum(acc);
    if (lane == 0) {
        float d = rbf(rbf(sum) * inv_hc);
        t[(long long)r * N + n] = f2bf(silu_f(d));
    }
}

// v1 prefill path (N = 256, K = 8192, any M > 8): used for sub-slices under 320 rows, where the
// chain-tiled `qwen4_hc_down_silu_prefill_bf16` underfills the GPU, and as its byte-equality
// oracle and timing baseline.
// Barrier-free warp-dot tiling: each warp in a 4-warp CTA (block 128) computes
// 4 output columns x 8 rows (`acc[4][8]` = 32 accumulators, zero shared memory,
// zero `__syncthreads()` stalls, zero spills), raising FMA-to-load density 3x and
// cutting per-warp activation loads 4x while keeping exact per-lane k0 FMA order.
// grid (256 / 16, ceil(M / 8)), block 128.
extern "C" __global__ void qwen4_hc_down_silu_prefill_v1_bf16(
    const bf16* __restrict__ normed, const bf16* __restrict__ down,
    bf16* __restrict__ t, int M, float inv_hc) {
    constexpr int N = 256, K = 8192;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 4;
    const int r0 = blockIdx.y * 8;
    if (n0 >= N || r0 >= M) return;
    const int nr = min(8, M - r0);

    float acc[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[c][r] = 0.0f;
    }

    if (nr == 8) {
#pragma unroll 2
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            float wf[4][8];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                load8(down + (long long)(n0 + c) * K + k0, wf[c]);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float xf[8];
                load8(normed + (long long)(r0 + r) * K + k0, xf);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[c][r] = fmaf(wf[c][i], xf[i], acc[c][r]);
                }
            }
        }
    } else {
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            float wf[4][8];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                load8(down + (long long)(n0 + c) * K + k0, wf[c]);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < nr) {
                    float xf[8];
                    load8(normed + (long long)(r0 + r) * K + k0, xf);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[c][r] = fmaf(wf[c][i], xf[i], acc[c][r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float my_acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s = warp_sum(acc[c][r]);
            if (lane == r) my_acc = s;
        }
        if (lane < nr) {
            float d = rbf(rbf(my_acc) * inv_hc);
            t[(long long)(r0 + lane) * N + n0 + c] = f2bf(silu_f(d));
        }
    }
}

// Prefill path (N = 256, K = 8192, any M >= 1), bit-identical to the warp-dot kernels above.
// Those give output (r, n) as warp_sum over 32 lane partials, where partial l is the fmaf chain
// over k = l * 8 + 256 j + i (j = 0..31, i = 0..7, ascending) from 0.0f. warp_sum's xor
// butterfly (16, 8, 4, 2, 1) is a fixed balanced tree whose leaves, read in bit-reversed lane
// order, are adjacent pairs; float addition is commutative, so the same tree evaluated in any
// thread gives the same bits. This kernel therefore computes each lane partial ("chain") in
// its own thread and register-blocks over outputs instead of over lanes:
//   * warp b of a 4-warp CTA owns chains l = b + 4 m (m = 0..7), the subtree warp_sum forms
//     with its xor 16, 8, 4 steps; it walks m in bit-reversed order 0, 4, 2, 6, 1, 5, 3, 7
//     and folds the chain results as ((L0 + L1) + (L2 + L3)) + ((L4 + L5) + (L6 + L7));
//   * the xor 2, 1 steps are ((S0 + S2) + (S1 + S3)) across the four warps, through smem;
//   * each lane holds 8 rows x 4 columns of one chain and reads fp32 operands broadcast from
//     shared memory (one 16-byte k segment per row and chain per stage, converted once per
//     CTA, XOR-swizzled so the transposing stores are bank-conflict free).
// CTA tile 32 rows x 32 columns; stages of 8 k for 4 chains, register prefetch 2 stages ahead.
// grid (256 / 32, ceil(M / 32)), block 128.
__device__ __forceinline__ int hc_bitrev3(int p) { return ((p & 1) << 2) | (p & 2) | ((p >> 2) & 1); }

extern "C" __global__ void __launch_bounds__(128, 3) qwen4_hc_down_silu_prefill_bf16(
    const bf16* __restrict__ normed, const bf16* __restrict__ down,
    bf16* __restrict__ t, int M, float inv_hc) {
    constexpr int N = 256, K = 8192, BM = 32, BN = 32, TS = 8;
    constexpr int SPC = 32, STAGES = 8 * SPC;  // stages per chain, total stages
    __shared__ __align__(16) float xs[2][4][TS * 32];  // [buf][chain b][t][row ^ 8b]
    __shared__ __align__(16) float ws[2][4][TS * 32];  // [buf][chain b][t][col ^ 8b]
    __shared__ __align__(16) float hold[4][BM * BN];   // per-warp left subtree, then S_b

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rg = lane >> 3, cg = lane & 7;
    const int n0 = blockIdx.x * BN, r0 = blockIdx.y * BM;
    if (r0 >= M) return;

    // Loader role: thread -> (chain b, row / column) of every stage.
    const int lb = tid & 3, lr = tid >> 2;
    const bool row_ok = r0 + lr < M;
    const bf16* xsrc = normed + (long long)(row_ok ? r0 + lr : r0) * K + 8 * lb;
    const bf16* wsrc = down + (long long)(n0 + lr) * K + 8 * lb;
    const int sw = lr ^ (8 * lb);
    auto gload = [&](int g, uint4& px, uint4& pw) {
        const int k = 256 * (g % SPC) + 32 * hc_bitrev3(g / SPC);
        px = row_ok ? *reinterpret_cast<const uint4*>(xsrc + k) : make_uint4(0, 0, 0, 0);
        pw = *reinterpret_cast<const uint4*>(wsrc + k);
    };
    auto sstore = [&](int buf, const uint4& px, const uint4& pw) {
        const uint32_t wx[4] = {px.x, px.y, px.z, px.w};
        const uint32_t ww[4] = {pw.x, pw.y, pw.z, pw.w};
        float* xd = &xs[buf][lb][sw];
        float* wd = &ws[buf][lb][sw];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xd[(2 * i) * 32] = __uint_as_float(wx[i] << 16);
            xd[(2 * i + 1) * 32] = __uint_as_float(wx[i] & 0xFFFF0000u);
            wd[(2 * i) * 32] = __uint_as_float(ww[i] << 16);
            wd[(2 * i + 1) * 32] = __uint_as_float(ww[i] & 0xFFFF0000u);
        }
    };

    float acc[8][4];
    const int xo = (rg ^ warp) * 8, wo = (cg * 4) ^ (8 * warp);
    auto compute = [&](int buf) {
        const float* xb = &xs[buf][warp][xo];
        const float* wb = &ws[buf][warp][wo];
#pragma unroll
        for (int tt = 0; tt < TS; ++tt) {
            const float4 x0 = *reinterpret_cast<const float4*>(xb + tt * 32);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + tt * 32 + 4);
            const float4 w4 = *reinterpret_cast<const float4*>(wb + tt * 32);
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            const float wv[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(wv[c], xv[r], acc[r][c]);
        }
    };

    uint4 qx[2], qw[2];
    gload(0, qx[0], qw[0]);
    gload(1, qx[1], qw[1]);
    sstore(0, qx[0], qw[0]);
    __syncthreads();

    float B[8][4];
    // Leaf pairs q = 0..3: (L0, L1), (L2, L3), (L4, L5), (L6, L7).
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
        float P[8][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int p = 2 * q + h;
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
            for (int js = 0; js < SPC; js += 2) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    // Stage g sits in smem buffer u; register set u is free, set u ^ 1 holds g + 1.
                    const int g = p * SPC + js + u;
                    gload(min(g + 2, STAGES - 1), qx[u], qw[u]);
                    compute(u);
                    sstore(u ^ 1, qx[u ^ 1], qw[u ^ 1]);
                    __syncthreads();
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) P[r][c] = h == 0 ? acc[r][c] : P[r][c] + acc[r][c];
        }
        if (q == 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) hold[warp][(rg * 8 + r) * BN + cg * 4 + c] = B[r][c] + P[r][c];
        } else if (q == 3) {
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) B[r][c] = B[r][c] + P[r][c];
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) B[r][c] = P[r][c];
        }
    }
    // S_b = left + right subtree of warp b's eight chains.
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float* hp = &hold[warp][(rg * 8 + r) * BN + cg * 4 + c];
            *hp = *hp + B[r][c];
        }
    __syncthreads();
    for (int o = tid; o < BM * BN; o += 128) {
        const int r = o / BN, c = o % BN;
        if (r0 + r < M) {
            const float v = (hold[0][o] + hold[2][o]) + (hold[1][o] + hold[3][o]);
            const float d = rbf(rbf(v) * inv_hc);
            t[(long long)(r0 + r) * N + n0 + c] = f2bf(silu_f(d));
        }
    }
}

// Part 2: m = bf16(sigmoid(bf16(t . up^T))) [M, hc * H]; mixed = bf16(mean_s bf16(m * normed)).
// up [hc * H, L = 256]. Generic fallback: grid (H / 8, ceil(M / 8)), block 256.
extern "C" __global__ void qwen4_hc_up_mix_bf16(const bf16* __restrict__ t, const bf16* __restrict__ up,
                                                const bf16* __restrict__ normed, bf16* __restrict__ mixed, int M,
                                                int H, int L, int hc) {
    const int c = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8;
    if (c >= H || r0 >= M) return;
    const int nr = min(8, M - r0);
    const int lane = threadIdx.x & 31;
    float sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) sum[r] = 0.0f;
    for (int s = 0; s < hc; ++s) {
        float acc[8];
        warp_dot_rows<8>(up + (long long)(s * H + c) * L, t + (long long)r0 * L, L, nr, L, acc);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
                float m = rbf(sigmoid_f(rbf(acc[r])));
                float p = rbf(m * bf(normed[(long long)(r0 + r) * hc * H + s * H + c]));
                sum[r] += p;
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < nr; ++r) mixed[(long long)(r0 + r) * H + c] = f2bf(sum[r] / (float)hc);
    }
}

// Sum of v[j] over the 32 lanes for all 32 slots at once; lane l returns slot l. Level o pairs
// lane l with lane l ^ o and adds (own + partner) exactly as warp_sum does, but each lane keeps
// only the slots whose bit o matches its own lane bit o and ships the other half to its partner.
// Every slot therefore goes through the same pairing tree as warp_sum(v[j]) (fp32 addition is
// commutative, so own + partner on either side of a pair is the same value): bit-identical,
// with 31 shuffles instead of 32 x 5.
__device__ __forceinline__ float warp_sum_transpose32(float (&v)[32], int lane) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int j = 0; j < o; ++j) {
            const float send = hi ? v[j] : v[j + o];
            const float keep = hi ? v[j + o] : v[j];
            v[j] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, o);
        }
    }
    return v[0];
}

constexpr int HC_UP_DEC_COLS = 2;   // columns per warp (Rust: HC_UP_DEC_COLS)
constexpr int HC_UP_DEC_WARPS = 8;  // warps per CTA (Rust: HC_UP_DEC_WARPS)

// Decode / verify fast path (1 <= M <= 8, H = 2048, L = 256, HC = 4): grid
// (H / (HC_UP_DEC_COLS * HC_UP_DEC_WARPS)), block 32 * HC_UP_DEC_WARPS. `t[0..M, 256]` is staged
// once per CTA in shared memory; each warp issues all HC_UP_DEC_COLS x 4 stream weight loads up
// front. Per (row r, stream s) the dot is the same 8-FMA lane chain as v0 followed by the
// warp_sum tree (via warp_sum_transpose32, which lands dot (r, s) on lane 4 r + s like v0), and
// streams are added in the same order (((0 + p0) + p1) + p2) + p3. Byte-identical to
// qwen4_hc_up_mix_decode_v0_bf16 (kbench: qwen4_hc_decode_kernels_match_v0_bitexact).
extern "C" __global__ void qwen4_hc_up_mix_decode_bf16(
    const bf16* __restrict__ t, const bf16* __restrict__ up,
    const bf16* __restrict__ normed, bf16* __restrict__ mixed, int M) {
    constexpr int H = 2048, L = 256, HC = 4;
    __shared__ __align__(16) uint4 ts[8][32];

    if (M <= 0) return;
    const int nr = min(8, M);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = (blockIdx.x * HC_UP_DEC_WARPS + warp) * HC_UP_DEC_COLS;

    uint4 wv[HC_UP_DEC_COLS][HC];
#pragma unroll
    for (int cc = 0; cc < HC_UP_DEC_COLS; ++cc) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            wv[cc][s] = __ldcs(reinterpret_cast<const uint4*>(up + (long long)(s * H + c0 + cc) * L) + lane);
        }
    }
    for (int idx = threadIdx.x; idx < nr * 32; idx += 32 * HC_UP_DEC_WARPS) {
        ts[idx >> 5][idx & 31] = reinterpret_cast<const uint4*>(t)[idx];
    }
    const int r_lane = lane >> 2;
    const int s_lane = lane & 3;
    float nv[HC_UP_DEC_COLS];
#pragma unroll
    for (int cc = 0; cc < HC_UP_DEC_COLS; ++cc) {
        nv[cc] = r_lane < nr ? bf(normed[((long long)r_lane * HC + s_lane) * H + c0 + cc]) : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int cc = 0; cc < HC_UP_DEC_COLS; ++cc) {
        float v[32];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float xf[8];
            if (r < nr) load8(reinterpret_cast<const bf16*>(&ts[r][lane]), xf);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float wf[8];
                unpack8(wv[cc][s], wf);
                float dot = 0.0f;
                if (r < nr) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot = fmaf(wf[k], xf[k], dot);
                }
                v[r * HC + s] = dot;
            }
        }
        const float my_dot = warp_sum_transpose32(v, lane);
        float p = 0.0f;
        if (r_lane < nr) {
            const float gate = rbf(sigmoid_f(rbf(my_dot)));
            p = rbf(gate * nv[cc]);
        }
        const float p1 = __shfl_down_sync(0xFFFFFFFFu, p, 1);
        const float p2 = __shfl_down_sync(0xFFFFFFFFu, p, 2);
        const float p3 = __shfl_down_sync(0xFFFFFFFFu, p, 3);
        if (s_lane == 0 && r_lane < nr) {
            const float sum = (((0.0f + p) + p1) + p2) + p3;
            mixed[(long long)r_lane * H + c0 + cc] = f2bf(sum / float(HC));
        }
    }
}

// Frozen copies of the pre-Phase-4 decode HC kernels (commit 2ea931b).
// `qwen4_hc_down_silu_decode_v0_bf16` is the byte-equality oracle only.
// `qwen4_hc_up_mix_decode_v0_bf16` is that oracle for m >= 2, and the kernel
// `hc_up_mix_decode` launches when m == 1 (the 256-thread CTA is slower here).
extern "C" __global__ void qwen4_hc_down_silu_decode_v0_bf16(
    const bf16* __restrict__ normed, const bf16* __restrict__ down,
    bf16* __restrict__ t, int M, int N, int K, float inv_hc) {
    const int n = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (n >= N || M <= 0) return;
    const int nr = min(8, M);
    const int lane = threadIdx.x & 31;
    const bf16* wn = down + (long long)n * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
        float wf[8];
        load8(wn + k0, wf);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
                float xf[8];
                load8(normed + (long long)r * K + k0, xf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], xf[i], acc[r]);
            }
        }
    }
    float my_acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float s = warp_sum(acc[r]);
        if (lane == r) my_acc = s;
    }
    if (lane < nr) {
        float d = rbf(rbf(my_acc) * inv_hc);
        t[(long long)lane * N + n] = f2bf(silu_f(d));
    }
}

extern "C" __global__ void qwen4_hc_up_mix_decode_v0_bf16(
    const bf16* __restrict__ t, const bf16* __restrict__ up,
    const bf16* __restrict__ normed, bf16* __restrict__ mixed, int M) {
    constexpr int H = 2048, L = 256, HC = 4;
    __shared__ __align__(16) uint4 ts[8][32];

    if (M <= 0) return;
    const int nr = min(8, M);
    for (int idx = threadIdx.x; idx < nr * 32; idx += 128) {
        ts[idx >> 5][idx & 31] = reinterpret_cast<const uint4*>(t)[idx];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;

    float wf[HC][8];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        load8(up + (long long)(s * H + c) * L + lane * 8, wf[s]);
    }

    float my_dot = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < nr) {
            float xf[8];
            load8(reinterpret_cast<const bf16*>(&ts[r][lane]), xf);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) dot = fmaf(wf[s][k], xf[k], dot);
                dot = warp_sum(dot);
                if (lane == r * HC + s) my_dot = dot;
            }
        }
    }

    const int r_lane = lane >> 2;
    const int s_lane = lane & 3;
    float p = 0.0f;
    if (r_lane < nr) {
        const float gate = rbf(sigmoid_f(rbf(my_dot)));
        p = rbf(gate * bf(normed[((long long)r_lane * HC + s_lane) * H + c]));
    }
    const float p1 = __shfl_down_sync(0xFFFFFFFFu, p, 1);
    const float p2 = __shfl_down_sync(0xFFFFFFFFu, p, 2);
    const float p3 = __shfl_down_sync(0xFFFFFFFFu, p, 3);
    if (s_lane == 0 && r_lane < nr) {
        const float sum = (((0.0f + p) + p1) + p2) + p3;
        mixed[(long long)r_lane * H + c] = f2bf(sum / float(HC));
    }
}

// Prefill tiled fast path (H = 2048, L = 256, HC = 4, any M > 8):
// Each warp owns a column and reuses its four streams of weights across 32 rows.
// Reduce eight rows x four streams together so each lane writes a distinct dot.
// grid (H / 8, ceil(M / 32)), block 256.
extern "C" __global__ void qwen4_hc_up_mix_prefill_bf16(
    const bf16* __restrict__ t, const bf16* __restrict__ up,
    const bf16* __restrict__ normed, bf16* __restrict__ mixed, int M) {
    constexpr int H = 2048, L = 256, HC = 4, ROWS = 32, COLS = 8;
    __shared__ __align__(16) uint4 ts[ROWS][32];
    __shared__ float dots[HC][ROWS][COLS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = blockIdx.x * COLS;
    const int c = c0 + warp;
    const int r0 = blockIdx.y * ROWS;
    if (r0 >= M) return;
    const int nr = min(ROWS, M - r0);

    for (int r = warp; r < ROWS; r += 8) {
        ts[r][lane] = r < nr ? *reinterpret_cast<const uint4*>(t + (long long)(r0 + r) * L + lane * 8)
                             : make_uint4(0, 0, 0, 0);
    }

    float weights[HC][8];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        load8(up + (long long)(s * H + c) * L + lane * 8, weights[s]);
    }
    __syncthreads();

    for (int base = 0; base < nr; base += 8) {
        float partial[HC * 8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float input[8];
            load8(reinterpret_cast<const bf16*>(&ts[base + r][lane]), input);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) dot = fmaf(weights[s][k], input[k], dot);
                partial[s * 8 + r] = dot;
            }
        }
        // Same XOR partners and FP32 addition order as warp_sum. At each step
        // keep the half matching this lane's bit and send the other half to
        // its partner. After five steps lane s*8+r owns just that dot.
#pragma unroll
        for (int bit = 16; bit > 0; bit >>= 1) {
#pragma unroll
            for (int i = 0; i < bit; ++i) {
                const float lo = partial[i], hi = partial[i + bit];
                const float send = (lane & bit) ? lo : hi;
                partial[i] = ((lane & bit) ? hi : lo) + __shfl_xor_sync(0xFFFFFFFFu, send, bit);
            }
        }
        dots[lane / 8][base + lane % 8][warp] = partial[0];
    }
    __syncthreads();

    const int er = threadIdx.x >> 3;
    const int col = threadIdx.x & 7;
    if (er < nr) {
        const long long row = r0 + er;
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float gate = rbf(sigmoid_f(rbf(dots[s][er][col])));
            sum += rbf(gate * bf(normed[(row * HC + s) * H + c0 + col]));
        }
        mixed[row * H + c0 + col] = f2bf(sum / float(HC));
    }
}

// =======================================================================================
// 4.3 Hyper-connection combine (in place):
//   inj[s] = bf16(2 * bf16(sigmoid(bf16(bf16(normed . inject[s]) / hc))))
//   x[s*H + c] = bf16(x + bf16(out[c] * inj[s])).
// grid M, block 256. hc must be 4.
// =======================================================================================
extern "C" __global__ void qwen4_hc_combine_bf16(bf16* __restrict__ x, const bf16* __restrict__ normed,
                                                 const bf16* __restrict__ block_out, const bf16* __restrict__ inject,
                                                 int M, int H, float inv_hc) {
    __shared__ float red[32 * 4];
    const int r = blockIdx.x;
    if (r >= M) return;
    const int W = 4 * H;
    const bf16* nr = normed + (long long)r * W;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = threadIdx.x * 8; k0 < W; k0 += blockDim.x * 8) {
        float nf[8];
        load8(nr + k0, nf);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float wf[8];
            load8(inject + (long long)s * W + k0, wf);
#pragma unroll
            for (int i = 0; i < 8; ++i) d[s] = fmaf(nf[i], wf[i], d[s]);
        }
    }
    block_sum_n<4>(d, red);
    float inj[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) inj[s] = rbf(2.0f * rbf(sigmoid_f(rbf(rbf(d[s]) * inv_hc))));
    bf16* xr = x + (long long)r * W;
    const bf16* o = block_out + (long long)r * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float ov = bf(o[c]);
#pragma unroll
        for (int s = 0; s < 4; ++s) xr[s * H + c] = f2bf(bf(xr[s * H + c]) + rbf(ov * inj[s]));
    }
}

// Fused Hyper-Connection combine + next sub-layer grouped (1 + w) RMSNorm (H = 2048, hc = 4):
// Updates `x` in place and holds the rounded BF16 values in 32 registers across one 4-stream
// block reduction to emit `normed_out` directly (safe when `normed_out == normed_in`),
// eliminating 79 of 81 global `x` re-reads and 79 kernel launches per forward pass while
// matching `qwen4_hc_combine_bf16` + `qwen4_rmsnorm_1pw_grouped_bf16` bit-for-bit.
// grid M, block 256.
extern "C" __global__ void qwen4_hc_combine_rmsnorm_bf16(
    bf16* __restrict__ x, const bf16* __restrict__ normed_in,
    const bf16* __restrict__ block_out, const bf16* __restrict__ inject,
    const bf16* __restrict__ norm_w, int w_len, bf16* __restrict__ normed_out,
    int M, float inv_hc, float eps) {
    constexpr int H = 2048, W = 4 * H;
    __shared__ float red[32 * 4];
    const int r = blockIdx.x;
    if (r >= M) return;
    const bf16* nr = normed_in + (long long)r * W;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = threadIdx.x * 8; k0 < W; k0 += 256 * 8) {
        float nf[8];
        load8(nr + k0, nf);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float wf[8];
            load8(inject + (long long)s * W + k0, wf);
#pragma unroll
            for (int i = 0; i < 8; ++i) d[s] = fmaf(nf[i], wf[i], d[s]);
        }
    }
    block_sum_n<4>(d, red);
    float inj[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) inj[s] = rbf(2.0f * rbf(sigmoid_f(rbf(rbf(d[s]) * inv_hc))));

    bf16* xr = x + (long long)r * W;
    const bf16* o = block_out + (long long)r * H;
    float xv[4][8];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = threadIdx.x + j * 256;
        const float ov = bf(o[c]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const bf16 xb = f2bf(bf(xr[s * H + c]) + rbf(ov * inj[s]));
            xr[s * H + c] = xb;
            const float v = bf(xb);
            xv[s][j] = v;
            ss[s] = fmaf(v, v, ss[s]);
        }
    }
    block_sum_n<4>(ss, red);
    float inv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) inv[s] = rsqrtf(ss[s] / float(H) + eps);

    bf16* yn = normed_out + (long long)r * W;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = threadIdx.x + j * 256;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int wc = (s * H + c) % w_len;
            yn[s * H + c] = f2bf((xv[s][j] * inv[s]) * (1.0f + bf(norm_w[wc])));
        }
    }
}

// =======================================================================================
// 4.4 PLE n-gram hash + scaled FP8 or unscaled BF16 gather.
// Token history: full = hist[0], hist[1], ids[0..M) (hist[1] is the newest committed id).
// For row t: tok0 = ids[t], tok1 = full[t+1], tok2 = (tok1 == eos) ? eos : full[t].
// (An eos in the window ends the segment; substituting eos for an eos is a no-op, so only
// tok2 needs the check.) Bigram heads 0..7: tok0*m0 ^ tok1*m1; trigram heads 8..15 add
// ^ tok2*m2 (int64 wrap-around). row = (key mod vocab[h]) + offset[h], non-negative.
// BF16 rows are copied verbatim; E4M3 rows are multiplied by weight_scale.
// CTA 0 handles rows 0 and 1 (the only rows that read `hist`), CTA b >= 1 handles row b+1,
// so CTA 0 can update `hist` after its reads when `commit` != 0. grid max(M - 1, 1),
// block 256 (16 heads x 16 threads x 8 bytes).
// =======================================================================================
__device__ __forceinline__ void ple_row(int t, uint32_t h0, uint32_t h1, const int* __restrict__ ids, int eos,
                                        const long long* __restrict__ mult, const long long* __restrict__ vocab,
                                        const long long* __restrict__ offs,
                                        const unsigned long long* __restrict__ shard_ptrs, long long shard_rows,
                                        float scale, int is_bf16, long long* __restrict__ row_ids, bf16* __restrict__ emb,
                                        int heads, int head_dim, int ngram_heads) {
    const int h = threadIdx.x / 16, sub = threadIdx.x % 16;
    if (h >= heads) return;
    auto full = [&](int i) -> long long { return i == 0 ? (long long)h0 : (i == 1 ? (long long)h1 : (long long)ids[i - 2]); };
    const long long t0 = ids[t];
    const long long t1 = full(t + 1);
    const long long t2 = (t1 == (long long)eos) ? (long long)eos : full(t);
    unsigned long long key = (unsigned long long)t0 * (unsigned long long)mult[0];
    key ^= (unsigned long long)t1 * (unsigned long long)mult[1];
    if (h >= ngram_heads) key ^= (unsigned long long)t2 * (unsigned long long)mult[2];
    const long long vs = vocab[h];
    long long rem = ((long long)key) % vs;
    if (rem < 0) rem += vs;
    const long long row = rem + offs[h];
    if (row_ids && sub == 0) row_ids[(long long)t * heads + h] = row;
    const long long shard = row / shard_rows;
    const long long local = row - shard * shard_rows;
    bf16* dst = emb + (long long)t * heads * head_dim + h * head_dim;
    if (is_bf16) {
        const bf16* src = reinterpret_cast<const bf16*>(shard_ptrs[shard]) + local * head_dim;
        reinterpret_cast<uint4*>(dst)[sub] = reinterpret_cast<const uint4*>(src)[sub];
        return;
    }
    const uint8_t* src = reinterpret_cast<const uint8_t*>(shard_ptrs[shard]) + local * head_dim;
    for (int j = sub * 8; j < head_dim; j += 128) {
        uint2 u = *reinterpret_cast<const uint2*>(src + j);
        uint8_t b[8];
        *reinterpret_cast<uint2*>(b) = u;
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t lo = f2bf(fp8_e4m3_to_f32(b[2 * i]) * scale);
            uint32_t hi = f2bf(fp8_e4m3_to_f32(b[2 * i + 1]) * scale);
            o[i] = lo | (hi << 16);
        }
        *reinterpret_cast<uint4*>(dst + j) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

extern "C" __global__ void qwen4_ple_hash_gather(
    uint32_t* __restrict__ hist, const int* __restrict__ ids, int M, int eos, const long long* __restrict__ mult,
    const long long* __restrict__ vocab, const long long* __restrict__ offs,
    const unsigned long long* __restrict__ shard_ptrs, long long shard_rows, float scale, int is_bf16, long long* __restrict__ row_ids,
    bf16* __restrict__ emb, int commit) {
    const int heads = 16, head_dim = 128, ngram_heads = 8;
    const uint32_t h0 = hist[0], h1 = hist[1];
    if (blockIdx.x == 0) {
        if (M > 0) ple_row(0, h0, h1, ids, eos, mult, vocab, offs, shard_ptrs, shard_rows, scale, is_bf16, row_ids, emb, heads, head_dim, ngram_heads);
        if (M > 1) ple_row(1, h0, h1, ids, eos, mult, vocab, offs, shard_ptrs, shard_rows, scale, is_bf16, row_ids, emb, heads, head_dim, ngram_heads);
        __syncthreads();
        if (commit && threadIdx.x == 0 && M > 0) {
            hist[0] = M >= 2 ? (uint32_t)ids[M - 2] : h1;
            hist[1] = (uint32_t)ids[M - 1];
        }
    } else {
        const int t = blockIdx.x + 1;
        if (t < M) ple_row(t, h0, h1, ids, eos, mult, vocab, offs, shard_ptrs, shard_rows, scale, is_bf16, row_ids, emb, heads, head_dim, ngram_heads);
    }
}

// =======================================================================================
// 4.4 PLE gate + norm (per row, all 4 streams):
//   g_s  = bf16(sum_c bf16(k[s,c] q[s,c])); g_s = bf16(g_s / sqrt(H));
//   g_s  = sign(g_s) * bf16(sqrt(bf16(max(|g_s|, 1e-6))))              -> gate_out (f32)
//   gated[s, c] = bf16(bf16(sigmoid(g_s)) * v[c])
//   n = RMSNorm_(1+w), group H (gated)                                  -> n_out
// q_normed, k_normed [M, 4H]; v [M, H]. grid M, block 256. H = 2048.
// =======================================================================================
#define PLE_H 2048
#define PLE_PER (PLE_H / 256)
__device__ __forceinline__ float ple_gated(float g, float v) { return rbf(rbf(sigmoid_f(g)) * v); }

extern "C" __global__ void qwen4_ple_gate_norm_bf16(const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                                                    const bf16* __restrict__ v, const bf16* __restrict__ norm_conv_w,
                                                    float* __restrict__ gate_out, bf16* __restrict__ n_out, int M,
                                                    float eps) {
    __shared__ float red[32 * 4];
    const int r = blockIdx.x;
    if (r >= M || blockDim.x != 256) return;
    const int W = 4 * PLE_H;
    const bf16* q = qn + (long long)r * W;
    const bf16* k = kn + (long long)r * W;
    const int c0 = threadIdx.x * PLE_PER;
    float d[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float qf[8], kf[8];
        load8(q + s * PLE_H + c0, qf);
        load8(k + s * PLE_H + c0, kf);
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += rbf(kf[i] * qf[i]);
        d[s] = a;
    }
    block_sum_n<4>(d, red);
    float g[4];
    const float sqrt_h = 45.254833995939045f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float gb = rbf(rbf(d[s]) / sqrt_h);
        float mag = rbf(sqrtf(rbf(fmaxf(fabsf(gb), 1e-6f))));
        g[s] = gb > 0.0f ? mag : (gb < 0.0f ? -mag : 0.0f);
    }
    if (gate_out && threadIdx.x < 4) gate_out[r * 4 + threadIdx.x] = g[threadIdx.x];
    float vf[8];
    load8(v + (long long)r * PLE_H + c0, vf);
    float gt[4][8];
    float ss[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        ss[s] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            gt[s][i] = ple_gated(g[s], vf[i]);
            ss[s] = fmaf(gt[s][i], gt[s][i], ss[s]);
        }
    }
    block_sum_n<4>(ss, red);
    bf16* no = n_out + (long long)r * W;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float inv = rsqrtf(ss[s] / (float)PLE_H + eps);
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = s * PLE_H + c0 + 2 * i;
            uint32_t lo = f2bf((gt[s][2 * i] * inv) * (1.0f + bf(norm_conv_w[c])));
            uint32_t hi = f2bf((gt[s][2 * i + 1] * inv) * (1.0f + bf(norm_conv_w[c + 1])));
            o[i] = lo | (hi << 16);
        }
        *reinterpret_cast<uint4*>(no + s * PLE_H + c0) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// =======================================================================================
// Causal depthwise conv over [state (SL rows) ++ in (M rows)], k = 4, dilation DIL,
// SL = 3 * DIL: out[t] = bf16(sum_j w[c, j] * full[t + j*DIL]). Thread = channel, CTA row
// block of CONV_RB rows (>= SL, so only row block 0 reads the state). With `commit`,
// row-block-0 threads rewrite their channel's state as full[n .. n + SL) after reading it.
// =======================================================================================
#define CONV_RB 16

template <int DIL>
struct ConvCtx {
    static constexpr int SL = 3 * DIL;
    float st[SL];
};

template <int DIL>
__device__ __forceinline__ void conv_load_state(ConvCtx<DIL>& cx, const bf16* state, int C, int c) {
#pragma unroll
    for (int i = 0; i < ConvCtx<DIL>::SL; ++i) cx.st[i] = bf(state[(long long)i * C + c]);
}

template <int DIL>
__device__ __forceinline__ float conv_full(const ConvCtx<DIL>& cx, const bf16* in, int C, int c, int i) {
    constexpr int SL = ConvCtx<DIL>::SL;
    if (i < SL) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < SL; ++j)
            if (j == i) v = cx.st[j];
        return v;
    }
    return bf(in[(long long)(i - SL) * C + c]);
}

template <int DIL>
__device__ __forceinline__ float conv_at(const ConvCtx<DIL>& cx, const bf16* in, int C, int c, int t,
                                         const float (&w)[4]) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc = fmaf(w[j], conv_full<DIL>(cx, in, C, c, t + j * DIL), acc);
    return rbf(acc);
}

template <int DIL>
__device__ __forceinline__ void conv_commit(const ConvCtx<DIL>& cx, bf16* state, const bf16* in, int C, int c, int n) {
    constexpr int SL = ConvCtx<DIL>::SL;
    float nv[SL];
#pragma unroll
    for (int i = 0; i < SL; ++i) nv[i] = conv_full<DIL>(cx, in, C, c, n + i);
#pragma unroll
    for (int i = 0; i < SL; ++i) state[(long long)i * C + c] = f2bf(nv[i]);
}

// DeltaNet: out = bf16(silu(conv)), k = 4, dilation 1, state [3, C] of pre-conv rows.
// grid (C / 256, ceil(M / CONV_RB)), block 256.
extern "C" __global__ void qwen4_deltanet_conv_silu_bf16(const bf16* __restrict__ in, bf16* __restrict__ out,
                                                         bf16* __restrict__ state, const bf16* __restrict__ w,
                                                         int M, int C, int commit, int n_host,
                                                         const int* __restrict__ d_n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    ConvCtx<1> cx = {};
    if (blockIdx.y == 0) conv_load_state<1>(cx, state, C, c);
    float wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = bf(w[(long long)c * 4 + j]);
    const int t0 = blockIdx.y * CONV_RB;
    for (int t = t0; t < min(M, t0 + CONV_RB); ++t)
        out[(long long)t * C + c] = f2bf(silu_f(conv_at<1>(cx, in, C, c, t, wf)));
    if (commit && blockIdx.y == 0) {
        const int n = resolve_n(n_host, d_n);
        if (n > 0) conv_commit<1>(cx, state, in, C, c, n);
    }
}

// Commit-only for the DeltaNet conv state (after a non-committing verify).
// grid C / 256, block 256.
extern "C" __global__ void qwen4_deltanet_conv_commit_bf16(bf16* __restrict__ state, const bf16* __restrict__ in,
                                                           int C, int n_host, const int* __restrict__ d_n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = resolve_n(n_host, d_n);
    if (n <= 0) return;
    ConvCtx<1> cx;
    conv_load_state<1>(cx, state, C, c);
    conv_commit<1>(cx, state, in, C, c, n);
}

// PLE conv + residual add: c = bf16(silu(conv_{k4,d3}([state ++ n]))),
// out = bf16(gated + c) (gated recomputed from gate and v), x = bf16(x + out).
// grid (4H / 256, ceil(M / CONV_RB)), block 256.
extern "C" __global__ void qwen4_ple_conv_add_bf16(bf16* __restrict__ x, const bf16* __restrict__ v,
                                                   const float* __restrict__ gate, const bf16* __restrict__ n_rows,
                                                   bf16* __restrict__ conv_state, const bf16* __restrict__ conv_w,
                                                   bf16* __restrict__ ple_out, int M, int commit, int n_host,
                                                   const int* __restrict__ d_n) {
    const int C = 4 * PLE_H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int s = c / PLE_H, cc = c % PLE_H;
    ConvCtx<3> cx = {};
    if (blockIdx.y == 0) conv_load_state<3>(cx, conv_state, C, c);
    float wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = bf(conv_w[(long long)c * 4 + j]);
    const int t0 = blockIdx.y * CONV_RB;
    for (int t = t0; t < min(M, t0 + CONV_RB); ++t) {
        const float cv = rbf(silu_f(conv_at<3>(cx, n_rows, C, c, t, wf)));
        const float gd = ple_gated(gate[t * 4 + s], bf(v[(long long)t * PLE_H + cc]));
        const float o = rbf(gd + cv);
        if (ple_out) ple_out[(long long)t * C + c] = f2bf(o);
        x[(long long)t * C + c] = f2bf(bf(x[(long long)t * C + c]) + o);
    }
    if (commit && blockIdx.y == 0) {
        const int n = resolve_n(n_host, d_n);
        if (n > 0) conv_commit<3>(cx, conv_state, n_rows, C, c, n);
    }
}

// PLE commit after a non-committing verify: hist <- (hist ++ ids)[n .. n + 2],
// conv_state <- ([state ++ n_rows])[n .. n + 9]. grid 4H / 256, block 256.
extern "C" __global__ void qwen4_ple_commit_state(uint32_t* __restrict__ hist, bf16* __restrict__ conv_state,
                                                  const int* __restrict__ ids, const bf16* __restrict__ n_rows,
                                                  int n_host, const int* __restrict__ d_n) {
    const int C = 4 * PLE_H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = resolve_n(n_host, d_n);
    if (n <= 0 || c >= C) return;
    if (c == 0) {
        const uint32_t h1 = hist[1];
        hist[0] = n >= 2 ? (uint32_t)ids[n - 2] : h1;
        hist[1] = (uint32_t)ids[n - 1];
    }
    ConvCtx<3> cx;
    conv_load_state<3>(cx, conv_state, C, c);
    conv_commit<3>(cx, conv_state, n_rows, C, c, n);
}

// =======================================================================================
// 4.5 Gated DeltaNet, per-token recurrent form (decode / verify / commit).
// qkv: post-conv [M, ld_qkv] with q at 0, k at 16*128, v at 32*128; a, b [M, ld_ab] (32
// heads). state [32][128 (dk)][128 (dv)] fp32. One CTA per V head (QK head = v / 2),
// 256 threads: thread (j = tid >> 1, half = tid & 1) keeps S[half*64 .. +64][j] in
// registers for all tokens. Steps (HF torch_recurrent_gated_delta_rule):
//   S *= exp(g); kv = S^T k; delta = (v - kv) * beta; S += k delta^T; o = S^T q.
// q, k: l2norm (eps 1e-6) in fp32, q / sqrt(128). g = -exp(A_log) * softplus(a + dt_bias),
// beta = bf16(sigmoid(b)).
// n_steps = write_state ? resolve(n_host, d_n) : M. Outputs (if o) for steps < n_steps.
// write_state = 0: verify (state untouched). write_state = 1 with o: in-place decode.
// write_state = 1 without o: commit replay of the first n accepted tokens.
// =======================================================================================
#define DN_HK 16
#define DN_HV 32
#define DN_D 128

__device__ __forceinline__ void dn_gate_beta(const bf16* a, const bf16* b, const bf16* A_log, const bf16* dt_bias,
                                             int h, float& g, float& beta) {
    const float af = bf(a[h]);
    g = -expf(bf(A_log[h])) * softplus_f(af + bf(dt_bias[h]));
    beta = rbf(sigmoid_f(bf(b[h])));
}

extern "C" __global__ void __launch_bounds__(256) qwen4_deltanet_recurrent_m8(
    const bf16* __restrict__ qkv, int ld_qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, int ld_ab,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, float* __restrict__ state,
    bf16* __restrict__ o, int M, int write_state, int n_host, const int* __restrict__ d_n) {
    __shared__ float sq[DN_D], sk[DN_D], sv[DN_D];
    __shared__ float sgb[2];
    const int h = blockIdx.x, hk = h / 2;
    const int tid = threadIdx.x, j = tid >> 1, half = tid & 1, lane = tid & 31, wid = tid >> 5;
    const int n_steps = write_state ? min(resolve_n(n_host, d_n), M) : M;
    if (n_steps <= 0) return;
    float* st = state + (long long)h * DN_D * DN_D;
    float S[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = st[(half * 64 + i) * DN_D + j];
    const float inv_sqrt_d = 11.313708498984761f;
    for (int t = 0; t < n_steps; ++t) {
        const bf16* row = qkv + (long long)t * ld_qkv;
        if (wid < 2) {
            const bf16* src = row + (wid == 0 ? 0 : DN_HK * DN_D) + hk * DN_D;
            float f[4];
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = bf(src[lane * 4 + i]);
                ss = fmaf(f[i], f[i], ss);
            }
            ss = warp_sum(ss);
            const float r = rsqrtf(ss + 1e-6f);
            float* dst = wid == 0 ? sq : sk;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = wid == 0 ? (f[i] * r) / inv_sqrt_d : f[i] * r;
        } else if (wid < 6) {
            const int c = (wid - 2) * 32 + lane;
            sv[c] = bf(row[2 * DN_HK * DN_D + h * DN_D + c]);
        } else if (tid == 192) {
            float g, beta;
            dn_gate_beta(a + (long long)t * ld_ab, b + (long long)t * ld_ab, A_log, dt_bias, h, g, beta);
            sgb[0] = expf(g);
            sgb[1] = beta;
        }
        __syncthreads();
        const float eg = sgb[0], beta = sgb[1];
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            S[i] *= eg;
            kv = fmaf(S[i], sk[half * 64 + i], kv);
        }
        kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1);
        const float delta = (sv[j] - kv) * beta;
        float out = 0.0f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            S[i] = fmaf(sk[half * 64 + i], delta, S[i]);
            out = fmaf(S[i], sq[half * 64 + i], out);
        }
        out += __shfl_xor_sync(0xFFFFFFFFu, out, 1);
        if (o && half == 0) o[((long long)t * DN_HV + h) * DN_D + j] = f2bf(out);
        __syncthreads();
    }
    if (write_state) {
#pragma unroll
        for (int i = 0; i < 64; ++i) st[(half * 64 + i) * DN_D + j] = S[i];
    }
}

// =======================================================================================
// 4.5 Gated DeltaNet, chunked prefill (chunk 64, HF torch_chunk_gated_delta_rule):
// per chunk, with qn = l2norm(q) * 128^-0.5, kn = l2norm(k), cum = cumsum(g),
//   L[i][j]  = (kn_i beta_i . kn_j) exp(cum_i - cum_j)     (i > j)      UT matrix
//   In[i][j] = (qn_i . kn_j) exp(cum_i - cum_j)            (i >= j)
//   vn = (I + L)^-1 (v beta - (kn beta exp(cum)) S)        (forward substitution)
//   o  = (qn exp(cum)) S + In vn
//   S  = S exp(cum_last) + (kn exp(cum_last - cum))^T vn
// vn uses (I+L)^-1 (v_beta - dkb S) = new_v - k_cum S (the same quantity, one solve).
// grid (32 V heads, 128 / DNP_SL value slices), block 256, dynamic smem DNP_SMEM.
// The state columns are independent, so each CTA owns a 32-column slice of S.
// =======================================================================================
// D (16x8 fp32) += A (16x16 bf16, row) * B (16x8 bf16, col).
__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#define DNP_C 64
#define DNP_SL 32
#define DNP_KS 136  // bf16 row stride of the q/k tiles and the S^T hi / lo tiles (conflict-free)
#define DNP_MS 65   // fp32 row stride of L / In
#define DNP_SS 33   // fp32 row stride of U
#define DNP_US 72   // bf16 row stride of the (kf U)^T hi / lo tiles
#define DNP_SMEM (2 * DNP_C * DNP_KS * 2 + 6 * DNP_C * 4 + 2 * DNP_C * DNP_MS * 4 + 2 * DNP_SL * DNP_KS * 2 + DNP_C * DNP_SS * 4)

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// fp32 -> bf16 hi + bf16 lo (hi + lo carries ~16 mantissa bits; products against exact
// bf16 operands accumulate in fp32 on the tensor cores).
__device__ __forceinline__ void split_bf16(float v, bf16& hi, bf16& lo) {
    hi = f2bf(v);
    lo = f2bf(v - bf(hi));
}

// Tensor-core layout: the CTA's state slice S[d][c] (128 x 32) lives in fp32 MMA
// accumulators (warp w: rows 16 w .. 16 w + 15, all 4 column tiles) and is mirrored after
// every update as split-bf16 S^T tiles (B operand of Kr S / Qr S). The state update
// S = S exp(cl) + Kr^T (kf U) runs on ldmatrix.trans fragments of Kr against the split
// (kf U)^T tiles (aliasing Qr, which is dead after the Kr S / Qr S products).
template<bool FAST>
__device__ __forceinline__ void wy_chunk64(
    const bf16* __restrict__ qkv, int ld_qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, int ld_ab,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, float* __restrict__ state,
    bf16* __restrict__ o, int M) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* Kr = reinterpret_cast<bf16*>(smem);
    bf16* Qr = Kr + DNP_C * DNP_KS;
    float* rk = reinterpret_cast<float*>(Qr + DNP_C * DNP_KS);
    float* rq = rk + DNP_C;
    float* bt = rq + DNP_C;
    float* cm = bt + DNP_C;
    float* kf = cm + DNP_C;   // rk_i * exp(cum_last - cum_i)
    float* uf = kf + DNP_C;   // beta_i * exp(cum_i) * rk_i
    float* Lm = uf + DNP_C;
    float* In = Lm + DNP_C * DNP_MS;
    bf16* Sh = reinterpret_cast<bf16*>(In + DNP_C * DNP_MS);  // S^T hi [32][DNP_KS]
    bf16* Sl = Sh + DNP_SL * DNP_KS;                            // S^T lo
    float* U = reinterpret_cast<float*>(Sl + DNP_SL * DNP_KS);
    bf16* Uh = Qr;                     // (kf U)^T hi [32][DNP_US] (aliases Qr)
    bf16* Ul = Qr + DNP_SL * DNP_US;   // (kf U)^T lo

    const int h = blockIdx.x, hk = h / 2, c0 = blockIdx.y * DNP_SL;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, gid = lane >> 2, tq = lane & 3;
    const float qscale = 0.08838834764831845f;  // 128 ** -0.5
    float* st = state + (long long)h * DN_D * DN_D;
    // state accumulators: Sacc[ct][q] = S[16 wid + gid + 8 (q >> 1)][8 ct + 2 tq + (q & 1)]
    float Sacc[4][4];
    auto mirror_state = [&]() {
#pragma unroll
        for (int ct = 0; ct < 4; ++ct)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int d = 16 * wid + gid + 8 * (q >> 1), c = 8 * ct + 2 * tq + (q & 1);
                bf16 hi, lo;
                split_bf16(Sacc[ct][q], hi, lo);
                Sh[c * DNP_KS + d] = hi;
                Sl[c * DNP_KS + d] = lo;
            }
    };
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int d = 16 * wid + gid + 8 * (q >> 1), c = 8 * ct + 2 * tq + (q & 1);
            Sacc[ct][q] = st[d * DN_D + c0 + c];
        }
    mirror_state();
    const int n_chunks = (M + DNP_C - 1) / DNP_C;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base = ch * DNP_C;
        __syncthreads();
        // --- load raw q / k rows (zero padded) and v * beta slice
        for (int i = tid; i < DNP_C * 16; i += 256) {
            const int r = i / 16, seg = i % 16;
            uint4 kq = make_uint4(0, 0, 0, 0), qq = make_uint4(0, 0, 0, 0);
            if (base + r < M) {
                const bf16* row = qkv + (long long)(base + r) * ld_qkv;
                qq = *reinterpret_cast<const uint4*>(row + hk * DN_D + seg * 8);
                kq = *reinterpret_cast<const uint4*>(row + DN_HK * DN_D + hk * DN_D + seg * 8);
            }
            *reinterpret_cast<uint4*>(Kr + r * DNP_KS + seg * 8) = kq;
            *reinterpret_cast<uint4*>(Qr + r * DNP_KS + seg * 8) = qq;
        }
        if (tid < DNP_C) {
            const int t = base + tid;
            float g = 0.0f, beta = 0.0f;
            if (t < M) dn_gate_beta(a + (long long)t * ld_ab, b + (long long)t * ld_ab, A_log, dt_bias, h, g, beta);
            bt[tid] = beta;
            cm[tid] = g;
        }
        __syncthreads();
        if (wid == 0) {  // inclusive cumsum of g over the chunk (warp scan, 2 per lane)
            float lo = cm[lane], hi = cm[lane + 32];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float yl = __shfl_up_sync(0xFFFFFFFFu, lo, o), yh = __shfl_up_sync(0xFFFFFFFFu, hi, o);
                if (lane >= o) {
                    lo += yl;
                    hi += yh;
                }
            }
            hi += __shfl_sync(0xFFFFFFFFu, lo, 31);
            cm[lane] = lo;
            cm[lane + 32] = hi;
        }
        // l2 norms: warp w handles rows w, w + 8, ...
        for (int r = wid; r < DNP_C; r += 8) {
            float sk2 = 0.0f, sq2 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float kv = bf(Kr[r * DNP_KS + lane * 4 + i]);
                const float qv = bf(Qr[r * DNP_KS + lane * 4 + i]);
                sk2 = fmaf(kv, kv, sk2);
                sq2 = fmaf(qv, qv, sq2);
            }
            sk2 = warp_sum(sk2);
            sq2 = warp_sum(sq2);
            if (lane == 0) {
                rk[r] = rsqrtf(sk2 + 1e-6f);
                rq[r] = rsqrtf(sq2 + 1e-6f);
            }
        }
        __syncthreads();
        const float cl = cm[DNP_C - 1];
        if (tid < DNP_C) {
            kf[tid] = rk[tid] * expf(cl - cm[tid]);
            uf[tid] = bt[tid] * expf(cm[tid]) * rk[tid];
        }
        // v * beta into U
        for (int i = tid; i < DNP_C * DNP_SL; i += 256) {
            const int r = i / DNP_SL, c = i % DNP_SL;
            float vv = 0.0f;
            if (base + r < M) vv = bf(qkv[(long long)(base + r) * ld_qkv + 2 * DN_HK * DN_D + h * DN_D + c0 + c]);
            U[r * DNP_SS + c] = vv * bt[r];
        }
        const uint32_t* K32 = reinterpret_cast<const uint32_t*>(Kr);
        const uint32_t* Q32 = reinterpret_cast<const uint32_t*>(Qr);
        // --- Gram matrices on BF16 tensor cores (raw bf16 q / k are exact, fp32 accumulate):
        // warp w owns row tile w / 2 (16 rows) and column tiles 4 (w % 2) .. + 3 (8 cols each).
        {
            const int rt = wid >> 1, ct0 = (wid & 1) * 4;
            float kk[4][4], qk[4][4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int q = 0; q < 4; ++q) kk[t][q] = qk[t][q] = 0.0f;
            const int ra = (rt * 16 + gid) * (DNP_KS / 2), rb = (rt * 16 + gid + 8) * (DNP_KS / 2);
#pragma unroll
            for (int ks = 0; ks < DN_D / 16; ++ks) {
                // Alternate the two halves of the K dimension in the FAST Gram MMA.
                const int tile = FAST ? (ks / 2 + (ks % 2) * 4) : ks;
                const int kw = tile * 8 + tq;
                const uint32_t ak[4] = {K32[ra + kw], K32[rb + kw], K32[ra + kw + 4], K32[rb + kw + 4]};
                const uint32_t aq[4] = {Q32[ra + kw], Q32[rb + kw], Q32[ra + kw + 4], Q32[rb + kw + 4]};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int nb = ((ct0 + t) * 8 + gid) * (DNP_KS / 2);
                    const uint32_t b0 = K32[nb + kw], b1 = K32[nb + kw + 4];
                    mma_bf16_16816(kk[t], ak, b0, b1);
                    mma_bf16_16816(qk[t], aq, b0, b1);
                }
            }
            __syncthreads();  // cm / rk / rq / bt visible (written before the previous barrier)
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int i = rt * 16 + gid + 8 * (q >> 1), jj = (ct0 + t) * 8 + 2 * tq + (q & 1);
                    const float dec = i >= jj ? expf(cm[i] - cm[jj]) : 0.0f;
                    Lm[i * DNP_MS + jj] = i > jj ? (bt[i] * rk[i] * rk[jj] * kk[t][q]) * dec : 0.0f;
                    In[i * DNP_MS + jj] = i >= jj ? ((rq[i] * qscale) * rk[jj] * qk[t][q]) * dec : 0.0f;
                }
        }
        // --- Kr S and Qr S on tensor cores (S as split bf16): warp w owns row tile w / 2 and
        // column tiles 2 (w % 2), + 1. U -= uf (Kr S) in place; Qr S stays in registers.
        const int ot = wid >> 1, oc0 = (wid & 1) * 2;
        float ks_[2][4], qs_[2][4];
        {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int q = 0; q < 4; ++q) ks_[t][q] = qs_[t][q] = 0.0f;
            const uint32_t* SH = reinterpret_cast<const uint32_t*>(Sh);
            const uint32_t* SL = reinterpret_cast<const uint32_t*>(Sl);
            const int ra = (ot * 16 + gid) * (DNP_KS / 2), rb = (ot * 16 + gid + 8) * (DNP_KS / 2);
#pragma unroll
            for (int ks = 0; ks < DN_D / 16; ++ks) {
                const int kw = ks * 8 + tq;
                const uint32_t ak[4] = {K32[ra + kw], K32[rb + kw], K32[ra + kw + 4], K32[rb + kw + 4]};
                const uint32_t aq[4] = {Q32[ra + kw], Q32[rb + kw], Q32[ra + kw + 4], Q32[rb + kw + 4]};
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int nb = ((oc0 + t) * 8 + gid) * (DNP_KS / 2);
                    const uint32_t h0 = SH[nb + kw], h1 = SH[nb + kw + 4];
                    const uint32_t l0 = SL[nb + kw], l1 = SL[nb + kw + 4];
                    mma_bf16_16816(ks_[t], ak, l0, l1);
                    mma_bf16_16816(ks_[t], ak, h0, h1);
                    mma_bf16_16816(qs_[t], aq, l0, l1);
                    mma_bf16_16816(qs_[t], aq, h0, h1);
                }
            }
        }
        __syncthreads();  // U (v beta) and uf written; Lm / In complete
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = ot * 16 + gid + 8 * (q >> 1), c = (oc0 + t) * 8 + 2 * tq + (q & 1);
                U[i * DNP_SS + c] -= uf[i] * ks_[t][q];
            }
        __syncthreads();
        // --- forward substitution vn = (I + L)^-1 U: one thread per value column, the column
        // in registers, L rows read as shared-memory broadcasts (fully unrolled).
        if (FAST) {
            // Eight lanes per value column. Broadcast each solved element and
            // update the independent pending rows in parallel. FP32 throughout.
            const int c = tid >> 3, part = tid & 7;
            float v[DNP_C / 8];
#pragma unroll
            for (int r = 0; r < DNP_C / 8; ++r)
                v[r] = U[(8 * r + part) * DNP_SS + c];
#pragma unroll
            for (int i = 0; i < DNP_C; ++i) {
                const float solved = __shfl_sync(0xffffffff, v[i / 8], i & 7, 8);
#pragma unroll
                for (int r = i / 8; r < DNP_C / 8; ++r) {
                    const int row = 8 * r + part;
                    if (row > i) v[r] = fmaf(-Lm[row * DNP_MS + i], solved, v[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < DNP_C / 8; ++r)
                U[(8 * r + part) * DNP_SS + c] = v[r];
        } else if (tid < DNP_SL) {
            const int c = tid;
            float v[DNP_C];
#pragma unroll
            for (int i = 0; i < DNP_C; ++i) {
                float a0 = U[i * DNP_SS + c], a1 = 0.0f;
                const float* Lr = Lm + i * DNP_MS;
#pragma unroll
                for (int jj = 0; jj + 1 < i; jj += 2) {
                    a0 = fmaf(-Lr[jj], v[jj], a0);
                    a1 = fmaf(-Lr[jj + 1], v[jj + 1], a1);
                }
                if (i & 1) a0 = fmaf(-Lr[i - 1], v[i - 1], a0);
                v[i] = a0 + a1;
                U[i * DNP_SS + c] = v[i];
            }
        }
        __syncthreads();
        // --- output o_i = exp(cum_i) qscale rq_i (Qr_i S) + sum_{j<=i} In[i][j] vn_j (MMA
        // layout of qs_), and the split (kf vn)^T tiles for the state update.
        {
            // FAST removes the long dependency chain in the WY output dot.
            // In and U are FP32. Never narrow them to feed a BF16 MMA.
            float odd[2][4] = {};
            float acc2[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc2[t][q] = 0.0f;
            const int i0 = ot * 16 + gid, i1 = i0 + 8;
            const int jmax = ot * 16 + 16;  // In[i][j] = 0 for j > i
            for (int jj = 0; jj < jmax; ++jj) {
                auto& sum = (FAST && (jj & 1)) ? odd : acc2;
                const float w0 = In[i0 * DNP_MS + jj], w1 = In[i1 * DNP_MS + jj];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int c = (oc0 + t) * 8 + 2 * tq;
                    const float u0 = U[jj * DNP_SS + c], u1 = U[jj * DNP_SS + c + 1];
                    sum[t][0] = fmaf(w0, u0, sum[t][0]);
                    sum[t][1] = fmaf(w0, u1, sum[t][1]);
                    sum[t][2] = fmaf(w1, u0, sum[t][2]);
                    sum[t][3] = fmaf(w1, u1, sum[t][3]);
                }
            }
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int i = q >> 1 ? i1 : i0, c = (oc0 + t) * 8 + 2 * tq + (q & 1), tt = base + i;
                    if (tt < M) {
                        const float v = (expf(cm[i]) * (rq[i] * qscale)) * qs_[t][q] + (FAST ? acc2[t][q] + odd[t][q] : acc2[t][q]);
                        o[((long long)tt * DN_HV + h) * DN_D + c0 + c] = f2bf(v);
                    }
                }
            // (kf vn)^T hi / lo (Qr is dead: its last reads were the Qr S products)
            for (int idx = tid; idx < DNP_C * DNP_SL; idx += 256) {
                const int i = idx / DNP_SL, c = idx % DNP_SL;
                bf16 hi, lo;
                split_bf16(U[i * DNP_SS + c] * kf[i], hi, lo);
                Uh[c * DNP_US + i] = hi;
                Ul[c * DNP_US + i] = lo;
            }
        }
        __syncthreads();
        // --- state: S = S exp(cl) + Kr^T (kf vn); warp w: state rows 16 w .. 16 w + 15
        {
            const float decay = expf(cl);
#pragma unroll
            for (int ct = 0; ct < 4; ++ct)
#pragma unroll
                for (int q = 0; q < 4; ++q) Sacc[ct][q] *= decay;
            const uint32_t* UH = reinterpret_cast<const uint32_t*>(Uh);
            const uint32_t* UL = reinterpret_cast<const uint32_t*>(Ul);
            const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
            for (int ks = 0; ks < DNP_C / 16; ++ks) {
                // A[m = d][k = i] = Kr[i][d]: matrices (d 0-7 | 8-15) x (i 0-7 | 8-15)
                uint32_t af[4];
                ldmatrix_x4_trans(af, Kr + (ks * 16 + mr + 8 * (mi >> 1)) * DNP_KS + 16 * wid + 8 * (mi & 1));
#pragma unroll
                for (int ct = 0; ct < 4; ++ct) {
                    const int nb = (ct * 8 + gid) * (DNP_US / 2) + ks * 8 + tq;
                    mma_bf16_16816(Sacc[ct], af, UL[nb], UL[nb + 4]);
                    mma_bf16_16816(Sacc[ct], af, UH[nb], UH[nb + 4]);
                }
            }
            mirror_state();
        }
    }
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int d = 16 * wid + gid + 8 * (q >> 1), c = 8 * ct + 2 * tq + (q & 1);
            st[d * DN_D + c0 + c] = Sacc[ct][q];
        }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_deltanet_prefill_chunk64(
    const bf16* __restrict__ qkv, int ld_qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, int ld_ab,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, float* __restrict__ state,
    bf16* __restrict__ o, int M) {
    wy_chunk64<false>(qkv, ld_qkv, a, b, ld_ab, A_log, dt_bias, state, o, M);
}

extern "C" __global__ void __launch_bounds__(256) qwen4_deltanet_prefill_chunk64_fast(
    const bf16* __restrict__ qkv, int ld_qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, int ld_ab,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, float* __restrict__ state,
    bf16* __restrict__ o, int M) {
    wy_chunk64<true>(qkv, ld_qkv, a, b, ld_ab, A_log, dt_bias, state, o, M);
}

// =======================================================================================
// 4.6 QSA q / k / v preparation.
// qg [M, 16 * 512] (per head: 256 q | 256 gate), kp, vp [M, 2 * 256].
// q = RoPE(RMSNorm_(1+w)(q)), k = RoPE(RMSNorm_(1+w)(k)), NeoX on dims 0..63 at position
// pos = (d_pos ? *d_pos : base_pos) + row; RoPE rounding: bf16(bf16(x cos) + bf16(rot(x) sin)).
// k / v go to the cache row of pos: contiguous (page_size == 0) or
// block_table[pos / page_size] * page_size + pos % page_size. Cache rows are [2, 256].
// grid (16 + 2, M), block 256.
// =======================================================================================
#define QSA_NH 16
#define QSA_NKV 2
#define QSA_HD 256
#define QSA_ROT 64

__device__ __forceinline__ long long qsa_cache_row(int pos, const int* block_table, int page_size) {
    if (page_size <= 0 || block_table == nullptr) return pos;
    return (long long)__ldg(block_table + pos / page_size) * page_size + pos % page_size;
}

// Normalize one head of `dim` values (thread d owns element d), then RoPE the first
// QSA_ROT dims. `xs` is a shared scratch of dim floats. Returns the output value.
__device__ __forceinline__ float head_norm_rope(float v, const bf16* w, float eps, int dim, int pos, float theta,
                                                float* xs, float* red) {
    const int d = threadIdx.x;
    float ss[1] = {v * v};
    block_sum_n<1>(ss, red);
    const float n = rbf((v * rsqrtf(ss[0] / (float)dim + eps)) * (1.0f + bf(w[d])));
    xs[d] = n;
    __syncthreads();
    float out = n;
    if (d < QSA_ROT) {
        const int half = QSA_ROT / 2;
        const int i = d % half;
        float c, s;
        rope_cs(pos, i, QSA_ROT, theta, c, s);
        const float rot = d < half ? -xs[d + half] : xs[d - half];
        out = rbf(rbf(n * c) + rbf(rot * s));
    }
    __syncthreads();
    return out;
}

extern "C" __global__ void qwen4_qsa_qkv_prep_bf16(const bf16* __restrict__ qg, const bf16* __restrict__ kp,
                                                   const bf16* __restrict__ vp, const bf16* __restrict__ q_norm_w,
                                                   const bf16* __restrict__ k_norm_w, bf16* __restrict__ q_out,
                                                   bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                                   const int* __restrict__ block_table, int page_size, int M,
                                                   int base_pos, const int* __restrict__ d_pos, float theta,
                                                   float eps) {
    __shared__ float xs[QSA_HD];
    __shared__ float red[32];
    const int hx = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (r >= M) return;
    const int pos = (d_pos ? __ldg(d_pos) : base_pos) + r;
    if (hx < QSA_NH) {
        const float v = bf(qg[(long long)r * QSA_NH * 2 * QSA_HD + hx * 2 * QSA_HD + d]);
        const float o = head_norm_rope(v, q_norm_w, eps, QSA_HD, pos, theta, xs, red);
        q_out[((long long)r * QSA_NH + hx) * QSA_HD + d] = f2bf(o);
    } else {
        const int j = hx - QSA_NH;
        const float v = bf(kp[(long long)r * QSA_NKV * QSA_HD + j * QSA_HD + d]);
        const float o = head_norm_rope(v, k_norm_w, eps, QSA_HD, pos, theta, xs, red);
        const long long row = qsa_cache_row(pos, block_table, page_size);
        k_cache[(row * QSA_NKV + j) * QSA_HD + d] = f2bf(o);
        v_cache[(row * QSA_NKV + j) * QSA_HD + d] = vp[(long long)r * QSA_NKV * QSA_HD + j * QSA_HD + d];
    }
}

// =======================================================================================
// 4.6 QSA indexer.
// iqk [M, 4 * 128 + 128]: iq heads then the raw key ik.
// raw tail buffer: entry e holds the raw key of position 4 * floor(base / 4) + e. Committed
// entries are 0 .. base % 4; this launch writes base % 4 + row.
// (a) qwen4_qsa_indexer_prep: iq = RoPE(RMSNorm_(1+w)(iq)) per head; store raw ik.
//     grid (5, M), block 128.
// (b) qwen4_qsa_block_keys: for every block b completed by this launch (4b + 3 in
//     [base, base + M)): kb = RoPE_at(4b)(RMSNorm_(1+w)(bf16(mean_f32(ik[4b .. 4b+4))))).
//     grid ceil((M + 3) / 4), block 128.
// =======================================================================================
#define IDX_NH 4
#define IDX_HD 128
#define IDX_R 4

extern "C" __global__ void qwen4_qsa_indexer_prep_bf16(const bf16* __restrict__ iqk, const bf16* __restrict__ q_ln_w,
                                                       bf16* __restrict__ iq_out, bf16* __restrict__ raw_tail, int M,
                                                       int base_pos, const int* __restrict__ d_pos, float theta,
                                                       float eps) {
    __shared__ float xs[IDX_HD];
    __shared__ float red[32];
    const int hx = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (r >= M) return;
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int pos = base + r;
    const bf16* row = iqk + (long long)r * (IDX_NH + 1) * IDX_HD;
    if (hx < IDX_NH) {
        const float v = bf(row[hx * IDX_HD + d]);
        const float o = head_norm_rope(v, q_ln_w, eps, IDX_HD, pos, theta, xs, red);
        iq_out[((long long)r * IDX_NH + hx) * IDX_HD + d] = f2bf(o);
    } else {
        raw_tail[(long long)(base % IDX_R + r) * IDX_HD + d] = row[IDX_NH * IDX_HD + d];
    }
}

extern "C" __global__ void qwen4_qsa_block_keys_bf16(const bf16* __restrict__ raw_tail, const bf16* __restrict__ k_ln_w,
                                                     bf16* __restrict__ block_keys, int M, int base_pos,
                                                     const int* __restrict__ d_pos, float theta, float eps) {
    __shared__ float xs[IDX_HD];
    __shared__ float red[32];
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int i = blockIdx.x;
    const int b = base / IDX_R + i;
    if (IDX_R * b + IDX_R > base + M) return;  // block not complete in this launch
    const int d = threadIdx.x;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < IDX_R; ++j) s += bf(raw_tail[(long long)(IDX_R * i + j) * IDX_HD + d]);
    const float mean = rbf(s / (float)IDX_R);
    const float o = head_norm_rope(mean, k_ln_w, eps, IDX_HD, IDX_R * b, theta, xs, red);
    block_keys[(long long)b * IDX_HD + d] = f2bf(o);
}

// =======================================================================================
// (c) qwen4_qsa_select: for query row r at position p = base + r, complete blocks
// C = (p + 1) / 4, score(b) = sum_h relu(iq_h . kb) / sqrt(128) for b < C, exact top
// K = min(budget_blocks, C) under torch.topk's order (larger score first, ties -> lower
// block index), expanded to tokens 4b .. 4b + 3 in ascending order, then the tail
// 4C .. p. Writes sel_idx[r, 0 .. count) (absolute positions) and sel_count[r].
// scores: scratch [M, max_blocks] f32. grid M, block 256.
// =======================================================================================
__device__ __forceinline__ uint32_t score_key(float s) {
    uint32_t u = __float_as_uint(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // monotone float -> uint
}

// Block scores (reference / M=1 decode): thread per block b < C,
// score = sum_h relu(iq_h . kb) / sqrt(128) with a sequential fp32 dot per head.
// grid (ceil(max_blocks / 128), M), block 128.
extern "C" __global__ void __launch_bounds__(128) qwen4_qsa_block_scores(
    const bf16* __restrict__ iq, const bf16* __restrict__ block_keys, int M, int base_pos,
    const int* __restrict__ d_pos, float* __restrict__ scores, int max_blocks) {
    __shared__ float q[IDX_NH * IDX_HD];
    const int r = blockIdx.y;
    if (r >= M) return;
    const int p = (d_pos ? __ldg(d_pos) : base_pos) + r;
    const int C = (p + 1) / IDX_R;
    const int b0 = blockIdx.x * 128;
    if (b0 >= C) return;
    for (int i = threadIdx.x; i < IDX_NH * IDX_HD; i += 128) q[i] = bf(iq[(long long)r * IDX_NH * IDX_HD + i]);
    __syncthreads();
    const int b = b0 + threadIdx.x;
    if (b >= C) return;
    float d[IDX_NH] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bf16* kb = block_keys + (long long)b * IDX_HD;
    for (int e0 = 0; e0 < IDX_HD; e0 += 8) {
        float kf[8];
        load8(kb + e0, kf);
#pragma unroll
        for (int hh = 0; hh < IDX_NH; ++hh)
#pragma unroll
            for (int e = 0; e < 8; ++e) d[hh] = fmaf(q[hh * IDX_HD + e0 + e], kf[e], d[hh]);
    }
    float tot = 0.0f;
#pragma unroll
    for (int hh = 0; hh < IDX_NH; ++hh) tot += fmaxf(d[hh], 0.0f);
    scores[(long long)r * max_blocks + b] = tot / 11.313708498984761f;
}

// Coalesced multi-row tiled block scores (B_TILE = 32 block keys x R_TILE = 8 query rows):
// 16 consecutive threads coalesce each 256-byte block_key row into padded shared memory
// sk[32][136] (0 bank conflicts), and warp w (0..3) scores query rows 2*w and 2*w+1 against
// key lane (0..31) with the exact sequential fp32 fmaf order of qwen4_qsa_block_scores.
// Cuts block_keys DRAM traffic 8x and makes all global reads/writes 100% coalesced.
// grid (ceil(max_c / 32), ceil(M / 8)), block 128.
#define QSA_BS_BTILE 32
#define QSA_BS_RTILE 8
#define QSA_BS_KS 136  // 128 + 8 bf16 padding (17 uint4s/row, gcd(17, 8) = 1 -> 0 bank conflicts)

extern "C" __global__ void __launch_bounds__(128, 6) qwen4_qsa_block_scores_r8(
    const bf16* __restrict__ iq, const bf16* __restrict__ block_keys, int M, int base_pos,
    const int* __restrict__ d_pos, float* __restrict__ scores, int max_blocks) {
    __shared__ __align__(16) bf16 sq[QSA_BS_RTILE][IDX_NH * IDX_HD];  //  8,192 B
    __shared__ __align__(16) bf16 sk[QSA_BS_BTILE][QSA_BS_KS];        //  8,704 B (total 16,896 B)
    const int r0 = blockIdx.y * QSA_BS_RTILE;
    if (r0 >= M) return;
    const int nr = min(QSA_BS_RTILE, M - r0);
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int c_max = (base + r0 + nr) / IDX_R;
    const int b0 = blockIdx.x * QSA_BS_BTILE;
    if (b0 >= c_max) return;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nb = min(QSA_BS_BTILE, c_max - b0);

    // Coalesced load of nr query rows (nr * 512 bf16 = nr * 64 uint4s) into sq
    const int total_q16 = nr * (IDX_NH * IDX_HD / 8);
    const uint4* iq_src = reinterpret_cast<const uint4*>(iq + (long long)r0 * IDX_NH * IDX_HD);
    uint4* sq_dst = reinterpret_cast<uint4*>(&sq[0][0]);
    for (int i = tid; i < total_q16; i += 128) sq_dst[i] = __ldg(iq_src + i);

    // Coalesced load of nb block keys (16 threads x 16 B = 256 B contiguous per block key) into sk
    for (int i = tid; i < (nb << 4); i += 128) {
        const int bk = i >> 4, seg = i & 15;
        *reinterpret_cast<uint4*>(&sk[bk][seg * 8]) =
            __ldg(reinterpret_cast<const uint4*>(block_keys + (long long)(b0 + bk) * IDX_HD + seg * 8));
    }
    __syncthreads();

    if (lane >= nb) return;
    const int rr0 = 2 * w;
    if (rr0 >= nr) return;
    const bool has_r1 = (rr0 + 1) < nr;

    float d0[IDX_NH] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[IDX_NH] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e0 = 0; e0 < IDX_HD; e0 += 8) {
        float kf[8];
        load8(&sk[lane][e0], kf);
#pragma unroll
        for (int hh = 0; hh < IDX_NH; ++hh) {
            float qf0[8];
            load8(&sq[rr0][hh * IDX_HD + e0], qf0);
#pragma unroll
            for (int e = 0; e < 8; ++e) d0[hh] = fmaf(qf0[e], kf[e], d0[hh]);
            if (has_r1) {
                float qf1[8];
                load8(&sq[rr0 + 1][hh * IDX_HD + e0], qf1);
#pragma unroll
                for (int e = 0; e < 8; ++e) d1[hh] = fmaf(qf1[e], kf[e], d1[hh]);
            }
        }
    }

    const int b = b0 + lane;
    const int c0 = (base + r0 + rr0 + 1) / IDX_R;
    if (b < c0) {
        float tot0 = 0.0f;
#pragma unroll
        for (int hh = 0; hh < IDX_NH; ++hh) tot0 += fmaxf(d0[hh], 0.0f);
        scores[(long long)(r0 + rr0) * max_blocks + b] = tot0 / 11.313708498984761f;
    }
    if (has_r1) {
        const int c1 = (base + r0 + rr0 + 2) / IDX_R;
        if (b < c1) {
            float tot1 = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_NH; ++hh) tot1 += fmaxf(d1[hh], 0.0f);
            scores[(long long)(r0 + rr0 + 1) * max_blocks + b] = tot1 / 11.313708498984761f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_select_ref(
    int M, int base_pos, const int* __restrict__ d_pos, int budget_blocks, const float* __restrict__ scores, int max_blocks,
    int* __restrict__ sel_idx, int* __restrict__ sel_count, int max_sel) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_need;
    __shared__ int wsum[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (r >= M) return;
    const int p = (d_pos ? __ldg(d_pos) : base_pos) + r;
    const int C = (p + 1) / IDX_R;
    const float* sc = scores + (long long)r * max_blocks;
    const int K = min(budget_blocks, C);
    uint32_t kth = 0;
    int need_eq = 0;
    if (K < C) {
        if (tid == 0) {
            s_prefix = 0;
            s_mask = 0;
            s_need = (uint32_t)K;
        }
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix, mask = s_mask;
            for (int bb = tid; bb < C; bb += 256) {
                const uint32_t k = score_key(sc[bb]);
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = s_need;
                int dgt = 255;
                for (; dgt > 0; --dgt) {
                    if (hist[dgt] >= need) break;
                    need -= hist[dgt];
                }
                s_need = need;
                s_prefix = prefix | ((uint32_t)dgt << shift);
                s_mask = mask | (255u << shift);
            }
            __syncthreads();
        }
        kth = s_prefix;
        need_eq = (int)s_need;
    }
    int* out = sel_idx + (long long)r * max_sel;
    int written = 0, eq_seen = 0;
    for (int b0 = 0; b0 < C; b0 += 256) {
        const int bb = b0 + tid;
        int sel = 0, eq = 0;
        if (bb < C) {
            if (K >= C) {
                sel = 1;
            } else {
                const uint32_t k = score_key(sc[bb]);
                sel = k > kth;
                eq = k == kth;
            }
        }
        unsigned bal = __ballot_sync(0xFFFFFFFFu, eq);
        int eq_rank = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) wsum[wid] = __popc(bal);
        __syncthreads();
        int eq_before = eq_seen;
        for (int w = 0; w < wid; ++w) eq_before += wsum[w];
        int eq_tot = 0;
        for (int w = 0; w < 8; ++w) eq_tot += wsum[w];
        __syncthreads();
        if (eq && eq_before + eq_rank < need_eq) sel = 1;
        eq_seen += eq_tot;
        bal = __ballot_sync(0xFFFFFFFFu, sel);
        const int rank = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) wsum[wid] = __popc(bal);
        __syncthreads();
        int before = written;
        for (int w = 0; w < wid; ++w) before += wsum[w];
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        __syncthreads();
        if (sel) {
            const int o0 = (before + rank) * IDX_R;
#pragma unroll
            for (int j = 0; j < IDX_R; ++j) out[o0 + j] = IDX_R * bb + j;
        }
        written += tot;
    }
    const int n_tail = p - IDX_R * C + 1;
    if (tid < n_tail) out[written * IDX_R + tid] = IDX_R * C + tid;
    if (tid == 0) sel_count[r] = written * IDX_R + n_tail;
}

extern "C" __global__ void __launch_bounds__(256, 4) qwen4_qsa_select(
    int M, int base_pos, const int* __restrict__ d_pos, int budget_blocks, const float* __restrict__ scores, int max_blocks,
    int* __restrict__ sel_idx, int* __restrict__ sel_count, int max_sel) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_need;
    __shared__ int wsum[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (r >= M) return;
    const int p = (d_pos ? __ldg(d_pos) : base_pos) + r;
    const int C = (p + 1) / IDX_R;
    const int K = min(budget_blocks, C);
    int* out = sel_idx + (long long)r * max_sel;
    if (K >= C) {
        const int total = p + 1;
        for (int t = tid; t < total; t += 256) out[t] = t;
        if (tid == 0) sel_count[r] = total;
        return;
    }
    const float* sc = scores + (long long)r * max_blocks;
    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_need = (uint32_t)K;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        if (shift >= 16) {
            for (int b0 = 0; b0 < C; b0 += 256) {
                const int bb = b0 + tid;
                uint32_t dgt = 0;
                bool hit = false;
                if (bb < C) {
                    const uint32_t k = score_key(__ldg(sc + bb));
                    if ((k & mask) == prefix) {
                        hit = true;
                        dgt = (k >> shift) & 255u;
                    }
                }
                const unsigned active = __ballot_sync(0xFFFFFFFFu, hit);
                if (hit) {
                    const unsigned peers = __match_any_sync(active, dgt);
                    const int leader = __ffs(peers) - 1;
                    if (lane == leader) atomicAdd(&hist[dgt], (uint32_t)__popc(peers));
                }
            }
        } else {
            for (int bb = tid; bb < C; bb += 256) {
                const uint32_t k = score_key(__ldg(sc + bb));
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = s_need;
            int dgt = 255;
            for (; dgt > 0; --dgt) {
                if (hist[dgt] >= need) break;
                need -= hist[dgt];
            }
            s_need = need;
            s_prefix = prefix | ((uint32_t)dgt << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const uint32_t kth = s_prefix;
    const int need_eq = (int)s_need;
    int written = 0, eq_seen = 0;
    for (int b0 = 0; b0 < C; b0 += 256) {
        const int bb = b0 + tid;
        int sel = 0, eq = 0;
        if (bb < C) {
            const uint32_t k = score_key(__ldg(sc + bb));
            sel = k > kth;
            eq = k == kth;
        }
        unsigned bal = __ballot_sync(0xFFFFFFFFu, eq);
        int eq_rank = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) wsum[wid] = __popc(bal);
        __syncthreads();
        int eq_before = eq_seen;
        for (int w = 0; w < wid; ++w) eq_before += wsum[w];
        int eq_tot = 0;
        for (int w = 0; w < 8; ++w) eq_tot += wsum[w];
        __syncthreads();
        if (eq && eq_before + eq_rank < need_eq) sel = 1;
        eq_seen += eq_tot;
        bal = __ballot_sync(0xFFFFFFFFu, sel);
        const int rank = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) wsum[wid] = __popc(bal);
        __syncthreads();
        int before = written;
        for (int w = 0; w < wid; ++w) before += wsum[w];
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        __syncthreads();
        if (sel) {
            const int o0 = (before + rank) * IDX_R;
#pragma unroll
            for (int j = 0; j < IDX_R; ++j) out[o0 + j] = IDX_R * bb + j;
        }
        written += tot;
    }
    const int n_tail = p - IDX_R * C + 1;
    if (tid < n_tail) out[written * IDX_R + tid] = IDX_R * C + tid;
    if (tid == 0) sel_count[r] = written * IDX_R + n_tail;
}

// Commit of the indexer raw-key tail after accepting n rows of a launch that started at
// base: entries of positions 4 floor((base+n)/4) .. base+n-1 move from src (indexed from
// 4 floor(base/4)) to dst (indexed from 4 floor((base+n)/4)). src may equal dst
// (in-place) or be a prefill scratch. grid 1, block 128.
extern "C" __global__ void qwen4_qsa_tail_commit_bf16(const bf16* src, bf16* dst, int base_pos,
                                                      const int* __restrict__ d_pos, int n_host,
                                                      const int* __restrict__ d_n) {
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int n = resolve_n(n_host, d_n);
    const int nb = base + n;
    const int keep = nb % IDX_R;
    const int from = IDX_R * (nb / IDX_R) - IDX_R * (base / IDX_R);
    const int d = threadIdx.x;
    if (n <= 0 && src == dst) return;
    bf16 v[IDX_R];
#pragma unroll
    for (int j = 0; j < IDX_R; ++j) v[j] = j < keep ? src[(long long)(from + j) * IDX_HD + d] : (bf16)0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < IDX_R; ++j)
        if (j < keep) dst[(long long)j * IDX_HD + d] = v[j];
}

// =======================================================================================
// 4.6 QSA sparse attention, split-K over the selected keys (64 per split) with an online
// softmax, then a combine with the output gate.
// scores: s = bf16(q . k) / 16; per split m = max s, l = sum exp(s - m), o = sum exp(s - m) v.
// q [M, 16, 256]; caches [rows, 2, 256]. grid (n_splits, 2, M), block 256 (warp w = q head
// 8 j + w). Partials: o_part [M, 16, n_splits, 256] f32, ml_part [M, 16, n_splits, 2].
// =======================================================================================
#define QA_SPLIT 64
#define QA_KS 264  // bf16 row stride of the K / V tile

extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_attn_partial_bf16(
    const bf16* __restrict__ q, const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    const int* __restrict__ block_table, int page_size, const int* __restrict__ sel_idx,
    const int* __restrict__ sel_count, int max_sel, float* __restrict__ o_part, float* __restrict__ ml_part,
    int n_splits) {
    __shared__ __align__(16) bf16 tile[QA_SPLIT * QA_KS];
    __shared__ float qs[8 * QSA_HD];
    __shared__ float ps[8 * QA_SPLIT];
    __shared__ long long rows[QA_SPLIT];
    const int sp = blockIdx.x, j = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int head = j * 8 + w;
    const int cnt = sel_count[r];
    const int k0 = sp * QA_SPLIT;
    const int nk = max(0, min(QA_SPLIT, cnt - k0));
    float* op = o_part + (((long long)r * QSA_NH + head) * n_splits + sp) * QSA_HD;
    float* ml = ml_part + (((long long)r * QSA_NH + head) * n_splits + sp) * 2;
    if (nk == 0) {
        for (int d = lane; d < QSA_HD; d += 32) op[d] = 0.0f;
        if (lane == 0) {
            ml[0] = -INFINITY;
            ml[1] = 0.0f;
        }
        return;
    }
    if (tid < nk) rows[tid] = qsa_cache_row(sel_idx[(long long)r * max_sel + k0 + tid], block_table, page_size);
    for (int i = tid; i < 8 * QSA_HD; i += 256) qs[i] = bf(q[((long long)r * QSA_NH + j * 8) * QSA_HD + i]);
    __syncthreads();
    for (int i = tid; i < nk * 32; i += 256) {
        const int kr = i / 32, seg = i % 32;
        *reinterpret_cast<uint4*>(tile + kr * QA_KS + seg * 8) =
            *reinterpret_cast<const uint4*>(k_cache + (rows[kr] * QSA_NKV + j) * QSA_HD + seg * 8);
    }
    __syncthreads();
    // scores: lane handles keys lane and lane + 32
    float s[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int kr = lane + 32 * e;
        float acc = 0.0f;
        if (kr < nk) {
            for (int d = 0; d < QSA_HD; d += 8) {
                float kf[8];
                load8(tile + kr * QA_KS + d, kf);
#pragma unroll
                for (int x = 0; x < 8; ++x) acc = fmaf(qs[w * QSA_HD + d + x], kf[x], acc);
            }
            s[e] = rbf(acc) * 0.0625f;
        } else {
            s[e] = -INFINITY;
        }
    }
    const float m = warp_max(fmaxf(s[0], s[1]));
    float pe[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) pe[e] = (lane + 32 * e) < nk ? expf(s[e] - m) : 0.0f;
    const float l = warp_sum(pe[0] + pe[1]);
    ps[w * QA_SPLIT + lane] = pe[0];
    ps[w * QA_SPLIT + lane + 32] = pe[1];
    __syncthreads();
    for (int i = tid; i < nk * 32; i += 256) {
        const int kr = i / 32, seg = i % 32;
        *reinterpret_cast<uint4*>(tile + kr * QA_KS + seg * 8) =
            *reinterpret_cast<const uint4*>(v_cache + (rows[kr] * QSA_NKV + j) * QSA_HD + seg * 8);
    }
    __syncthreads();
    float acc[8];
#pragma unroll
    for (int x = 0; x < 8; ++x) acc[x] = 0.0f;
    for (int kr = 0; kr < nk; ++kr) {
        const float pv = ps[w * QA_SPLIT + kr];
        float vf[8];
        load8(tile + kr * QA_KS + lane * 8, vf);
#pragma unroll
        for (int x = 0; x < 8; ++x) acc[x] = fmaf(pv, vf[x], acc[x]);
    }
#pragma unroll
    for (int x = 0; x < 8; ++x) op[lane * 8 + x] = acc[x];
    if (lane == 0) {
        ml[0] = m;
        ml[1] = l;
    }
}

// out[r, h*256 + d] = bf16(bf16(o / l) * bf16(sigmoid(gate))), gate read from the
// q_proj output (per head stride 512, offset 256). grid (16, M), block 256.
extern "C" __global__ void qwen4_qsa_attn_combine_gate_bf16(const float* __restrict__ o_part,
                                                            const float* __restrict__ ml_part,
                                                            const bf16* __restrict__ qg, bf16* __restrict__ out,
                                                            int M, int n_splits) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (r >= M) return;
    const float* ml = ml_part + ((long long)r * QSA_NH + h) * n_splits * 2;
    const float* op = o_part + ((long long)r * QSA_NH + h) * n_splits * QSA_HD;
    float mx = -INFINITY;
    for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, ml[2 * s]);
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float l = ml[2 * s + 1];
        if (l == 0.0f) continue;
        const float f = expf(ml[2 * s] - mx);
        L = fmaf(f, l, L);
        acc = fmaf(f, op[(long long)s * QSA_HD + d], acc);
    }
    const float attn = rbf(L > 0.0f ? acc / L : 0.0f);
    const float g = bf(qg[(long long)r * QSA_NH * 2 * QSA_HD + h * 2 * QSA_HD + QSA_HD + d]);
    out[((long long)r * QSA_NH + h) * QSA_HD + d] = f2bf(attn * rbf(sigmoid_f(g)));
}

// High-occupancy sm_121a sparse attention partial kernel (4 CTAs/SM = 1,024 threads/SM):
// - Shrinks static shared memory from 44,544 B (<= 2 CTAs/SM) to 23,552 B (4 CTAs/SM) by
//   storing qs in BF16 and staging K and V in two 32-key half-passes (skipping pass 1 when
//   nk <= 32).
// - Eliminates dead 1 KiB/head global zero-writes when nk == 0 (combine skips ml[1] == 0).
// - Issues 4 concurrent 128-bit __ldg global gathers per thread when loading full 32-key
//   half-tiles, hiding scattered KV L2/DRAM latency while preserving 100% bit-identical
//   sequential fp32 fmaf order for both Q.K and P.V.
#define QA_HALF 32
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_qsa_attn_partial_fast_bf16(
    const bf16* __restrict__ q, const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    const int* __restrict__ block_table, int page_size, const int* __restrict__ sel_idx,
    const int* __restrict__ sel_count, int max_sel, float* __restrict__ o_part, float* __restrict__ ml_part,
    int n_splits) {
    __shared__ __align__(16) bf16 tile[QA_HALF * QA_KS];  // 16,896 B
    __shared__ __align__(16) bf16 qs[8 * QSA_HD];         //  4,096 B
    __shared__ float ps[8 * QA_SPLIT];                    //  2,048 B
    __shared__ long long rows[QA_SPLIT];                  //    512 B (total 23,552 B)
    const int sp = blockIdx.x, j = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int head = j * 8 + w;
    const int cnt = __ldg(sel_count + r);
    const int k0 = sp * QA_SPLIT;
    const int nk = max(0, min(QA_SPLIT, cnt - k0));
    float* ml = ml_part + (((long long)r * QSA_NH + head) * n_splits + sp) * 2;
    if (nk == 0) {
        if (lane == 0) {
            ml[0] = -INFINITY;
            ml[1] = 0.0f;
        }
        return;
    }
    if (tid < nk) rows[tid] = qsa_cache_row(__ldg(sel_idx + (long long)r * max_sel + k0 + tid), block_table, page_size);
    *reinterpret_cast<uint4*>(qs + tid * 8) =
        __ldg(reinterpret_cast<const uint4*>(q + ((long long)r * QSA_NH + j * 8) * QSA_HD + tid * 8));
    const int n0 = min(QA_HALF, nk);
    const int n1 = nk - n0;
    __syncthreads();

    // K Pass 0: keys 0 .. n0 - 1
    if (n0 == QA_HALF) {
        const uint4 k0v = __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[w] * QSA_NKV + j) * QSA_HD + lane * 8));
        const uint4 k1v = __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[w + 8] * QSA_NKV + j) * QSA_HD + lane * 8));
        const uint4 k2v = __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[w + 16] * QSA_NKV + j) * QSA_HD + lane * 8));
        const uint4 k3v = __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[w + 24] * QSA_NKV + j) * QSA_HD + lane * 8));
        *reinterpret_cast<uint4*>(tile + w * QA_KS + lane * 8) = k0v;
        *reinterpret_cast<uint4*>(tile + (w + 8) * QA_KS + lane * 8) = k1v;
        *reinterpret_cast<uint4*>(tile + (w + 16) * QA_KS + lane * 8) = k2v;
        *reinterpret_cast<uint4*>(tile + (w + 24) * QA_KS + lane * 8) = k3v;
    } else {
        for (int i = tid; i < (n0 << 5); i += 256) {
            const int kr = i >> 5, seg = i & 31;
            *reinterpret_cast<uint4*>(tile + kr * QA_KS + seg * 8) =
                __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[kr] * QSA_NKV + j) * QSA_HD + seg * 8));
        }
    }
    __syncthreads();

    float s0 = -INFINITY;
    if (lane < n0) {
        float acc = 0.0f;
#pragma unroll 4
        for (int d = 0; d < QSA_HD; d += 8) {
            float qf[8], kf[8];
            load8(qs + w * QSA_HD + d, qf);
            load8(tile + lane * QA_KS + d, kf);
#pragma unroll
            for (int x = 0; x < 8; ++x) acc = fmaf(qf[x], kf[x], acc);
        }
        s0 = rbf(acc) * 0.0625f;
    }

    // K Pass 1: keys 32 .. nk - 1 (skipped when nk <= 32)
    float s1 = -INFINITY;
    if (n1 > 0) {
        __syncthreads();
        if (n1 == QA_HALF) {
            const uint4 k0v =
                __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[32 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            const uint4 k1v =
                __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[40 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            const uint4 k2v =
                __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[48 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            const uint4 k3v =
                __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[56 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            *reinterpret_cast<uint4*>(tile + w * QA_KS + lane * 8) = k0v;
            *reinterpret_cast<uint4*>(tile + (w + 8) * QA_KS + lane * 8) = k1v;
            *reinterpret_cast<uint4*>(tile + (w + 16) * QA_KS + lane * 8) = k2v;
            *reinterpret_cast<uint4*>(tile + (w + 24) * QA_KS + lane * 8) = k3v;
        } else {
            for (int i = tid; i < (n1 << 5); i += 256) {
                const int kr = i >> 5, seg = i & 31;
                *reinterpret_cast<uint4*>(tile + kr * QA_KS + seg * 8) =
                    __ldg(reinterpret_cast<const uint4*>(k_cache + (rows[QA_HALF + kr] * QSA_NKV + j) * QSA_HD + seg * 8));
            }
        }
        __syncthreads();
        if (lane < n1) {
            float acc = 0.0f;
#pragma unroll 4
            for (int d = 0; d < QSA_HD; d += 8) {
                float qf[8], kf[8];
                load8(qs + w * QSA_HD + d, qf);
                load8(tile + lane * QA_KS + d, kf);
#pragma unroll
                for (int x = 0; x < 8; ++x) acc = fmaf(qf[x], kf[x], acc);
            }
            s1 = rbf(acc) * 0.0625f;
        }
    }

    const float m = warp_max(fmaxf(s0, s1));
    const float pe0 = (lane < n0) ? expf(s0 - m) : 0.0f;
    const float pe1 = (lane < n1) ? expf(s1 - m) : 0.0f;
    const float l = warp_sum(pe0 + pe1);
    ps[w * QA_SPLIT + lane] = pe0;
    ps[w * QA_SPLIT + QA_HALF + lane] = pe1;
    __syncthreads();

    float acc[8];
#pragma unroll
    for (int x = 0; x < 8; ++x) acc[x] = 0.0f;

    // V Pass 0: keys 0 .. n0 - 1
    if (n0 == QA_HALF) {
        const uint4 v0v = __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[w] * QSA_NKV + j) * QSA_HD + lane * 8));
        const uint4 v1v = __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[w + 8] * QSA_NKV + j) * QSA_HD + lane * 8));
        const uint4 v2v = __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[w + 16] * QSA_NKV + j) * QSA_HD + lane * 8));
        const uint4 v3v = __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[w + 24] * QSA_NKV + j) * QSA_HD + lane * 8));
        *reinterpret_cast<uint4*>(tile + w * QA_KS + lane * 8) = v0v;
        *reinterpret_cast<uint4*>(tile + (w + 8) * QA_KS + lane * 8) = v1v;
        *reinterpret_cast<uint4*>(tile + (w + 16) * QA_KS + lane * 8) = v2v;
        *reinterpret_cast<uint4*>(tile + (w + 24) * QA_KS + lane * 8) = v3v;
        __syncthreads();
#pragma unroll 4
        for (int kr = 0; kr < QA_HALF; ++kr) {
            const float pv = ps[w * QA_SPLIT + kr];
            float vf[8];
            load8(tile + kr * QA_KS + lane * 8, vf);
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[x] = fmaf(pv, vf[x], acc[x]);
        }
    } else {
        for (int i = tid; i < (n0 << 5); i += 256) {
            const int kr = i >> 5, seg = i & 31;
            *reinterpret_cast<uint4*>(tile + kr * QA_KS + seg * 8) =
                __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[kr] * QSA_NKV + j) * QSA_HD + seg * 8));
        }
        __syncthreads();
        for (int kr = 0; kr < n0; ++kr) {
            const float pv = ps[w * QA_SPLIT + kr];
            float vf[8];
            load8(tile + kr * QA_KS + lane * 8, vf);
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[x] = fmaf(pv, vf[x], acc[x]);
        }
    }

    // V Pass 1: keys 32 .. nk - 1 (skipped when nk <= 32)
    if (n1 > 0) {
        __syncthreads();
        if (n1 == QA_HALF) {
            const uint4 v0v =
                __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[32 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            const uint4 v1v =
                __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[40 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            const uint4 v2v =
                __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[48 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            const uint4 v3v =
                __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[56 + w] * QSA_NKV + j) * QSA_HD + lane * 8));
            *reinterpret_cast<uint4*>(tile + w * QA_KS + lane * 8) = v0v;
            *reinterpret_cast<uint4*>(tile + (w + 8) * QA_KS + lane * 8) = v1v;
            *reinterpret_cast<uint4*>(tile + (w + 16) * QA_KS + lane * 8) = v2v;
            *reinterpret_cast<uint4*>(tile + (w + 24) * QA_KS + lane * 8) = v3v;
            __syncthreads();
#pragma unroll 4
            for (int kr = 0; kr < QA_HALF; ++kr) {
                const float pv = ps[w * QA_SPLIT + QA_HALF + kr];
                float vf[8];
                load8(tile + kr * QA_KS + lane * 8, vf);
#pragma unroll
                for (int x = 0; x < 8; ++x) acc[x] = fmaf(pv, vf[x], acc[x]);
            }
        } else {
            for (int i = tid; i < (n1 << 5); i += 256) {
                const int kr = i >> 5, seg = i & 31;
                *reinterpret_cast<uint4*>(tile + kr * QA_KS + seg * 8) =
                    __ldg(reinterpret_cast<const uint4*>(v_cache + (rows[QA_HALF + kr] * QSA_NKV + j) * QSA_HD + seg * 8));
            }
            __syncthreads();
            for (int kr = 0; kr < n1; ++kr) {
                const float pv = ps[w * QA_SPLIT + QA_HALF + kr];
                float vf[8];
                load8(tile + kr * QA_KS + lane * 8, vf);
#pragma unroll
                for (int x = 0; x < 8; ++x) acc[x] = fmaf(pv, vf[x], acc[x]);
            }
        }
    }

    float* op = o_part + (((long long)r * QSA_NH + head) * n_splits + sp) * QSA_HD + lane * 8;
    *reinterpret_cast<float4*>(op) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(op + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        ml[0] = m;
        ml[1] = l;
    }
}

// Fast shared-memory precomputed combine + sigmoid gate (4 CTAs/SM):
// Coalesces ml_part once per CTA into shared memory, computes expf(m_s - mx) in parallel
// across warp 0, compacts active splits (l != 0), and streams L2-resident o_part with 4-way
// unrolled memory-level parallelism while preserving exact ascending s = 0..n_splits-1 fmaf order.
#define QA_MAX_FAST_SPLITS 64
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_qsa_attn_combine_gate_fast_bf16(
    const float* __restrict__ o_part, const float* __restrict__ ml_part, const bf16* __restrict__ qg,
    bf16* __restrict__ out, int M, int n_splits) {
    __shared__ float s_ml[2 * QA_MAX_FAST_SPLITS];
    __shared__ float s_f[QA_MAX_FAST_SPLITS];
    __shared__ float s_fa[QA_MAX_FAST_SPLITS];
    __shared__ int s_act[QA_MAX_FAST_SPLITS];
    __shared__ float s_L;
    __shared__ int s_na;

    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (r >= M) return;
    const float* ml = ml_part + ((long long)r * QSA_NH + h) * n_splits * 2;
    const float* op = o_part + ((long long)r * QSA_NH + h) * n_splits * QSA_HD;

    if (n_splits <= QA_MAX_FAST_SPLITS) {
        if (d < 2 * n_splits) s_ml[d] = __ldg(ml + d);
        __syncthreads();
        if (d < 32) {
            const float v0 = (d < n_splits) ? s_ml[2 * d] : -INFINITY;
            const float v1 = (d + 32 < n_splits) ? s_ml[2 * (d + 32)] : -INFINITY;
            const float mx = warp_max(fmaxf(v0, v1));
            if (d < n_splits) {
                s_f[d] = (s_ml[2 * d + 1] == 0.0f) ? 0.0f : expf(s_ml[2 * d] - mx);
            }
            if (d + 32 < n_splits) {
                s_f[d + 32] = (s_ml[2 * (d + 32) + 1] == 0.0f) ? 0.0f : expf(s_ml[2 * (d + 32)] - mx);
            }
            __syncwarp();
            if (d == 0) {
                float L = 0.0f;
                int na = 0;
                for (int s = 0; s < n_splits; ++s) {
                    const float l = s_ml[2 * s + 1];
                    if (l == 0.0f) continue;
                    const float f = s_f[s];
                    L = fmaf(f, l, L);
                    s_act[na] = s;
                    s_fa[na] = f;
                    ++na;
                }
                s_L = L;
                s_na = na;
            }
        }
        __syncthreads();

        float acc = 0.0f;
        const int na = s_na;
        int k = 0;
        for (; k + 3 < na; k += 4) {
            const float o0 = __ldg(op + (long long)s_act[k] * QSA_HD + d);
            const float o1 = __ldg(op + (long long)s_act[k + 1] * QSA_HD + d);
            const float o2 = __ldg(op + (long long)s_act[k + 2] * QSA_HD + d);
            const float o3 = __ldg(op + (long long)s_act[k + 3] * QSA_HD + d);
            acc = fmaf(s_fa[k], o0, acc);
            acc = fmaf(s_fa[k + 1], o1, acc);
            acc = fmaf(s_fa[k + 2], o2, acc);
            acc = fmaf(s_fa[k + 3], o3, acc);
        }
        for (; k < na; ++k) {
            acc = fmaf(s_fa[k], __ldg(op + (long long)s_act[k] * QSA_HD + d), acc);
        }
        const float L = s_L;
        const float attn = rbf(L > 0.0f ? acc / L : 0.0f);
        const float g = bf(__ldg(qg + (long long)r * QSA_NH * 2 * QSA_HD + h * 2 * QSA_HD + QSA_HD + d));
        out[((long long)r * QSA_NH + h) * QSA_HD + d] = f2bf(attn * rbf(sigmoid_f(g)));
        return;
    }

    float mx = -INFINITY;
    for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, ml[2 * s]);
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float l = ml[2 * s + 1];
        if (l == 0.0f) continue;
        const float f = expf(ml[2 * s] - mx);
        L = fmaf(f, l, L);
        acc = fmaf(f, op[(long long)s * QSA_HD + d], acc);
    }
    const float attn = rbf(L > 0.0f ? acc / L : 0.0f);
    const float g = bf(qg[(long long)r * QSA_NH * 2 * QSA_HD + h * 2 * QSA_HD + QSA_HD + d]);
    out[((long long)r * QSA_NH + h) * QSA_HD + d] = f2bf(attn * rbf(sigmoid_f(g)));
}

// =======================================================================================
// 4.7 MoE router: logits = bf16(x . Wr^T) [E] (in-kernel, or precomputed by qwen4_gemv_bf16), p = softmax_fp32, top-k (ties -> lower
// expert id, slots in descending order), w = bf16(p_k / sum p_k). grid M, block 256.
// =======================================================================================
extern "C" __global__ void __launch_bounds__(1024) qwen4_moe_router_bf16(
    const bf16* __restrict__ x, const bf16* __restrict__ wr, const bf16* __restrict__ logits, int M, int E,
    int hidden, int topk, int* __restrict__ topk_ids, bf16* __restrict__ topk_w, float* __restrict__ probs_out) {
    __shared__ float p[512];
    __shared__ float red[32];
    __shared__ int s_id[8];
    __shared__ float s_v[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    if (r >= M || E > 512 || topk > 8) return;
    if (logits) {  // precomputed by qwen4_gemv_bf16 (identical per-element reduction)
        for (int e = tid; e < E; e += blockDim.x) p[e] = bf(logits[(long long)r * E + e]);
    } else {
        for (int e = wid; e < E; e += nw) {
            float acc[1];
            warp_dot_rows<1>(wr + (long long)e * hidden, x + (long long)r * hidden, hidden, 1, hidden, acc);
            if (lane == 0) p[e] = rbf(acc[0]);
        }
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, p[e]);
    mx = warp_max(mx);
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < nw; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float se[1] = {0.0f};
    for (int e = tid; e < E; e += blockDim.x) {
        const float v = expf(p[e] - mx);
        p[e] = v;
        se[0] += v;
    }
    block_sum_n<1>(se, red);
    for (int e = tid; e < E; e += blockDim.x) {
        p[e] = p[e] / se[0];
        if (probs_out) probs_out[(long long)r * E + e] = p[e];
    }
    __syncthreads();
    // top-k in warp 0 by repeated arg-max (larger value first, ties -> lower index);
    // lane l holds experts l, l + 32, ... (E <= 512)
    if (wid == 0) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = (lane + 32 * i) < E ? p[lane + 32 * i] : -INFINITY;
        for (int k = 0; k < topk; ++k) {
            float bv = -INFINITY;
            int bi = 0x7FFFFFFF;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = lane + 32 * i;
                if (e < E && (v[i] > bv || (v[i] == bv && e < bi))) {
                    bv = v[i];
                    bi = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if ((bi & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (lane + 32 * i == bi) v[i] = -INFINITY;
            }
            if (lane == 0) {
                s_id[k] = bi;
                s_v[k] = bv;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int k = 0; k < topk; ++k) s += s_v[k];
        for (int k = 0; k < topk; ++k) {
            topk_ids[r * topk + k] = s_id[k];
            topk_w[r * topk + k] = f2bf(s_v[k] / s);
        }
    }
}

// =======================================================================================
// MoE routing table: pairs (row * topk + slot) grouped by expert.
// expert_start [E + 1], pair_list [n_pairs] (grouped by expert, stable by pair index),
// active [E] = ascending expert ids with at least one pair, n_active [1]. grid 1, block 1024.
// =======================================================================================
extern "C" __global__ void qwen4_moe_align(const int* __restrict__ topk_ids, int n_pairs, int E,
                                           int* __restrict__ expert_start, int* __restrict__ pair_list,
                                           int* __restrict__ active, int* __restrict__ n_active) {
    __shared__ int cnt[1024];
    __shared__ int start[1025];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < n_pairs; i += blockDim.x) atomicAdd(&cnt[topk_ids[i]], 1);
    __syncthreads();
    // block exclusive scans of the counts and of the active flags (E <= blockDim.x = 1024)
    {
        __shared__ int wc[32], wf[32];
        const int lane = tid & 31, wid = tid >> 5;
        const int c = tid < E ? cnt[tid] : 0, f = c > 0;
        int ic = c, inf = f;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yc = __shfl_up_sync(0xFFFFFFFFu, ic, o), yf = __shfl_up_sync(0xFFFFFFFFu, inf, o);
            if (lane >= o) {
                ic += yc;
                inf += yf;
            }
        }
        if (lane == 31) {
            wc[wid] = ic;
            wf[wid] = inf;
        }
        __syncthreads();
        if (wid == 0) {
            int vc = wc[lane], vf = wf[lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int yc = __shfl_up_sync(0xFFFFFFFFu, vc, o), yf = __shfl_up_sync(0xFFFFFFFFu, vf, o);
                if (lane >= o) {
                    vc += yc;
                    vf += yf;
                }
            }
            wc[lane] = vc;
            wf[lane] = vf;
        }
        __syncthreads();
        const int ec = ic - c + (wid > 0 ? wc[wid - 1] : 0);
        const int ef = inf - f + (wid > 0 ? wf[wid - 1] : 0);
        if (tid < E) {
            start[tid] = ec;
            expert_start[tid] = ec;
            if (f) active[ef] = tid;
        }
        if (tid == E - 1) {
            start[E] = ec + c;
            expert_start[E] = ec + c;
            *n_active = ef + f;
        }
    }
    __syncthreads();
    // stable placement: one thread per expert walks the pairs in order (n_pairs is small
    // for decode / verify; prefill pays O(E * n_pairs / blockDim) here)
    for (int e = tid; e < E; e += blockDim.x) {
        if (cnt[e] == 0) continue;
        int o = start[e];
        for (int i = 0; i < n_pairs; ++i)
            if (topk_ids[i] == e) pair_list[o++] = i;
    }
}

// =======================================================================================
// 4.8 NVFP4 experts. Layout per expert e:
//   w13_packed [E, 2I, H/2] u8 (rows 0..I gate, I..2I up), w13_scale [E, 2I, H/16] e4m3,
//   w13_scale2 [E, 2] f32 (gate, up), w13_input_scale [E, 2] f32;
//   w2_packed [E, H, I/2], w2_scale [E, H, I/16], w2_scale2 [E], w2_input_scale [E].
// Activation rows come from pair_list: pair p uses x row p / topk; h / y rows are indexed
// by pair p. Grid.y walks the active experts (CTAs past n_active exit).
// =======================================================================================
struct MoeW13 {
    const uint8_t* packed;
    const uint8_t* scale;
    const float* scale2;
    const float* input_scale;
};

// W4A16 dequant: w = bf16((e2m1 * ue4m3) * scale2), fp32 accumulation against bf16 x.
// Lane owns 32 weights (16 bytes) per 512-weight step: bytes [16 lane + 512 it, +16).
__device__ __forceinline__ void w4a16_dot_rows(const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ srow,
                                               float s2, const bf16* xs, int ldxs, int nr, int K,
                                               float (&acc)[8]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int b0 = lane * 16; b0 < K / 2; b0 += 512) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(wrow + b0));
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&u);
        const float sc0 = fp8_e4m3_to_f32(__ldg(srow + b0 / 8));
        const float sc1 = fp8_e4m3_to_f32(__ldg(srow + b0 / 8 + 1));
        float wf[32];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float sc = i < 8 ? sc0 : sc1;
            wf[2 * i] = rbf((e2m1_to_f32(bytes[i] & 0xFu) * sc) * s2);
            wf[2 * i + 1] = rbf((e2m1_to_f32(bytes[i] >> 4) * sc) * s2);
        }
        const int k0 = b0 * 2;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float xf[8];
                    load8(xs + r * ldxs + k0 + q * 8, xf);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[q * 8 + i], xf[i], acc[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = warp_sum(acc[r]);
}

// K = 512 rows (down projection): lane owns one 16-value scale group (8 bytes), NW rows at once.
template <int NW>
__device__ __forceinline__ void w4a16_dot_k512(const uint8_t* const (&wrow)[NW], const uint8_t* const (&srow)[NW],
                                               float s2, const bf16* xs, int ldxs, int nr, float (&acc)[NW][8]) {
    const int lane = threadIdx.x & 31;
    uint2 u[NW];
    uint8_t scb[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        u[w] = __ldg(reinterpret_cast<const uint2*>(wrow[w] + lane * 8));
        scb[w] = __ldg(srow[w] + lane);
    }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&u[w]);
        const float sc = fp8_e4m3_to_f32(scb[w]);
        float wf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wf[2 * i] = rbf((e2m1_to_f32(bytes[i] & 0xFu) * sc) * s2);
            wf[2 * i + 1] = rbf((e2m1_to_f32(bytes[i] >> 4) * sc) * s2);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[w][r] = 0.0f;
            if (r < nr) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    float xf[8];
                    load8(xs + r * ldxs + lane * 16 + q * 8, xf);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[w][r] = fmaf(wf[q * 8 + i], xf[i], acc[w][r]);
                }
            }
        }
    }
#pragma unroll
    for (int w = 0; w < NW; ++w)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[w][r] = warp_sum(acc[w][r]);
}

#define MOE_RB 8  // activation rows per pass (W4A16)

// h[p, j] = bf16(bf16(silu(bf16(x . Wg_j))) * bf16(x . Wu_j)). grid (I / 32, max_active),
// block 256 (warp w: columns 4 w .. 4 w + 3 of the CTA's 32). smem: x rows [8][H] bf16.
// delta_gu (optional): routed-expert LoRA pre-activation deltas [pairs, 2 I] (gate | up),
// added as g = bf16(bf16(x . Wg) + d) before the SiLU.
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_w13_w4a16(
    const bf16* __restrict__ x, int topk, const int* __restrict__ expert_start, const int* __restrict__ pair_list,
    const int* __restrict__ active, const int* __restrict__ n_active, MoeW13 w, bf16* __restrict__ h, int H, int I,
    const bf16* __restrict__ delta_gu) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* xs = reinterpret_cast<bf16*>(smem);
    if ((int)blockIdx.y >= *n_active) return;
    const int e = active[blockIdx.y];
    const int p0 = expert_start[e], p1 = expert_start[e + 1];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const long long rows2 = 2LL * I;
    const uint8_t* wp = w.packed + (long long)e * rows2 * (H / 2);
    const uint8_t* ws = w.scale + (long long)e * rows2 * (H / 16);
    const float sg = w.scale2[2 * e], su = w.scale2[2 * e + 1];
    for (int q0 = p0; q0 < p1; q0 += MOE_RB) {
        const int nr = min(MOE_RB, p1 - q0);
        __syncthreads();
        for (int i = threadIdx.x; i < nr * (H / 8); i += blockDim.x) {
            const int rr = i / (H / 8), seg = i % (H / 8);
            const int xrow = pair_list[q0 + rr] / topk;
            *reinterpret_cast<uint4*>(xs + rr * H + seg * 8) =
                *reinterpret_cast<const uint4*>(x + (long long)xrow * H + seg * 8);
        }
        __syncthreads();
        for (int cc = 0; cc < 4; ++cc) {
            const int jcol = blockIdx.x * 32 + wid * 4 + cc;
            if (jcol >= I) continue;
            float ag[8], au[8];
            w4a16_dot_rows(wp + (long long)jcol * (H / 2), ws + (long long)jcol * (H / 16), sg, xs, H, nr, H, ag);
            w4a16_dot_rows(wp + (long long)(I + jcol) * (H / 2), ws + (long long)(I + jcol) * (H / 16), su, xs, H, nr,
                           H, au);
            if (lane == 0) {
                for (int rr = 0; rr < nr; ++rr) {
                    const int pair = pair_list[q0 + rr];
                    float g = rbf(ag[rr]), u = rbf(au[rr]);
                    if (delta_gu) {
                        const bf16* d = delta_gu + (long long)pair * 2 * I;
                        g = rbf(g + bf(d[jcol]));
                        u = rbf(u + bf(d[I + jcol]));
                    }
                    h[(long long)pair * I + jcol] = f2bf(rbf(silu_f(g)) * u);
                }
            }
        }
    }
}

struct MoeW2 {
    const uint8_t* packed;
    const uint8_t* scale;
    const float* scale2;
    const float* input_scale;
};

// y[p, n] = bf16(h_p . W2_n). grid (H / 64, max_active), block 256 (warp w: 8 columns).
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_w2_w4a16(
    const bf16* __restrict__ hbuf, const int* __restrict__ expert_start, const int* __restrict__ pair_list,
    const int* __restrict__ active, const int* __restrict__ n_active, MoeW2 w, bf16* __restrict__ y, int H, int I) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* hs = reinterpret_cast<bf16*>(smem);
    if ((int)blockIdx.y >= *n_active) return;
    const int e = active[blockIdx.y];
    const int p0 = expert_start[e], p1 = expert_start[e + 1];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const uint8_t* wp = w.packed + (long long)e * H * (I / 2);
    const uint8_t* ws = w.scale + (long long)e * H * (I / 16);
    const float s2 = w.scale2[e];
    if (I != 512) return;
    for (int q0 = p0; q0 < p1; q0 += MOE_RB) {
        const int nr = min(MOE_RB, p1 - q0);
        __syncthreads();
        for (int i = threadIdx.x; i < nr * (I / 8); i += blockDim.x) {
            const int rr = i / (I / 8), seg = i % (I / 8);
            *reinterpret_cast<uint4*>(hs + rr * I + seg * 8) =
                *reinterpret_cast<const uint4*>(hbuf + (long long)pair_list[q0 + rr] * I + seg * 8);
        }
        __syncthreads();
        {
            const int n0 = blockIdx.x * 64 + wid * 8;
            const uint8_t* rows[8];
            const uint8_t* srows[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                rows[t] = wp + (long long)(n0 + t) * (I / 2);
                srows[t] = ws + (long long)(n0 + t) * (I / 16);
            }
            float acc[8][8];
            w4a16_dot_k512<8>(rows, srows, s2, hs, I, nr, acc);
            if (lane == 0)
                for (int rr = 0; rr < nr; ++rr)
#pragma unroll
                    for (int t = 0; t < 8; ++t) y[(long long)pair_list[q0 + rr] * H + n0 + t] = f2bf(acc[t][rr]);
        }
    }
}

// ---------------------------------------------------------------------------------------
// W4A4: native block-scaled MMA m16n8k64 (e2m1 x e2m1, ue4m3 scale per 16, fp32 acc).
// Activations quantized per (row, 16) block with the expert's static input scale s:
//   bs = e4m3(min(amax / (6 s), 448)), q = e2m1_rn(x / (bs s))  (q = 0 when bs s == 0);
//   the MMA computes sum (q bs)(w sw); the epilogue multiplies by s * weight_scale_2.
// Fragments (same register layout as a 16 x 16 BF16 tile, 32 bytes of K per MMA):
//   A: a0 = row gid bytes 4 tq, a1 = row gid + 8, a2 / a3 = the same + 16 bytes;
//   B: b0 = weight row (n) gid bytes 4 tq, b1 = + 16 bytes;
//   scale A: lane supplies row gid + 8 (tq & 1) (4 ue4m3 bytes); scale B: row gid.
// Accumulator c0..c3 = (gid, 2tq), (gid, 2tq+1), (gid+8, 2tq), (gid+8, 2tq+1).
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ void mma_nvfp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                          uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    __trap();
#endif
}

// Quantize one 16-value group (bf16 source) -> 8 packed bytes + ue4m3 scale (oracle
// fake_quant_nvfp4_act).
__device__ __forceinline__ void quant_group16(const bf16* src, float s, uint8_t* dst, uint8_t* sdst) {
    float v[16];
    load8(src, *reinterpret_cast<float(*)[8]>(v));
    load8(src + 8, *reinterpret_cast<float(*)[8]>(v + 8));
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t bs8 = f32_to_e4m3_sat(fminf(amax / (6.0f * s), 448.0f));
    const float denom = fp8_e4m3_to_f32(bs8) * s;
    uint8_t out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (denom > 0.0f) out[i] = f32x2_to_e2m1x2(v[2 * i] / denom, v[2 * i + 1] / denom);
        else out[i] = 0;
    }
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2*>(out);
    *sdst = bs8;
}

// Fill both halves of m16n8k64 on prefill. The 8-row path keeps the smaller
// shared tile and supplies zeros for the upper fragment and its scales.
template<int Rows, int Stride, int ScaleStride>
__device__ __forceinline__ uint32_t activation_fragment(uint32_t (&a)[4], const uint8_t* data,
                                                        const uint8_t* scales, int gid, int tq, int kc) {
    const uint8_t* p = data + gid * Stride + kc * 32 + tq * 4;
    a[0] = *reinterpret_cast<const uint32_t*>(p);
    a[1] = Rows == 16 ? *reinterpret_cast<const uint32_t*>(p + 8 * Stride) : 0u;
    a[2] = *reinterpret_cast<const uint32_t*>(p + 16);
    a[3] = Rows == 16 ? *reinterpret_cast<const uint32_t*>(p + 8 * Stride + 16) : 0u;
    const int row = gid + 8 * (tq & 1);
    return row < Rows ? *reinterpret_cast<const uint32_t*>(scales + row * ScaleStride + kc * 4) : 0u;
}

// h = W4A4 gate / up GEMM + silu-mul (optional pre-SiLU LoRA delta_gu [pairs, 2 I]; optional
// BF16 copy h_out [pairs, I] for the routed-expert LoRA down), emitted already quantized for the down projection:
// hq row p (stride 2 I bytes) = e2m1 packed [I / 2] then ue4m3 group scales [I / 16]
// (w2 input scale w2_in[e]). grid (I / 32, max_active), block 128 (warp w: gate columns
// 8 w .. 8 w + 7 and the matching up columns of the CTA's 32).
// smem: two quantized copies of 16 prepacked or 8 raw rows (gate / up input scale).
#define W13_AS (1024 + 16)  // bytes per quantized row (H = 2048) + pad
// Two packed rows per routed pair, one per expert input scale. Stage 1 borrows
// the lane's W2 output buffer (2304 bytes per pair out of 4096 available).
extern "C" __global__ void qwen4_moe_pack_w13(const bf16* x, int topk, const int* ids,
                                               const float* scales, uint8_t* packed) {
    const int p = blockIdx.x, group = threadIdx.x, e = ids[p];
    const bf16* src = x + (long long)(p / topk) * 2048 + group * 16;
    uint8_t* gate = packed + (long long)p * 2 * 1152;
    uint8_t* up = gate + 1152;
    const float sg = scales[2 * e], su = scales[2 * e + 1];
    quant_group16(src, sg, gate + group * 8, gate + 1024 + group);
    if (__float_as_uint(sg) == __float_as_uint(su)) {
        // Each thread owns both packed copies of its 16-value group.
        reinterpret_cast<uint2*>(up)[group] = reinterpret_cast<const uint2*>(gate)[group];
        up[1024 + group] = gate[1024 + group];
    } else {
        quant_group16(src, su, up + group * 8, up + 1024 + group);
    }
}

// Every routed expert of this layer shares one gate and one up input scale (checked
// bit for bit on the host), so each token is quantized once instead of once per
// routed pair. Same bytes as qwen4_moe_pack_w13 for each of the token's pairs.
// grid M, block 128: packed [M][gate 1152 | up 1152].
extern "C" __global__ void qwen4_moe_pack_w13_tokens(const bf16* x, const float* scales, uint8_t* packed) {
    const int t = blockIdx.x, group = threadIdx.x;
    const bf16* src = x + (long long)t * 2048 + group * 16;
    uint8_t* gate = packed + (long long)t * 2 * 1152;
    uint8_t* up = gate + 1152;
    const float sg = scales[0], su = scales[1];
    quant_group16(src, sg, gate + group * 8, gate + 1024 + group);
    if (__float_as_uint(sg) == __float_as_uint(su)) {
        reinterpret_cast<uint2*>(up)[group] = reinterpret_cast<const uint2*>(gate)[group];
        up[1024 + group] = gate[1024 + group];
    } else {
        quant_group16(src, su, up + group * 8, up + 1024 + group);
    }
}

// A verification batch fits in one 8-row expert tile. Stream its packed
// weights with evict-first priority. Larger batches can reuse the weights
// across tiles and keep the ordinary read-only loads.
template<bool streaming>
__device__ __forceinline__ uint4 expert_weight(const uint8_t* p) {
    const uint4* v = reinterpret_cast<const uint4*>(p);
    return streaming ? __ldcs(v) : __ldg(v);
}

template<bool prepacked, bool streaming = false, bool by_token = false>
__device__ __forceinline__ void w13_w4a4_impl(
    const void* __restrict__ input, int topk, const int* __restrict__ expert_start, const int* __restrict__ pair_list,
    const int* __restrict__ active, const int* __restrict__ n_active, MoeW13 w, const float* __restrict__ w2_in,
    uint8_t* __restrict__ hq, int H, int I, const bf16* __restrict__ delta_gu, bf16* __restrict__ h_out) {
    constexpr int W4_ROWS = prepacked ? 16 : 8;
    __shared__ __align__(16) uint8_t Aq[2][W4_ROWS * W13_AS];
    __shared__ __align__(16) bf16 Hs[W4_ROWS][32 + 8];
    __shared__ __align__(16) uint8_t As[2][W4_ROWS * 128];
    // Four K-chunks keep raw tiles below 32 KiB and prepacked tiles below 48 KiB.
    constexpr int CHUNKS = 4;  // one uint4 of scales per weight row
    constexpr int W13_BS = CHUNKS * 32 + 16;  // 128 weight bytes per row + padding
    constexpr int SEGMENTS = CHUNKS * 32 / 16;  // uint4 loads per row
    constexpr int LOADS = 8 * SEGMENTS / 32;    // per lane, across eight rows
    __shared__ __align__(16) uint8_t Bs[4][2][8 * W13_BS];
    __shared__ int prow[W4_ROWS];
    if ((int)blockIdx.y >= *n_active || H != 2048) return;
    const int e = active[blockIdx.y];
    const int p0 = expert_start[e], p1 = expert_start[e + 1];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, gid = lane >> 2, tq = lane & 3;
    const long long rows2 = 2LL * I;
    const uint8_t* wp = w.packed + (long long)e * rows2 * (H / 2);
    const uint8_t* ws = w.scale + (long long)e * rows2 * (H / 16);
    const float s_in[2] = {w.input_scale[2 * e], w.input_scale[2 * e + 1]};
    const float s2[2] = {w.scale2[2 * e], w.scale2[2 * e + 1]};
    const int jcol = blockIdx.x * 32 + wid * 8;  // first gate column of this warp
    const uint8_t* sgp = ws + (long long)(jcol + gid) * (H / 16);
    const uint8_t* sup = ws + (long long)(I + jcol + gid) * (H / 16);
    // weights: each batch of 4 K-chunks is a contiguous 128 B per weight row; the warp
    // loads its 8 gate + 8 up rows with coalesced 16 B loads (prefetched one batch ahead
    // in registers) into a per-warp staging tile, then reads MMA fragments from it.
    uint8_t* sg_t = Bs[wid][0];
    uint8_t* su_t = Bs[wid][1];
    uint4 rg[LOADS], ru[LOADS];
    auto fetch = [&](int kc0) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int idx = lane + 32 * i, row = idx / SEGMENTS, seg = idx % SEGMENTS;
            rg[i] = expert_weight<streaming>(wp + (long long)(jcol + row) * (H / 2) + kc0 * 32 + seg * 16);
            ru[i] = expert_weight<streaming>(wp + (long long)(I + jcol + row) * (H / 2) + kc0 * 32 + seg * 16);
        }
    };
    const float s_h = w2_in[e];
    for (int q0 = p0; q0 < p1; q0 += W4_ROWS) {
        const int nr = min(W4_ROWS, p1 - q0);
        // first weight batch is in flight while the activations are quantized
        fetch(0);
        __syncthreads();
        if (tid < W4_ROWS) prow[tid] = tid < nr ? pair_list[q0 + tid] : -1;
        if (prepacked) {
            const int rr = tid / 8, seg = tid % 8;
            const int pair = rr < nr ? pair_list[q0 + rr] : 0;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int src = by_token ? pair / topk : pair;
                const uint8_t* row = static_cast<const uint8_t*>(input) + ((long long)src * 2 + v) * 1152;
                uint4* dst = reinterpret_cast<uint4*>(Aq[v] + rr * W13_AS);
#pragma unroll
                for (int s = seg; s < 64; s += 8) {
                    dst[s] = rr < nr ? reinterpret_cast<const uint4*>(row)[s] : make_uint4(0,0,0,0);
                }
                reinterpret_cast<uint4*>(As[v] + rr * 128)[seg] =
                    rr < nr ? reinterpret_cast<const uint4*>(row + 1024)[seg] : make_uint4(0,0,0,0);
            }
        } else for (int i = tid; i < W4_ROWS * (H / 16); i += 128) {
            const int rr = i / (H / 16), gq = i % (H / 16);
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                uint8_t* dst = Aq[v] + rr * W13_AS + gq * 8;
                uint8_t* sd = As[v] + rr * 128 + gq;
                if (v == 1 && __float_as_uint(s_in[0]) == __float_as_uint(s_in[1])) {
                    *reinterpret_cast<uint2*>(dst) =
                        *reinterpret_cast<const uint2*>(Aq[0] + rr * W13_AS + gq * 8);
                    *sd = As[0][rr * 128 + gq];
                } else if (rr < nr) {
                    const int xrow = pair_list[q0 + rr] / topk;
                    quant_group16(static_cast<const bf16*>(input) + (long long)xrow * H + gq * 16, s_in[v], dst, sd);
                } else {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
                    *sd = 0;
                }
            }
        }
        __syncthreads();
        float cg[4] = {0, 0, 0, 0}, cu[4] = {0, 0, 0, 0};
        for (int kc0 = 0; kc0 < H / 64; kc0 += CHUNKS) {
            __syncwarp();
#pragma unroll
            for (int i = 0; i < LOADS; ++i) {
                const int idx = lane + 32 * i, row = idx / SEGMENTS, seg = idx % SEGMENTS;
                *reinterpret_cast<uint4*>(sg_t + row * W13_BS + seg * 16) = rg[i];
                *reinterpret_cast<uint4*>(su_t + row * W13_BS + seg * 16) = ru[i];
            }
            __syncwarp();
            if (kc0 + CHUNKS < H / 64) fetch(kc0 + CHUNKS);
            // Each stage consumes exactly one aligned vector of scales per weight row.
            const uint4 sg = __ldg(reinterpret_cast<const uint4*>(sgp + kc0 * 4));
            const uint4 su = __ldg(reinterpret_cast<const uint4*>(sup + kc0 * 4));
            const uint32_t sbg[CHUNKS] = {sg.x, sg.y, sg.z, sg.w};
            const uint32_t sbu[CHUNKS] = {su.x, su.y, su.z, su.w};
#pragma unroll
            for (int b = 0; b < CHUNKS; ++b) {
                const int kc = kc0 + b, lb = b * 32 + tq * 4;
                uint32_t ag[4], au[4];
                const uint32_t sag = activation_fragment<W4_ROWS, W13_AS, 128>(ag, Aq[0], As[0], gid, tq, kc);
                const uint32_t sau = activation_fragment<W4_ROWS, W13_AS, 128>(au, Aq[1], As[1], gid, tq, kc);
                const uint32_t g0 = *reinterpret_cast<const uint32_t*>(sg_t + gid * W13_BS + lb);
                const uint32_t g1 = *reinterpret_cast<const uint32_t*>(sg_t + gid * W13_BS + lb + 16);
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(su_t + gid * W13_BS + lb);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(su_t + gid * W13_BS + lb + 16);
                mma_nvfp4(cg, ag, g0, g1, sag, sbg[b]);
                mma_nvfp4(cu, au, u0, u1, sau, sbu[b]);
            }
        }
        const float fg = s_in[0] * s2[0], fu = s_in[1] * s2[1];
#pragma unroll
        for (int q = 0; q < W4_ROWS / 4; ++q) {
            const int rr = gid + (q / 2) * 8;
            const int col = jcol + 2 * tq + (q & 1);
            float g = rbf(cg[q] * fg), u = rbf(cu[q] * fu);
            if (delta_gu && rr < nr) {  // LoRA pre-activation deltas [pairs, 2 I]
                const bf16* d = delta_gu + (long long)prow[rr] * 2 * I;
                g = rbf(g + bf(d[col]));
                u = rbf(u + bf(d[I + col]));
            }
            const bf16 hb = f2bf(rbf(silu_f(g)) * u);
            Hs[rr][col - blockIdx.x * 32] = hb;
            if (h_out && rr < nr) h_out[(long long)prow[rr] * I + col] = hb;  // BF16 h for the LoRA down
        }
        // fused down-projection activation quantization: the CTA's 32 h columns are two
        // 16-wide ue4m3 groups per row (identical to quantizing the BF16 h row in w2).
        __syncthreads();
        if (tid < 2 * W4_ROWS) {
            const int rr = tid >> 1, g = tid & 1;
            if (rr < nr) {
                uint8_t* row = hq + (long long)prow[rr] * I * 2;
                const int gq = blockIdx.x * 2 + g;
                quant_group16(&Hs[rr][g * 16], s_h, row + gq * 8, row + I / 2 + gq);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_moe_w13_w4a4(
    const bf16* x, int topk, const int* starts, const int* pairs, const int* active, const int* n_active,
    MoeW13 w, const float* w2_in, uint8_t* hq, int H, int I, const bf16* delta_gu, bf16* h_out) {
    w13_w4a4_impl<false>(x, topk, starts, pairs, active, n_active, w, w2_in, hq, H, I, delta_gu, h_out);
}

extern "C" __global__ void __launch_bounds__(128) qwen4_moe_w13_stream(
    const bf16* x, int topk, const int* starts, const int* pairs, const int* active, const int* n_active,
    MoeW13 w, const float* w2_in, uint8_t* hq, int H, int I, const bf16* delta_gu, bf16* h_out) {
    w13_w4a4_impl<false, true>(x, topk, starts, pairs, active, n_active, w, w2_in, hq, H, I, delta_gu, h_out);
}

extern "C" __global__ void __launch_bounds__(128) qwen4_moe_w13_prepacked(
    const uint8_t* x, int topk, const int* starts, const int* pairs, const int* active, const int* n_active,
    MoeW13 w, const float* w2_in, uint8_t* hq, int H, int I, const bf16* delta_gu, bf16* h_out) {
    w13_w4a4_impl<true>(x, topk, starts, pairs, active, n_active, w, w2_in, hq, H, I, delta_gu, h_out);
}

// qwen4_moe_w13_prepacked over per-token packed rows (qwen4_moe_pack_w13_tokens).
extern "C" __global__ void __launch_bounds__(128) qwen4_moe_w13_prepacked_tokens(
    const uint8_t* x, int topk, const int* starts, const int* pairs, const int* active, const int* n_active,
    MoeW13 w, const float* w2_in, uint8_t* hq, int H, int I, const bf16* delta_gu, bf16* h_out) {
    w13_w4a4_impl<true, false, true>(x, topk, starts, pairs, active, n_active, w, w2_in, hq, H, I, delta_gu, h_out);
}

// y = W4A4 down GEMM over the pre-quantized hq rows (see qwen4_moe_w13_w4a4). grid
// (H / 64, max_active), block 128 (warp w: 16 columns, 2 MMA n-tiles, K = I = 512). The
// warp's weights and block scales are loaded once into registers before the activations.
#define W2_AS (256 + 16)
template<bool streaming>
__device__ __forceinline__ void w2_w4a4_impl(
    const uint8_t* __restrict__ hq, const int* __restrict__ expert_start, const int* __restrict__ pair_list,
    const int* __restrict__ active, const int* __restrict__ n_active, MoeW2 w, bf16* __restrict__ y, int H, int I) {
    constexpr int W4_ROWS = streaming ? 8 : 16;
    __shared__ __align__(16) uint8_t Aq[W4_ROWS * W2_AS];
    __shared__ __align__(16) uint8_t As[W4_ROWS * 32];
    constexpr int W4_BS = 256 + 16;  // staged weight row: 8 K-chunks of 32 B + pad
    __shared__ __align__(16) uint8_t Bs[4][16 * W4_BS];
    __shared__ int prow[W4_ROWS];
    if ((int)blockIdx.y >= *n_active || I != 512) return;
    const int e = active[blockIdx.y];
    const int p0 = expert_start[e], p1 = expert_start[e + 1];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, gid = lane >> 2, tq = lane & 3;
    const uint8_t* wp = w.packed + (long long)e * H * (I / 2);
    const uint8_t* ws = w.scale + (long long)e * H * (I / 16);
    const int n0 = blockIdx.x * 64 + wid * 16;
    uint4 rb[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + 32 * i, row = idx >> 4, seg = idx & 15;
        rb[i] = expert_weight<streaming>(wp + (long long)(n0 + row) * (I / 2) + seg * 16);
    }
    uint4 sbv[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const uint4* sp = reinterpret_cast<const uint4*>(ws + (long long)(n0 + nt * 8 + gid) * (I / 16));
        sbv[nt][0] = __ldg(sp);
        sbv[nt][1] = __ldg(sp + 1);
    }
    const float f = w.input_scale[e] * w.scale2[e];
    uint8_t* bt = Bs[wid];
    for (int q0 = p0; q0 < p1; q0 += W4_ROWS) {
        const int nr = min(W4_ROWS, p1 - q0);
        __syncthreads();
        if (tid < W4_ROWS) prow[tid] = tid < nr ? pair_list[q0 + tid] : -1;
        // copy the quantized rows: 16 x 16 B packed + 2 x 16 B scales per row
        for (int i = tid; i < W4_ROWS * 18; i += 128) {
            const int rr = i / 18, seg = i % 18;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (rr < nr)
                v = *reinterpret_cast<const uint4*>(hq + (long long)pair_list[q0 + rr] * I * 2 + seg * 16);
            if (seg < 16) *reinterpret_cast<uint4*>(Aq + rr * W2_AS + seg * 16) = v;
            else *reinterpret_cast<uint4*>(As + rr * 32 + (seg - 16) * 16) = v;
        }
        if (q0 == p0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = lane + 32 * i, row = idx >> 4, seg = idx & 15;
                *reinterpret_cast<uint4*>(bt + row * W4_BS + seg * 16) = rb[i];
            }
        }
        __syncthreads();
        float c[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int kb = kc * 32 + tq * 4;
            uint32_t a[4];
            const uint32_t sa = activation_fragment<W4_ROWS, W2_AS, 32>(a, Aq, As, gid, tq, kc);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint8_t* br = bt + (nt * 8 + gid) * W4_BS;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br + kb);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(br + kb + 16);
                const uint32_t* sw = reinterpret_cast<const uint32_t*>(&sbv[nt][kc >> 2]);
                mma_nvfp4(c[nt], a, b0, b1, sa, sw[kc & 3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int q = 0; q < W4_ROWS / 4; ++q) {
                const int rr = gid + (q / 2) * 8;
                const int col = n0 + nt * 8 + 2 * tq + (q & 1);
                if (rr < nr) y[(long long)prow[rr] * H + col] = f2bf(c[nt][q] * f);
            }
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_moe_w2_w4a4(
    const uint8_t* __restrict__ hq, const int* __restrict__ expert_start, const int* __restrict__ pair_list,
    const int* __restrict__ active, const int* __restrict__ n_active, MoeW2 w, bf16* __restrict__ y, int H, int I) {
    w2_w4a4_impl<false>(hq, expert_start, pair_list, active, n_active, w, y, H, I);
}

extern "C" __global__ void __launch_bounds__(128) qwen4_moe_w2_stream(
    const uint8_t* __restrict__ hq, const int* __restrict__ expert_start, const int* __restrict__ pair_list,
    const int* __restrict__ active, const int* __restrict__ n_active, MoeW2 w, bf16* __restrict__ y, int H, int I) {
    w2_w4a4_impl<true>(hq, expert_start, pair_list, active, n_active, w, y, H, I);
}

// =======================================================================================
// Shared expert (BF16): h = bf16(bf16(silu(bf16(x . Wg))) * bf16(x . Wu)) [M, I] and the
// gate logit sg = bf16(x . Wsg) [M]. grid (I / 8 + 1, ceil(M / 8)), block 256; the last
// x-block computes sg.
// =======================================================================================
extern "C" __global__ void qwen4_shared_gate_up_bf16(const bf16* __restrict__ x, const bf16* __restrict__ wg,
                                                     const bf16* __restrict__ wu, const bf16* __restrict__ wsg,
                                                     bf16* __restrict__ h, bf16* __restrict__ sg, int M, int H,
                                                     int I, const bf16* __restrict__ delta_gu) {
    const int r0 = blockIdx.y * 8;
    if (r0 >= M) return;
    const int nr = min(8, M - r0);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const bf16* xr = x + (long long)r0 * H;
    if ((int)blockIdx.x == I / 8) {
        if (wid != 0) return;
        float acc[8];
        warp_dot_rows<8>(wsg, xr, H, nr, H, acc);
        if (lane == 0)
            for (int r = 0; r < nr; ++r) sg[r0 + r] = f2bf(acc[r]);
        return;
    }
    const int j = blockIdx.x * 8 + wid;
    if (j >= I) return;
    float ag[8], au[8];
    warp_dot_rows<8>(wg + (long long)j * H, xr, H, nr, H, ag);
    warp_dot_rows<8>(wu + (long long)j * H, xr, H, nr, H, au);
    if (lane == 0)
        for (int r = 0; r < nr; ++r) {
            float g = rbf(ag[r]), u = rbf(au[r]);
            if (delta_gu) {  // LoRA pre-activation deltas [M, 2 I] (gate | up)
                const bf16* d = delta_gu + (long long)(r0 + r) * 2 * I;
                g = rbf(g + bf(d[j]));
                u = rbf(u + bf(d[I + j]));
            }
            h[(long long)(r0 + r) * I + j] = f2bf(rbf(silu_f(g)) * u);
        }
}

// =======================================================================================
// MoE combine (HF order): acc = 0; for experts in ascending id: acc = bf16(acc +
// bf16(y_e * w_e)); out = bf16(acc + bf16(bf16(sigmoid(sg)) * y_shared)).
// y [M * topk, H] by pair; y_sh [M, H]. grid M, block 256.
// =======================================================================================
extern "C" __global__ void qwen4_moe_combine_bf16(const bf16* __restrict__ y, const int* __restrict__ topk_ids,
                                                  const bf16* __restrict__ topk_w, const bf16* __restrict__ y_sh,
                                                  const bf16* __restrict__ sg, bf16* __restrict__ out, int M, int topk,
                                                  int H) {
    const int r = blockIdx.x;
    if (r >= M || topk > 8) return;
    int order[8];
    for (int k = 0; k < topk; ++k) order[k] = k;
    for (int a = 1; a < topk; ++a) {
        const int o = order[a];
        int b = a - 1;
        while (b >= 0 && topk_ids[r * topk + order[b]] > topk_ids[r * topk + o]) {
            order[b + 1] = order[b];
            --b;
        }
        order[b + 1] = o;
    }
    const float gsh = y_sh ? rbf(sigmoid_f(bf(sg[r]))) : 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k) {
            const int slot = order[k];
            const float yv = bf(y[((long long)r * topk + slot) * H + c]);
            acc = rbf(acc + rbf(yv * bf(topk_w[r * topk + slot])));
        }
        if (y_sh) acc = rbf(acc + rbf(gsh * bf(y_sh[(long long)r * H + c])));
        out[(long long)r * H + c] = f2bf(acc);
    }
}

// =======================================================================================
// Wave 3: dense BF16 / rowwise-FP8 linears and engine glue.
//
// Dense weights are `[N, K]` BF16, or `[N, K]` E4M3 with an f32 row scale (`--fp8-dense`):
//   y[r, n] = bf16(scale[n] * sum_k x[r, k] w[n, k])        (scale = 1 for BF16)
// `out_f32` stores the same BF16-rounded value as f32 (logits).
// =======================================================================================

// 16 E4M3 bytes -> 16 floats (exact, via half2).
__device__ __forceinline__ void fp8x16_to_f32(const uint4 u, float (&f)[16]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] >> (16 * j)), __NV_E4M3);
            __half2 h;
            memcpy(&h, &hr, sizeof(h));
            const float2 v = __half22float2(h);
            f[4 * i + 2 * j] = v.x;
            f[4 * i + 2 * j + 1] = v.y;
        }
    }
}

// Lane-strided dots of one E4M3 weight row against up to R BF16 rows. Lane l owns the
// 16-element chunks k0 = 16 l + 512 j; fixed order and butterfly, so row independent.
template <int R>
__device__ __forceinline__ void warp_dot_rows_fp8(const uint8_t* __restrict__ w, const bf16* __restrict__ x,
                                                  long long ldx, int nr, int K, float (&acc)[R]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int k0 = lane * 16; k0 < K; k0 += 512) {
        float wf[16];
        fp8x16_to_f32(__ldg(reinterpret_cast<const uint4*>(w + k0)), wf);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                float xa[8], xb[8];
                load8(x + (long long)r * ldx + k0, xa);
                load8(x + (long long)r * ldx + k0 + 8, xb);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], xa[i], acc[r]);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[8 + i], xb[i], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = warp_sum(acc[r]);
}

__device__ __forceinline__ void dense_store(void* y, long long ldy, int r, int n, float v, int out_f32) {
    if (out_f32)
        reinterpret_cast<float*>(y)[(long long)r * ldy + n] = rbf(v);
    else
        reinterpret_cast<bf16*>(y)[(long long)r * ldy + n] = f2bf(v);
}

// Row-independent skinny linear (decode / verify, any M in passes of 8 rows). One warp per
// output column. `wscale` null = BF16 weights. grid (ceil(N / 8), ceil(M / 8)), block 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_gemv(const bf16* __restrict__ x, long long ldx,
                                                                   const void* __restrict__ w,
                                                                   const float* __restrict__ wscale, void* y,
                                                                   long long ldy, int M, int N, int K, int out_f32) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8;
    if (n >= N || r0 >= M) return;
    const int nr = min(8, M - r0);
    float acc[8];
    if (wscale) {
        warp_dot_rows_fp8<8>(reinterpret_cast<const uint8_t*>(w) + (long long)n * K, x + r0 * ldx, ldx, nr, K, acc);
        const float s = __ldg(wscale + n);
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] *= s;
    } else {
        warp_dot_rows<8>(reinterpret_cast<const bf16*>(w) + (long long)n * K, x + r0 * ldx, ldx, nr, K, acc);
    }
    if ((threadIdx.x & 31) == 0)
        for (int r = 0; r < nr; ++r) dense_store(y, ldy, r0 + r, n, acc[r], out_f32);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    return (uint32_t)f2bf(lo) | ((uint32_t)f2bf(hi) << 16);
}

// Prefill linear on BF16 tensor cores (M > 8): CTA tile 64 x 128 x 32, 8 warps of 32 x 32,
// register-prefetched double-buffered shared tiles. E4M3 weights are widened to BF16 (exact)
// while staging; the row scale is applied in the fp32 epilogue. K % 32 == 0.
// grid (ceil(N / 128), ceil(M / 64)), block 256.
#define DG_BM 64
#define DG_BN 128
#define DG_BK 32
#define DG_S 40  // bf16 row stride of the shared tiles (80 B: conflict-free ldmatrix)
struct DenseSlice {
    const void* w;
    const float* scale;
    void* y;
    long long ldy;
    int n, end;
};
struct DenseGroup { DenseSlice slices[4]; };
static_assert(sizeof(DenseGroup) == 160);

__device__ __forceinline__ int dense_slice(const DenseGroup& group, int& tile) {
    int p = 0;
    while (tile >= group.slices[p].end) ++p;
    if (p) tile -= group.slices[p - 1].end;
    return p;
}

__device__ __forceinline__ void fp8x8_to_f32(uint32_t w0, uint32_t w1, float (&f)[8]) {
    const uint32_t w[2] = {w0, w1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] >> (16 * j)), __NV_E4M3);
            __half2 h;
            memcpy(&h, &hr, sizeof(h));
            const float2 v = __half22float2(h);
            f[4 * i + 2 * j] = v.x;
            f[4 * i + 2 * j + 1] = v.y;
        }
    }
}

// Preserve the reference lane assignment: FP8 uses 16-wide chunks, BF16 uses 8.
// Process each FP8 chunk in two halves to bound the live weight registers while
// issuing a single 128-bit weight load per 16-byte chunk and unpacking only 8 E4M3 values per half.
template<bool FP8>
__device__ __forceinline__ void dense_four(const DenseSlice& d, const bf16* x, long long ldx,
                                          int m, int k, int n, int out_f32) {
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 8;
    const int nr = min(8, m - r0);
    if (nr <= 0) return;
    float acc[4][8] = {};
    constexpr int width = FP8 ? 16 : 8;
    const bool aligned = !(k & (width - 1)) && !(ldx & 7);
    if (FP8 && aligned && nr == 1) {
        for (int base = lane * 16; base < k; base += 512) {
            uint4 w16[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                w16[c] = (n + c < d.n)
                    ? __ldg(reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(d.w) + (long long)(n + c) * k + base))
                    : make_uint4(0, 0, 0, 0);
            }
            float xv0[8], xv1[8];
            load8(x + (long long)r0 * ldx + base, xv0);
            load8(x + (long long)r0 * ldx + base + 8, xv1);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float wf[8];
                fp8x8_to_f32(w16[c].x, w16[c].y, wf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[c][0] = fmaf(wf[i], xv0[i], acc[c][0]);
                fp8x8_to_f32(w16[c].z, w16[c].w, wf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[c][0] = fmaf(wf[i], xv1[i], acc[c][0]);
            }
        }
    } else if (FP8 && aligned) {
        for (int base = lane * 16; base < k; base += 512) {
            uint4 w16[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                w16[c] = (n + c < d.n)
                    ? __ldg(reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(d.w) + (long long)(n + c) * k + base))
                    : make_uint4(0, 0, 0, 0);
            }
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int k0 = base + half * 8;
                float w[4][8];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (half == 0) fp8x8_to_f32(w16[c].x, w16[c].y, w[c]);
                    else fp8x8_to_f32(w16[c].z, w16[c].w, w[c]);
                }
                for (int r = 0; r < nr; ++r) {
                    float xv[8];
                    load8(x + (long long)(r0 + r) * ldx + k0, xv);
#pragma unroll
                    for (int c = 0; c < 4; ++c)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[c][r] = fmaf(w[c][i], xv[i], acc[c][r]);
                }
            }
        }
    } else {
        const bool align8 = !(k & 7) && !(ldx & 7);
        for (int base = lane * width; base < k; base += 32 * width) {
#pragma unroll 1
            for (int off = 0; off < width && base + off < k; off += 8) {
                const int k0 = base + off;
                float w[4][8] = {};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (n + c >= d.n) continue;
                    const long long idx = (long long)(n + c) * k + k0;
                    if (FP8) {
                        const auto* a = static_cast<const uint8_t*>(d.w) + idx;
                        if (align8) {
                            uint2 bits = __ldg(reinterpret_cast<const uint2*>(a));
                            fp8x8_to_f32(bits.x, bits.y, w[c]);
                        } else {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                if (k0 + i < k) w[c][i] = fp8_e4m3_to_f32(a[i]);
                        }
                    } else {
                        const auto* a = static_cast<const bf16*>(d.w) + idx;
                        if (align8) load8(a, w[c]);
                        else {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                if (k0 + i < k) w[c][i] = bf(a[i]);
                        }
                    }
                }
                for (int r = 0; r < nr; ++r) {
                    const bf16* a = x + (long long)(r0 + r) * ldx + k0;
                    float xv[8] = {};
                    if (align8) load8(a, xv);
                    else {
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            if (k0 + i < k) xv[i] = bf(a[i]);
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[c][r] = fmaf(w[c][i], xv[i], acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (n + c >= d.n) continue;
        const float scale = FP8 ? __ldg(d.scale + n + c) : 1.f;
        for (int r = 0; r < nr; ++r) {
            float v = warp_sum(acc[c][r]) * scale;
            if (!lane) dense_store(d.y, d.ldy, r0 + r, n + c, v, out_f32);
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) qwen4_dense_gemv_grouped(
    const __grid_constant__ DenseGroup group, const bf16* x, long long ldx, int m, int k, int out_f32) {
    int tile = blockIdx.x;
    const auto& d = group.slices[dense_slice(group, tile)];
    const int n = tile * 16 + (threadIdx.x >> 5) * 4;
    if (n >= d.n) return;
    if (d.scale) dense_four<true>(d, x, ldx, m, k, n, out_f32);
    else dense_four<false>(d, x, ldx, m, k, n, out_f32);
}

template<bool HC_PARTIAL = false>
__device__ __forceinline__ void dense_mma_tile(
    const bf16* __restrict__ x, long long ldx, const void* __restrict__ w, const float* __restrict__ wscale,
    void* __restrict__ y, long long ldy, int M, int N, int K, int out_f32, int m_blk, int tile) {
    __shared__ __align__(16) bf16 As[2][DG_BM * DG_S];
    __shared__ __align__(16) bf16 Bs[2][DG_BN * DG_S];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = m_blk * DG_BM, n0 = tile * DG_BN;
    const int wm = (warp >> 2) * 32, wn = (warp & 3) * 32;
    const bool fp8 = wscale != nullptr;
    const int a_r = tid >> 2, a_c = (tid & 3) * 8;
    uint4 ra, rb[2];
    auto gload = [&](int k0) {
        const int gm = m0 + a_r;
        ra = gm < M ? *reinterpret_cast<const uint4*>(x + (long long)gm * ldx + k0 + a_c) : make_uint4(0, 0, 0, 0);
        if (fp8) {
            const int br = tid >> 1, bc = (tid & 1) * 16, gn = n0 + br;
            rb[0] = gn < N ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w) +
                                                                (long long)gn * K + k0 + bc))
                           : make_uint4(0, 0, 0, 0);
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int br = a_r + 64 * i, gn = n0 + br;
                rb[i] = gn < N ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(w) +
                                                                    (long long)gn * (HC_PARTIAL ? 8192 : K) + k0 + a_c))
                               : make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto sstore = [&](int buf) {
        *reinterpret_cast<uint4*>(&As[buf][a_r * DG_S + a_c]) = ra;
        if (fp8) {
            const int br = tid >> 1, bc = (tid & 1) * 16;
            float f[16];
            fp8x16_to_f32(rb[0], f);
            uint4 lo = make_uint4(pack_bf2(f[0], f[1]), pack_bf2(f[2], f[3]), pack_bf2(f[4], f[5]), pack_bf2(f[6], f[7]));
            uint4 hi = make_uint4(pack_bf2(f[8], f[9]), pack_bf2(f[10], f[11]), pack_bf2(f[12], f[13]),
                                  pack_bf2(f[14], f[15]));
            *reinterpret_cast<uint4*>(&Bs[buf][br * DG_S + bc]) = lo;
            *reinterpret_cast<uint4*>(&Bs[buf][br * DG_S + bc + 8]) = hi;
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4*>(&Bs[buf][(a_r + 64 * i) * DG_S + a_c]) = rb[i];
        }
    };
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    gload(0);
    sstore(0);
    __syncthreads();
    const int nk = K / DG_BK;
    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nk) gload((kt + 1) * DG_BK);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t af[2][4], bfr[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                ldmatrix_x4(af[mi], &As[buf][(wm + mi * 16 + (lane & 15)) * DG_S + ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np)
                ldmatrix_x4(bfr[np], &Bs[buf][(wn + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * DG_S + ks * 16 +
                                             ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 4; ++nj)
                    mma_bf16_16816(acc[mi][nj], af[mi], bfr[nj >> 1][(nj & 1) * 2], bfr[nj >> 1][(nj & 1) * 2 + 1]);
        }
        if (kt + 1 < nk) sstore(buf ^ 1);
        __syncthreads();
    }
    const int gid = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int n = n0 + wn + nj * 8 + tq * 2 + c;
            if (n >= N) continue;
            const float s = fp8 ? __ldg(wscale + n) : 1.0f;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + wm + mi * 16 + gid + h * 8;
                    if (r < M) {
                        const float value = acc[mi][nj][h * 2 + c] * s;
                        if (HC_PARTIAL) reinterpret_cast<float*>(y)[r * ldy + n] = value;
                        else dense_store(y, ldy, r, n, value, out_f32);
                    }
                }
            }
        }
    }
}

// Swizzle CTAs into 16-row-tile (<= 1024 rows = 4..8 MiB of X) super-strips so all M-tiles
// share each 128-col weight tile in GB10's 24 MiB L2 instead of cyclically streaming >24 MiB.
__device__ __forceinline__ void dense_mma_cta_swizzle(int& m_blk, int& tile) {
    const int grid_n = (int)gridDim.x, grid_m = (int)gridDim.y;
    const int cta = (int)blockIdx.x + (int)blockIdx.y * grid_n;
    constexpr int group_m = 16;
    const int m_base = (cta / (group_m * grid_n)) * group_m;
    const int rem = cta - m_base * grid_n;
    const int cur_gm = min(group_m, grid_m - m_base);
    m_blk = m_base + (rem % cur_gm);
    tile = rem / cur_gm;
}

extern "C" __global__ void __launch_bounds__(256) qwen4_dense_gemm_mma(const bf16* __restrict__ x, long long ldx,
                                                                       const void* __restrict__ w,
                                                                       const float* __restrict__ wscale, void* y,
                                                                       long long ldy, int M, int N, int K,
                                                                       int out_f32) {
    int m_blk, tile;
    dense_mma_cta_swizzle(m_blk, tile);
    dense_mma_tile(x, ldx, w, wscale, y, ldy, M, N, K, out_f32, m_blk, tile);
}

extern "C" __global__ void __launch_bounds__(256) qwen4_dense_gemm_mma_grouped(
    const __grid_constant__ DenseGroup group, const bf16* __restrict__ x, long long ldx, int m, int k, int out_f32) {
    int m_blk, tile;
    dense_mma_cta_swizzle(m_blk, tile);
    const auto& d = group.slices[dense_slice(group, tile)];
    dense_mma_tile(x, ldx, d.w, d.scale, d.y, d.ldy, m, d.n, k, out_f32, m_blk, tile);
}

// Shared expert gate / up for rowwise-FP8 weights (same rounding as the BF16 kernel):
// h = bf16(bf16(silu(bf16(sg_g * x . Wg))) * bf16(sg_u * x . Wu)); the BF16 gate logit
// sg = bf16(x . Wsg). grid (I / 8 + 1, ceil(M / 8)), block 256.
extern "C" __global__ void qwen4_shared_gate_up_fp8(const bf16* __restrict__ x, const uint8_t* __restrict__ wg,
                                                    const float* __restrict__ sgs, const uint8_t* __restrict__ wu,
                                                    const float* __restrict__ sus, const bf16* __restrict__ wsg,
                                                    bf16* __restrict__ h, bf16* __restrict__ sg, int M, int H, int I,
                                                    const bf16* __restrict__ delta_gu) {
    const int r0 = blockIdx.y * 8;
    if (r0 >= M) return;
    const int nr = min(8, M - r0);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const bf16* xr = x + (long long)r0 * H;
    if ((int)blockIdx.x == I / 8) {
        if (wid != 0) return;
        float acc[8];
        warp_dot_rows<8>(wsg, xr, H, nr, H, acc);
        if (lane == 0)
            for (int r = 0; r < nr; ++r) sg[r0 + r] = f2bf(acc[r]);
        return;
    }
    const int j = blockIdx.x * 8 + wid;
    if (j >= I) return;
    float ag[8], au[8];
    warp_dot_rows_fp8<8>(wg + (long long)j * H, xr, H, nr, H, ag);
    warp_dot_rows_fp8<8>(wu + (long long)j * H, xr, H, nr, H, au);
    const float s_g = __ldg(sgs + j), s_u = __ldg(sus + j);
    if (lane == 0)
        for (int r = 0; r < nr; ++r) {
            float g = rbf(ag[r] * s_g), u = rbf(au[r] * s_u);
            if (delta_gu) {  // LoRA pre-activation deltas [M, 2 I] (gate | up)
                const bf16* d = delta_gu + (long long)(r0 + r) * 2 * I;
                g = rbf(g + bf(d[j]));
                u = rbf(u + bf(d[I + j]));
            }
            h[(long long)(r0 + r) * I + j] = f2bf(rbf(silu_f(g)) * u);
        }
}

// h = bf16(bf16(silu(g)) * u) over n BF16 elements (prefill shared expert after MMA).
extern "C" __global__ void qwen4_silu_mul_bf16(const bf16* __restrict__ g, const bf16* __restrict__ u,
                                               bf16* __restrict__ h, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        h[i] = f2bf(rbf(silu_f(bf(g[i]))) * bf(u[i]));
}

// Drafter taps: dst[r * ldd + c] = src[r * lds + c] (mean4 = 0), or the mean of the four
// residual streams bf16((s0 + s1 + s2 + s3) / 4) (mean4 = 1). grid (ceil(H / 256), M).
extern "C" __global__ void qwen4_tap_rows_bf16(const bf16* __restrict__ src, long long lds, bf16* __restrict__ dst,
                                               long long ldd, int M, int H, int mean4) {
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= H) return;
    const bf16* s = src + (long long)r * lds;
    if (mean4) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) acc += bf(s[k * H + c]);
        dst[(long long)r * ldd + c] = f2bf(acc / 4.0f);
    } else {
        dst[(long long)r * ldd + c] = s[c];
    }
}

// Greedy argmax of each logits row (first index of the maximum, like the host loop).
// grid M, block 1024.
extern "C" __global__ void __launch_bounds__(1024) qwen4_argmax_rows(const float* __restrict__ logits, long long ld,
                                                                     int V, int* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* row = logits + (long long)blockIdx.x * ld;
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) {
        sv[wid] = bv;
        si[wid] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        out[blockIdx.x] = bi == 0x7FFFFFFF ? 0 : bi;
    }
}

// Greedy speculative acceptance: accept argmax[0..], stopping at an EOS id, at `budget`
// emitted tokens, or when the next draft token differs from this argmax. One thread.
// io = [budget, ...]; writes *acc (>= 1).
extern "C" __global__ void qwen4_accept_greedy(const int* __restrict__ argmax, const int* __restrict__ tokens,
                                               int M, const int* __restrict__ eos, int n_eos,
                                               const int* __restrict__ d_budget, int* __restrict__ acc) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int budget = *d_budget;
    int n = 0;
    for (int i = 0; i < M; ++i) {
        const int t = argmax[i];
        ++n;
        bool stop = n >= budget;
        for (int e = 0; e < n_eos; ++e) stop |= t == eos[e];
        if (stop || i + 1 >= M || tokens[i + 1] != t) break;
    }
    *acc = n;
}

// End of a commit: copies logits row n - 1 of `src [*, ld]` into `dst [V]` (n = accepted
// rows; n == 0 or src == null leaves dst) and advances *d_pos by n. Last launch of a commit,
// so every other commit kernel has read the old position. grid ceil(V / 256), block 256.
extern "C" __global__ void qwen4_commit_finalize(const float* __restrict__ src, long long ld, float* __restrict__ dst,
                                                 int V, int n_host, const int* __restrict__ d_n,
                                                 int* __restrict__ d_pos) {
    const int n = resolve_n(n_host, d_n);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (src && n > 0 && i < V) dst[i] = src[(long long)(n - 1) * ld + i];
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_pos) *d_pos += n;
}

// Eight independent FP32 partials improve occupancy at small M and limit
// accumulation depth. Do not use dense_store here: it rounds even F32 logits.
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_down_partial(
    const bf16* x, const bf16* w, float* partial, int m) {
    const int k0 = blockIdx.z * 1024;
    dense_mma_tile<true>(x + k0, 8192, w + k0, nullptr, partial + blockIdx.z * m * 256,
                         256, m, 256, 1024, 1, blockIdx.y, blockIdx.x);
}

extern "C" __global__ void qwen4_hc_down_silu_fast(const float* partial, bf16* t, int m) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float d = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) d += partial[k * m * 256 + i];
    t[i] = f2bf(silu_f(rbf(rbf(d) * 0.25f)));
}

extern "C" __global__ void qwen4_hc_up_mix_fast(
    const bf16* __restrict__ dots, const bf16* __restrict__ normed, bf16* __restrict__ mixed, int m) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= m) return;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = (row * 4 + s) * 2048 + col;
        sum += rbf(rbf(sigmoid_f(bf(dots[i]))) * bf(normed[i]));
    }
    mixed[row * 2048 + col] = f2bf(sum * 0.25f);
}

// =======================================================================================
// 4.9 Single-pass speculative tree verification & path-compacting commit (M <= 8).
// `parents[0..M]` is a parent-before-child tree (`parents[0] == -1`, `0 <= parents[r] < r`
// for `r >= 1`). Every row `r` is evaluated at sequence position `base + depth[r]` along
// its exact root-to-node ancestor path `anc[0..=depth[r]]`, producing bit-identical values
// to running that chain standalone. On acceptance, `d_path[0..*acc]` (`0 = d_path[0] <
// d_path[1] < ...`) records the accepted node indices and commits only that path in place.
// =======================================================================================
__device__ __forceinline__ int tree_ancestors(const int* __restrict__ parents, int r, int (&anc)[8]) {
    int rev[8];
    int len = 0;
    int cur = r;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        if (cur >= 0) {
            rev[len++] = cur;
            cur = __ldg(parents + cur);
        }
    }
    const int d = len - 1;
    for (int i = 0; i < len; ++i) anc[i] = rev[d - i];
    return d;
}

// PLE gather over a parent-before-child tree (non-committing verify).
// grid M, block 256 (16 heads x 16 threads).
extern "C" __global__ void qwen4_ple_hash_gather_tree(
    const uint32_t* __restrict__ hist, const int* __restrict__ ids, const int* __restrict__ parents,
    int M, int eos, const long long* __restrict__ mult, const long long* __restrict__ vocab,
    const long long* __restrict__ offs, const unsigned long long* __restrict__ shard_ptrs,
    long long shard_rows, float scale, int is_bf16, bf16* __restrict__ emb) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int heads = 16, head_dim = 128, ngram_heads = 8;
    const int p1 = __ldg(parents + t);
    const int p2 = p1 >= 0 ? __ldg(parents + p1) : -1;
    // Each node is a one-token sequence with its own two-token history.
    const uint32_t h1 = p1 < 0 ? hist[1] : ids[p1];
    const uint32_t h0 = p1 < 0 ? hist[0] : (p2 < 0 ? hist[1] : ids[p2]);
    ple_row(0, h0, h1, ids + t, eos, mult, vocab, offs, shard_ptrs, shard_rows, scale, is_bf16,
            nullptr, emb + t * heads * head_dim, heads, head_dim, ngram_heads);
}

// PLE conv + residual add over a verify tree (M <= 8, non-committing). grid 4H / 256, block 256.
extern "C" __global__ void qwen4_ple_conv_add_tree_bf16(
    bf16* __restrict__ x, const bf16* __restrict__ v, const float* __restrict__ gate,
    const bf16* __restrict__ n_rows, const bf16* __restrict__ conv_state,
    const bf16* __restrict__ conv_w, const int* __restrict__ parents, int M) {
    const int C = 4 * PLE_H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int s = c / PLE_H, cc = c % PLE_H;
    ConvCtx<3> cx = {};
    conv_load_state<3>(cx, conv_state, C, c);
    float wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = bf(conv_w[(long long)c * 4 + j]);
    for (int r = 0; r < M; ++r) {
        int anc[8];
        const int d = tree_ancestors(parents, r, anc);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vi = d + 3 * j;
            float val = 0.0f;
            if (vi < 9) {
#pragma unroll
                for (int k = 0; k < 9; ++k)
                    if (k == vi) val = cx.st[k];
            } else {
                val = bf(n_rows[(long long)anc[vi - 9] * C + c]);
            }
            acc = fmaf(wf[j], val, acc);
        }
        const float cv = rbf(silu_f(rbf(acc)));
        const float gd = ple_gated(gate[r * 4 + s], bf(v[(long long)r * PLE_H + cc]));
        const float o = rbf(gd + cv);
        x[(long long)r * C + c] = f2bf(bf(x[(long long)r * C + c]) + o);
    }
}

// PLE commit along accepted tree path `d_path[0..n)`. grid 4H / 256, block 256.
extern "C" __global__ void qwen4_ple_commit_tree_state(
    uint32_t* __restrict__ hist, bf16* __restrict__ conv_state, const int* __restrict__ ids,
    const bf16* __restrict__ n_rows, const int* __restrict__ d_path, int n_host,
    const int* __restrict__ d_n) {
    const int C = 4 * PLE_H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = resolve_n(n_host, d_n);
    if (n <= 0 || c >= C) return;
    if (c == 0) {
        const uint32_t h1 = hist[1];
        hist[0] = n >= 2 ? (uint32_t)ids[d_path[n - 2]] : h1;
        hist[1] = (uint32_t)ids[d_path[n - 1]];
    }
    ConvCtx<3> cx;
    conv_load_state<3>(cx, conv_state, C, c);
    float nv[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int vi = n + i;
        if (vi < 9) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < 9; ++k)
                if (k == vi) v = cx.st[k];
            nv[i] = v;
        } else {
            nv[i] = bf(n_rows[(long long)d_path[vi - 9] * C + c]);
        }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) conv_state[(long long)i * C + c] = f2bf(nv[i]);
}

// DeltaNet depthwise conv + SiLU over a verify tree (M <= 8, non-committing). grid C / 256, block 256.
extern "C" __global__ void qwen4_deltanet_conv_silu_tree_bf16(
    const bf16* __restrict__ in, bf16* __restrict__ out, const bf16* __restrict__ state,
    const bf16* __restrict__ w, const int* __restrict__ parents, int M, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    ConvCtx<1> cx = {};
    conv_load_state<1>(cx, state, C, c);
    float wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = bf(w[(long long)c * 4 + j]);
    for (int r = 0; r < M; ++r) {
        int anc[8];
        const int d = tree_ancestors(parents, r, anc);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vi = d + j;
            float val = 0.0f;
            if (vi < 3) {
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    if (k == vi) val = cx.st[k];
            } else {
                val = bf(in[(long long)anc[vi - 3] * C + c]);
            }
            acc = fmaf(wf[j], val, acc);
        }
        out[(long long)r * C + c] = f2bf(silu_f(rbf(acc)));
    }
}

// DeltaNet conv commit along accepted tree path `d_path[0..n)`. grid C / 256, block 256.
extern "C" __global__ void qwen4_deltanet_conv_commit_tree_bf16(
    bf16* __restrict__ state, const bf16* __restrict__ in, int C,
    const int* __restrict__ d_path, int n_host, const int* __restrict__ d_n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = resolve_n(n_host, d_n);
    if (n <= 0) return;
    ConvCtx<1> cx;
    conv_load_state<1>(cx, state, C, c);
    float nv[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vi = n + i;
        if (vi < 3) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < 3; ++k)
                if (k == vi) v = cx.st[k];
            nv[i] = v;
        } else {
            nv[i] = bf(in[(long long)d_path[vi - 3] * C + c]);
        }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) state[(long long)i * C + c] = f2bf(nv[i]);
}

// Recurrent Gated DeltaNet tree verify (`write_state == 0`, using `fork_lo` for slots 0..3 and
// `fork_hi` for slots 4..7 only at nodes referenced out-of-line) and path commit (`write_state == 1`,
// replaying `d_path[0..n)` in registers). grid 32, block 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_deltanet_recurrent_tree_m8(
    const bf16* __restrict__ qkv, int ld_qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, int ld_ab,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, float* __restrict__ state,
    float* __restrict__ fork_lo, float* __restrict__ fork_hi, bf16* __restrict__ o,
    const int* __restrict__ parents, const int* __restrict__ d_path, int M, int write_state,
    int n_host, const int* __restrict__ d_n) {
    __shared__ float sq[DN_D], sk[DN_D], sv[DN_D];
    __shared__ float sgb[2];
    const int h = blockIdx.x, hk = h / 2;
    const int tid = threadIdx.x, j = tid >> 1, half = tid & 1, lane = tid & 31, wid = tid >> 5;
    const int n_steps = write_state ? min(resolve_n(n_host, d_n), M) : M;
    if (n_steps <= 0) return;

    int par[8];
    bool need_save[8] = {};
    if (!write_state) {
        for (int u = 0; u < M; ++u) par[u] = __ldg(parents + u);
        for (int u = 1; u < M; ++u) {
            const int p = par[u];
            if (p >= 0 && p != u - 1) need_save[p] = true;
        }
    }

    const long long head_elems = (long long)DN_D * DN_D;
    const long long state_elems = (long long)DN_HV * head_elems;
    auto fork_slot = [&](int slot) -> float* {
        float* base = (slot < 4) ? fork_lo : fork_hi;
        const int idx = (slot < 4) ? slot : (slot - 4);
        return base + (long long)idx * state_elems + (long long)h * head_elems;
    };

    float* st = state + (long long)h * head_elems;
    float S[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = st[(half * 64 + i) * DN_D + j];
    const float inv_sqrt_d = 11.313708498984761f;

    for (int step = 0; step < n_steps; ++step) {
        const int t = write_state ? __ldg(d_path + step) : step;
        if (!write_state && step > 0 && par[step] != step - 1) {
            const float* fsrc = fork_slot(par[step]);
#pragma unroll
            for (int i = 0; i < 64; ++i) S[i] = fsrc[(half * 64 + i) * DN_D + j];
        }
        const bf16* row = qkv + (long long)t * ld_qkv;
        if (wid < 2) {
            const bf16* src = row + (wid == 0 ? 0 : DN_HK * DN_D) + hk * DN_D;
            float f[4];
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = bf(src[lane * 4 + i]);
                ss = fmaf(f[i], f[i], ss);
            }
            ss = warp_sum(ss);
            const float r = rsqrtf(ss + 1e-6f);
            float* dst = wid == 0 ? sq : sk;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = wid == 0 ? (f[i] * r) / inv_sqrt_d : f[i] * r;
        } else if (wid < 6) {
            const int c = (wid - 2) * 32 + lane;
            sv[c] = bf(row[2 * DN_HK * DN_D + h * DN_D + c]);
        } else if (tid == 192) {
            float g, beta;
            dn_gate_beta(a + (long long)t * ld_ab, b + (long long)t * ld_ab, A_log, dt_bias, h, g, beta);
            sgb[0] = expf(g);
            sgb[1] = beta;
        }
        __syncthreads();
        const float eg = sgb[0], beta = sgb[1];
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            S[i] *= eg;
            kv = fmaf(S[i], sk[half * 64 + i], kv);
        }
        kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1);
        const float delta = (sv[j] - kv) * beta;
        float out = 0.0f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            S[i] = fmaf(sk[half * 64 + i], delta, S[i]);
            out = fmaf(S[i], sq[half * 64 + i], out);
        }
        out += __shfl_xor_sync(0xFFFFFFFFu, out, 1);
        if (o && half == 0) o[((long long)t * DN_HV + h) * DN_D + j] = f2bf(out);
        if (!write_state && need_save[step]) {
            float* fdst = fork_slot(step);
#pragma unroll
            for (int i = 0; i < 64; ++i) fdst[(half * 64 + i) * DN_D + j] = S[i];
        }
        __syncthreads();
    }
    if (write_state) {
#pragma unroll
        for (int i = 0; i < 64; ++i) st[(half * 64 + i) * DN_D + j] = S[i];
    }
}

// QSA q/k/v prep for a verify tree: RoPE at `base + depth[r]`, KV stored in collision-free
// slot `base + r`. grid (18, M), block 256.
extern "C" __global__ void qwen4_qsa_qkv_prep_tree_bf16(
    const bf16* __restrict__ qg, const bf16* __restrict__ kp, const bf16* __restrict__ vp,
    const bf16* __restrict__ q_norm_w, const bf16* __restrict__ k_norm_w, bf16* __restrict__ q_out,
    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache, const int* __restrict__ block_table,
    int page_size, const int* __restrict__ parents, int M, int base_pos,
    const int* __restrict__ d_pos, float theta, float eps) {
    __shared__ float xs[QSA_HD];
    __shared__ float red[32];
    const int hx = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (r >= M) return;
    int anc[8];
    const int depth = tree_ancestors(parents, r, anc);
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int rope_pos = base + depth;
    const int slot_pos = base + r;
    if (hx < QSA_NH) {
        const float v = bf(qg[(long long)r * QSA_NH * 2 * QSA_HD + hx * 2 * QSA_HD + d]);
        const float o = head_norm_rope(v, q_norm_w, eps, QSA_HD, rope_pos, theta, xs, red);
        q_out[((long long)r * QSA_NH + hx) * QSA_HD + d] = f2bf(o);
    } else {
        const int j = hx - QSA_NH;
        const float v = bf(kp[(long long)r * QSA_NKV * QSA_HD + j * QSA_HD + d]);
        const float o = head_norm_rope(v, k_norm_w, eps, QSA_HD, rope_pos, theta, xs, red);
        const long long row = qsa_cache_row(slot_pos, block_table, page_size);
        k_cache[(row * QSA_NKV + j) * QSA_HD + d] = f2bf(o);
        v_cache[(row * QSA_NKV + j) * QSA_HD + d] = vp[(long long)r * QSA_NKV * QSA_HD + j * QSA_HD + d];
    }
}

// QSA tree indexer prep: RoPE `iq` at `base + depth[r]`; store raw `ik` at `raw_tail[base % 4 + r]`.
// grid (5, M), block 128.
extern "C" __global__ void qwen4_qsa_indexer_prep_tree_bf16(
    const bf16* __restrict__ iqk, const bf16* __restrict__ q_ln_w, bf16* __restrict__ iq_out,
    bf16* __restrict__ raw_tail, const int* __restrict__ parents, int M, int base_pos,
    const int* __restrict__ d_pos, float theta, float eps) {
    __shared__ float xs[IDX_HD];
    __shared__ float red[32];
    const int hx = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (r >= M) return;
    int anc[8];
    const int depth = tree_ancestors(parents, r, anc);
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const bf16* row = iqk + (long long)r * (IDX_NH + 1) * IDX_HD;
    if (hx < IDX_NH) {
        const float v = bf(row[hx * IDX_HD + d]);
        const float o = head_norm_rope(v, q_ln_w, eps, IDX_HD, base + depth, theta, xs, red);
        iq_out[((long long)r * IDX_NH + hx) * IDX_HD + d] = f2bf(o);
    } else {
        raw_tail[(long long)(base % IDX_R + r) * IDX_HD + d] = row[IDX_NH * IDX_HD + d];
    }
}

// Coalesced 8-row block scorer for all committed blocks `b < base / 4` (shared across every
// node of the verify tree without mutating `block_keys`). grid (ceil(max_blocks / 32), 1), block 128.
extern "C" __global__ void __launch_bounds__(128, 6) qwen4_qsa_block_scores_committed_r8(
    const bf16* __restrict__ iq, const bf16* __restrict__ block_keys, int M, int base_pos,
    const int* __restrict__ d_pos, float* __restrict__ scores, int max_blocks) {
    __shared__ __align__(16) bf16 sq[QSA_BS_RTILE][IDX_NH * IDX_HD];
    __shared__ __align__(16) bf16 sk[QSA_BS_BTILE][QSA_BS_KS];
    const int r0 = blockIdx.y * QSA_BS_RTILE;
    if (r0 >= M) return;
    const int nr = min(QSA_BS_RTILE, M - r0);
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int c_base = base / IDX_R;
    const int b0 = blockIdx.x * QSA_BS_BTILE;
    if (b0 >= c_base) return;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nb = min(QSA_BS_BTILE, c_base - b0);

    const int total_q16 = nr * (IDX_NH * IDX_HD / 8);
    const uint4* iq_src = reinterpret_cast<const uint4*>(iq + (long long)r0 * IDX_NH * IDX_HD);
    uint4* sq_dst = reinterpret_cast<uint4*>(&sq[0][0]);
    for (int i = tid; i < total_q16; i += 128) sq_dst[i] = __ldg(iq_src + i);

    for (int i = tid; i < (nb << 4); i += 128) {
        const int bk = i >> 4, seg = i & 15;
        *reinterpret_cast<uint4*>(&sk[bk][seg * 8]) =
            __ldg(reinterpret_cast<const uint4*>(block_keys + (long long)(b0 + bk) * IDX_HD + seg * 8));
    }
    __syncthreads();

    if (lane >= nb) return;
    const int rr0 = 2 * w;
    if (rr0 >= nr) return;
    const bool has_r1 = (rr0 + 1) < nr;

    float d0[IDX_NH] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[IDX_NH] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e0 = 0; e0 < IDX_HD; e0 += 8) {
        float kf[8];
        load8(&sk[lane][e0], kf);
#pragma unroll
        for (int hh = 0; hh < IDX_NH; ++hh) {
            float qf0[8];
            load8(&sq[rr0][hh * IDX_HD + e0], qf0);
#pragma unroll
            for (int e = 0; e < 8; ++e) d0[hh] = fmaf(qf0[e], kf[e], d0[hh]);
            if (has_r1) {
                float qf1[8];
                load8(&sq[rr0 + 1][hh * IDX_HD + e0], qf1);
#pragma unroll
                for (int e = 0; e < 8; ++e) d1[hh] = fmaf(qf1[e], kf[e], d1[hh]);
            }
        }
    }

    const int b = b0 + lane;
    float tot0 = 0.0f;
#pragma unroll
    for (int hh = 0; hh < IDX_NH; ++hh) tot0 += fmaxf(d0[hh], 0.0f);
    scores[(long long)(r0 + rr0) * max_blocks + b] = tot0 / 11.313708498984761f;
    if (has_r1) {
        float tot1 = 0.0f;
#pragma unroll
        for (int hh = 0; hh < IDX_NH; ++hh) tot1 += fmaxf(d1[hh], 0.0f);
        scores[(long long)(r0 + rr0 + 1) * max_blocks + b] = tot1 / 11.313708498984761f;
    }
}

// Per-node local block-key synthesis & scoring for the <= 2 blocks in `[base / 4, (base + depth + 1) / 4)`
// completed along node `r`'s ancestor path, without writing `block_keys`. grid M, block 128.
extern "C" __global__ void qwen4_qsa_tree_local_scores_bf16(
    const bf16* __restrict__ iq, const bf16* __restrict__ raw_tail, const bf16* __restrict__ k_ln_w,
    const int* __restrict__ parents, int M, int base_pos, const int* __restrict__ d_pos,
    float theta, float eps, float* __restrict__ scores, int max_blocks) {
    __shared__ float xs[IDX_HD];
    __shared__ float red[32];
    __shared__ bf16 kb[IDX_HD];
    const int r = blockIdx.x, d = threadIdx.x;
    if (r >= M) return;
    int anc[8];
    const int depth = tree_ancestors(parents, r, anc);
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int c_base = base / IDX_R;
    const int c_end = (base + depth + 1) / IDX_R;
    const int rem = base % IDX_R;
    for (int b = c_base; b < c_end; ++b) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < IDX_R; ++j) {
            const int tp = IDX_R * b + j;
            const int slot = (tp < base) ? (tp - IDX_R * c_base) : (rem + anc[tp - base]);
            s += bf(raw_tail[(long long)slot * IDX_HD + d]);
        }
        const float mean = rbf(s / (float)IDX_R);
        const float o = head_norm_rope(mean, k_ln_w, eps, IDX_HD, IDX_R * b, theta, xs, red);
        kb[d] = f2bf(o);
        __syncthreads();
        if (d == 0) {
            const bf16* qr = iq + (long long)r * IDX_NH * IDX_HD;
            float hd[IDX_NH] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int e0 = 0; e0 < IDX_HD; e0 += 8) {
                float kf[8];
                load8(kb + e0, kf);
#pragma unroll
                for (int hh = 0; hh < IDX_NH; ++hh) {
                    float qf[8];
                    load8(qr + hh * IDX_HD + e0, qf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) hd[hh] = fmaf(qf[e], kf[e], hd[hh]);
                }
            }
            float tot = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_NH; ++hh) tot += fmaxf(hd[hh], 0.0f);
            scores[(long long)r * max_blocks + b] = tot / 11.313708498984761f;
        }
        __syncthreads();
    }
}

// Top-k block selection for a verify tree: identical selection order to `qwen4_qsa_select`
// at `p = base + depth[r]`, remapping any selected token position `tp >= base` to its physical
// cache slot `base + anc[tp - base]`. grid M, block 256.
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_qsa_select_tree(
    const int* __restrict__ parents, int M, int base_pos, const int* __restrict__ d_pos,
    int budget_blocks, const float* __restrict__ scores, int max_blocks,
    int* __restrict__ sel_idx, int* __restrict__ sel_count, int max_sel) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_need;
    __shared__ int wsum[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (r >= M) return;
    int anc[8];
    const int depth = tree_ancestors(parents, r, anc);
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int p = base + depth;
    const int C = (p + 1) / IDX_R;
    const int K = min(budget_blocks, C);
    int* out = sel_idx + (long long)r * max_sel;
    auto map_pos = [&](int tp) -> int { return tp < base ? tp : (base + anc[tp - base]); };
    if (K >= C) {
        const int total = p + 1;
        for (int t = tid; t < total; t += 256) out[t] = map_pos(t);
        if (tid == 0) sel_count[r] = total;
        return;
    }
    const float* sc = scores + (long long)r * max_blocks;
    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_need = (uint32_t)K;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        if (shift >= 16) {
            for (int b0 = 0; b0 < C; b0 += 256) {
                const int bb = b0 + tid;
                uint32_t dgt = 0;
                bool hit = false;
                if (bb < C) {
                    const uint32_t k = score_key(__ldg(sc + bb));
                    if ((k & mask) == prefix) {
                        hit = true;
                        dgt = (k >> shift) & 255u;
                    }
                }
                const unsigned active = __ballot_sync(0xFFFFFFFFu, hit);
                if (hit) {
                    const unsigned peers = __match_any_sync(active, dgt);
                    const int leader = __ffs(peers) - 1;
                    if (lane == leader) atomicAdd(&hist[dgt], (uint32_t)__popc(peers));
                }
            }
        } else {
            for (int bb = tid; bb < C; bb += 256) {
                const uint32_t k = score_key(__ldg(sc + bb));
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = s_need;
            int dgt = 255;
            for (; dgt > 0; --dgt) {
                if (hist[dgt] >= need) break;
                need -= hist[dgt];
            }
            s_need = need;
            s_prefix = prefix | ((uint32_t)dgt << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const uint32_t kth = s_prefix;
    const int need_eq = (int)s_need;
    int written = 0, eq_seen = 0;
    for (int b0 = 0; b0 < C; b0 += 256) {
        const int bb = b0 + tid;
        int sel = 0, eq = 0;
        if (bb < C) {
            const uint32_t k = score_key(__ldg(sc + bb));
            sel = k > kth;
            eq = k == kth;
        }
        unsigned bal = __ballot_sync(0xFFFFFFFFu, eq);
        int eq_rank = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) wsum[wid] = __popc(bal);
        __syncthreads();
        int eq_before = eq_seen;
        for (int w = 0; w < wid; ++w) eq_before += wsum[w];
        int eq_tot = 0;
        for (int w = 0; w < 8; ++w) eq_tot += wsum[w];
        __syncthreads();
        if (eq && eq_before + eq_rank < need_eq) sel = 1;
        eq_seen += eq_tot;
        bal = __ballot_sync(0xFFFFFFFFu, sel);
        const int rank = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) wsum[wid] = __popc(bal);
        __syncthreads();
        int before = written;
        for (int w = 0; w < wid; ++w) before += wsum[w];
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        __syncthreads();
        if (sel) {
            const int o0 = (before + rank) * IDX_R;
#pragma unroll
            for (int j = 0; j < IDX_R; ++j) out[o0 + j] = map_pos(IDX_R * bb + j);
        }
        written += tot;
    }
    const int n_tail = p - IDX_R * C + 1;
    if (tid < n_tail) out[written * IDX_R + tid] = map_pos(IDX_R * C + tid);
    if (tid == 0) sel_count[r] = written * IDX_R + n_tail;
}

// QSA commit along accepted tree path `d_path[0..n)`: compacts KV cache rows `base + d_path[d] ->
// base + d`, materializes any newly completed `block_keys`, and shifts `raw_tail`.
// grid 1, block 128 (`blockDim.x == IDX_HD`).
extern "C" __global__ void qwen4_qsa_commit_tree_bf16(
    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache, const int* __restrict__ block_table,
    int page_size, bf16* __restrict__ raw_tail, const bf16* __restrict__ k_ln_w,
    bf16* __restrict__ block_keys, const int* __restrict__ d_path, int base_pos,
    const int* __restrict__ d_pos, int n_host, const int* __restrict__ d_n,
    float theta, float eps) {
    __shared__ float xs[IDX_HD];
    __shared__ float red[32];
    __shared__ bf16 stail[12][IDX_HD];
    const int base = d_pos ? __ldg(d_pos) : base_pos;
    const int n = resolve_n(n_host, d_n);
    if (n <= 0) return;
    const int tid = threadIdx.x;
    const int kv_u4 = (QSA_NKV * QSA_HD) / 8;  // 64 uint4s per KV row
    for (int d = 1; d < n; ++d) {
        const int src_node = __ldg(d_path + d);
        if (src_node != d && tid < kv_u4) {
            const long long dst_row = qsa_cache_row(base + d, block_table, page_size);
            const long long src_row = qsa_cache_row(base + src_node, block_table, page_size);
            reinterpret_cast<uint4*>(k_cache + dst_row * QSA_NKV * QSA_HD)[tid] =
                reinterpret_cast<const uint4*>(k_cache + src_row * QSA_NKV * QSA_HD)[tid];
            reinterpret_cast<uint4*>(v_cache + dst_row * QSA_NKV * QSA_HD)[tid] =
                reinterpret_cast<const uint4*>(v_cache + src_row * QSA_NKV * QSA_HD)[tid];
        }
    }
    const int rem = base % IDX_R;
    for (int e = 0; e < rem; ++e) stail[e][tid] = raw_tail[(long long)e * IDX_HD + tid];
    for (int d = 0; d < n; ++d) {
        const int src_node = __ldg(d_path + d);
        stail[rem + d][tid] = raw_tail[(long long)(rem + src_node) * IDX_HD + tid];
    }
    __syncthreads();
    const int c_base = base / IDX_R;
    const int c_end = (base + n) / IDX_R;
    for (int i = 0; c_base + i < c_end; ++i) {
        const int b = c_base + i;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < IDX_R; ++j) s += bf(stail[IDX_R * i + j][tid]);
        const float mean = rbf(s / (float)IDX_R);
        const float o = head_norm_rope(mean, k_ln_w, eps, IDX_HD, IDX_R * b, theta, xs, red);
        block_keys[(long long)b * IDX_HD + tid] = f2bf(o);
    }
    const int nb = base + n;
    const int keep = nb % IDX_R;
    const int from = IDX_R * c_end - IDX_R * c_base;
    for (int j = 0; j < keep; ++j) raw_tail[(long long)j * IDX_HD + tid] = stail[from + j][tid];
}

// Device-side greedy tree acceptance: walks from root 0 following the unique child matching
// `argmax[node]`, writing `emitted[0..n)`, `d_path[0..n)`, and `*acc = n` (>= 1).
extern "C" __global__ void qwen4_accept_tree_greedy(
    const int* __restrict__ argmax, const int* __restrict__ tokens, const int* __restrict__ parents,
    int M, const int* __restrict__ eos, int n_eos, const int* __restrict__ d_budget,
    int* __restrict__ emitted, int* __restrict__ d_path, int* __restrict__ acc) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int budget = *d_budget;
    int n = 0;
    int node = 0;
    for (int step = 0; step < M; ++step) {
        const int t = argmax[node];
        d_path[n] = node;
        emitted[n] = t;
        ++n;
        bool stop = n >= budget;
        for (int e = 0; e < n_eos; ++e) stop |= t == eos[e];
        if (stop) break;
        int next = -1;
        for (int c = node + 1; c < M; ++c) {
            if (parents[c] == node && tokens[c] == t) {
                next = c;
                break;
            }
        }
        if (next < 0) break;
        node = next;
    }
    *acc = n;
}

// In-place compaction of drafter tap rows along accepted path `d_path[0..n)`:
// since `d_path[d] >= d` is strictly increasing, ascending copies per independent column `c`
// never alias. grid ceil(row_elems / 256), block 256.
extern "C" __global__ void qwen4_compact_tree_taps_bf16(
    bf16* __restrict__ taps, long long row_elems, const int* __restrict__ d_path,
    int n_host, const int* __restrict__ d_n) {
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = resolve_n(n_host, d_n);
    if (n <= 1 || c >= row_elems) return;
    for (int d = 1; d < n; ++d) {
        const int src = __ldg(d_path + d);
        if (src != d) taps[(long long)d * row_elems + c] = taps[(long long)src * row_elems + c];
    }
}

// Tree commit epilogue: copies logits row `d_path[n - 1]` of `src` to `dst [V]` and advances `*d_pos += n`.
extern "C" __global__ void qwen4_commit_tree_finalize(
    const float* __restrict__ src, long long ld, float* __restrict__ dst, int V,
    const int* __restrict__ d_path, int n_host, const int* __restrict__ d_n,
    int* __restrict__ d_pos) {
    const int n = resolve_n(n_host, d_n);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (src && n > 0 && i < V) {
        const int last_node = __ldg(d_path + (n - 1));
        dst[i] = src[(long long)last_node * ld + i];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_pos) *d_pos += n;
}

// =======================================================================================
// Opt-in FAST W8A8 prefill linear (`ExecMode::Fast`, rowwise FP8 weights, M > 8, K % 64 == 0):
// dynamically quantized E4M3 activations on E4M3 tensor cores. Lower activation precision than
// `qwen4_dense_gemm_mma`; EXACT never launches it. Same tile as kernels/fp8_dense.cu.
// =======================================================================================

__device__ __forceinline__ void w8a8_load8(const bf16* p, float (&f)[8]) { load8(p, f); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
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

extern "C" __global__ void __launch_bounds__(128) qwen4_quantize_activations_bf16(
    const bf16* __restrict__ x, long long ldx, int k, uint8_t* __restrict__ q, float* __restrict__ scales) {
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

// grid (ceil(N / 128), ceil(M / 128)), block 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_gemm_w8a8_mma(
    const uint8_t* __restrict__ xq, const float* __restrict__ xs, const uint8_t* __restrict__ w,
    const float* __restrict__ wscale, void* y, long long ldy, int M, int N, int K, int out_f32) {
    int m_blk, tile;
    dense_mma_cta_swizzle(m_blk, tile);
    w8a8_tile(xq, xs, w, wscale, M, K, N, m_blk * W8_BM, tile * W8_BN,
              [=](int r, int n, float v) { dense_store(y, ldy, r, n, v, out_f32); });
}

// grid (sum over slices of ceil(n / 128), ceil(M / 128)), block 256. Every slice is rowwise FP8.
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_gemm_w8a8_mma_grouped(
    const __grid_constant__ DenseGroup group, const uint8_t* __restrict__ xq, const float* __restrict__ xs, int m,
    int k, int out_f32) {
    int m_blk, tile;
    dense_mma_cta_swizzle(m_blk, tile);
    const auto& d = group.slices[dense_slice(group, tile)];
    void* y = d.y;
    const long long ldy = d.ldy;
    w8a8_tile(xq, xs, static_cast<const uint8_t*>(d.w), d.scale, m, k, d.n, m_blk * W8_BM, tile * W8_BN,
              [=](int r, int n, float v) { dense_store(y, ldy, r, n, v, out_f32); });
}

// =======================================================================================
// Sampled verify: the logits that can carry probability, so the host need not copy whole rows.
// =======================================================================================

#define SURV_CAP 128

// IEEE order as unsigned order; -0 and +0 share a key, like the host's comparisons.
__device__ __forceinline__ uint32_t surv_key(float v) {
    const uint32_t b = v == 0.0f ? 0u : __float_as_uint(v);
    return (b >> 31) ? ~b : (b | 0x80000000u);
}

// k-th largest of the keys that `each(f)` feeds to f across the block (0 if fewer than k):
// MSB-first radix selection. `hist` [256], `st` [2].
template <typename Each>
__device__ __forceinline__ uint32_t surv_kth(uint32_t* hist, uint32_t* st, uint32_t k, Each each) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0, mask = 0;
    if (tid == 0) st[1] = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        each([&](uint32_t key) {
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        });
        __syncthreads();
        if (tid == 0) {
            uint32_t left = st[1];
            int d = 255;
            while (d > 0 && hist[d] < left) left -= hist[d--];
            st[0] = prefix | ((uint32_t)d << shift);
            st[1] = left;
        }
        __syncthreads();
        prefix = st[0];
        mask |= 255u << shift;
        __syncthreads();
    }
    return prefix;
}

// For each f32 logits row, writes every finite (token id, logit) that passes the cutoff to
// `pairs [M, SURV_CAP]` (unordered) and the number that passed to `counts [M]`. More than
// SURV_CAP means the row overflowed and its pairs are incomplete. 0xFFFFFFFF marks a row with
// NaN or +Inf, which the host handles from the full logits.
//   top_k > 0:  v >= the top_k-th largest logit, ties included (the host breaks them by id).
//   top_k == 0: (v - max) * inv_t >= log_cut in FP32, the exponent of the host's softmax.
// grid M, block 1024.
extern "C" __global__ void __launch_bounds__(1024) qwen4_verify_survivors(
    const float* __restrict__ logits, long long ld, int V, int top_k, float inv_t, float log_cut,
    uint32_t* __restrict__ counts, uint2* __restrict__ pairs) {
    __shared__ uint32_t hist[256], st[2], n_kept, bad;
    __shared__ float sm[32];
    const int tid = threadIdx.x, row = blockIdx.x;
    const float* l = logits + (long long)row * ld;
    if (tid == 0) n_kept = bad = 0;
    __syncthreads();
    float mx = -INFINITY;
    bool odd = false;
    for (int i = tid; i < V; i += 1024) {
        const float v = l[i];
        odd |= !(v < INFINITY);  // NaN or +Inf
        mx = fmaxf(mx, v);
    }
    if (odd) atomicOr(&bad, 1u);
    const float own = mx;
    mx = warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (bad) {
        if (tid == 0) counts[row] = 0xFFFFFFFFu;
        return;
    }
    for (int w = 0; w < 32; ++w) mx = fmaxf(mx, sm[w]);

    uint32_t cut = 0;
    if (top_k > 0) {
        // The top_k-th largest per-thread maximum bounds the row's from below, which leaves few
        // logits for the full selection. top_k <= 1024 threads.
        const uint32_t floor_key =
            surv_kth(hist, st, top_k, [&](auto f) { if (tid < V) f(surv_key(own)); });
        cut = surv_kth(hist, st, top_k, [&](auto f) {
            for (int i = tid; i < V; i += 1024) {
                const uint32_t key = surv_key(l[i]);
                if (key >= floor_key) f(key);
            }
        });
    }
    for (int i = tid; i < V; i += 1024) {
        const float v = l[i];
        const bool keep = v > -INFINITY && (top_k > 0 ? surv_key(v) >= cut : (v - mx) * inv_t >= log_cut);
        if (!keep) continue;
        const uint32_t slot = atomicAdd(&n_kept, 1u);
        if (slot < SURV_CAP) pairs[row * SURV_CAP + slot] = make_uint2((uint32_t)i, __float_as_uint(v));
    }
    __syncthreads();
    if (tid == 0) counts[row] = n_kept;
}

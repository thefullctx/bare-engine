// Gated DeltaProduct mixer.
//
// One projection of the mixer input yields a row [q | k | v | gate | decay | beta]:
//   q [heads, kd]   k [heads, H, kd]   v [heads, H, vd]   gate [heads, vd]
//   decay [heads]   beta [heads, H]
// The first three (`C` channels) pass the causal convolution.
#pragma once

#include "nemochonk_common.cuh"
#include "nemochonk_dense.cuh"

// y[t, c] = bf16(silu(w[c] . [last 3 inputs, x[t, c]])), kernel 4, oldest input first.
// `state` [C, 3] holds the last three inputs and advances by B. C and the strides are
// multiples of 8. With SNAP, `snap` [B, C, 3] gets the state from before each token.
// grid ceil(C / 2048), block 256.
template <bool SNAP>
__device__ __forceinline__ void gdp_conv(const bf16* __restrict__ x, long long ldx, const float* __restrict__ w,
                                         bf16* __restrict__ state, bf16* __restrict__ snap, bf16* __restrict__ y,
                                         long long ldy, int B, int C) {
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c0 >= C) return;
    float taps[4][8], past[3][8], f[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        load8(w + c0 * 4 + i * 8, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) taps[(i * 8 + e) % 4][(i * 8 + e) / 4] = f[e];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        load8(state + c0 * 3 + i * 8, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) past[(i * 8 + e) % 3][(i * 8 + e) / 3] = f[e];
    }
    auto save = [&](bf16* to) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) f[e] = past[(i * 8 + e) % 3][(i * 8 + e) / 3];
            store8(to + c0 * 3 + i * 8, f);
        }
    };
    float now[8], next[8];
    load8(x + c0, now);
    for (int t = 0; t < B; ++t) {
        if (SNAP) save(snap + (long long)t * C * 3);
        if (t + 1 < B) load8(x + (t + 1) * ldx + c0, next);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float s = taps[0][c] * past[0][c];
            s = fmaf(taps[1][c], past[1][c], s);
            s = fmaf(taps[2][c], past[2][c], s);
            s = fmaf(taps[3][c], now[c], s);
            f[c] = silu_f(s);
            past[0][c] = past[1][c];
            past[1][c] = past[2][c];
            past[2][c] = now[c];
            now[c] = next[c];
        }
        store8(y + t * ldy + c0, f);
    }
    save(state);
}

extern "C" __global__ void nemochonk_gdp_conv1d_silu_bf16(const bf16* __restrict__ x, long long ldx,
                                                          const float* __restrict__ w, bf16* __restrict__ state,
                                                          bf16* __restrict__ y, long long ldy, int B, int C) {
    gdp_conv<false>(x, ldx, w, state, nullptr, y, ldy, B, C);
}

extern "C" __global__ void nemochonk_gdp_conv1d_silu_snap_bf16(const bf16* __restrict__ x, long long ldx,
                                                               const float* __restrict__ w, bf16* __restrict__ state,
                                                               bf16* __restrict__ snap, bf16* __restrict__ y,
                                                               long long ldy, int B, int C) {
    gdp_conv<true>(x, ldx, w, state, snap, y, ldy, B, C);
}

// 4 of the kd entries of a head's vector; lanes past kd hold zeros.
__device__ __forceinline__ void gdp_load_unit(const bf16* p, bool on, float gain, float (&f)[4]) {
    f[0] = f[1] = f[2] = f[3] = 0.0f;
    if (on) load4(p, f);
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) ss = fmaf(f[c], f[c], ss);
    const float inv = rsqrtf(warp_sum(ss) + 1e-6f) * gain;
#pragma unroll
    for (int c = 0; c < 4; ++c) f[c] *= inv;
}

__device__ __forceinline__ void gdp_state_dot(const float (&S)[4][4], const float (&k)[4], float (&out)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float d = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) d = fmaf(S[r][c], k[c], d);
        out[r] = warp_sum(d);
    }
}

// Per token and head: S *= exp(g), then H updates S += beta_r (v_r - S k_r) k_r^T, then
// o = bf16(S q). `qkv` is the convolution output. The rows of the state S [heads, vd, kd] FP32
// are independent. A block keeps 32 of them in registers for all B tokens: warp w holds rows
// [4 w, 4 w + 4), lane l columns [4 l, 4 l + 4). Needs kd <= 128, and vd and kd multiples of 8.
// With SNAP, `snap` [B, heads, vd, kd] gets the state from before each token.
// grid (heads, ceil(vd / 32)), block 256.
template <bool SNAP>
__device__ __forceinline__ void gdp_recurrence(const bf16* __restrict__ qkv, long long ldq,
                                               const bf16* __restrict__ decay, const bf16* __restrict__ beta,
                                               long long ldg, const float* __restrict__ a_log,
                                               const float* __restrict__ dt_bias, float* __restrict__ state,
                                               float* __restrict__ snap, bf16* __restrict__ o, int B, int heads,
                                               int H, int kd, int vd) {
    const int h = blockIdx.x, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 32 + (threadIdx.x >> 5) * 4, col0 = lane * 4;
    // Only warp-level synchronization below, so whole warps may leave.
    if (row0 >= vd) return;
    const bool on = col0 < kd;
    const long long at = (long long)h * vd * kd + (long long)row0 * kd + col0;
    float* Sh = state + at;
    float S[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = on ? *reinterpret_cast<const float4*>(Sh + r * kd) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        S[r][0] = v.x, S[r][1] = v.y, S[r][2] = v.z, S[r][3] = v.w;
    }
    auto save = [&](float* to) {
        if (!on) return;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            *reinterpret_cast<float4*>(to + r * kd) = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
    };
    const float rate = -expf(a_log[h]), bias = dt_bias[h], q_gain = rsqrtf((float)kd);
    const bf16* q = qkv + h * kd + col0;
    const bf16* k = qkv + heads * kd + h * H * kd + col0;
    const bf16* v = qkv + heads * kd + heads * H * kd + h * H * vd + row0;
    for (int t = 0; t < B; ++t) {
        if (SNAP) save(snap + (long long)t * heads * vd * kd + at);
        const float keep = expf(rate * softplus_f(bf(decay[t * ldg + h]) + bias));
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) S[r][c] *= keep;
        float dots[4];
        for (int i = 0; i < H; ++i) {
            float kf[4], vf[4];
            load4(v + t * ldq + i * vd, vf);
            gdp_load_unit(k + t * ldq + i * kd, on, 1.0f, kf);
            const float b = sigmoid_f(bf(beta[t * ldg + h * H + i]));
            gdp_state_dot(S, kf, dots);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float delta = (vf[r] - dots[r]) * b;
#pragma unroll
                for (int c = 0; c < 4; ++c) S[r][c] = fmaf(delta, kf[c], S[r][c]);
            }
        }
        float qf[4];
        gdp_load_unit(q + t * ldq, on, q_gain, qf);
        gdp_state_dot(S, qf, dots);
        if (lane == 0)
            *reinterpret_cast<uint2*>(o + (long long)t * heads * vd + h * vd + row0) =
                make_uint2(pack2(dots[0], dots[1]), pack2(dots[2], dots[3]));
    }
    save(Sh);
}

extern "C" __global__ void __launch_bounds__(256)
    nemochonk_gdp_recurrence_f32(const bf16* __restrict__ qkv, long long ldq, const bf16* __restrict__ decay,
                                 const bf16* __restrict__ beta, long long ldg, const float* __restrict__ a_log,
                                 const float* __restrict__ dt_bias, float* __restrict__ state, bf16* __restrict__ o,
                                 int B, int heads, int H, int kd, int vd) {
    gdp_recurrence<false>(qkv, ldq, decay, beta, ldg, a_log, dt_bias, state, nullptr, o, B, heads, H, kd, vd);
}

extern "C" __global__ void __launch_bounds__(256)
    nemochonk_gdp_recurrence_snap_f32(const bf16* __restrict__ qkv, long long ldq, const bf16* __restrict__ decay,
                                      const bf16* __restrict__ beta, long long ldg, const float* __restrict__ a_log,
                                      const float* __restrict__ dt_bias, float* __restrict__ state,
                                      float* __restrict__ snap, bf16* __restrict__ o, int B, int heads, int H, int kd,
                                      int vd) {
    gdp_recurrence<true>(qkv, ldq, decay, beta, ldg, a_log, dt_bias, state, snap, o, B, heads, H, kd, vd);
}

// Chunkwise recurrence on tensor cores, for prefill. The H updates of 16 tokens are flattened
// into N = 16 H steps p = t H + i. With unit keys k_p, gates b_p, and cum_p the sum of the log
// decays up to and including token t (never increasing, so no exponential below exceeds 1):
//   L[p][r]  = b_p (k_p . k_r) exp(cum_p - cum_r)                       p > r
//   U        = (I + L)^-1 (b_p v_p - b_p exp(cum_p) S k_p)              forward substitution
//   In[t][r] = (q_t . k_r) exp(cum_t - cum_r)                           r < (t + 1) H
//   o_t      = exp(cum_t) S q_t + sum_r In[t][r] U[r]
//   S        = exp(cum_last) S + sum_r U[r] (exp(cum_last - cum_r) k_r)^T
// Steps past the last token have zero decay, gate, key and value, and so change nothing.
#define NC_GC 16                // tokens per chunk
#define NC_GN (NC_GC * 4)       // most steps per chunk
#define NC_GD 128               // kd
#define NC_GV 32                // state rows per block
#define NC_GKS 136              // bf16 row stride of the key, query and state tiles
#define NC_GUS 36               // fp32 row stride of U and of S q
#define NC_GMS (NC_GN + 1)      // fp32 row stride of L and In
#define NC_GTS 72               // bf16 row stride of the scaled U^T tiles
// Dynamic shared memory; GDP_CHUNK_SMEM in nemochonk_kernels.rs must match.
#define NC_GDP_CHUNK_SMEM                                                                                           \
    ((NC_GN + NC_GC + 2 * NC_GV) * NC_GKS * 2 + (NC_GN + NC_GC) * (NC_GUS + NC_GMS) * 4 + (3 * NC_GN + 3 * NC_GC) * 4)

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// v = hi + lo to about 16 significant bits. The products with BF16 operands accumulate in FP32.
__device__ __forceinline__ void split_bf16(float v, bf16& hi, bf16& lo) {
    hi = f2bf(v);
    lo = f2bf(v - bf(hi));
}

// 16 x 16 fragment of rows [row0, row0 + 16) and columns [col0, col0 + 16) of a tile.
__device__ __forceinline__ void gdp_frag_a(uint32_t (&f)[4], const bf16* tile, int row0, int col0) {
    const int gid = (threadIdx.x & 31) >> 2, tq = threadIdx.x & 3;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + (row0 + gid) * NC_GKS + col0) + tq;
    f[0] = p[0], f[1] = p[8 * NC_GKS / 2], f[2] = p[4], f[3] = p[8 * NC_GKS / 2 + 4];
}

// The state rows [32 blockIdx.y, + 32) stay in FP32 accumulators, as the S^T that the update
// computes: warp w holds columns [16 w, 16 w + 16) of all 32 rows. Each chunk multiplies a split
// BF16 copy of them. Only the FP32 state passes from chunk to chunk, so a prompt cut at a multiple
// of 16 tokens gives the same bits.
template <int H>
__device__ __forceinline__ void gdp_chunks(const bf16* __restrict__ qkv, long long ldq,
                                           const bf16* __restrict__ decay, const bf16* __restrict__ beta,
                                           long long ldg, const float* __restrict__ a_log,
                                           const float* __restrict__ dt_bias, float* __restrict__ state,
                                           bf16* __restrict__ o, int B, int heads, int vd, unsigned char* smem) {
    const int N = NC_GC * H;
    bf16* Ks = reinterpret_cast<bf16*>(smem);                     // k [N][kd], as stored
    bf16* Qs = Ks + NC_GN * NC_GKS;                               // q [16][kd], as stored
    bf16* Sh = Qs + NC_GC * NC_GKS;                               // S [32][kd], high and low parts
    bf16* Sl = Sh + NC_GV * NC_GKS;
    float* U = reinterpret_cast<float*>(Sl + NC_GV * NC_GKS);     // [N][32]
    float* So = U + NC_GN * NC_GUS;                               // exp(cum_t) S q_t [16][32]
    float* L = So + NC_GC * NC_GUS;                               // [N][N]
    float* In = L + NC_GN * NC_GMS;                               // [16][N]
    float* rk = In + NC_GC * NC_GMS;                              // 1 / |k_p|
    float* bt = rk + NC_GN;                                       // b_p
    float* kf = bt + NC_GN;                                       // exp(cum_last - cum_p) / |k_p|
    float* g = kf + NC_GN;                                        // log decay of a token
    float* cum = g + NC_GC;
    float* rq = cum + NC_GC;                                      // 1 / (|q_t| sqrt(kd))
    // The split U^T [32][N] replaces the split state, which is dead by then.
    bf16* Uh = Sh;
    bf16* Ul = Sh + NC_GV * NC_GTS;

    const int h = blockIdx.x, v0 = blockIdx.y * NC_GV;
    if (h >= heads || v0 >= vd) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tq = lane & 3;
    const float rate = -expf(a_log[h]), bias = dt_bias[h], q_gain = rsqrtf((float)NC_GD);
    const bf16* q = qkv + h * NC_GD;
    const bf16* k = qkv + heads * NC_GD + h * H * NC_GD;
    const bf16* v = qkv + heads * NC_GD + heads * H * NC_GD + h * H * vd + v0;
    float* st = state + ((long long)h * vd + v0) * NC_GD;

    // acc[c][e] is state row 8 c + 2 tq + (e & 1), column 16 warp + gid + 8 (e >> 1).
    float acc[4][4];
    auto each_state = [&](auto f) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int e = 0; e < 4; ++e) f(acc[c][e], 8 * c + 2 * tq + (e & 1), 16 * warp + gid + 8 * (e >> 1));
    };
    auto mirror = [&](float& s, int row, int col) {
        split_bf16(s, Sh[row * NC_GKS + col], Sl[row * NC_GKS + col]);
    };
    each_state([&](float& s, int row, int col) { s = st[row * NC_GD + col]; });
    each_state(mirror);

    for (int t0 = 0; t0 < B; t0 += NC_GC) {
        __syncthreads();
        // Raw keys and queries, gates and log decays.
#pragma unroll
        for (int i = tid; i < (N + NC_GC) * (NC_GD / 8); i += 256) {
            const int row = i / (NC_GD / 8), col = i % (NC_GD / 8) * 8;
            const bool key = row < N;
            const int t = t0 + (key ? row / H : row - N);
            uint4 f = make_uint4(0, 0, 0, 0);
            if (t < B) f = *reinterpret_cast<const uint4*>((key ? k + row % H * NC_GD : q) + t * ldq + col);
            *reinterpret_cast<uint4*>(key ? Ks + row * NC_GKS + col : Qs + (row - N) * NC_GKS + col) = f;
        }
        if (tid < N) {
            const int t = t0 + tid / H;
            bt[tid] = t < B ? sigmoid_f(bf(beta[t * ldg + h * H + tid % H])) : 0.0f;
        }
        if (tid < NC_GC) {
            const int t = t0 + tid;
            g[tid] = t < B ? rate * softplus_f(bf(decay[t * ldg + h]) + bias) : 0.0f;
        }
        __syncthreads();

        if (tid < NC_GC) {
            float sum = 0.0f;
            for (int t = 0; t <= tid; ++t) sum += g[t];
            cum[tid] = sum;
        }
        for (int row = warp; row < N + NC_GC; row += 8) {
            const bool key = row < N;
            float f[4], ss = 0.0f;
            load4((key ? Ks + row * NC_GKS : Qs + (row - N) * NC_GKS) + lane * 4, f);
#pragma unroll
            for (int c = 0; c < 4; ++c) ss = fmaf(f[c], f[c], ss);
            const float inv = rsqrtf(warp_sum(ss) + 1e-6f);
            if (lane == 0) (key ? rk[row] : rq[row - N]) = key ? inv : inv * q_gain;
        }
#pragma unroll
        for (int i = tid; i < N * NC_GV; i += 256) {
            const int p = i / NC_GV, c = i % NC_GV, t = t0 + p / H;
            U[p * NC_GUS + c] = t < B ? bf(v[t * ldq + p % H * vd + c]) * bt[p] : 0.0f;
        }
        // The products of raw keys and queries. Two warps share 16 rows of K K^T, whose upper
        // triangle is skipped, and of K S^T; Q K^T and Q S^T take a column tile of 8 per warp.
        const int kt = warp >> 1, half = warp & 1;
        const bool has_k = kt < H, has_qk = warp < 2 * H, has_qs = warp < NC_GV / 8;
        float kk[4][4] = {}, ks[2][4] = {}, qk[4] = {}, qs[4] = {};
#pragma unroll
        for (int d = 0; d < NC_GD; d += 16) {
            uint32_t af[4], b[4];
            if (has_k) {
                gdp_frag_a(af, Ks, kt * 16, d);
#pragma unroll
                for (int c = 0; c < 4; c += 2) {
                    if (half * 4 + c >= 2 * kt + 2) continue;
                    gdp_frag_a(b, Ks, (half * 4 + c) * 8, d);
                    mma_bf16(kk[c], af, b[0], b[2]);
                    mma_bf16(kk[c + 1], af, b[1], b[3]);
                }
                gdp_frag_a(b, Sl, half * 16, d);
                mma_bf16(ks[0], af, b[0], b[2]);
                mma_bf16(ks[1], af, b[1], b[3]);
                gdp_frag_a(b, Sh, half * 16, d);
                mma_bf16(ks[0], af, b[0], b[2]);
                mma_bf16(ks[1], af, b[1], b[3]);
            }
            gdp_frag_a(af, Qs, 0, d);
            if (has_qk) {
                gdp_frag_a(b, Ks, (warp >> 1) * 16, d);
                mma_bf16(qk, af, b[half], b[half + 2]);
            }
            if (has_qs) {
                gdp_frag_a(b, Sl, (warp >> 1) * 16, d);
                mma_bf16(qs, af, b[half], b[half + 2]);
                gdp_frag_a(b, Sh, (warp >> 1) * 16, d);
                mma_bf16(qs, af, b[half], b[half + 2]);
            }
        }
        __syncthreads();

        const float last = cum[NC_GC - 1];
        if (tid < N) kf[tid] = rk[tid] * expf(last - cum[tid / H]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = gid + 8 * (e >> 1), col = 2 * tq + (e & 1);
            if (has_k) {
                const int p = kt * 16 + row;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int r = (half * 4 + c) * 8 + col;
                    if (p > r)
                        L[p * NC_GMS + r] = bt[p] * rk[p] * rk[r] * kk[c][e] * expf(cum[p / H] - cum[r / H]);
                }
                const float uf = bt[p] * expf(cum[p / H]) * rk[p];
#pragma unroll
                for (int c = 0; c < 2; ++c) U[p * NC_GUS + (half * 2 + c) * 8 + col] -= uf * ks[c][e];
            }
            const int r = warp * 8 + col;
            if (has_qk && r / H <= row) In[row * NC_GMS + r] = rq[row] * rk[r] * qk[e] * expf(cum[row] - cum[r / H]);
            if (has_qs) So[row * NC_GUS + r] = expf(cum[row]) * rq[row] * qs[e];
        }
        __syncthreads();

        // Forward substitution in FP32: 8 lanes share a column of U. Each solved element is
        // broadcast and taken out of the rows below it.
        {
            const int c = tid >> 3, part = tid & 7;
            float u[2 * H];
#pragma unroll
            for (int i = 0; i < 2 * H; ++i) u[i] = U[(8 * i + part) * NC_GUS + c];
#pragma unroll
            for (int r = 0; r < N; ++r) {
                const float solved = __shfl_sync(0xFFFFFFFFu, u[r / 8], r % 8, 8);
#pragma unroll
                for (int i = r / 8; i < 2 * H; ++i)
                    if (8 * i + part > r) u[i] = fmaf(-L[(8 * i + part) * NC_GMS + r], solved, u[i]);
            }
#pragma unroll
            for (int i = 0; i < 2 * H; ++i) {
                const int p = 8 * i + part;
                U[p * NC_GUS + c] = u[i];
                split_bf16(u[i] * kf[p], Uh[c * NC_GTS + p], Ul[c * NC_GTS + p]);
            }
        }
        __syncthreads();

        // Outputs, two channels per thread.
        const int t = tid >> 4, c = (tid & 15) * 2;
        if (t0 + t < B) {
            float sum0 = So[t * NC_GUS + c], sum1 = So[t * NC_GUS + c + 1];
            for (int r = 0; r < (t + 1) * H; ++r) {
                const float w = In[t * NC_GMS + r];
                const float2 u = *reinterpret_cast<const float2*>(U + r * NC_GUS + c);
                sum0 = fmaf(w, u.x, sum0);
                sum1 = fmaf(w, u.y, sum1);
            }
            *reinterpret_cast<uint32_t*>(o + ((long long)(t0 + t) * heads + h) * vd + v0 + c) = pack2(sum0, sum1);
        }
        // State update: K^T (columns of the state x steps) times the split U.
        const float keep = expf(last);
        each_state([&](float& s, int, int) { s *= keep; });
#pragma unroll
        for (int p = 0; p < N; p += 16) {
            uint32_t af[4];
            ldmatrix_x4_trans(af, Ks + (p + (lane & 7) + 8 * (lane >> 4)) * NC_GKS + 16 * warp + 8 * ((lane >> 3) & 1));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int at = (i * 8 + gid) * (NC_GTS / 2) + p / 2 + tq;
                const uint32_t* lo = reinterpret_cast<const uint32_t*>(Ul) + at;
                const uint32_t* hi = reinterpret_cast<const uint32_t*>(Uh) + at;
                mma_bf16(acc[i], af, lo[0], lo[4]);
                mma_bf16(acc[i], af, hi[0], hi[4]);
            }
        }
        if (t0 + NC_GC < B) {
            __syncthreads();
            each_state(mirror);
        }
    }
    each_state([&](float& s, int row, int col) { st[row * NC_GD + col] = s; });
}

// Same contract as nemochonk_gdp_recurrence_f32, for kd = 128, vd a multiple of 32 and H <= 4.
// The results agree with it up to rounding. grid (heads, vd / 32), block 256, dynamic shared
// memory NC_GDP_CHUNK_SMEM.
extern "C" __global__ void __launch_bounds__(256)
    nemochonk_gdp_recurrence_chunk_f32(const bf16* __restrict__ qkv, long long ldq, const bf16* __restrict__ decay,
                                       const bf16* __restrict__ beta, long long ldg, const float* __restrict__ a_log,
                                       const float* __restrict__ dt_bias, float* __restrict__ state,
                                       bf16* __restrict__ o, int B, int heads, int H, int kd, int vd) {
    extern __shared__ __align__(16) unsigned char smem[];
    static_assert(NC_GDP_CHUNK_SMEM == 72448, "GDP_CHUNK_SMEM in nemochonk_kernels.rs");
    if (H == 1) gdp_chunks<1>(qkv, ldq, decay, beta, ldg, a_log, dt_bias, state, o, B, heads, vd, smem);
    if (H == 2) gdp_chunks<2>(qkv, ldq, decay, beta, ldg, a_log, dt_bias, state, o, B, heads, vd, smem);
    if (H == 3) gdp_chunks<3>(qkv, ldq, decay, beta, ldg, a_log, dt_bias, state, o, B, heads, vd, smem);
    if (H == 4) gdp_chunks<4>(qkv, ldq, decay, beta, ldg, a_log, dt_bias, state, o, B, heads, vd, smem);
}

// y = bf16(rmsnorm_head(o * silu(gate)) * w), per head of vd channels, one warp per head.
// grid (ceil(heads / 8), B), block 256.
extern "C" __global__ void nemochonk_gdp_gated_rmsnorm_bf16(const bf16* __restrict__ o, const bf16* __restrict__ gate,
                                                            long long ldg, const float* __restrict__ w,
                                                            bf16* __restrict__ y, int B, int heads, int vd,
                                                            float eps) {
    const int h = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y, lane = threadIdx.x & 31;
    if (h >= heads || t >= B) return;
    const long long at = ((long long)t * heads + h) * vd;
    const bf16* g = gate + t * ldg + h * vd;
    float ss = 0.0f;
    for (int c = lane; c < vd; c += 32) {
        const float z = bf(o[at + c]) * silu_f(bf(g[c]));
        ss = fmaf(z, z, ss);
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)vd + eps);
    for (int c = lane; c < vd; c += 32) {
        const float z = bf(o[at + c]) * silu_f(bf(g[c]));
        y[at + c] = f2bf(z * inv * w[h * vd + c]);
    }
}

// Gated DeltaProduct mixer.
//
// One projection of the mixer input yields a row [q | k | v | gate | decay | beta]:
//   q [heads, kd]   k [heads, H, kd]   v [heads, H, vd]   gate [heads, vd]
//   decay [heads]   beta [heads, H]
// The first three (`C` channels) pass the causal convolution.
#pragma once

#include "nemochonk_common.cuh"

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

__device__ __forceinline__ void gdp_state_dot(const float (&S)[8][4], const float (&k)[4], float (&out)[8]) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float d = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) d = fmaf(S[r][c], k[c], d);
        out[r] = warp_sum(d);
    }
}

// Per token and head: S *= exp(g), then H updates S += beta_r (v_r - S k_r) k_r^T, then
// o = bf16(S q). `qkv` is the convolution output. The state S [heads, vd, kd] FP32 of one
// head stays in the registers of one block for all B tokens: warp w holds rows
// [8 w, 8 w + 8), lane l columns [4 l, 4 l + 4). Needs vd <= 64, kd <= 128, both multiples
// of 8. With SNAP, `snap` [B, heads, vd, kd] gets the state from before each token.
// grid heads, block 256.
template <bool SNAP>
__device__ __forceinline__ void gdp_recurrence(const bf16* __restrict__ qkv, long long ldq,
                                               const bf16* __restrict__ decay, const bf16* __restrict__ beta,
                                               long long ldg, const float* __restrict__ a_log,
                                               const float* __restrict__ dt_bias, float* __restrict__ state,
                                               float* __restrict__ snap, bf16* __restrict__ o, int B, int heads,
                                               int H, int kd, int vd) {
    const int h = blockIdx.x, lane = threadIdx.x & 31;
    const int row0 = (threadIdx.x >> 5) * 8, col0 = lane * 4;
    // Only warp-level synchronization below, so whole warps may leave.
    if (row0 >= vd) return;
    const bool on = col0 < kd;
    const long long at = (long long)h * vd * kd + (long long)row0 * kd + col0;
    float* Sh = state + at;
    float S[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 v = on ? *reinterpret_cast<const float4*>(Sh + r * kd) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        S[r][0] = v.x, S[r][1] = v.y, S[r][2] = v.z, S[r][3] = v.w;
    }
    auto save = [&](float* to) {
        if (!on) return;
#pragma unroll
        for (int r = 0; r < 8; ++r)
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
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) S[r][c] *= keep;
        float dots[8];
        for (int i = 0; i < H; ++i) {
            float kf[4], vf[8];
            load8(v + t * ldq + i * vd, vf);
            gdp_load_unit(k + t * ldq + i * kd, on, 1.0f, kf);
            const float b = sigmoid_f(bf(beta[t * ldg + h * H + i]));
            gdp_state_dot(S, kf, dots);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float delta = (vf[r] - dots[r]) * b;
#pragma unroll
                for (int c = 0; c < 4; ++c) S[r][c] = fmaf(delta, kf[c], S[r][c]);
            }
        }
        float qf[4];
        gdp_load_unit(q + t * ldq, on, q_gain, qf);
        gdp_state_dot(S, qf, dots);
        if (lane == 0) store8(o + (long long)t * heads * vd + h * vd + row0, dots);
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

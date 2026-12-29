// Number formats, reductions and vector loads shared by the NemoChonk kernels.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef unsigned short bf16;

// ------------------------------------------------------------------------- number formats
__device__ __forceinline__ float bf(bf16 bits) { return __uint_as_float(((uint32_t)bits) << 16); }

__device__ __forceinline__ bf16 f2bf(float v) { return __nv_bfloat16_raw(__float2bfloat16_rn(v)).x; }

// Value of v after a round trip through BF16.
__device__ __forceinline__ float rbf(float v) { return bf(f2bf(v)); }

__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// 4 E4M3 bytes -> 4 floats. Exact: every E4M3 value is an FP16 value.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t bits, float* f) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(bits >> (16 * i)), __NV_E4M3);
        __half2 h;
        memcpy(&h, &raw, sizeof(h));
        const float2 v = __half22float2(h);
        f[2 * i] = v.x;
        f[2 * i + 1] = v.y;
    }
}

// Smallest power of two >= amax / 448 (0 for 0), and its inverse (0 for 0).
__device__ __forceinline__ float fp8_scale(float amax, float& inverse) {
    const float s = __uint_as_float((__float_as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u);
    inverse = s == 0.0f ? 0.0f : 1.0f / s;
    return s;
}

__device__ __forceinline__ uint8_t fp8_quant(float v, float inverse) {
    return f32_to_e4m3(fminf(fmaxf(v * inverse, -448.0f), 448.0f));
}

__device__ __forceinline__ float ue8m0_to_f32(uint32_t e) {
    return e == 0u ? 0x1p-127f : __uint_as_float(e << 23);
}

// Total order on scores with NaN on top, as the router and the indexer rank them. Zeros
// of either sign compare equal.
__device__ __forceinline__ uint32_t order_key(float v) {
    if (isnan(v)) v = INFINITY;
    const uint32_t bits = __float_as_uint(v + 0.0f);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// ----------------------------------------------------------------------------------- math
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// max(0, bf16(scale * tanh(x / scale)))^2 for a BF16-valued x.
__device__ __forceinline__ bf16 clamped_relu2(float x, float scale) {
    const float c = rbf(scale * tanhf(x / scale));
    const float r = c < 0.0f ? 0.0f : c;
    return f2bf(r * r);
}

// ----------------------------------------------------------------------------- reductions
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

// Sums N values across the block; every thread gets the totals. `red` holds 32 N floats.
template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N], float* red) {
    const int warps = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * 32 + (threadIdx.x >> 5)] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = 0.0f;
        for (int w = 0; w < warps; ++w) v[i] += red[i * 32 + w];
    }
    __syncthreads();
}

// --------------------------------------------------------------------------- vector loads
__device__ __forceinline__ void unpack8(const uint4 u, float (&f)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

// 8 BF16 values at a 16-byte aligned address.
__device__ __forceinline__ void load8(const bf16* p, float (&f)[8]) {
    unpack8(*reinterpret_cast<const uint4*>(p), f);
}

__device__ __forceinline__ void load4(const bf16* p, float (&f)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    f[0] = __uint_as_float(u.x << 16);
    f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16);
    f[3] = __uint_as_float(u.y & 0xFFFF0000u);
}

// 8 FP32 values at a 16-byte aligned address.
__device__ __forceinline__ void load8(const float* p, float (&f)[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
    f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w;
    f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    return (uint32_t)f2bf(lo) | ((uint32_t)f2bf(hi) << 16);
}

__device__ __forceinline__ void store8(bf16* p, const float (&f)[8]) {
    *reinterpret_cast<uint4*>(p) =
        make_uint4(pack2(f[0], f[1]), pack2(f[2], f[3]), pack2(f[4], f[5]), pack2(f[6], f[7]));
}

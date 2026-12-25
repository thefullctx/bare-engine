// Rows in the widest verification tile.
constexpr int STEP_ROWS = 64;
// Verification tile shared by the drafter, the target and the host. Row r owns physical KV
// slot pos + r; anc[r][d] is the row holding its ancestor at depth d (anc[r][depth] = r).
struct Step {
    int pos, rows, base, keep;
    int ids[STEP_ROWS], parent[STEP_ROWS], depth[STEP_ROWS], path[STEP_ROWS], preds[STEP_ROWS];
    float prob[STEP_ROWS];
    unsigned char anc[STEP_ROWS][STEP_ROWS];
};
// Output channels per warp. Wide tiles share each activation load between channels.
template <int M>
constexpr int channels = M == 1 ? 1 : M <= 6 ? 2 : 4;
// Physical order of a BF16 projection's weights, in blocks of 16 inputs. Canonical matrices
// (group 0) store whole rows. Striped ones store 256 inputs of each of GROUP rows, then the
// next 256 of the same rows, so that a tile of channels reads adjacent DRAM.
struct Stripes {
    static constexpr int GROUP = 64;
    int group; // Zero or GROUP.
    // First block of a row.
    __device__ __forceinline__ size_t row(int r, int k) const {
        return group ? (size_t(r / GROUP * GROUP) * (k / 256) + r % GROUP) * 16
                     : size_t(r) * (k / 16);
    }
    // Blocks between consecutive stripes of a row, or 16 if canonical.
    __device__ __forceinline__ int step() const { return group ? GROUP * 16 : 16; }
};
// Use native BF16 inputs without rounding the product or the FP32 accumulator.
__device__ __forceinline__ float dot_fma(bf x, bf w, float c) {
    float y;
    asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(y)
        : "h"(__bfloat16_as_ushort(x)), "h"(__bfloat16_as_ushort(w)), "f"(c));
    return y;
}

// One lane per 16-scalar block. The order within a block, across blocks and in the
// warp reduction is the same for every M, R and U, so all widths agree bit for bit.
// STEP is the number of blocks between stripes of a row.
template <int M, int R, int U, int STEP = 16>
__device__ __forceinline__ void dot(const bf *__restrict__ x, const uint2 *const (&w)[R],
                                    const __nv_fp8_e4m3 *const (&sc)[R], int k,
                                    float (&acc)[R][M]) {
    constexpr bool packed = M >= 15 && STEP != 16;
    using Pair = std::conditional_t<packed, __nv_bfloat162, float2>;
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < M; t++)
            acc[r][t] = 0;
#pragma unroll U
    for (int i = lane; i < k / 16; i += 32) {
        uint2 wv[R];
        float scale[R];
        Pair a[R][8];
#pragma unroll
        for (int r = 0; r < R; r++) {
            // A canonical row is contiguous, so its blocks need no other index.
            const int at = STEP == 16 ? i : i / 16 * STEP + lane % 16;
            wv[r] = __ldcs(w[r] + at);
            scale[r] = float(sc[r][at]);
        }
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 pair(__nv_cvt_fp4x2_to_halfraw2(((uint8_t *)&wv[r])[j], __NV_E2M1));
                if constexpr (packed) {
                    // E2M1 times finite E4M3 needs at most six significant bits;
                    // nonzero magnitudes [2^-10, 2688] fit both FP16 and BF16 exactly.
                    auto product = __hmul2(pair, __float2half2_rn(scale[r]));
                    a[r][j] = __float22bfloat162_rn(__half22float2(product));
                } else {
                    float2 v = __half22float2(pair);
                    a[r][j] = make_float2(v.x * scale[r], v.y * scale[r]);
                }
            }
#pragma unroll
        for (int t = 0; t < M; t++) {
            auto p = (const uint4 *)(x + t * k + i * 16);
            uint4 b[2] = {p[0], p[1]};
            float s[R];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto load = [&](int index) -> Pair {
                    if constexpr (packed) {
                        return reinterpret_cast<const __nv_bfloat162 *>(b)[index];
                    } else {
                        unsigned w = reinterpret_cast<const unsigned *>(b)[index];
                        return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
                    }
                };
                Pair f = load(j), h = load(4 + j);
#pragma unroll
                for (int r = 0; r < R; r++) {
                    Pair u = a[r][j], v = a[r][4 + j];
                    float q;
                    if constexpr (packed) {
                        q = dot_fma(f.x, u.x, 0.f);
                        q = dot_fma(f.y, u.y, q);
                        q = dot_fma(h.x, v.x, q);
                        q = dot_fma(h.y, v.y, q);
                    } else {
                        q = f.x * u.x + f.y * u.y + h.x * v.x + h.y * v.y;
                    }
                    s[r] = j ? s[r] + q : q;
                }
            }
#pragma unroll
            for (int r = 0; r < R; r++)
                acc[r][t] += s[r];
        }
    }
}
template <int R, int M>
__device__ __forceinline__ void reduce_dot(float (&acc)[R][M]) {
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < M; t++)
            acc[r][t] = warp_sum(acc[r][t]);
}
// Two channels x sixteen tokens fill a warp. The target and draft both keep
// their gate partials in rows 0..1 and up partials in rows 2..3.
__device__ __forceinline__ void swiglu16(const float (&acc)[4][16], float gg, float gu, int n,
                                         bf *out) {
    float gate[32], up[32];
#pragma unroll
    for (int i = 0; i < 32; i++) {
        gate[i] = acc[i / 16][i % 16];
        up[i] = acc[2 + i / 16][i % 16];
    }
    float a = float(bf(warp_sum32(gate) * gg));
    bf b = bf(warp_sum32(up) * gu);
    int lane = threadIdx.x & 31;
    out[(lane % 16) * n + lane / 16] = bf(a / (1.f + expf(-a))) * b;
}
// Eight output channels per block: launch with 256 / channels(M) threads.
template <int M, int U>
__device__ __forceinline__ void proj(const bf *__restrict__ x, const uint2 *__restrict__ w,
                                     const __nv_fp8_e4m3 *__restrict__ sc, const float *g, int k,
                                     int n, bf *out) {
    constexpr int R = channels<M>;
    int c = blockIdx.x * 8 + threadIdx.x / 32 * R;
    const uint2 *ww[R];
    const __nv_fp8_e4m3 *ss[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        ww[r] = w + (c + r) * (k / 16);
        ss[r] = sc + (c + r) * (k / 16);
    }
    float acc[R][M];
    dot<M, R, M == 1 ? 7 : U>(x, ww, ss, k, acc);
    reduce_dot(acc);
    if (threadIdx.x & 31)
        return;
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < M; t++)
            out[t * n + c + r] = bf(acc[r][t] * g[0]);
}
// Sibling matrices with consecutive rows in memory. Channel c belongs to the first
// segment whose `end` exceeds it, and keeps that matrix's own global scale. Channels from
// `split` on read rows `gap` further down, which skips the middle of the draft head.
struct Segments {
    const uint2 *w;
    const __nv_fp8_e4m3 *sc;
    bf *out[4];
    float g[4];
    int end[4], split, gap;
    Stripes stripes;
};
// Launch with 256 / R threads. Adjacent rows of a stripe favor wide tiles even for one token.
template <int M, bool Striped>
__device__ __forceinline__ void fused(const bf *x, const Segments &m, int k) {
    constexpr int R = Striped && M == 1 ? 4 : channels<M>;
    int c = blockIdx.x * 8 + threadIdx.x / 32 * R;
    int row = c < m.split ? c : c + m.gap;
    const uint2 *ww[R];
    const __nv_fp8_e4m3 *ss[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        size_t at = Striped ? Stripes{Stripes::GROUP}.row(row + r, k) : (row + r) * (k / 16);
        ww[r] = m.w + at;
        ss[r] = m.sc + at;
    }
    float acc[R][M];
    constexpr int U = M > 1 ? 1 : Striped ? 2 : 7;
    dot<M, R, U, Striped ? 16 * Stripes::GROUP : 16>(x, ww, ss, k, acc);
    if constexpr (M == 16 || (Striped && M == 15)) {
        // Constant indices keep the segment table off the stack. The draft
        // head pads each channel to 16 sums so every lane can still shuffle.
        int first = 0, end = m.end[0];
        bf *dst = m.out[0];
        float gain = m.g[0];
#pragma unroll
        for (int j = 1; j < 4; j++) {
            if (c >= end) {
                first = end;
                end = m.end[j];
                dst = m.out[j];
                gain = m.g[j];
            }
        }
        int n = end - first;
#pragma unroll
        for (int pair = 0; pair < R; pair += 2) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; i++)
                v[i] = i % 16 < M ? acc[pair + i / 16][i % 16] : 0.f;
            int lane = threadIdx.x & 31;
            float sum = warp_sum32(v);
            if (lane % 16 < M)
                dst[(lane % 16) * n + c + pair + lane / 16 - first] = bf(sum * gain);
        }
    } else {
        reduce_dot(acc);
        if (threadIdx.x & 31)
            return;
        int seg = 0, first = 0;
        while (c >= m.end[seg])
            first = m.end[seg++];
        int n = m.end[seg] - first;
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int t = 0; t < M; t++)
                m.out[seg][t * n + c + r - first] = bf(acc[r][t] * m.g[seg]);
    }
}
#define FUSED(M)                                                                                   \
    extern "C" __global__ void fused##M(const bf *x, Segments m, int k) {                          \
        fused<M, false>(x, m, k);                                                                  \
    }                                                                                              \
    extern "C" __global__ void striped_fused##M(const bf *x, Segments m, int k) {                  \
        fused<M, true>(x, m, k);                                                                   \
    }
FUSED(1) FUSED(2) FUSED(3) FUSED(4) FUSED(5) FUSED(6) FUSED(7) FUSED(8)
FUSED(9) FUSED(10) FUSED(11) FUSED(12) FUSED(13) FUSED(14) FUSED(15) FUSED(16)

// W4A16 gate, up and SwiGLU for the sixteen-row draft block, two channels per warp.
// A striped pair keeps both channels of a block in one 64-row group, so the second
// row of the pair starts 16 blocks after the first.
template <bool Striped>
__device__ __forceinline__ void draft_mlp16_impl(const bf *x, const uint2 *wg, const uint2 *wu,
                                                 const __nv_fp8_e4m3 *sg,
                                                 const __nv_fp8_e4m3 *su, float gg, float gu,
                                                 int k, int n, bf *out) {
    int c = blockIdx.x * 2;
    size_t row = Striped ? Stripes{Stripes::GROUP}.row(c, k) : size_t(c) * (k / 16);
    int next = Striped ? 16 : k / 16;
    const uint2 *w[4] = {wg + row, wg + row + next, wu + row, wu + row + next};
    const __nv_fp8_e4m3 *sc[4] = {sg + row, sg + row + next, su + row, su + row + next};
    float acc[4][16];
    dot<16, 4, 1, Striped ? 16 * Stripes::GROUP : 16>(x, w, sc, k, acc);
    swiglu16(acc, gg, gu, n, out + c);
}
extern "C" __global__ void draft_mlp16(const bf *x, const uint2 *wg, const uint2 *wu,
                                       const __nv_fp8_e4m3 *sg, const __nv_fp8_e4m3 *su, float gg,
                                       float gu, int k, int n, bf *out) {
    draft_mlp16_impl<false>(x, wg, wu, sg, su, gg, gu, k, n, out);
}
extern "C" __global__ void striped_draft_mlp16(const bf *x, const uint2 *wg, const uint2 *wu,
                                               const __nv_fp8_e4m3 *sg,
                                               const __nv_fp8_e4m3 *su, float gg, float gu,
                                               int k, int n, bf *out) {
    draft_mlp16_impl<true>(x, wg, wu, sg, su, gg, gu, k, n, out);
}
#define PROJ(M, U)                                                                                 \
    extern "C" __global__ void projection##M(const bf *x, const uint2 *w, const __nv_fp8_e4m3 *sc, \
                                             const float *g, int k, int n, bf *out) {              \
        proj<M, U>(x, w, sc, g, k, n, out);                                                        \
    }
PROJ(1, 3)
PROJ(2, 2)
PROJ(3, 1)
PROJ(4, 1)
PROJ(5, 1)
PROJ(6, 1)
PROJ(7, 1)
PROJ(8, 1)

// Rows of 6656 values are spread over 832 threads to overlap all loads in eight batches.
constexpr int NORM_THREADS = 832;
// Inverse RMS in the order of `rms`: 256 interleaved columns, then their warps.
__device__ __forceinline__ float row_rms(const float (&a)[8], float *row, float *sums, float eps) {
    int i = threadIdx.x;
#pragma unroll
    for (int t = 0; t < 8; t++)
        row[i + t * NORM_THREADS] = a[t];
    __syncthreads();
    if (i < 256) {
        float sum = 0;
        for (int j = i; j < 6656; j += 256)
            sum += row[j] * row[j];
        sum = warp_sum(sum);
        if (!(i & 31))
            sums[i >> 5] = sum;
    }
    __syncthreads();
    float total = warp_sum((i & 31) < 8 ? sums[i & 31] : 0.f);
    __syncthreads();
    return rsqrtf(total / 6656.f + eps);
}
// Normalize the residual row into `out` (BF16) or into pack_int's layout for one or two
// input scales, and optionally tap it for the drafter.
struct NormOut {
    const bf *w;
    bf *out, *tap;
    signed char *packed[2];
    float global[2];
    float centered;
};
__device__ __forceinline__ void norm_row(const bf (&x)[8], const bf (&w)[8], float *row,
                                         float *sums, const NormOut &o) {
    int i = threadIdx.x, r = blockIdx.x, rows = gridDim.x;
    float a[8];
#pragma unroll
    for (int t = 0; t < 8; t++)
        a[t] = float(x[t]);
    if (o.tap)
#pragma unroll
        for (int t = 0; t < 8; t++)
            o.tap[r * 5 * 6656 + i + t * NORM_THREADS] = x[t];
    float inv = row_rms(a, row, sums, 1e-5f);
#pragma unroll
    for (int t = 0; t < 8; t++)
        a[t] = float(bf(a[t] * inv * (float(w[t]) + o.centered)));
    if (o.out)
#pragma unroll
        for (int t = 0; t < 8; t++)
            o.out[r * 6656 + i + t * NORM_THREADS] = bf(a[t]);
#pragma unroll 1
    for (int p = 0; p < 2; p++) {
        if (!o.packed[p])
            continue;
        signed char *q = o.packed[p] + r * 6656;
        float *sc = (float *)(o.packed[p] + rows * 6656) + r * 416;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            int j = i + t * NORM_THREADS;
            float mx = fabsf(a[t]);
#pragma unroll
            for (int d = 8; d; d >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
            float s = float(__nv_fp8_e4m3(fmaxf(mx / (6.f * o.global[p]), 1.f / 512.f)));
            q[j] = int(float(__nv_fp4_e2m1(a[t] / (s * o.global[p]))) * 2.f);
            if (!(j & 15))
                sc[j / 16] = s * .25f;
        }
    }
}
struct Tokens {
    int ids[32];
};
// Token embedding, its unweighted RMS norm, then the first layer's input norm.
// Token IDs come from a device tile, or by value when `device` is null.
extern "C" __global__ void embed_norm(const int *device, Tokens tokens, const uint8_t *w,
                                      const __nv_fp8_e4m3 *sc, float global, bf *x, NormOut o) {
    __shared__ float row[6656], sums[8];
    int i = threadIdx.x;
    size_t token = (device ? device : tokens.ids)[blockIdx.x];
    w += token * 3328;
    sc += token * 416;
    float a[8];
    bf y[8], next[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
        int j = i + t * NORM_THREADS;
        next[t] = o.w[j];
        float2 pair = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(w[j / 2], __NV_E2M1)));
        a[t] = float(bf((j & 1 ? pair.y : pair.x) * (float(sc[j / 16]) * global)));
    }
    float inv = row_rms(a, row, sums, 1e-5f);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        y[t] = bf(a[t] * inv * 1.f);
        x[blockIdx.x * 6656 + i + t * NORM_THREADS] = y[t];
    }
    norm_row(y, next, row, sums, o);
}
// Post norm of a branch, residual add and the next pre norm.
template <bool Edited>
__device__ __forceinline__ void residual_norm_impl(const bf *branch, const bf *post, bf *x,
                                                   NormOut o, const float *pair) {
    constexpr int warps = NORM_THREADS / 32;
    __shared__ float row[6656], sums[Edited ? warps : 8];
    int i = threadIdx.x;
    branch += blockIdx.x * 6656;
    x += blockIdx.x * 6656;
    float a[8];
    bf y[8], w[8], next[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
        int j = i + t * NORM_THREADS;
        a[t] = float(branch[j]);
        y[t] = x[j];
        w[t] = post[j];
        next[t] = o.w[j];
    }
    if constexpr (Edited) {
        // Pairs have a 6657-float stride, so only scalar alignment is guaranteed.
        float v[8], sum = 0.f;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            v[t] = pair[i + t * NORM_THREADS];
            sum += v[t] * a[t];
        }
        sum = warp_sum(sum);
        int lane = i & 31;
        if (!lane)
            sums[i >> 5] = sum;
        __syncthreads();
        float strength = pair[6656];
        float scale = strength * warp_sum(lane < warps ? sums[lane] : 0.f);
        __syncthreads(); // All warps have read their partials before row_rms reuses sums.
        // Even subtracting -0 can change a -0 branch value to +0.
        if (strength != 0.f)
#pragma unroll
            for (int t = 0; t < 8; t++)
                a[t] -= v[t] * scale;
    }
    float inv = row_rms(a, row, sums, 1e-8f);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        y[t] = y[t] + bf(a[t] * inv * (float(w[t]) + 1));
        x[i + t * NORM_THREADS] = y[t];
    }
    norm_row(y, next, row, sums, o);
}
extern "C" __global__ void residual_norm(const bf *branch, const bf *post, bf *x, NormOut o) {
    residual_norm_impl<false>(branch, post, x, o, nullptr);
}
extern "C" __global__ __launch_bounds__(NORM_THREADS) void edited_residual_norm(
    const bf *branch, const bf *post, bf *x, NormOut o, const float *pair) {
    residual_norm_impl<true>(branch, post, x, o, pair);
}
// The anchor, then mask tokens.
extern "C" __global__ void draft_embed(const Step *st, int mask, const uint8_t *w,
                                       const __nv_fp8_e4m3 *sc, float global, bf *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    size_t token = blockIdx.y ? mask : st->ids[0];
    if (i >= 3328)
        return;
    float2 pair =
        __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(w[token * 3328 + i], __NV_E2M1)));
    float scale = float(sc[token * 416 + i / 8]) * global;
    out += blockIdx.y * 6656 + 2 * i;
    out[0] = bf(pair.x * scale);
    out[1] = bf(pair.y * scale);
}
extern "C" __global__ void norm_fast(const bf *x, const bf *w, bf *out, int width, float eps,
                                     int centered, int residual) {
    x += blockIdx.x * 6656;
    out += blockIdx.x * 6656;
    int i = threadIdx.x;
    float sum = 0, a[26];
    __shared__ float sums[8];
#pragma unroll
    for (int t = 0; t < 26; t++) {
        a[t] = float(x[i + 256 * t]);
        sum += a[t] * a[t];
    }
    sum = warp_sum(sum);
    if (!(i & 31))
        sums[i >> 5] = sum;
    __syncthreads();
    float total = warp_sum((i & 31) < 8 ? sums[i & 31] : 0.f);
    float inv = rsqrtf(total / 6656.f + eps);
#pragma unroll
    for (int t = 0; t < 26; t++) {
        int j = i + t * 256;
        float weight = w ? float(w[j]) + centered : 1.f;
        bf y = bf(a[t] * inv * weight);
        out[j] = residual ? out[j] + y : y;
    }
}
// Online softmax over eight interleaved key partitions, one per warp. A warp serves Q heads
// of one row and scores Q * U = 32 (head, key) pairs at a time. The butterfly below adds
// lanes at distances 16, 8, 4, 2, 1 like `warp_sum`, but halves the number of live scores
// at each step, leaving pair i in lane i. Running maxima are associative, so every head
// sees the same sequence of rounded updates as a key-by-key loop.
// Draft queries can see the entire proposal block, target queries are causal.
template <int Q, bool DRAFT>
__device__ __forceinline__ void att(const bf *__restrict__ q, const bf *__restrict__ keys,
                                    const bf *__restrict__ values, const bf *gate, bf *out, int pos,
                                    int capacity, int window, const Step *st = nullptr) {
    constexpr int U = 32 / Q, GROUP = DRAFT ? 4 : 16;
    constexpr size_t STRIDE = DRAFT ? 1024 : 256;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int h = blockIdx.x * Q, row = blockIdx.y;
    int depth = st ? st->depth[row] : row;
    int end = pos + (DRAFT ? gridDim.y : depth + 1);
    int start = window ? max(0, pos + depth + 1 - window) : 0;
    const bf *qq = q + (row * 32 + h) * 128 + lane;
    float mx[Q], den[Q], acc[Q][4], query[Q][4];
#pragma unroll
    for (int j = 0; j < Q; j++) {
        mx[j] = -INFINITY;
        den[j] = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[j][i] = 0;
            query[j][i] = float(qq[j * 128 + i * 32]);
        }
    }
    int base = (start + warp) % capacity;
    int head = h / GROUP * 128 + lane;
    for (int t = start + warp; t < end; t += 8 * U) {
        bf k[U][4], v[U][4];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int idx = base + u * 8, key = t + u * 8;
            if (idx >= capacity)
                idx -= capacity;
            if (key >= end)
                idx = base;
            else if (st && key >= pos)
                idx = (pos + st->anc[row][key - pos]) % capacity;
            size_t off = idx * STRIDE + head;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                k[u][i] = keys[off + i * 32];
                v[u][i] = values[off + i * 32];
            }
        }
        float score[32];
#pragma unroll
        for (int u = 0; u < U; u++) {
            float kk[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                kk[i] = float(k[u][i]);
#pragma unroll
            for (int j = 0; j < Q; j++) {
                float dot = query[j][0] * kk[0];
#pragma unroll
                for (int i = 1; i < 4; i++)
                    dot += query[j][i] * kk[i];
                score[j * U + u] = dot;
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            bool high = lane & d;
#pragma unroll
            for (int i = 0; i < d; i++) {
                float give = high ? score[i] : score[i + d];
                float own = high ? score[i + d] : score[i];
                score[i] = own + __shfl_xor_sync(0xffffffff, give, d);
            }
        }
        int u = lane % U;
        bool valid = t + u * 8 < end;
        float mine = valid ? score[0] * 0.08838834765f : -INFINITY;
        float prev = mx[0], top = mine;
#pragma unroll
        for (int j = 1; j < Q; j++)
            if (lane / U == j)
                prev = mx[j];
#pragma unroll
        for (int d = 1; d < U; d <<= 1) {
            float left = __shfl_up_sync(0xffffffff, top, d);
            if (u >= d)
                top = fmaxf(top, left);
        }
        float left = __shfl_up_sync(0xffffffff, top, 1);
        float next = fmaxf(prev, top);
        if (u)
            prev = fmaxf(prev, left);
        float alpha = valid ? expf(prev - next) : 1.f, beta = valid ? expf(mine - next) : 0.f;
#pragma unroll
        for (int u = 0; u < U; u++) {
            float vv[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                vv[i] = float(v[u][i]);
#pragma unroll
            for (int j = 0; j < Q; j++) {
                float a = __shfl_sync(0xffffffff, alpha, j * U + u);
                float b = __shfl_sync(0xffffffff, beta, j * U + u);
                den[j] = den[j] * a + b;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[j][i] = acc[j][i] * a + b * vv[i];
            }
        }
#pragma unroll
        for (int j = 0; j < Q; j++)
            mx[j] = __shfl_sync(0xffffffff, next, j * U + U - 1);
        base += 8 * U;
        if (base >= capacity)
            base -= capacity;
    }
    __shared__ float maxima[8][Q], sums[8][Q], partial[8][Q][128];
#pragma unroll
    for (int j = 0; j < Q; j++) {
        if (!lane) {
            maxima[warp][j] = mx[j];
            sums[warp][j] = den[j];
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
            partial[warp][j][lane + i * 32] = acc[j][i];
    }
    __syncthreads();
    for (int n = threadIdx.x; n < Q * 128; n += 256) {
        int j = n / 128, d = n % 128;
        float top = maxima[0][j], sum = 0, val = 0;
        for (int w = 1; w < 8; w++)
            top = fmaxf(top, maxima[w][j]);
        for (int w = 0; w < 8; w++) {
            float factor = expf(maxima[w][j] - top);
            sum += factor * sums[w][j];
            val += factor * partial[w][j][d];
        }
        int o = (row * 32 + h + j) * 128 + d;
        out[o] = DRAFT ? bf(val / sum)
                       : bf(val / sum) * bf(1.f / (1.f + expf(-float(gate[o]))));
    }
}
// Launch on a 32 / Q by rows grid.
extern "C" __global__ void fast_att(const bf *q, const bf *k, const bf *v, const bf *g, bf *y,
                                    int p, int c, int w) {
    att<4, false>(q, k, v, g, y, p, c, w);
}
extern "C" __global__ void draft_att(const bf *q, const bf *k, const bf *v, bf *y, const Step *st,
                                     int c, int w) {
    att<4, true>(q, k, v, nullptr, y, st->pos, c, w);
}
extern "C" __global__ void step_att(const bf *q, const bf *k, const bf *v, const bf *g, bf *y,
                                    const Step *st, int c, int w) {
    att<4, false>(q, k, v, g, y, st->pos, c, w, st);
}
// A single row has few heads to share loads, so spread them over more warps.
extern "C" __global__ void step_att1(const bf *q, const bf *k, const bf *v, const bf *g, bf *y,
                                     const Step *st, int c, int w) {
    att<2, false>(q, k, v, g, y, st->pos, c, w, st);
}

__device__ __forceinline__ float soft_cap(bf head) {
    return 20.f * tanhf(float(head) * (0.19611613513818404f / 20.f));
}
// First index of the largest logit in each row.
extern "C" __global__ void winners(const bf *head, int *out, int n) {
    int j = threadIdx.x;
    __shared__ float vals[1024];
    __shared__ int ids[1024];
    head += blockIdx.x * n;
    float best = -INFINITY;
    int id = 0;
    for (int i = j; i < n; i += 1024) {
        float value = soft_cap(head[i]);
        if (value > best) {
            best = value;
            id = i;
        }
    }
    vals[j] = best;
    ids[j] = id;
    for (int d = 512; d; d /= 2) {
        __syncthreads();
        if (j < d && (vals[j + d] > vals[j] || (vals[j + d] == vals[j] && ids[j + d] < ids[j]))) {
            vals[j] = vals[j + d];
            ids[j] = ids[j + d];
        }
    }
    if (!j)
        out[blockIdx.x] = ids[0];
}
extern "C" __global__ void draft_logits(const bf *head, float *out, int n) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < n) {
        // Make non-finite rows visible to the selector's top-16 validation.
        float value = float(head[j]);
        out[j] = isfinite(value) ? value : INFINITY;
    }
}

// Host arguments of one step. `path` settles the previous tile before `ids` starts a new chain.
struct Begin {
    int pos, rows, base, keep;
    int ids[STEP_ROWS], path[STEP_ROWS];
};
// Launch with STEP_ROWS threads.
extern "C" __global__ void begin_step(Step *st, Begin b) {
    int r = threadIdx.x;
    if (!r) {
        st->pos = b.pos;
        st->rows = b.rows;
        st->base = b.base;
        st->keep = b.keep;
    }
    // Rows past the chain are valid inputs that no path can reach.
    bool used = r < b.rows;
    st->ids[r] = used ? b.ids[r] : 0;
    st->parent[r] = used ? r - 1 : -1;
    st->depth[r] = used ? r : 0;
    st->path[r] = b.path[r];
    for (int d = 0; d < STEP_ROWS; d++)
        st->anc[r][d] = used ? d : r;
}

struct Ring {
    uint8_t *kv[2];
    int capacity;
    int nvfp4; // KvFormat: BF16 rows, or nibble rows followed by scale rows.
};
// Move the kept path of a verified tile onto consecutive slots, sixteen rows at a time. A path
// visits rows in increasing order, so path[r] >= r and no chunk overwrites a row that it or a
// later chunk still has to read.
extern "C" __global__ void commit_step(const Step *st, const Ring *rings, int layers, bf *taps) {
    int block = blockIdx.x, i = threadIdx.x, keep = st->keep;
    auto move = [&](auto *data, size_t width, int i, int base, int capacity) {
        std::remove_reference_t<decltype(*data)> col[16];
#pragma unroll 1
        for (int first = 0; first < keep; first += 16) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                int r = first + j;
                if (r < keep && st->path[r] != r)
                    col[j] = data[(base + st->path[r]) % capacity * width + i];
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                int r = first + j;
                if (r < keep && st->path[r] != r)
                    data[(base + r) % capacity * width + i] = col[j];
            }
        }
    };
    if (block < 2 * layers) {
        const Ring &l = rings[block / 2];
        uint8_t *kv = l.kv[block % 2];
        if (!l.nvfp4)
            move((bf *)kv, 256, i, st->base, l.capacity);
        else if (i < 32)
            move((unsigned *)kv, 32, i, st->base, l.capacity);
        else if (i < 36)
            move((unsigned *)(kv + size_t(l.capacity) * 128), 4, i - 32, st->base, l.capacity);
    } else {
        move(taps + (block - 2 * layers) * 256, 5 * 6656, i, 0, STEP_ROWS);
    }
}

// Draft Q or K: weighted RMS norm, then RoPE with BF16 sine and cosine. K and V go to the ring.
extern "C" __global__ void draft_heads(bf *x, const bf *w, const bf *v, bf *keys, bf *values,
                                       int capacity, const int *base, int pos) {
    int lane = threadIdx.x, heads = gridDim.x, h = blockIdx.x, row = blockIdx.y;
    if (base)
        pos = *base;
    int src = (row * heads + h) * 128, dst = (pos + row) % capacity * heads * 128 + h * 128;
    float a[4], sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        a[i] = float(x[src + lane + i * 32]);
        sum += a[i] * a[i];
    }
    float inv = rsqrtf(warp_sum(sum) / 128.f + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; i++)
        a[i] = float(bf(float(bf(a[i] * inv)) * float(w[lane + i * 32])));
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int j = lane + i * 32;
        float s, c;
        sincosf((pos + row) * powf(500000.f, -j / 64.f), &s, &c);
        s = float(bf(s));
        c = float(bf(c));
        bf *y = keys ? keys + dst : x + src;
        y[j] = bf(a[i] * c - a[i + 2] * s);
        y[j + 64] = bf(a[i + 2] * c + a[i] * s);
        if (keys) {
            values[dst + j] = v[src + j];
            values[dst + j + 64] = v[src + j + 64];
        }
    }
}

// Grow the proposal tree best first by the selector's path probability, up to `budget` rows
// with the anchor: confident contexts become long chains, uncertain ones keep alternatives.
// Rows are in order of falling probability, so a smaller tree is a prefix of a larger one.
// `chain` > 0 limits it to a single greedy chain of that many tokens. Flattening the
// parent-conditioned scores keeps more alternatives, which only affects acceptance.
extern "C" __global__ void draft_tree(Step *st, const int *top_ids, const float *top_vals,
                                      const bf *hidden, const bf *pred, const bf *succ, int vocab,
                                      int split, int gap, int chain, int budget, float sharpness) {
    auto token = [&](int column) { return column < split ? column : column + gap; };
    int i = threadIdx.x, warp = i / 32, lane = i % 32;
    __shared__ float query[256], score[16], best[8];
    __shared__ int where[8];
    // Slot t holds candidate c % 16 below row c / 16, for c = i + 256 * t.
    constexpr int SLOTS = STEP_ROWS * 16 / 256;
    float mine[SLOTS] = {};
    int limit = chain ? chain : budget - 1;
    if (!i)
        st->prob[0] = 1;
    __syncthreads();
    for (int row = 0; row < limit; row++) {
        int d = st->depth[row], prev = st->ids[row];
        if (d < 15) {
            query[i] = float(pred[size_t(prev) * 256 + i]) * float(hidden[d * 256 + i]);
            __syncthreads();
#pragma unroll
            for (int c = warp; c < 16; c += 8) {
                int id = token(top_ids[d * 16 + c]);
                float dot = -INFINITY;
                if (id >= 0 && id < vocab) {
                    dot = 0;
#pragma unroll
                    for (int j = lane; j < 256; j += 32)
                        dot += query[j] * float(succ[size_t(id) * 256 + j]);
                    dot = top_vals[d * 16 + c] + warp_sum(dot);
                }
                if (!lane)
                    score[c] = isfinite(dot) ? dot : -INFINITY;
            }
            __syncthreads();
            if (i / 16 == row % 16) {
                float top = -INFINITY, sum = 0;
                for (int c = 0; c < 16; c++)
                    top = fmaxf(top, score[c]);
                for (int c = 0; c < 16; c++)
                    sum += expf(sharpness * (score[c] - top));
                float p = top > -INFINITY
                              ? st->prob[row] * expf(sharpness * (score[i % 16] - top)) / sum
                              : 0;
#pragma unroll
                for (int t = 0; t < SLOTS; t++)
                    if (t == row / 16)
                        mine[t] = p;
            }
        }
        // The lowest candidate wins ties.
        float p = -1;
        int id = i;
#pragma unroll
        for (int t = 0; t < SLOTS; t++) {
            float q = chain && i / 16 + 16 * t != row ? 0 : mine[t];
            if (q > p) {
                p = q;
                id = i + 256 * t;
            }
        }
#pragma unroll
        for (int s = 16; s; s >>= 1) {
            float q = __shfl_xor_sync(0xffffffff, p, s);
            int j = __shfl_xor_sync(0xffffffff, id, s);
            if (q > p || (q == p && j < id)) {
                p = q;
                id = j;
            }
        }
        if (!lane) {
            best[warp] = p;
            where[warp] = id;
        }
        __syncthreads();
        p = best[0];
        id = where[0];
        for (int s = 1; s < 8; s++)
            if (best[s] > p || (best[s] == p && where[s] < id)) {
                p = best[s];
                id = where[s];
            }
        __syncthreads();
        if (!(p > 0))
            break;
        int parent = id / 16, next = row + 1, depth = st->depth[parent] + 1;
#pragma unroll
        for (int t = 0; t < SLOTS; t++)
            if (i + 256 * t == id)
                mine[t] = 0;
        if (i < STEP_ROWS)
            st->anc[next][i] = i < depth ? st->anc[parent][i] : next;
        if (!i) {
            st->ids[next] = token(top_ids[(depth - 1) * 16 + id % 16]);
            st->parent[next] = parent;
            st->depth[next] = depth;
            st->prob[next] = p;
            st->rows = next + 1;
        }
        __syncthreads();
    }
}

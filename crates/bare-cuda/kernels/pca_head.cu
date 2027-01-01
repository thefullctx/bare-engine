// Draft only. All launches use the caller's stream, including QR dependencies.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

using bf = __nv_bfloat16;
using u64 = unsigned long long;
using u32 = unsigned;

__device__ u64 mix(u64 i) {
    u64 z = (i + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Hash every BF16 word, so a changed checkpoint at the same path misses.
extern "C" __global__ void pca_hash(const uint16_t* w, u64* hashes, int words) {
    int v = blockIdx.x * 256 + threadIdx.x;
    u64 h = mix(v);
    for (size_t j = 0; j * 65536 + v < words; ++j) h = mix(h ^ w[j*65536+v]);
    hashes[v] = h;
}

extern "C" __global__ void pca_sketch(float* q, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) q[i] = mix(i) >> 63 ? 1.f : -1.f;
}

// [m,k] x [k,l]. The second half of a power iteration reads W transposed.
extern "C" __global__ void pca_mul(const bf* w, const float* x, float* y,
                                    int m, int k, int l, int transpose) {
    __shared__ float a[16][17], b[16][16];
    int i = threadIdx.x / 16, j = threadIdx.x % 16;
    int row = blockIdx.y * 16 + i, col = blockIdx.x * 16 + j;
    float sum = 0;
    for (int t = 0; t < k; t += 16) {
        if (transpose) {
            int r = blockIdx.y * 16 + j;
            a[j][i] = r < m && t+i < k ? float(w[(size_t)(t+i)*m+r]) : 0.f;
        } else {
            a[i][j] = row < m && t+j < k ? float(w[(size_t)row*k+t+j]) : 0.f;
        }
        b[i][j] = col < l && t+i < k ? x[(t+i)*l+col] : 0.f;
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 16; ++p) sum = fmaf(a[i][p], b[p][j], sum);
        __syncthreads();
    }
    if (row < m && col < l) y[row*l+col] = sum;
}

template<bool Max = false>
__device__ float reduce(float x) {
    __shared__ float s[256];
    int i = threadIdx.x;
    s[i] = x;
    __syncthreads();
    for (int n = 128; n; n /= 2) {
        if (i < n) s[i] = Max ? fmaxf(s[i], s[i+n]) : s[i] + s[i+n];
        __syncthreads();
    }
    return s[0];
}

// MGS: normalize pivot, then remove it from each trailing column in parallel.
extern "C" __global__ void pca_qr(float* q, int d, int l, int pivot, int normalize) {
    int col = normalize ? pivot : pivot + 1 + blockIdx.x;
    float dot = 0;
    for (int i = threadIdx.x; i < d; i += 256)
        dot = fmaf(q[i*l+pivot], q[i*l+col], dot);
    dot = reduce(dot);
    for (int i = threadIdx.x; i < d; i += 256) {
        float& x = q[i*l+col];
        x = normalize ? (dot > 0 ? x / sqrtf(dot) : 0.f) : fmaf(-dot, q[i*l+pivot], x);
    }
}

extern "C" __global__ void pca_round(float* q, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) q[i] = float(__float2bfloat16(q[i]));
}

// Retain the r directions with the most projected energy from all r+16.
// Break ties by column index so even a zero matrix has a defined ordering.
extern "C" __global__ void pca_energy(const float* y, float* energy, int n, int l) {
    int j = blockIdx.x;
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        float x = y[i*l+j];
        sum = fmaf(x, x, sum);
    }
    sum = reduce(sum);
    if (!threadIdx.x) energy[j] = isfinite(sum) ? sum : 0.f;
}

extern "C" __global__ void pca_basis(const float* q, bf* v, const float* energy, int* order,
                                      int d, int l, int r) {
    int j = blockIdx.x, pos = 0;
    for (int i = 0; i < l; ++i)
        pos += energy[i] > energy[j] || (energy[i] == energy[j] && i < j);
    if (pos >= r) return;
    if (!threadIdx.x) order[pos] = j;
    for (int i = threadIdx.x; i < d; i += 256) v[pos*d+i] = __float2bfloat16(q[i*l+j]);
}

extern "C" __global__ void pca_pack(const float* y, unsigned char* u, float* scales,
                                     const int* order, int l, int r) {
    int row = blockIdx.x, j = threadIdx.x;
    float m = 0;
    for (int i = j; i < r; i += 256) m = fmaxf(m, fabsf(y[row*l+order[i]]));
    m = reduce<true>(m);
    float scale = m > 0 ? m / 448.f : 1.f;
    if (!j) scales[row] = scale;
    for (int i = j; i < r; i += 256)
        u[row*r+i] = __nv_cvt_float_to_fp8(y[row*l+order[i]] / scale, __NV_SATFINITE, __NV_E4M3);
}

extern "C" __global__ void pca_project(const bf* v, const bf* h, float* p, int d) {
    float dot = 0;
    for (int i = threadIdx.x; i < d; i += 256)
        dot = fmaf(float(v[blockIdx.x*d+i]), float(h[i]), dot);
    dot = reduce(dot);
    if (!threadIdx.x) p[blockIdx.x] = dot;
}

// One half warp per token. The rank is a multiple of 16.
extern "C" __global__ void pca_score(const uint4* u, const float* scales, const float* p,
                                     float* scores, int n, int r) {
    int row = blockIdx.x * 16 + threadIdx.x / 16, lane = threadIdx.x % 16;
    if (row >= n) return;
    float dot = 0;
    for (int j = lane; j < r/16; j += 16) {
        uint4 bytes = u[row*(r/16)+j];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            __nv_fp8_e4m3 x;
            x.__x = reinterpret_cast<unsigned char*>(&bytes)[i];
            dot = fmaf(float(x), p[j*16+i], dot);
        }
    }
    // All sixteen lanes participate even for a short rank or an odd row count.
    u32 group = 0xffffu << (threadIdx.x & 16);
    for (int s = 8; s; s /= 2) dot += __shfl_down_sync(group, dot, s, 16);
    if (!lane) {
        float value = dot * scales[row];
        scores[row] = isnan(value) ? -INFINITY : value;
    }
}

// Finite scores in unsigned ascending order. Normalize signed zeros.
__device__ u32 key(float x) {
    if (isnan(x)) return 0;
    u32 b = __float_as_uint(x == 0 ? 0.f : x);
    return b ^ (b >> 31 ? ~0u : 0x80000000u);
}

// MSD radix selection. Each tile contributes a histogram of the next byte.
struct State { u32 prefix, needed, count; };
extern "C" __global__ void pca_hist(const float* scores, State* state, int n, int shift) {
    __shared__ u32 bins[256];
    int t = threadIdx.x;
    bins[t] = 0;
    __syncthreads();
    u32 mask = ~(0xffffffffu >> (24-shift));
    for (int i = blockIdx.x*4096+t; i < min(n, int(blockIdx.x+1)*4096); i += 256) {
        u32 k = key(scores[i]);
        if (shift == 24 || (k & mask) == state->prefix) atomicAdd(bins+((k >> shift)&255), 1);
    }
    __syncthreads();
    reinterpret_cast<u32*>(state+1)[blockIdx.x*256+t] = bins[t];
}

extern "C" __global__ void pca_select(State* state, int tiles, int shift, int k) {
    __shared__ int sums[256];
    int t = threadIdx.x, total = 0;
    for (int i = 0; i < tiles; ++i) total += reinterpret_cast<u32*>(state+1)[i*256+t];
    sums[t] = total;
    __syncthreads();
    if (!t) {
        if (shift == 24) *state = {0, (u32)k, 0};
        for (int i = 255; i >= 0; --i) {
            if (state->needed <= sums[i]) {
                state->prefix |= (u32)i << shift;
                break;
            }
            state->needed -= sums[i];
        }
    }
}

// Unordered strict winners, followed by the lowest ids at the cutoff.
// Count preceding ties per tile to avoid any dependence on CTA scheduling.
extern "C" __global__ void pca_gather(const float* scores, State* state, u32* ids, int n, int k) {
    __shared__ int ties[8];
    int t = threadIdx.x, start = blockIdx.x*4096;
    // The final histogram already counts exact ties in each preceding tile.
    int before = 0;
    for (int j = 0; j < blockIdx.x; ++j)
        before += reinterpret_cast<u32*>(state+1)[j*256+(state->prefix&255)];
    for (int base = start; base < min(n, start+4096); base += 256) {
        int i = base+t;
        u32 v = i < n ? key(scores[i]) : 0;
        if (i < n && v > state->prefix) ids[atomicAdd(&state->count, 1)] = i;
        u32 mask = __ballot_sync(~0u, i < n && v == state->prefix);
        __syncthreads();
        if (!(t%32)) ties[t/32] = __popc(mask);
        __syncthreads();
        int pos = before + __popc(mask & ((1u << (t%32))-1));
        for (int j = 0; j < 8; ++j) {
            if (j < t/32) pos += ties[j];
            before += ties[j];
        }
        if (i < n && v == state->prefix && pos < state->needed)
            ids[k-state->needed+pos] = i;
    }
}

extern "C" __global__ void pca_sort(const float* scores, u32* ids, int k) {
    __shared__ u64 a[4096];
    int n = 1;
    while (n < k) n *= 2;
    // Mapped argmax breaks ties by position, so it needs the same winners
    // in ascending id order. A null score pointer selects that ordering.
    for (int i = threadIdx.x; i < n; i += 256) {
        u64 high = scores && i < k ? key(scores[ids[i]]) : 0;
        a[i] = i < k ? (high << 32) | ~ids[i] : 0;
    }
    __syncthreads();
    for (int size = 2; size <= n; size *= 2)
        for (int stride = size/2; stride; stride /= 2) {
            for (int i = threadIdx.x; i < n/2; i += 256) {
                int j = i + (i & -stride);
                u64 x = a[j], y = a[j+stride];
                if ((x < y) != bool(j & size)) { a[j] = y; a[j+stride] = x; }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < k; i += 256) ids[i] = ~u32(a[i]);
}

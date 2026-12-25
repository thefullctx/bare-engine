// Reorder target and assistant projections after upload to
// [output group, 256-input stripe, row, fragment]. Launch with 128 or 256 threads.
extern "C" __global__ void stripe_mlp(const uint4 *src, uint4 *dst, int stripes, int group,
                                     int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int p = idx / width, row = p % group, x = p / group;
    dst[idx] = src[(((x / stripes) * group + row) * stripes + x % stripes) * width + idx % width];
}

// Check the uploaded bytes before changing the layout. Write one flag per
// 4096 bytes; even a single exceptional byte disables six-bit encoding.
extern "C" __global__ void check_mlp_scales(const uint4 *src, uint8_t *invalid) {
    uint4 a = src[blockIdx.x * 256 + threadIdx.x];
    // The integer reference reads signed E4M3, but the masked MMA
    // requires finite unsigned scales. Keep unsupported layers canonical.
    unsigned hi = __vmaxu4(__vmaxu4(a.x, a.y), __vmaxu4(a.z, a.w));
    unsigned lo = __vminu4(__vminu4(a.x, a.y), __vminu4(a.z, a.w));
    int unsupported = __syncthreads_or(__vminu4(hi, 0x7e7e7e7eu) != hi);
    int uncompressed = __syncthreads_or(__vmaxu4(lo, 0x40404040u) != lo);
    if (!threadIdx.x)
        invalid[blockIdx.x] = unsupported ? 2 : uncompressed ? 1 : 0;
}

// Codes 64..126 have a fixed 01 prefix. Store the fourth word's six
// variable bits in those spare pairs of bits in the other three words.
extern "C" __global__ void pack_mlp_scales(const uint4 *src, unsigned *out, int group) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    uint4 a = src[idx];
    constexpr unsigned hi = 0xc0c0c0c0u;
    int dst = idx / group * group * 3 + idx % group;
    out[dst] = (a.x & ~hi) | ((a.w << 6) & hi);
    out[dst + group] = (a.y & ~hi) | ((a.w << 4) & hi);
    out[dst + 2 * group] = (a.z & ~hi) | ((a.w << 2) & hi);
}

__device__ __forceinline__ uint4 expand_scales(unsigned a, unsigned b, unsigned c) {
    constexpr unsigned hi = 0xc0c0c0c0u;
    unsigned d = ((a & hi) >> 6) | ((b & hi) >> 4) | ((c & hi) >> 2);
    auto expand = [](unsigned v) { return 0x40404040u | (v & 0x3f3f3f3fu); };
    return make_uint4(expand(a), expand(b), expand(c), expand(d));
}

// Fused tiles store all three gate planes before all three up planes.
template <bool Six, int C>
__device__ __forceinline__ uint4 tile_scales(const uint4 *sb, int row) {
    if constexpr (!Six)
        return sb[row];
    auto p = reinterpret_cast<const unsigned *>(sb) + row / C * 3 * C + row % C;
    return expand_scales(p[0], p[C], p[2 * C]);
}

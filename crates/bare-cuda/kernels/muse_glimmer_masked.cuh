// EXACT decode. Each consumer warp owns eight channels for 16 tokens.
// As in wide_mma, masking three of the four scale bytes makes the MMA
// produce a single 16-input block product. Keep all 32 independent lane
// chains, then add them in the same tree as the integer reference.
namespace mg_masked {
constexpr int N = 32, S = 4, W = N / 8;
struct Stage {
    uint4 a[S][16][8];
    uint4 b[S][N][8];
    uint4 sb[S][N];
    uint4 sa[S][16];
};
static_assert(sizeof(Stage) == (N + 16) * 144 * S);

template <bool Fused, bool Six>
__device__ __forceinline__ void mlp(const mg_fast::Maps *maps, const float *g, const float *ug,
                                    bf *out, int k, int n, int rows) {
    using namespace mg_fast;
    constexpr int C = Fused ? N / 2 : N, G = 4 * C;
    auto &s = *reinterpret_cast<mg_masked::Stage *>(storage);
    __shared__ uint64_t ready[S], empty[S];
    __shared__ bf up[16 * C];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = blockIdx.x * C, stripes = k / 256;
    if (!threadIdx.x) {
        for (int i = 0; i < S; i++) {
            bar_init(&ready[i], 1);
            bar_init(&empty[i], W);
        }
        proxy_fence();
    }
    __syncthreads();
    if (warp == W) {
        if (lane)
            return;
        // Each CTA reads a quarter of a physical group, including a quarter of each
        // scale plane when the scales use six bits.
        const int start = (col / G) * G * stripes + col % G;
        for (int i = 0; i < stripes; i++) {
            int z = i % S, p = start + i * G;
            auto bar = &ready[z];
            if (i >= S)
                bar_wait(&empty[z], (i / S - 1) & 1);
            bar_expect(bar, sizeof(mg_masked::Stage) / S - (Six ? N * 4 : 0));
            tile_load(s.a[z], &maps->x, i * 128, 0, bar);
            tile_load(s.sa[z], &maps->xs, i * 16, 0, bar);
            int sx = Six ? 4 * (col % G) : 0, sy = Six ? 3 * (p / G) : p / 8;
            tile_load(s.b[z], &maps->w, 0, p, bar);
            tile_load(s.sb[z], &maps->ws, sx, sy, bar);
            if constexpr (Fused) {
                tile_load(s.b[z] + C, &maps->up, 0, p, bar);
                // Reserve all C slots: the 192-byte Six tile ends off the TMA alignment.
                tile_load(s.sb[z] + C, &maps->us, sx, sy, bar);
            }
        }
        return;
    }
    float acc[32][4] = {};
    int base = warp * 8;
#pragma unroll 2
    for (int t = 0; t < stripes; t += 2) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int i = t + h, z = i % S;
            bar_wait(&ready[z], i / S & 1);
            uint4 sa = s.sa[z][lane / 4 + lane % 2 * 8];
            uint4 sb = tile_scales<Six, C>(s.sb[z] + (base >= C ? C : 0), base % C + lane / 4);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t a[4], b[2];
                load4(a, &s.a[z][lane % 16][(2 * j + lane / 16) ^ (lane % 8)]);
                load2(b, &s.b[z][base + lane % 8][(2 * j + lane / 8 % 2) ^ (lane % 8)]);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float d[4];
                    block_product(d, make_uint4(a[0], a[1], a[2], a[3]), b[0], b[1],
                                  word(sa, j) & (255u << (q * 8)), word(sb, j));
#pragma unroll
                    for (int e = 0; e < 4; e++)
                        acc[h * 16 + j * 4 + q][e] += d[e];
                }
            }
            proxy_fence();
            __syncwarp();
            if (!lane)
                bar_arrive(&empty[z]);
        }
    }
#pragma unroll
    for (int d = 16; d; d /= 2)
#pragma unroll
        for (int j = 0; j < d; j++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                acc[j][e] += acc[j + d][e];
    if constexpr (Fused) {
        if (base >= C) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = lane / 4 + e / 2 * 8, c = base - C + lane % 4 * 2 + e % 2;
                up[r * C + c] = bf(acc[0][e] * ug[0]);
            }
        }
        // Only the consumer warps participate; the TMA warp has exited.
        asm volatile("barrier.sync 1, %0;" :: "n"(W * 32) : "memory");
        if (base >= C)
            return;
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
        int r = lane / 4 + e / 2 * 8, c = base + lane % 4 * 2 + e % 2;
        bf v = bf(acc[0][e] * g[0]);
        if constexpr (Fused) {
            float x = float(v);
            v = bf(x / (1.f + expf(-x))) * up[r * C + c];
        }
        if (r < rows)
            out[r * n + col + c] = v;
    }
}
} // namespace mg_masked

// Same tensor-map ABI for both arithmetic modes and every tile width.
#define STRIPE_KERNEL(name, threads, kernel, ...)                                               \
    extern "C" __global__ __launch_bounds__(threads) void name(                               \
        const __grid_constant__ mg_fast::Maps maps, const float *g, const float *ug, bf *out,  \
        int k, int n, int rows) {                                                              \
        kernel<__VA_ARGS__>(&maps, g, ug, out, k, n, rows);                                    \
    }
#define STRIPE_GROUP(prefix, fused, six)                                                        \
    STRIPE_KERNEL(prefix##_exact, 160, mg_masked::mlp, fused, six)                             \
    STRIPE_KERNEL(prefix##_t1, 160, mg_step::mlp, fused, 1, true, six)                         \
    STRIPE_KERNEL(prefix##_t2, 160, mg_step::mlp, fused, 2, true, six)                         \
    STRIPE_KERNEL(prefix##_t3, 160, mg_step::mlp, fused, 3, true, six)                         \
    STRIPE_KERNEL(prefix##_t4, 160, mg_step::mlp, fused, 4, true, six)                         \
    STRIPE_KERNEL(prefix##_wide, 288, mg_fast::mlp, fused, true, six)
STRIPE_GROUP(stripe_down, false, false)
STRIPE_GROUP(stripe_gate_up, true, false)
STRIPE_GROUP(six_down, false, true)
STRIPE_GROUP(six_gate_up, true, true)
#undef STRIPE_GROUP
#undef STRIPE_KERNEL

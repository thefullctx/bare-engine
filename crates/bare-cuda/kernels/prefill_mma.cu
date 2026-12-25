// Tensor-core batched-prefill kernels, compiled as their own module (prefill_mma.cubin).
// Keeping them out of inkling2.cu leaves every decode/verify kernel there compiled exactly
// as before (sharing a translation unit changed ptxas register allocation elsewhere).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include "nvfp4_mma.cuh"

// Helpers (same definitions as inkling2.cu).
__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte) {
    __half2 h = __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
    return __half22float2(h);
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    return __nv_bfloat16_raw(b).x;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t s = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    float val;
    if (exp == 0) {
        val = ldexpf((float)mant * 0.125f, -6);
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return s ? -val : val;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t bits) {
    if (bits == 0xFFu) return 0.0f;
    return exp2f((float)((int)bits - 127));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Tensor-core batched prefill (M > 8 tokens): BF16 mma.sync.m16n8k16 with FP32 accumulation.
//
// These kernels are used only for batched prefill; speculative verify/decode (M <= 8) never runs them, so
// decode numerics and K-invariance are untouched. Their rounding differs from the CUDA-core
// prefill path (FP32 MMA accumulation order), which `--exact-prefill` keeps available.
//
// NVFP4 / MXFP8 weights dequantize exactly into BF16: an e2m1 value (<= 2 significant bits)
// times an e4m3 block scale (<= 4 bits) or a power-of-two ue8m0 scale fits BF16's 8-bit
// significand. The per-expert FP32 global scale is applied to the FP32 accumulators in the
// epilogue, so weight quantization adds no rounding beyond the reference kernels.

#define PM_TM 64             // tokens per CTA tile (= MoE work-item size)
#define PM_BN 128            // output rows per CTA tile
#define PM_BK 32             // K per shared-memory stage
#define PM_LDS (PM_BK + 8)   // padded row stride (bf16): conflict-free 32-bit fragment loads
#define PM_THREADS 256       // 8 warps: 2 (tokens) x 4 (rows), each 32 x 32

#define PM_FMT_BF16 0
#define PM_FMT_NVFP4 1
#define PM_FMT_MXFP8 2

__device__ __forceinline__ void pm_mma_16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 16-byte async global->shared copy; src_bytes = 0 zero-fills the destination.
__device__ __forceinline__ void pm_cp_async16(void* smem, const void* gmem, int src_bytes) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void pm_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void pm_cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// One PM_BK stage. As: [PM_TM][PM_LDS] tokens x K; Bs: [PM_BN][PM_LDS] rows x K.
// Warp (wm, wn) accumulates tokens [wm*32, +32) x rows [wn*32, +32): acc[2 m16][4 n8][4].
__device__ __forceinline__ void pm_mma_stage(
    const uint16_t* __restrict__ As,
    const uint16_t* __restrict__ Bs,
    int wm,
    int wn,
    int lane,
    float acc[2][4][4]
) {
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int ks = 0; ks < PM_BK; ks += 16) {
        uint32_t a[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint16_t* ar0 = As + (wm * 32 + mi * 16 + gid) * PM_LDS + ks + tq * 2;
            const uint16_t* ar1 = ar0 + 8 * PM_LDS;
            a[mi][0] = *reinterpret_cast<const uint32_t*>(ar0);
            a[mi][1] = *reinterpret_cast<const uint32_t*>(ar1);
            a[mi][2] = *reinterpret_cast<const uint32_t*>(ar0 + 8);
            a[mi][3] = *reinterpret_cast<const uint32_t*>(ar1 + 8);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint16_t* br = Bs + (wn * 32 + ni * 8 + gid) * PM_LDS + ks + tq * 2;
            uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(br), *reinterpret_cast<const uint32_t*>(br + 8)};
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) pm_mma_16816(acc[mi][ni], a[mi], b);
        }
    }
}

// Async A tile: PM_TM rows x PM_BK bf16 = 256 chunks of 16 B, one per thread.
// Null rows zero-fill (the source pointer is then only a valid placeholder).
__device__ __forceinline__ void pm_issue_a(uint16_t* As, const uint16_t* const* rows, const uint16_t* dummy, int k0) {
    int r = threadIdx.x >> 2;
    int c = threadIdx.x & 3;
    const uint16_t* src = rows[r];
    pm_cp_async16(As + r * PM_LDS + c * 8, src ? src + k0 + c * 8 : dummy, src ? 16 : 0);
}

// Async dense BF16 B tile: PM_BN rows x PM_BK = 512 chunks, two per thread.
__device__ __forceinline__ void pm_issue_b_bf16(uint16_t* Bs, const uint16_t* const* rows, const uint16_t* dummy, int k0) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = threadIdx.x + it * PM_THREADS;
        int r = idx >> 2;
        int c = idx & 3;
        const uint16_t* src = rows[r];
        pm_cp_async16(Bs + r * PM_LDS + c * 8, src ? src + k0 + c * 8 : dummy, src ? 16 : 0);
    }
}

// Quantized expert B tile, fetched into registers a stage ahead and dequantized into
// shared memory after the current stage's MMAs. Two threads per row, 16 values each.
// Values are exact in BF16 (e2m1 x e4m3, or e4m3 x 2^k); NVFP4's FP32 global scale is
// applied in the epilogue.
struct PmQuantRegs {
    uint4 w;     // NVFP4: .x,.y = 8 packed bytes; MXFP8: 16 fp8 bytes
    float scale;
};

template <int FMT>
__device__ __forceinline__ void pm_fetch_b_quant(
    PmQuantRegs& q, const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scale,
    size_t row_base, int k_dim, int k0
) {
    int r = threadIdx.x >> 1;
    int half = threadIdx.x & 1;
    size_t grow = row_base + r;
    int kk = k0 + half * 16;
    if constexpr (FMT == PM_FMT_NVFP4) {
        uint2 w = __ldg(reinterpret_cast<const uint2*>(weight + grow * (k_dim >> 1) + (kk >> 1)));
        q.w = make_uint4(w.x, w.y, 0, 0);
        q.scale = fp8_e4m3_to_f32(__ldg(scale + grow * (k_dim >> 4) + (kk >> 4)));
    } else {
        q.w = __ldg(reinterpret_cast<const uint4*>(weight + grow * k_dim + kk));
        q.scale = ue8m0_to_f32(__ldg(scale + grow * (k_dim >> 5) + (kk >> 5)));
    }
}

template <int FMT>
__device__ __forceinline__ void pm_store_b_quant(uint16_t* Bs, const PmQuantRegs& q) {
    int r = threadIdx.x >> 1;
    int half = threadIdx.x & 1;
    uint32_t out[8];
    if constexpr (FMT == PM_FMT_NVFP4) {
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&q.w);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = e2m1x2_to_f32x2(wb[j]);
            __nv_bfloat162 p = __floats2bfloat162_rn(f.x * q.scale, f.y * q.scale);
            out[j] = *reinterpret_cast<uint32_t*>(&p);
        }
    } else {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&q.w);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = fp8x2_to_f32x2(wp[j]);
            __nv_bfloat162 p = __floats2bfloat162_rn(f.x * q.scale, f.y * q.scale);
            out[j] = *reinterpret_cast<uint32_t*>(&p);
        }
    }
    uint4* dst = reinterpret_cast<uint4*>(Bs + r * PM_LDS + half * 16);
    dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
}

// Double-buffered main loop over K. B is either dense BF16 (async rows) or a quantized
// expert (register-staged). Accumulates the warp's 32 x 32 tile into acc.
template <int FMT>
__device__ __forceinline__ void pm_gemm_mainloop(
    uint16_t (*As)[PM_TM * PM_LDS],
    uint16_t (*Bs)[PM_BN * PM_LDS],
    const uint16_t* const* arow,
    const uint16_t* const* brow,       // PM_FMT_BF16 only
    const uint16_t* dummy,
    const uint8_t* __restrict__ qweight, // quantized formats only
    const uint8_t* __restrict__ qscale,
    size_t qrow_base,
    int k_dim,
    float acc[2][4][4]
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int nk = k_dim / PM_BK;
    PmQuantRegs q;

    pm_issue_a(As[0], arow, dummy, 0);
    if constexpr (FMT == PM_FMT_BF16) {
        pm_issue_b_bf16(Bs[0], brow, dummy, 0);
    } else {
        pm_fetch_b_quant<FMT>(q, qweight, qscale, qrow_base, k_dim, 0);
        pm_store_b_quant<FMT>(Bs[0], q);
    }
    pm_cp_async_commit();

    for (int kb = 0; kb < nk; ++kb) {
        int cur = kb & 1;
        bool more = kb + 1 < nk;
        if (more) {
            int k1 = (kb + 1) * PM_BK;
            pm_issue_a(As[cur ^ 1], arow, dummy, k1);
            if constexpr (FMT == PM_FMT_BF16) {
                pm_issue_b_bf16(Bs[cur ^ 1], brow, dummy, k1);
            } else {
                pm_fetch_b_quant<FMT>(q, qweight, qscale, qrow_base, k_dim, k1);
            }
        }
        pm_cp_async_commit();
        pm_cp_async_wait<1>();
        __syncthreads();
        pm_mma_stage(As[cur], Bs[cur], wm, wn, lane, acc);
        if constexpr (FMT != PM_FMT_BF16) {
            // Stage cur^1 was last read before the previous iteration's closing barrier.
            if (more) pm_store_b_quant<FMT>(Bs[cur ^ 1], q);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void pm_zero_acc(float acc[2][4][4]) {
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;
}

// =======================================================================================
// Pipelined GEMM building blocks (dense BF16 + NVFP4 / MXFP8 MoE).
//
// - Multi-stage cp.async (global -> shared) pipelines, one barrier per K stage.
// - Activation / weight tiles are XOR-swizzled in 16-byte chunks so ldmatrix and the
//   fragment loads are bank-conflict free without padding.
// - Every output element accumulates its k16 MMA steps in ascending K order into a single
//   FP32 accumulator, exactly like the previous kernels, and quantized weights dequantize
//   through the same exact BF16 math: results are bit-identical to them.
// =======================================================================================

__device__ __forceinline__ uint32_t p2_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void p2_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void p2_cp_async4(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(p2_smem_addr(smem)), "l"(gmem));
}

template <int N>
__device__ __forceinline__ void p2_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// bf16 element offset of 16-byte chunk `c` of row `r` in a swizzled tile whose rows are
// 64 bf16 (128 B, 8 chunks) or 32 bf16 (64 B, 4 chunks).
__device__ __forceinline__ int p2_off64(int r, int c) { return r * 64 + ((c ^ (r & 7)) << 3); }
__device__ __forceinline__ int p2_off32(int r, int c) { return r * 32 + ((c ^ ((r >> 1) & 3)) << 3); }

// One 16x8 tile, four consecutive K=16 instructions.
__device__ __forceinline__ void mma_tile64(float* acc, const uint16_t* tile, int lane) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a[4], b[2];
        p2_ldsm_x4(a, p2_smem_addr(tile + p2_off64(lane & 15, 2 * j + (lane >> 4))));
        uint32_t addr = p2_smem_addr(tile + p2_off64(16 + (lane & 7), 2 * j + ((lane >> 3) & 1)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
        pm_mma_16816(acc, a, b);
    }
}

// DFlash2 convolution and selector, 16 or 15 rows. Give each eight output
// channels a warp, keeping the full prefill MMA's ascending K order. Splitting
// K across warps would round partial sums differently.
extern "C" __global__ void draft_linear(
    const uint16_t* x, const uint16_t* w, int m, int k, int n, uint16_t* out
) {
    constexpr int stages = 4;
    __shared__ __align__(16) uint16_t tiles[stages][24 * 64];
    int lane = threadIdx.x, row = lane >> 3, chunk = lane & 7, col = blockIdx.x * 8;
    auto issue = [&](int t) {
        if (t < k / 64) {
            #pragma unroll
            for (int r = 0; r < 24; r += 4) {
                int i = r + row;
                const uint16_t* src = i < 16 ? x + min(i, m - 1) * k : w + (col + i - 16) * k;
                pm_cp_async16(tiles[t % stages] + p2_off64(i, chunk), src + t * 64 + chunk * 8, 16);
            }
        }
        // Empty groups drain the pipeline at the tail.
        pm_cp_async_commit();
    };
    float acc[4] = {};
    #pragma unroll
    for (int t = 0; t < stages - 1; ++t) issue(t);
    #pragma unroll 4
    for (int t = 0; t < k / 64; ++t) {
        issue(t + stages - 1);
        p2_cp_async_wait<stages - 1>();
        __syncwarp();
        mma_tile64(acc, tiles[t % stages], lane);
        __syncwarp();
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int token = lane / 4 + j * 8;
        if (token < m) {
            auto dst = out + token * n + col + lane % 4 * 2;
            *reinterpret_cast<uint32_t*>(dst) = uint32_t(f32_to_bf16(acc[2 * j])) |
                                                 (uint32_t(f32_to_bf16(acc[2 * j + 1])) << 16);
        }
    }
}

// Eight token rows, 16 output channels per CTA. Split K across the eight
// warps so even a narrow projection has many weight loads in flight. Each
// warp streams 128 contiguous bytes per weight row, double buffered.
extern "C" __global__ void linear_bf16_mma_eight(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    int k, int n, uint16_t* __restrict__ out
) {
    constexpr int warps = 8, tile_k = 64;
    __shared__ union {
        __align__(16) uint16_t tiles[warps][2][24 * tile_k];
        float4 partial[warps][32];
    } scratch;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int channel = blockIdx.x * 16;
    const int row = lane >> 3, chunk = lane & 7;
    auto issue = [&](int stage, int kk) {
        uint16_t* tile = scratch.tiles[warp][stage];
        #pragma unroll
        for (int r = 0; r < 24; r += 4) {
            int i = r + row;
            const uint16_t* src = i < 16 ? w + (size_t)(channel + i) * k : x + (size_t)(i - 16) * k;
            pm_cp_async16(tile + p2_off64(i, chunk), src + kk + chunk * 8, 16);
        }
    };
    float acc[4] = {};
    int stage = 0;
    issue(stage, warp * tile_k);
    pm_cp_async_commit();
    for (int kk = warp * tile_k; kk < k; kk += warps * tile_k) {
        if (kk + warps * tile_k < k) issue(stage ^ 1, kk + warps * tile_k);
        pm_cp_async_commit();
        pm_cp_async_wait<1>();
        __syncwarp();
        mma_tile64(acc, scratch.tiles[warp][stage], lane);
        __syncwarp();
        stage ^= 1;
    }
    __syncthreads();
    scratch.partial[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (warp == 0) {
        float4 sum = scratch.partial[0][lane];
        #pragma unroll
        for (int widx = 1; widx < warps; ++widx) {
            float4 v = scratch.partial[widx][lane];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        int token = 2 * (lane & 3), col = channel + (lane >> 2);
        out[token * n + col] = f32_to_bf16(sum.x);
        out[(token + 1) * n + col] = f32_to_bf16(sum.y);
        out[token * n + col + 8] = f32_to_bf16(sum.z);
        out[(token + 1) * n + col + 8] = f32_to_bf16(sum.w);
    }
}

// e4m3 block scale -> f32, identical to fp8_e4m3_to_f32 (NaN encodings decode to 0).
__device__ __forceinline__ float p2_e4m3_scale(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(h));
}

// ue8m0 scale -> f32, identical to ue8m0_to_f32 (2^(b - 127); 0xFF -> 0).
__device__ __forceinline__ float p2_ue8m0_scale(uint32_t b) {
    if (b == 0xFFu) return 0.0f;
    return b == 0u ? __int_as_float(0x00400000) : __int_as_float((int)(b << 23));
}

// Two e2m1 values (one byte; low nibble = lower K) times a block scale, as a BF16 pair.
__device__ __forceinline__ uint32_t p2_nvfp4_pair(uint32_t byte, float s) {
    float2 f = e2m1x2_to_f32x2((uint8_t)byte);
    __nv_bfloat162 p = __floats2bfloat162_rn(f.x * s, f.y * s);
    return *reinterpret_cast<uint32_t*>(&p);
}

// Two e4m3 values (16 bits; low byte = lower K) times a ue8m0 scale, as a BF16 pair.
__device__ __forceinline__ uint32_t p2_mxfp8_pair(uint32_t pair, float s) {
    float2 f = fp8x2_to_f32x2((uint16_t)pair);
    __nv_bfloat162 p = __floats2bfloat162_rn(f.x * s, f.y * s);
    return *reinterpret_cast<uint32_t*>(&p);
}

// ---------------------------------------------------------------------------------------
// Dense BF16 GEMM: out[t][n] = sum_k x[t][k] * w[n][k]; k % 32 == 0.
// CTA tile 128 tokens x 128 rows, BK 32, LIN_STAGES-deep cp.async pipeline; 8 warps as
// 2 (tokens) x 4 (rows), warp tile 64 x 32, ldmatrix fragments. 1-D grid of
// ceil(m / 128) * ceil(n / 128) CTAs rasterized in groups of LIN_GROUP_M token tiles so
// the CTAs in flight share both activation and weight tiles through L2.
// ---------------------------------------------------------------------------------------
#define LIN_BM 128
#define LIN_BN 128
#define LIN_BK 32
#define LIN_STAGES 4
#define LIN_THREADS 256
#define LIN_GROUP_M 8
#define LIN_STAGE_ELEMS ((LIN_BM + LIN_BN) * LIN_BK)
#define LIN_SMEM_BYTES (LIN_STAGES * LIN_STAGE_ELEMS * 2)

template <bool OUT_F32, typename OutT>
__device__ __forceinline__ void linear_bf16_mma_prefill_impl(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    OutT* __restrict__ out
) {
    extern __shared__ __align__(128) uint8_t lin_smem[];
    uint16_t* smem = reinterpret_cast<uint16_t*>(lin_smem);

    // Grouped rasterization: LIN_GROUP_M token tiles x all row tiles per group.
    int num_m = (m_tokens + LIN_BM - 1) / LIN_BM;
    int num_n = (n + LIN_BN - 1) / LIN_BN;
    int pid = blockIdx.x;
    int per_group = LIN_GROUP_M * num_n;
    int first_m = (pid / per_group) * LIN_GROUP_M;
    int gsz = min(num_m - first_m, LIN_GROUP_M);
    int in_group = pid % per_group;
    int t0 = (first_m + in_group % gsz) * LIN_BM;
    int n0 = (in_group / gsz) * LIN_BN;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp & 1;
    int wn = warp >> 1;

    // Each thread copies 2 A chunks and 2 B chunks (16 B) per stage; rows past the end
    // are zero-filled (their outputs are never stored).
    const uint16_t* asrc[2];
    const uint16_t* bsrc[2];
    int asz[2], bsz[2], aoff[2], boff[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * LIN_THREADS;
        int r = idx >> 2;
        int c = idx & 3;
        bool av = t0 + r < m_tokens;
        bool bv = n0 + r < n;
        asrc[i] = av ? x + (size_t)(t0 + r) * k + c * 8 : x;
        bsrc[i] = bv ? w + (size_t)(n0 + r) * k + c * 8 : w;
        asz[i] = av ? 16 : 0;
        bsz[i] = bv ? 16 : 0;
        aoff[i] = p2_off32(r, c);
        boff[i] = LIN_BM * LIN_BK + p2_off32(r, c);
    }
    auto issue = [&](int stage, int kb) {
        uint16_t* st = smem + stage * LIN_STAGE_ELEMS;
        int k0 = kb * LIN_BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            pm_cp_async16(st + aoff[i], asrc[i] + (asz[i] ? k0 : 0), asz[i]);
            pm_cp_async16(st + boff[i], bsrc[i] + (bsz[i] ? k0 : 0), bsz[i]);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    int nk = k / LIN_BK;
    #pragma unroll
    for (int s = 0; s < LIN_STAGES - 1; ++s) {
        if (s < nk) issue(s, s);
        pm_cp_async_commit();
    }

    // ldmatrix lane roles: A rows (lane & 15), chunk (lane >> 4); B rows
    // ((lane >> 4) << 3) + (lane & 7), chunk (lane >> 3) & 1.
    int a_row = wm * 64 + (lane & 15);
    int a_chk = lane >> 4;
    int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
    int b_chk = (lane >> 3) & 1;

    for (int kb = 0; kb < nk; ++kb) {
        p2_cp_async_wait<LIN_STAGES - 2>();
        __syncthreads();
        int nb = kb + LIN_STAGES - 1;
        if (nb < nk) issue(nb % LIN_STAGES, nb);
        pm_cp_async_commit();

        const uint16_t* st = smem + (kb % LIN_STAGES) * LIN_STAGE_ELEMS;
        uint32_t a_base = p2_smem_addr(st);
        uint32_t b_base = p2_smem_addr(st + LIN_BM * LIN_BK);
        #pragma unroll
        for (int j = 0; j < LIN_BK / 16; ++j) {
            uint32_t bf[4][2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t r[4];
                p2_ldsm_x4(r, b_base + 2 * p2_off32(b_row + p * 16, 2 * j + b_chk));
                bf[2 * p][0] = r[0];
                bf[2 * p][1] = r[1];
                bf[2 * p + 1][0] = r[2];
                bf[2 * p + 1][1] = r[3];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t af[4];
                p2_ldsm_x4(af, a_base + 2 * p2_off32(a_row + mi * 16, 2 * j + a_chk));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) pm_mma_16816(acc[mi][ni], af, bf[ni]);
            }
        }
    }
    p2_cp_async_wait<0>();

    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn * 32 + ni * 8 + tq * 2;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int t = t0 + wm * 64 + mi * 16 + gid + hh * 8;
                if (t >= m_tokens) continue;
                float v0 = acc[mi][ni][2 * hh];
                float v1 = acc[mi][ni][2 * hh + 1];
                size_t o = (size_t)t * n + col;
                if constexpr (OUT_F32) {
                    if (col + 1 < n && (n & 1) == 0) {
                        *reinterpret_cast<float2*>(out + o) = make_float2(v0, v1);
                    } else {
                        if (col < n) out[o] = v0;
                        if (col + 1 < n) out[o + 1] = v1;
                    }
                } else {
                    if (col + 1 < n && (n & 1) == 0) {
                        *reinterpret_cast<uint32_t*>(out + o) = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
                    } else {
                        if (col < n) out[o] = f32_to_bf16(v0);
                        if (col + 1 < n) out[o + 1] = f32_to_bf16(v1);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(LIN_THREADS) linear_bf16_mma_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    linear_bf16_mma_prefill_impl<false>(x, w, m_tokens, k, n, out);
}

extern "C" __global__ void __launch_bounds__(LIN_THREADS) linear_bf16_mma_prefill_f32(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    linear_bf16_mma_prefill_impl<true>(x, w, m_tokens, k, n, out);
}

// ---------------------------------------------------------------------------------------
// MoE grouping for the MMA kernels: slots sorted expert-major and split into work items of
// <= MOE_BM slots: work[i] = (expert, start, count, 0). Slot order inside an expert does
// not affect results (each slot is one independent GEMM row). One block of 1024 threads
// (n_experts <= 256).
// ---------------------------------------------------------------------------------------
#ifndef MOE_BM
#define MOE_BM 64            // slots per MoE work item (= CTA token tile)
#endif
#ifndef MOE_NVFP4_STAGES
#define MOE_NVFP4_STAGES 3
#endif
#ifndef MOE_MIN_BLOCKS
#define MOE_MIN_BLOCKS 2     // NVFP4 CTAs per SM (registers / shared memory sized for it)
#endif
#ifndef MOE_PF_LINES
#define MOE_PF_LINES 1       // L2 prefetch distance for weight rows, in 128 B lines
#endif
#define MOE_BN 128           // weight rows per CTA: 8 warps x 16
#define MOE_BK 64
#define MOE_THREADS 256

template <int BM>
__device__ __forceinline__ void moe_group_experts_impl(
    const int* __restrict__ topk_ids,
    int m_tokens,
    int n_experts,
    int* __restrict__ sorted_slots,
    int4* __restrict__ work,
    int* __restrict__ num_work
) {
    __shared__ int cnt[256];
    __shared__ int off[256];
    __shared__ int fill[256];
    int tid = threadIdx.x;
    int total = m_tokens * 8;
    for (int e = tid; e < 256; e += blockDim.x) {
        cnt[e] = 0;
        fill[e] = 0;
    }
    __syncthreads();
    for (int flat = tid; flat < total; flat += blockDim.x) {
        int e = topk_ids[flat];
        if ((unsigned)e < (unsigned)n_experts) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid < 32) {
        // Warp-parallel exclusive scan over experts, then work items.
        int o = 0;
        int wn = 0;
        for (int base = 0; base < n_experts; base += 32) {
            int e = base + tid;
            int c = e < n_experts ? cnt[e] : 0;
            int items = (c + BM - 1) / BM;
            int cs = c, is = items;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int a = __shfl_up_sync(0xFFFFFFFFu, cs, d);
                int b = __shfl_up_sync(0xFFFFFFFFu, is, d);
                if (tid >= d) {
                    cs += a;
                    is += b;
                }
            }
            int c_ex = o + cs - c;
            int i_ex = wn + is - items;
            if (e < n_experts) {
                off[e] = c_ex;
                for (int s = 0; s < items; ++s) {
                    work[i_ex + s] = make_int4(e, c_ex + s * BM, min(BM, c - s * BM), 0);
                }
            }
            o += __shfl_sync(0xFFFFFFFFu, cs, 31);
            wn += __shfl_sync(0xFFFFFFFFu, is, 31);
        }
        if (tid == 0) *num_work = wn;
    }
    __syncthreads();
    for (int flat = tid; flat < total; flat += blockDim.x) {
        int e = topk_ids[flat];
        if ((unsigned)e < (unsigned)n_experts) sorted_slots[off[e] + atomicAdd(&fill[e], 1)] = flat;
    }
}

extern "C" __global__ void __launch_bounds__(1024) moe_group_experts_mma(
    const int* __restrict__ topk_ids, int m_tokens, int n_experts,
    int* __restrict__ sorted_slots, int4* __restrict__ work, int* __restrict__ num_work
) {
    moe_group_experts_impl<MOE_BM>(topk_ids, m_tokens, n_experts, sorted_slots, work, num_work);
}

// ---------------------------------------------------------------------------------------
// Quantized-expert GEMM for one work item (<= 128 slots of one expert) x 128 weight rows.
// 8 warps, each owning 16 weight rows for all slots (warp tile up to 128 x 16), so every
// weight element is dequantized exactly once, straight from the raw bytes in shared
// memory into MMA B fragments (no BF16 weight tile). Activation rows past the item's
// count are neither loaded nor multiplied (whole 16-row blocks skipped).
// Raw weights, NVFP4 block scales and activations stream through a MOE_STAGES-deep
// cp.async pipeline; MXFP8 block scales for the CTA's rows are loaded once up front.
// ---------------------------------------------------------------------------------------
template <int FMT> struct MoeCfg;
template <> struct MoeCfg<PM_FMT_NVFP4> {
    static constexpr int STAGES = MOE_NVFP4_STAGES;
    static constexpr int B_ROW = MOE_BK / 2;                 // 32 bytes of e2m1 per row
    static constexpr int S_STAGE = MOE_BN * 4;               // 4 e4m3 scales per row
};
template <> struct MoeCfg<PM_FMT_MXFP8> {
    static constexpr int STAGES = 3;
    static constexpr int B_ROW = MOE_BK;                     // 64 bytes of e4m3 per row
    static constexpr int S_STAGE = 0;                        // scales preloaded
};
#define MOE_A_STAGE (MOE_BM * MOE_BK * 2)

// Dynamic shared memory for a quantized MoE GEMM with reduction length k (must match
// InklingKernels::moe_mma_smem).
template <int FMT>
__host__ __device__ constexpr int moe_mma_smem_bytes(int k) {
    return MoeCfg<FMT>::STAGES * (MOE_A_STAGE + MOE_BN * MoeCfg<FMT>::B_ROW + MoeCfg<FMT>::S_STAGE)
        + (FMT == PM_FMT_MXFP8 ? MOE_BN * (k / 32) : 0);
}

struct MoeArgs {
    const uint16_t* src;          // W13: x [m][hidden]; W2: act [slot][inter]
    const uint8_t* wq;
    const uint8_t* ws;
    const float* amax;
    const float* outer_denom;
    const int* sorted_slots;
    const int4* work;
    const int* num_work;
    const float* topk_weights;
    int hidden;
    int inter;
    float gate_cap;
    float up_cap;
    uint16_t* act_out;
    float* part_f32;
};

// B fragments (2 registers) of k16 step j for one n8 tile row `r` of the current stage.
template <int FMT>
__device__ __forceinline__ void moe_dequant_b(
    uint32_t (&out)[2], const uint32_t (&wv)[8], uint32_t sc, int j, int tq
) {
    if constexpr (FMT == PM_FMT_NVFP4) {
        // wv: the row's 32 raw bytes; byte tq of words 2j / 2j+1 = K pairs (16j + 2tq) / (+8).
        float s = p2_e4m3_scale((sc >> (8 * j)) & 0xFFu);
        uint32_t sel = 0x4440u | (uint32_t)tq;
        out[0] = p2_nvfp4_pair(__byte_perm(wv[2 * j], 0u, sel), s);
        out[1] = p2_nvfp4_pair(__byte_perm(wv[2 * j + 1], 0u, sel), s);
    } else {
        // wv[2j], wv[2j+1]: the words holding K pairs (16j + 2tq) / (+8); sc: 2 ue8m0 scales.
        float s = p2_ue8m0_scale((sc >> (8 * (j >> 1))) & 0xFFu);
        int hsh = (tq & 1) * 16;
        out[0] = p2_mxfp8_pair((wv[2 * j] >> hsh) & 0xFFFFu, s);
        out[1] = p2_mxfp8_pair((wv[2 * j + 1] >> hsh) & 0xFFFFu, s);
    }
}

// Pipeline + epilogue for a work item with exactly NMI active 16-slot blocks.
template <int FMT, bool W13, int NMI>
__device__ __forceinline__ void moe_mma_body(
    const MoeArgs& g, uint8_t* moe_smem, const int* s_slot, const uint16_t* const* arow,
    int e, int cnt, int r0, size_t grow0
) {
    using Cfg = MoeCfg<FMT>;
    constexpr int STAGES = Cfg::STAGES;
    constexpr int B_STAGE = MOE_BN * Cfg::B_ROW;
    uint16_t* As = reinterpret_cast<uint16_t*>(moe_smem);
    uint8_t* Bs = moe_smem + STAGES * MOE_A_STAGE;
    uint8_t* Ss = Bs + STAGES * B_STAGE;
    const int k_dim = W13 ? g.hidden : g.inter;
    int tid = threadIdx.x;

    auto issue = [&](int stage, int kb) {
        int k0 = kb * MOE_BK;
        uint16_t* a = As + stage * (MOE_BM * MOE_BK);
        for (int idx = tid; idx < cnt * 8; idx += MOE_THREADS) {
            int r = idx >> 3;
            int c = idx & 7;
            pm_cp_async16(a + p2_off64(r, c), arow[r] + k0 + c * 8, 16);
        }
        uint8_t* b = Bs + stage * B_STAGE;
        {
            // Weight rows are read 32 / 64 B per stage at a 1-2 KB stride; prefetching each
            // row's 128 B line MOE_PF_LINES lines ahead into L2 (a rotating share of rows per
            // stage) turns that into full-line DRAM reads and keeps them in flight.
            constexpr int SPL = (FMT == PM_FMT_NVFP4) ? 4 : 2;       // stages per 128 B line
            constexpr int RPS = MOE_BN / SPL;
            int line = kb / SPL + MOE_PF_LINES;
            size_t row_bytes = (FMT == PM_FMT_NVFP4) ? (size_t)(k_dim >> 1) : (size_t)k_dim;
            if (tid < RPS && (size_t)line * 128 < row_bytes) {
                int r = (kb % SPL) * RPS + tid;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(g.wq + (grow0 + r) * row_bytes + (size_t)line * 128));
            }
        }
        if constexpr (FMT == PM_FMT_NVFP4) {
            int r = tid >> 1;
            int c = tid & 1;
            pm_cp_async16(b + r * 32 + ((c ^ ((r >> 2) & 1)) << 4),
                          g.wq + (grow0 + r) * (k_dim >> 1) + (k0 >> 1) + c * 16, 16);
            if (tid < MOE_BN) {
                p2_cp_async4(Ss + stage * Cfg::S_STAGE + tid * 4, g.ws + (grow0 + tid) * (k_dim >> 4) + (k0 >> 4));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * MOE_THREADS;
                int r = idx >> 2;
                int c = idx & 3;
                pm_cp_async16(b + r * 64 + ((c ^ ((r >> 1) & 3)) << 4),
                              g.wq + (grow0 + r) * k_dim + k0 + c * 16, 16);
            }
        }
    };

    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tq = lane & 3;

    float acc[NMI][2][4];
    #pragma unroll
    for (int mi = 0; mi < NMI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    int nk = k_dim / MOE_BK;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) issue(s, s);
        pm_cp_async_commit();
    }

    int a_row = lane & 15;
    int a_chk = lane >> 4;
    for (int kb = 0; kb < nk; ++kb) {
        p2_cp_async_wait<STAGES - 2>();
        __syncthreads();
        int nb = kb + STAGES - 1;
        if (nb < nk) issue(nb % STAGES, nb);
        pm_cp_async_commit();

        int st = kb % STAGES;
        // Raw weight words + scales for this warp's two n8 rows.
        uint32_t wv[2][8];
        uint32_t sc[2];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int r = warp * 16 + ni * 8 + gid;
            const uint8_t* brow = Bs + st * B_STAGE + r * Cfg::B_ROW;
            if constexpr (FMT == PM_FMT_NVFP4) {
                int sw = (r >> 2) & 1;
                uint4 lo = *reinterpret_cast<const uint4*>(brow + (sw << 4));
                uint4 hi = *reinterpret_cast<const uint4*>(brow + ((sw ^ 1) << 4));
                wv[ni][0] = lo.x; wv[ni][1] = lo.y; wv[ni][2] = lo.z; wv[ni][3] = lo.w;
                wv[ni][4] = hi.x; wv[ni][5] = hi.y; wv[ni][6] = hi.z; wv[ni][7] = hi.w;
                sc[ni] = *reinterpret_cast<const uint32_t*>(Ss + st * Cfg::S_STAGE + r * 4);
            } else {
                int sw = (r >> 1) & 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* chunk = reinterpret_cast<const uint32_t*>(brow + ((j ^ sw) << 4));
                    wv[ni][2 * j] = chunk[tq >> 1];
                    wv[ni][2 * j + 1] = chunk[2 + (tq >> 1)];
                }
                const uint8_t* srow = Ss + r * (k_dim / 32) + kb * 2;
                sc[ni] = (uint32_t)srow[0] | ((uint32_t)srow[1] << 8);
            }
        }
        uint32_t a_base = p2_smem_addr(As + st * (MOE_BM * MOE_BK));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t bf[2][2];
            moe_dequant_b<FMT>(bf[0], wv[0], sc[0], j, tq);
            moe_dequant_b<FMT>(bf[1], wv[1], sc[1], j, tq);
            #pragma unroll
            for (int mi = 0; mi < NMI; ++mi) {
                uint32_t af[4];
                p2_ldsm_x4(af, a_base + 2 * p2_off64(mi * 16 + a_row, 2 * j + a_chk));
                pm_mma_16816(acc[mi][0], af, bf[0]);
                pm_mma_16816(acc[mi][1], af, bf[1]);
            }
        }
    }
    p2_cp_async_wait<0>();

    float gs = 1.0f;
    if constexpr (FMT == PM_FMT_NVFP4) gs = g.amax[e] / g.outer_denom[0];
    #pragma unroll
    for (int mi = 0; mi < NMI; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = r0 + warp * 16 + ni * 8 + tq * 2;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int sl = s_slot[mi * 16 + gid + hh * 8];
                if (sl < 0) continue;
                if constexpr (W13) {
                    int j = col >> 1;
                    float gv = acc[mi][ni][2 * hh] * gs;
                    float u = acc[mi][ni][2 * hh + 1] * gs;
                    float sig = sigmoidf(gv);
                    float g_cap = (g.gate_cap > 0.0f) ? (g.gate_cap * tanhf(gv / g.gate_cap)) : gv;
                    float u_cap = (g.up_cap > 0.0f) ? (g.up_cap * tanhf(u / g.up_cap)) : u;
                    g.act_out[(size_t)sl * g.inter + j] = f32_to_bf16(g_cap * sig * u_cap * g.topk_weights[sl]);
                } else {
                    float2 v = make_float2(acc[mi][ni][2 * hh] * gs, acc[mi][ni][2 * hh + 1] * gs);
                    *reinterpret_cast<float2*>(g.part_f32 + (size_t)sl * g.hidden + col) = v;
                }
            }
        }
    }
}

template <int FMT, bool W13>
__device__ __forceinline__ void moe_mma_impl(const MoeArgs& g) {
    if ((int)blockIdx.y >= *g.num_work) return;
    extern __shared__ __align__(128) uint8_t moe_smem[];
    __shared__ int s_slot[MOE_BM];
    __shared__ const uint16_t* arow[MOE_BM];

    const int k_dim = W13 ? g.hidden : g.inter;
    const int rows_per_expert = W13 ? 2 * g.inter : g.hidden;
    int4 wi = g.work[blockIdx.y];
    int e = wi.x;
    int cnt = wi.z;
    int tid = threadIdx.x;
    for (int i = tid; i < MOE_BM; i += MOE_THREADS) {
        int sl = (i < cnt) ? g.sorted_slots[wi.y + i] : -1;
        s_slot[i] = sl;
        arow[i] = (sl >= 0) ? g.src + (W13 ? (size_t)(sl >> 3) * g.hidden : (size_t)sl * g.inter) : nullptr;
    }
    int r0 = blockIdx.x * MOE_BN;
    size_t grow0 = (size_t)e * rows_per_expert + r0;
    __syncthreads();

    if constexpr (FMT == PM_FMT_MXFP8) {
        // All K / 32 ue8m0 scales of the CTA's 128 rows (k % 128 == 0: whole words); they
        // complete with the first pipeline stage's cp.async group.
        uint8_t* Ss = moe_smem + MoeCfg<FMT>::STAGES * (MOE_A_STAGE + MOE_BN * MoeCfg<FMT>::B_ROW);
        int words = k_dim / 128;
        for (int i = tid; i < MOE_BN * words; i += MOE_THREADS) {
            int r = i / words;
            int c = i - r * words;
            p2_cp_async4(Ss + r * (k_dim / 32) + c * 4, g.ws + (grow0 + r) * (k_dim / 32) + c * 4);
        }
    }

    // Specialize the pipeline on the number of active 16-slot blocks (branch-free MMA loop).
    int nmi = (cnt + 15) >> 4;
    if (nmi <= 1) moe_mma_body<FMT, W13, 1>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if (nmi == 2) moe_mma_body<FMT, W13, 2>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if (nmi == 3) moe_mma_body<FMT, W13, 3>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if constexpr (MOE_BM == 64) moe_mma_body<FMT, W13, 4>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if (nmi == 4) moe_mma_body<FMT, W13, 4>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if (nmi == 5) moe_mma_body<FMT, W13, 5>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if (nmi == 6) moe_mma_body<FMT, W13, 6>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else if (nmi == 7) moe_mma_body<FMT, W13, 7>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
    else moe_mma_body<FMT, W13, 8>(g, moe_smem, s_slot, arow, e, cnt, r0, grow0);
}

// Expert W13 + gated activation. Gate/up rows are interleaved (row 2j = gate j, 2j+1 = up j),
// so each thread's C-fragment column pair (2q, 2q+1) is one (gate, up) pair.
// Grid: ((2 * inter) / 128, max_work), block 256, dynamic smem moe_mma_smem_bytes(hidden).
#define PM_W13_PARAMS \
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w13_weight, \
    const uint8_t* __restrict__ w13_scale, const float* __restrict__ w13_amax, \
    const float* __restrict__ w13_outer_denom, const int* __restrict__ sorted_slots, \
    const int4* __restrict__ work, const int* __restrict__ num_work, \
    const float* __restrict__ topk_weights, int hidden, int inter, float gate_cap, \
    float up_cap, uint16_t* __restrict__ act_out
#define PM_W13_ARGS {x, w13_weight, w13_scale, w13_amax, w13_outer_denom, sorted_slots, work, \
    num_work, topk_weights, hidden, inter, gate_cap, up_cap, act_out, nullptr}

extern "C" __global__ void __launch_bounds__(MOE_THREADS, MOE_MIN_BLOCKS) moe_nvfp4_w13_mma(PM_W13_PARAMS) {
    moe_mma_impl<PM_FMT_NVFP4, true>(MoeArgs PM_W13_ARGS);
}

// MXFP8 experts: w13_amax / w13_outer_denom unused (pass null).
extern "C" __global__ void __launch_bounds__(MOE_THREADS, 1) moe_mxfp8_w13_mma(PM_W13_PARAMS) {
    moe_mma_impl<PM_FMT_MXFP8, true>(MoeArgs PM_W13_ARGS);
}

// Expert W2: part[slot][row] = sum_k act[slot][k] * W2_e[row][k] (summed per token later in
// top-k order by moe_w2_reduce_*). Grid: (hidden / 128, max_work), block 256, dynamic smem
// moe_mma_smem_bytes(inter).
#define PM_W2_PARAMS \
    const uint16_t* __restrict__ act, const uint8_t* __restrict__ w2_weight, \
    const uint8_t* __restrict__ w2_scale, const float* __restrict__ w2_amax, \
    const float* __restrict__ w2_outer_denom, const int* __restrict__ sorted_slots, \
    const int4* __restrict__ work, const int* __restrict__ num_work, int hidden, int inter, \
    float* __restrict__ part_f32
#define PM_W2_ARGS {act, w2_weight, w2_scale, w2_amax, w2_outer_denom, sorted_slots, work, \
    num_work, nullptr, hidden, inter, 0.0f, 0.0f, nullptr, part_f32}

extern "C" __global__ void __launch_bounds__(MOE_THREADS, MOE_MIN_BLOCKS) moe_nvfp4_w2_mma(PM_W2_PARAMS) {
    moe_mma_impl<PM_FMT_NVFP4, false>(MoeArgs PM_W2_ARGS);
}

// MXFP8 experts: w2_amax / w2_outer_denom unused (pass null).
extern "C" __global__ void __launch_bounds__(MOE_THREADS, 1) moe_mxfp8_w2_mma(PM_W2_PARAMS) {
    moe_mma_impl<PM_FMT_MXFP8, false>(MoeArgs PM_W2_ARGS);
}

// Launch configuration exported for out-of-tree benchmark harnesses:
// {moe slots/item, moe rows/CTA, moe threads, nvfp4 smem(k=0), dense BM, dense BN, dense threads, dense smem}.
__constant__ int pm_launch_cfg[8] = {MOE_BM, MOE_BN, MOE_THREADS, moe_mma_smem_bytes<PM_FMT_NVFP4>(0),
                                     LIN_BM, LIN_BN, LIN_THREADS, LIN_SMEM_BYTES};

// ---------------------------------------------------------------------------------------
// FlashAttention-2-style batched-prefill attention on tensor cores (head_dim 128).
// One CTA per (query head, 64-token tile); 4 warps x 16 query rows. Per 64-key tile:
// S = Q K^T (BF16 MMA, FP32 accumulate), scale + relative-position bias, online softmax,
// O += P V. Each row attends to [kv_start(p), p] with p its absolute position, honoring the
// sliding window; keys live in a ring of kv_cap slots. Writes O / l (FP32) and
// lse = m + ln(l) for the gate/sink step, matching attention_gqa_flash_splitk + reduce.
//
// K and V tiles stream through cp.async into XOR-swizzled shared memory: the next K tile
// loads during the softmax and P V of the current one, the next V tile during its Q K^T.
// K fragments come from ldmatrix, V fragments from ldmatrix.trans (no transposing stores).
//
// Relative-position bias, two variants:
// - attention_prefill_mma_f32: precomputed rel_bias [m][heads][rel_extent] (bf16).
// - attention_prefill_mma_relproj_f32: computes it in-kernel from r [m][heads][16] and the
//   layer's proj [16][rel_extent] (bf16), bias(t, d) = bf16(sum_j r[t][j] * proj[j][d]).
//   Per key tile each warp evaluates the 16 x 88 window of distances its scores touch as
//   one small MMA (r rows x a staged proj slice) and gathers from it through shared
//   memory, so the [m][heads][1024] bias tensor is never written or read.
// Grid: (ceil(m / 64), num_q_heads), block 128, dynamic smem PA_SMEM_BYTES.
// ---------------------------------------------------------------------------------------
#define PA_KT 64                 // keys per tile
#define PA_PSW 152               // proj-slice row stride (bf16): 136 used, conflict-free ldmatrix
#define PA_GW 88                 // bias-window columns per warp (11 n8 tiles)
#define PA_K_ELEMS (PA_KT * 128)
#define PA_SMEM_BYTES ((2 * PA_K_ELEMS + 16 * PA_PSW + 4 * 16 * PA_GW) * 2)

// bf16 offset of 16-byte chunk c (0..15) of row r in a [rows][128] swizzled tile.
__device__ __forceinline__ int pa_off(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 3); }

__device__ __forceinline__ void p2_ldsm_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

template <bool RELPROJ, bool OUT_BF16 = false, bool GATED = false>
__device__ __forceinline__ void attention_prefill_mma_impl(
    const uint16_t* __restrict__ q,         // [m][num_q_heads][128]
    const uint16_t* __restrict__ k_cache,   // [kv_cap][num_kv_heads * 128]
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,  // !RELPROJ: [m][num_q_heads][rel_extent]
    const uint16_t* __restrict__ rel_r,     // RELPROJ: [m][num_q_heads][16]
    const uint16_t* __restrict__ rel_proj,  // RELPROJ: [16][rel_extent]
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    float* __restrict__ out_f32,            // [m][num_q_heads][128]
    float* __restrict__ lse_f32,            // [m][num_q_heads], unused for GATED
    const uint16_t* __restrict__ gate = nullptr,
    const uint16_t* __restrict__ sinks = nullptr
) {
    extern __shared__ __align__(128) uint8_t pa_smem[];
    uint16_t* Ks = reinterpret_cast<uint16_t*>(pa_smem);
    uint16_t* Vs = Ks + PA_K_ELEMS;
    uint16_t* Ps = Vs + PA_K_ELEMS;          // [16][PA_PSW] proj slice (RELPROJ)
    uint16_t* Gs = Ps + 16 * PA_PSW;         // [4 warps][16][PA_GW] bias window (RELPROJ)

    int h = blockIdx.y;
    int kv_h = h / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * 128;
    int t0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tq = lane & 3;
    int base_pos = *base_pos_ptr;

    // This thread's two query rows (gid, gid + 8 within the warp's 16).
    int tr[2] = {t0 + warp * 16 + gid, t0 + warp * 16 + gid + 8};
    int pos[2], lo[2];
    bool live[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        live[i] = tr[i] < m_tokens;
        pos[i] = base_pos + tr[i];
        lo[i] = (window_size > 0 && pos[i] >= window_size) ? pos[i] - window_size + 1 : 0;
    }

    // Q fragments for 8 k-steps of 16 over head_dim 128.
    uint32_t qa[8][4];
    {
        const uint16_t* q0 = live[0] ? q + ((size_t)tr[0] * num_q_heads + h) * 128 : nullptr;
        const uint16_t* q1 = live[1] ? q + ((size_t)tr[1] * num_q_heads + h) * 128 : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c = ks * 16 + tq * 2;
            qa[ks][0] = q0 ? *reinterpret_cast<const uint32_t*>(q0 + c) : 0u;
            qa[ks][1] = q1 ? *reinterpret_cast<const uint32_t*>(q1 + c) : 0u;
            qa[ks][2] = q0 ? *reinterpret_cast<const uint32_t*>(q0 + c + 8) : 0u;
            qa[ks][3] = q1 ? *reinterpret_cast<const uint32_t*>(q1 + c + 8) : 0u;
        }
    }
    // RELPROJ: r rows of this warp as an m16 x k16 A fragment.
    uint32_t ra[4] = {0u, 0u, 0u, 0u};
    if constexpr (RELPROJ) {
        if (rel_extent > 0) {
            const uint16_t* r0p = live[0] ? rel_r + ((size_t)tr[0] * num_q_heads + h) * 16 : nullptr;
            const uint16_t* r1p = live[1] ? rel_r + ((size_t)tr[1] * num_q_heads + h) * 16 : nullptr;
            ra[0] = r0p ? *reinterpret_cast<const uint32_t*>(r0p + tq * 2) : 0u;
            ra[1] = r1p ? *reinterpret_cast<const uint32_t*>(r1p + tq * 2) : 0u;
            ra[2] = r0p ? *reinterpret_cast<const uint32_t*>(r0p + tq * 2 + 8) : 0u;
            ra[3] = r1p ? *reinterpret_cast<const uint32_t*>(r1p + tq * 2 + 8) : 0u;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[dn][i] = 0.0f;
    float mrow[2] = {-1e30f, -1e30f};
    float lrow[2] = {0.0f, 0.0f};

    int tile_last = min(t0 + 63, m_tokens - 1);
    int first_pos = base_pos + t0;
    int kv_lo = (window_size > 0 && first_pos >= window_size) ? first_pos - window_size + 1 : 0;
    int kv_hi = base_pos + tile_last;
    const uint16_t* rb[2] = {nullptr, nullptr};
    if constexpr (!RELPROJ) {
        rb[0] = live[0] ? rel_bias + ((size_t)tr[0] * num_q_heads + h) * rel_extent : nullptr;
        rb[1] = live[1] ? rel_bias + ((size_t)tr[1] * num_q_heads + h) * rel_extent : nullptr;
    }

    // Async tile loads: 64 keys x 16 chunks each for K / V (8 per thread); keys past kv_hi
    // zero-fill. RELPROJ also stages proj columns [s0, s0 + 136) (zero outside the table).
    auto issue_kv = [&](uint16_t* dst, const uint16_t* cache, int kt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 4;
            int c = idx & 15;
            int key = kt + r;
            bool ok = key <= kv_hi;
            const uint16_t* src = ok ? cache + (size_t)(key % kv_cap) * kv_dim + kv_h * 128 + c * 8 : cache;
            pm_cp_async16(dst + pa_off(r, c), src, ok ? 16 : 0);
        }
    };
    auto slice_start = [&](int kt) { return ((first_pos - kt - 63) >> 3) << 3; };  // floor to 8
    auto issue_proj = [&](int kt) {
        int s0 = slice_start(kt);
        for (int idx = tid; idx < 16 * 17; idx += 128) {
            int d = idx / 17;
            int c = idx - d * 17;
            int col = s0 + c * 8;
            bool ok = col >= 0 && col + 8 <= rel_extent;
            const uint16_t* src = ok ? rel_proj + (size_t)d * rel_extent + col : rel_proj;
            pm_cp_async16(Ps + d * PA_PSW + c * 8, src, ok ? 16 : 0);
        }
    };
    // Whether any score of the tile at kt carries a bias (some distance < rel_extent).
    auto tile_biased = [&](int kt) { return rel_extent > 0 && first_pos - kt - 63 < rel_extent; };

    if (kv_lo <= kv_hi) {
        issue_kv(Ks, k_cache, kv_lo);
        if constexpr (RELPROJ) {
            if (tile_biased(kv_lo)) issue_proj(kv_lo);
        }
        pm_cp_async_commit();
        issue_kv(Vs, v_cache, kv_lo);
        pm_cp_async_commit();
    }

    uint32_t ks_base = p2_smem_addr(Ks);
    uint32_t vs_base = p2_smem_addr(Vs);
    for (int kt = kv_lo; kt <= kv_hi; kt += PA_KT) {
        bool more = kt + PA_KT <= kv_hi;
        p2_cp_async_wait<1>();   // K (+ proj) of this tile landed; V may still be in flight
        __syncthreads();

        // S = Q K^T for this warp's 16 rows x 64 keys (k16 steps in ascending order).
        float sacc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sacc[nt][i] = 0.0f;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                uint32_t b[4];
                p2_ldsm_x4(b, ks_base + 2 * pa_off(nt * 8 + (lane & 7), 4 * kp + (lane >> 3)));
                uint32_t b0[2] = {b[0], b[1]};
                uint32_t b1[2] = {b[2], b[3]};
                pm_mma_16816(sacc[nt], qa[2 * kp], b0);
                pm_mma_16816(sacc[nt], qa[2 * kp + 1], b1);
            }
        }

        // RELPROJ: this warp's bias window G[rr][j] = bias(row rr, distance sw + j).
        bool biased = false;
        int sw = 0;
        if constexpr (RELPROJ) {
            biased = tile_biased(kt);
            if (biased) {
                int s0 = slice_start(kt);
                sw = s0 + warp * 16;
                uint16_t* gw = Gs + warp * 16 * PA_GW;
                uint32_t ps_base = p2_smem_addr(Ps);
                #pragma unroll
                for (int jj = 0; jj < PA_GW / 8; ++jj) {
                    // B = proj slice (k = d 16, n = 8 distances): ldmatrix.trans of [d][col].
                    uint32_t b[4];
                    int col = warp * 16 + jj * 8;
                    p2_ldsm_x4_trans(b, ps_base + 2 * ((lane & 15) * PA_PSW + col));
                    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t bb[2] = {b[0], b[1]};
                    pm_mma_16816(g, ra, bb);
                    __nv_bfloat162 p01 = __floats2bfloat162_rn(g[0], g[1]);
                    __nv_bfloat162 p23 = __floats2bfloat162_rn(g[2], g[3]);
                    *reinterpret_cast<__nv_bfloat162*>(gw + gid * PA_GW + jj * 8 + tq * 2) = p01;
                    *reinterpret_cast<__nv_bfloat162*>(gw + (gid + 8) * PA_GW + jj * 8 + tq * 2) = p23;
                }
                __syncwarp();
            }
        }
        __syncthreads();   // every warp is done with Ks / Ps
        if (more) {
            issue_kv(Ks, k_cache, kt + PA_KT);
            if constexpr (RELPROJ) {
                if (tile_biased(kt + PA_KT)) issue_proj(kt + PA_KT);
            }
        }
        pm_cp_async_commit();

        // Scale, bias, mask; online softmax per row.
        float tmax[2] = {-1e30f, -1e30f};
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = i >> 1;
                int key = kt + nt * 8 + tq * 2 + (i & 1);
                bool valid = live[row] && key >= lo[row] && key <= pos[row];
                float s = -1e30f;
                if (valid) {
                    s = sacc[nt][i] * attn_scale;
                    int dist = pos[row] - key;
                    if constexpr (RELPROJ) {
                        if (biased && dist < rel_extent) {
                            s += bf16_to_f32(Gs[warp * 16 * PA_GW + (gid + 8 * row) * PA_GW + (dist - sw)]);
                        }
                    } else {
                        if (dist < rel_extent) s += bf16_to_f32(rb[row][dist]);
                    }
                    tmax[row] = fmaxf(tmax[row], s);
                }
                sacc[nt][i] = s;
            }
        }
        float alpha[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            tmax[row] = fmaxf(tmax[row], __shfl_xor_sync(0xFFFFFFFFu, tmax[row], 1));
            tmax[row] = fmaxf(tmax[row], __shfl_xor_sync(0xFFFFFFFFu, tmax[row], 2));
            float m_new = fmaxf(mrow[row], tmax[row]);
            alpha[row] = __expf(mrow[row] - m_new);
            mrow[row] = m_new;
            lrow[row] *= alpha[row];
        }
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o[dn][0] *= alpha[0];
            o[dn][1] *= alpha[0];
            o[dn][2] *= alpha[1];
            o[dn][3] *= alpha[1];
        }
        uint32_t pa[8][2];  // P as bf16 pairs: [nt][row]
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = i >> 1;
                p[i] = (sacc[nt][i] > -1e29f) ? __expf(sacc[nt][i] - mrow[row]) : 0.0f;
                lrow[row] += p[i];
            }
            __nv_bfloat162 p01 = __floats2bfloat162_rn(p[0], p[1]);
            __nv_bfloat162 p23 = __floats2bfloat162_rn(p[2], p[3]);
            pa[nt][0] = *reinterpret_cast<uint32_t*>(&p01);
            pa[nt][1] = *reinterpret_cast<uint32_t*>(&p23);
        }

        // O += P V over 4 key chunks of 16 (V fragments via ldmatrix.trans of [key][dim]).
        if (more) p2_cp_async_wait<1>(); else p2_cp_async_wait<0>();
        __syncthreads();
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint32_t a[4] = {pa[2 * kc][0], pa[2 * kc][1], pa[2 * kc + 1][0], pa[2 * kc + 1][1]};
            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b[4];
                int m = lane >> 3;
                p2_ldsm_x4_trans(b, vs_base + 2 * pa_off(kc * 16 + (m & 1) * 8 + (lane & 7), 2 * dp + (m >> 1)));
                uint32_t b0[2] = {b[0], b[1]};
                uint32_t b1[2] = {b[2], b[3]};
                pm_mma_16816(o[2 * dp], a, b0);
                pm_mma_16816(o[2 * dp + 1], a, b1);
            }
        }
        __syncthreads();   // every warp is done with Vs
        if (more) issue_kv(Vs, v_cache, kt + PA_KT);
        pm_cp_async_commit();
    }
    p2_cp_async_wait<0>();

    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        lrow[row] += __shfl_xor_sync(0xFFFFFFFFu, lrow[row], 1);
        lrow[row] += __shfl_xor_sync(0xFFFFFFFFu, lrow[row], 2);
    }
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        if (!live[row]) continue;
        float inv = lrow[row] > 0.0f ? 1.0f / lrow[row] : 0.0f;
        size_t obase = ((size_t)tr[row] * num_q_heads + h) * 128;
        float sink_scale = 0.0f;
        if constexpr (GATED) {
            if (tq == 0) {
                float lse = lrow[row] > 0.0f ? mrow[row] + logf(lrow[row]) : -1e30f;
                sink_scale = sigmoidf(lse - bf16_to_f32(sinks[obase / 128]));
            }
            // Only live rows participate; each is owned by four consecutive lanes.
            sink_scale = __shfl_sync(0xfu << (lane & ~3), sink_scale, 0, 4);
        }
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            float2 v = make_float2(o[dn][2 * row] * inv, o[dn][2 * row + 1] * inv);
            if constexpr (GATED) {
                uint32_t g = *reinterpret_cast<const uint32_t*>(gate + obase + dn * 8 + tq * 2);
                v.x = v.x * sigmoidf(bf16_to_f32((uint16_t)g)) * sink_scale;
                v.y = v.y * sigmoidf(bf16_to_f32((uint16_t)(g >> 16))) * sink_scale;
            }
            if constexpr (OUT_BF16) {
                // out_f32 carries a BF16 [m][heads][128] buffer: f32_to_bf16 of the F32 output.
                uint32_t packed = (uint32_t)f32_to_bf16(v.x) | ((uint32_t)f32_to_bf16(v.y) << 16);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(out_f32) + obase + dn * 8 + tq * 2) = packed;
            } else {
                *reinterpret_cast<float2*>(out_f32 + obase + dn * 8 + tq * 2) = v;
            }
        }
        if (!GATED && tq == 0) {
            lse_f32[(size_t)tr[row] * num_q_heads + h] = lrow[row] > 0.0f ? mrow[row] + logf(lrow[row]) : -1e30f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) attention_prefill_mma_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    float* __restrict__ out_f32,
    float* __restrict__ lse_f32
) {
    attention_prefill_mma_impl<false>(q, k_cache, v_cache, rel_bias, nullptr, nullptr, base_pos_ptr, m_tokens,
                                      num_q_heads, num_kv_heads, rel_extent, window_size, kv_cap, attn_scale,
                                      out_f32, lse_f32);
}

// attention_prefill_mma_f32 writing BF16 output (bf16 of the same F32 values, i.e. the F32
// kernel followed by f32_to_bf16_vec) to out_bf16 [m][num_q_heads][128].
extern "C" __global__ void __launch_bounds__(128, 2) attention_prefill_mma_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_f32
) {
    attention_prefill_mma_impl<false, true>(q, k_cache, v_cache, rel_bias, nullptr, nullptr, base_pos_ptr, m_tokens,
                                            num_q_heads, num_kv_heads, rel_extent, window_size, kv_cap, attn_scale,
                                            reinterpret_cast<float*>(out_bf16), lse_f32);
}

// As attention_prefill_mma_f32, with the relative-position bias computed in-kernel from
// r [m][heads][16] and proj [16][rel_extent] (rel_extent % 8 == 0) instead of a
// precomputed [m][heads][rel_extent] tensor.
extern "C" __global__ void __launch_bounds__(128, 2) attention_prefill_mma_relproj_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_r,
    const uint16_t* __restrict__ rel_proj,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    float* __restrict__ out_f32,
    float* __restrict__ lse_f32
) {
    attention_prefill_mma_impl<true>(q, k_cache, v_cache, nullptr, rel_r, rel_proj, base_pos_ptr, m_tokens,
                                     num_q_heads, num_kv_heads, rel_extent, window_size, kv_cap, attn_scale,
                                     out_f32, lse_f32);
}

// Default text prefill only consumes the gated BF16 result.
extern "C" __global__ void __launch_bounds__(128, 2) attention_prefill_mma_relproj_gate_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ rel_r,
    const uint16_t* __restrict__ rel_proj, const int* __restrict__ base_pos_ptr,
    int m_tokens, int num_q_heads, int num_kv_heads, int rel_extent, int window_size, int kv_cap,
    float attn_scale, const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sinks,
    uint16_t* __restrict__ out_bf16
) {
    attention_prefill_mma_impl<true, true, true>(q, k_cache, v_cache, nullptr, rel_r, rel_proj,
        base_pos_ptr, m_tokens, num_q_heads, num_kv_heads, rel_extent, window_size, kv_cap,
        attn_scale, reinterpret_cast<float*>(out_bf16), nullptr, gate, sinks);
}

__constant__ int pa_launch_cfg[2] = {128, PA_SMEM_BYTES};

// Batched-prefill W2 reduction, parallel over tokens (blockIdx.y): same per-token sum in
// top-k order as moe_w2_reduce_bf16, so results are identical to it.
extern "C" __global__ void moe_w2_reduce_prefill_bf16(
    const float* __restrict__ part_f32,
    int m_tokens,
    int hidden,
    uint16_t* __restrict__ out_bf16
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (row >= hidden || t >= m_tokens) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc += part_f32[(size_t)(t * 8 + k) * hidden + row];
    }
    out_bf16[(size_t)t * hidden + row] = f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------------------
// Dense NVFP4 GEMM for batched prefill (weight-only FP4; BF16 activations):
// out[t][n] = gscale * sum_k x[t][k] * dequant(w)[n][k]. Requires n % 128 == 0, k % 32 == 0.
// Grid: (ceil(m / 64), n / 128), block 256.
// ---------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(PM_THREADS) linear_nvfp4_mma_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ wscale,
    const float* __restrict__ gscale,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    __shared__ __align__(16) uint16_t As[2][PM_TM * PM_LDS];
    __shared__ __align__(16) uint16_t Bs[2][PM_BN * PM_LDS];
    __shared__ const uint16_t* arow[PM_TM];

    int t0 = blockIdx.x * PM_TM;
    int n0 = blockIdx.y * PM_BN;
    if (threadIdx.x < PM_TM) {
        int t = t0 + threadIdx.x;
        arow[threadIdx.x] = (t < m_tokens) ? x + (size_t)t * k : nullptr;
    }
    __syncthreads();

    float acc[2][4][4];
    pm_zero_acc(acc);
    pm_gemm_mainloop<PM_FMT_NVFP4>(As, Bs, arow, nullptr, x, w, wscale, (size_t)n0, k, acc);

    float gs = gscale[0];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn * 32 + ni * 8 + tq * 2;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int t = t0 + wm * 32 + mi * 16 + gid + hh * 8;
                if (t >= m_tokens) continue;
                size_t o = (size_t)t * n + col;
                out[o] = f32_to_bf16(acc[mi][ni][2 * hh] * gs);
                out[o + 1] = f32_to_bf16(acc[mi][ni][2 * hh + 1] * gs);
            }
        }
    }
}

// =======================================================================================
// Prefill-only glue kernels (batched prefill, M > 8, tensor-core path). Same math as the
// CUDA-core *_batch kernels in inkling2.cu; reductions are regrouped (not bit-identical),
// which the tensor-core prefill path already tolerates.
// =======================================================================================

struct AttnResSources {
    const uint16_t* ptrs[16];
};

__device__ __forceinline__ void p2_bf16x8_to_f32(uint4 u, float (&v)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(p[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
    }
}

// Attention residual over n_sources (<= 16) blocks and n_queries (<= 3) queries for one
// token per CTA (as attn_res_batch_f32). Each thread owns 8 contiguous hidden elements
// (uint4 / float4 I/O); one pass over the sources produces every source's sum of squares
// and query dots, reduced with a single barrier; a second pass mixes all queries at once.
// Block: hidden / 8 threads (a multiple of 32, <= 1024); grid: m_tokens.
// RMSNorm targets of the fused attn_res + RMSNorm launch, one per query slot (out == nullptr:
// that slot is not normalized; w == nullptr: no gamma). Same layout as inkling2.cu's.
struct AttnResNormTargets {
    const uint16_t* w[3];
    uint16_t* out[3];
};

#define PM_ROW_MAX 4096   // largest row the shared-memory row buffers below hold

__device__ __forceinline__ float pm_warp_sum_down(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    return val;
}

// Exact replay of inkling2.cu's rms / norm reductions on a row staged in shared memory: thread
// j < NT accumulates acc += v * v over i = j, j + NT, ... (ascending), then block_reduce_sum's
// tree (warp shfl_down tree; warp 0 reduces the NT / 32 warp sums the same way). Every thread
// of the block must call it; it returns the total to all of them. red: >= NT / 32 + 1 floats.
template <int NT>
__device__ __forceinline__ float pm_exact_sumsq(const float* row_s, int n, float* red) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (tid < NT) {
        float s = 0.0f;
        for (int i = tid; i < n; i += NT) {
            float v = row_s[i];
            s += v * v;
        }
        s = pm_warp_sum_down(s);
        if (lane == 0) red[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < NT / 32) ? red[lane] : 0.0f;
        total = pm_warp_sum_down(total);
        if (lane == 0) red[NT / 32] = total;
    }
    __syncthreads();
    return red[NT / 32];
}

// out[c * 8 .. c * 8 + 7] = bf16((x * rstd) * gamma), as rms_norm_f32_to_bf16.
__device__ __forceinline__ void pm_store_norm8(const float (&x)[8], float rstd, const uint16_t* w, size_t off, uint16_t* out) {
    float g[8];
    if (w != nullptr) {
        p2_bf16x8_to_f32(*reinterpret_cast<const uint4*>(w + off), g);
    }
    uint32_t packed[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = x[2 * j] * rstd;
        float b = x[2 * j + 1] * rstd;
        if (w != nullptr) {
            a *= g[2 * j];
            b *= g[2 * j + 1];
        }
        packed[j] = (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
    }
    *reinterpret_cast<uint4*>(out) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

template <bool IN_F32>
__device__ __forceinline__ void pm_load8(const void* base, size_t off, float (&v)[8]) {
    if constexpr (IN_F32) {
        const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + off);
        float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        p2_bf16x8_to_f32(*reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(base) + off), v);
    }
}

// Epilogues of the batched-prefill attn_res kernel.
#define AR_PLAIN 0   // F32 output only (attn_res_prefill_f32)
#define AR_NORM 1    // + rms_norm_f32_to_bf16 of the normalized slots (attn_res_norm_prefill_f32)
#define AR_CMN 2     // + controller_mix_norm_batch_bf16 of (dest, slot 0) (attn_res_cmn_prefill_f32)

// Controller-norm epilogue operands (AR_CMN): the controller's dest row (F32, else BF16) and
// the [m][2 * hidden] concat output.
struct ArCmnArgs {
    const uint16_t* dest_bf16;
    const float* dest_f32;
    uint16_t* concat;
    float eps;
};

template <int MODE, int FIXED_SOURCES = 0>
__device__ __forceinline__ void attn_res_prefill_body(
    const AttnResSources& sources,
    int source_count,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int n_queries,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out,
    const AttnResNormTargets& nt,
    float norm_eps,
    int write_f32,
    const ArCmnArgs& cmn
) {
    const int n_sources = FIXED_SOURCES ? FIXED_SOURCES : source_count;
    constexpr bool NORM = MODE == AR_NORM;
    __shared__ float red[32][FIXED_SOURCES ? FIXED_SOURCES : 16][4];   // [warp][source][sum_sq, dot q0..q2]
    __shared__ float rstd_s[16];
    __shared__ float logit_s[16][3];
    int t = blockIdx.x;
    int c = threadIdx.x;                // 8-element chunk
    int warp = c >> 5;
    int lane = c & 31;
    int nwarps = blockDim.x >> 5;
    size_t tok_off = (size_t)t * hidden + (size_t)c * 8;

    float qv[3][8];
    #pragma unroll
    for (int q = 0; q < 3; ++q) {
        if (q < n_queries) {
            const float4* qp = reinterpret_cast<const float4*>(queries_scaled + (size_t)q * hidden + c * 8);
            float4 a = qp[0], b = qp[1];
            qv[q][0] = a.x; qv[q][1] = a.y; qv[q][2] = a.z; qv[q][3] = a.w;
            qv[q][4] = b.x; qv[q][5] = b.y; qv[q][6] = b.z; qv[q][7] = b.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) qv[q][j] = 0.0f;
        }
    }

    auto load_src = [&](int s, float (&v)[8]) {
        p2_bf16x8_to_f32(*reinterpret_cast<const uint4*>(sources.ptrs[s] + tok_off), v);
        if (partial_addend != nullptr && s == n_sources - 1) {
            float a[8];
            p2_bf16x8_to_f32(*reinterpret_cast<const uint4*>(partial_addend + tok_off), a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] += a[j];
        }
    };

    // Keep the controller's two bank inputs live from scoring through mixing.
    // Dynamic source lists are reloaded rather than reserving 16 rows per thread.
    float cached[FIXED_SOURCES ? FIXED_SOURCES : 1][8];
    for (int s = 0; s < n_sources; ++s) {
        float v[8];
        load_src(s, v);
        if constexpr (FIXED_SOURCES) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) cached[s][j] = v[j];
        }
        float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            r[0] += v[j] * v[j];
            r[1] += v[j] * qv[0][j];
            r[2] += v[j] * qv[1][j];
            r[3] += v[j] * qv[2][j];
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) r[k] += __shfl_xor_sync(0xFFFFFFFFu, r[k], o);
        }
        if (lane == 0) {
            red[warp][s][0] = r[0];
            red[warp][s][1] = r[1];
            red[warp][s][2] = r[2];
            red[warp][s][3] = r[3];
        }
    }
    __syncthreads();
    if (c < n_sources) {
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            ss += red[w][c][0];
            d0 += red[w][c][1];
            d1 += red[w][c][2];
            d2 += red[w][c][3];
        }
        float rstd = rsqrtf(ss / (float)hidden + eps);
        rstd_s[c] = rstd;
        logit_s[c][0] = d0 * rstd;
        logit_s[c][1] = d1 * rstd;
        logit_s[c][2] = d2 * rstd;
    }
    __syncthreads();
    if (c < n_queries) {
        float mx = -1e30f;
        for (int s = 0; s < n_sources; ++s) mx = fmaxf(mx, logit_s[s][c]);
        float denom = 0.0f;
        for (int s = 0; s < n_sources; ++s) {
            float p = expf(logit_s[s][c] - mx);
            logit_s[s][c] = p;
            denom += p;
        }
        float inv = 1.0f / denom;
        for (int s = 0; s < n_sources; ++s) logit_s[s][c] *= inv;
    }
    __syncthreads();

    float acc[3][8];
    #pragma unroll
    for (int q = 0; q < 3; ++q)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[q][j] = 0.0f;
    for (int s = 0; s < n_sources; ++s) {
        float v[8];
        if constexpr (FIXED_SOURCES) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = cached[s][j];
        } else {
            load_src(s, v);
        }
        float nrm = normalize_values ? rstd_s[s] : 1.0f;
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            if (q < n_queries) {
                float w = logit_s[s][q] * nrm;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[q][j] += w * v[j];
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < 3; ++q) {
        if (q < n_queries && (!NORM || write_f32)) {
            float4* oq = reinterpret_cast<float4*>(out + ((size_t)q * m_tokens + t) * hidden + c * 8);
            oq[0] = make_float4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            oq[1] = make_float4(acc[q][4], acc[q][5], acc[q][6], acc[q][7]);
        }
    }
    if constexpr (NORM) {
        // Fused rms_norm_f32_to_bf16 of each normalized slot (its 128-thread reduction,
        // replayed exactly on the row staged in shared memory).
        __shared__ float row_s[PM_ROW_MAX];
        __shared__ float nred[8];
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            if (q >= n_queries || nt.out[q] == nullptr) continue;
            float4* rs = reinterpret_cast<float4*>(row_s + c * 8);
            rs[0] = make_float4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            rs[1] = make_float4(acc[q][4], acc[q][5], acc[q][6], acc[q][7]);
            __syncthreads();
            float total = pm_exact_sumsq<128>(row_s, hidden, nred);
            float rstd = rsqrtf(total / (float)hidden + norm_eps);
            pm_store_norm8(acc[q], rstd, nt.w[q], (size_t)c * 8, nt.out[q] + tok_off);
        }
    }
    if constexpr (MODE == AR_CMN) {
        // Fused controller_mix_norm_batch_bf16 on (dest, msg = slot 0): both 256-thread
        // reductions replayed exactly on rows staged in shared memory.
        __shared__ float d_s[PM_ROW_MAX];
        __shared__ float m_s[PM_ROW_MAX];
        __shared__ float cred[2][16];
        float d[8];
        if (cmn.dest_f32 != nullptr) pm_load8<true>(cmn.dest_f32, tok_off, d);
        else pm_load8<false>(cmn.dest_bf16, tok_off, d);
        float4* ds = reinterpret_cast<float4*>(d_s + c * 8);
        float4* ms = reinterpret_cast<float4*>(m_s + c * 8);
        ds[0] = make_float4(d[0], d[1], d[2], d[3]);
        ds[1] = make_float4(d[4], d[5], d[6], d[7]);
        ms[0] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        ms[1] = make_float4(acc[0][4], acc[0][5], acc[0][6], acc[0][7]);
        __syncthreads();
        float d_sq = pm_exact_sumsq<256>(d_s, hidden, cred[0]);
        float m_sq = pm_exact_sumsq<256>(m_s, hidden, cred[1]);
        float dr = rsqrtf(d_sq / (float)hidden + cmn.eps);
        float mr = rsqrtf(m_sq / (float)hidden + cmn.eps);
        uint16_t* o = cmn.concat + (size_t)t * (2 * hidden) + (size_t)c * 8;
        pm_store_norm8(d, dr, nullptr, 0, o);
        pm_store_norm8(acc[0], mr, nullptr, 0, o + hidden);
    }
}

extern "C" __global__ void __launch_bounds__(1024) attn_res_prefill_f32(
    AttnResSources sources,
    int n_sources,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int n_queries,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out
) {
    AttnResNormTargets none = {};
    ArCmnArgs no_cmn = {};
    attn_res_prefill_body<AR_PLAIN>(sources, n_sources, partial_addend, queries_scaled, n_queries, m_tokens, hidden,
                                    normalize_values, eps, out, none, 0.0f, 1, no_cmn);
}

// attn_res_prefill_f32 followed by rms_norm_f32_to_bf16 on the slots named in nt, bit-identical
// to the two launches. write_f32 == 0 skips the F32 output (when only the norm reads it).
// Block: max(hidden / 8, 128) threads (hidden <= PM_ROW_MAX); grid: m_tokens.
extern "C" __global__ void __launch_bounds__(1024) attn_res_norm_prefill_f32(
    AttnResSources sources,
    int n_sources,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int n_queries,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out,
    AttnResNormTargets nt,
    float norm_eps,
    int write_f32
) {
    ArCmnArgs no_cmn = {};
    attn_res_prefill_body<AR_NORM>(sources, n_sources, partial_addend, queries_scaled, n_queries, m_tokens, hidden,
                                   normalize_values, eps, out, nt, norm_eps, write_f32, no_cmn);
}

// Loop-controller message attn_res (one query) fused with the controller_mix_norm_batch_bf16
// that consumes it: out (the F32 message) as attn_res_prefill_f32, concat as
// controller_mix_norm_batch_bf16(dest, out); bit-identical to the two launches.
// Block: hidden / 8 threads (>= 256, hidden <= PM_ROW_MAX); grid: m_tokens.
extern "C" __global__ void __launch_bounds__(1024) attn_res_cmn_prefill_f32(
    AttnResSources sources,
    int n_sources,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out,
    ArCmnArgs cmn
) {
    AttnResNormTargets none = {};
    attn_res_prefill_body<AR_CMN>(sources, n_sources, partial_addend, queries_scaled, 1, m_tokens, hidden,
                                  normalize_values, eps, out, none, 0.0f, 1, cmn);
}

// A separate entry keeps the fixed and dynamic cases' shared scratch disjoint.
extern "C" __global__ void __launch_bounds__(1024) attn_res_cmn_two_source_prefill_f32(
    AttnResSources sources,
    int /* n_sources = 2 */,
    const uint16_t* /* partial_addend = nullptr */,
    const float* __restrict__ queries_scaled,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out,
    ArCmnArgs cmn
) {
    AttnResNormTargets none = {};
    attn_res_prefill_body<AR_CMN, 2>(sources, 2, nullptr, queries_scaled, 1, m_tokens, hidden,
                                     normalize_values, eps, out, none, 0.0f, 1, cmn);
}

// Loop-controller mix for batched prefill (as controller_mix_apply_batch_f32 with rank 64):
// g = latent . gain[i], f = latent . forget[i] on tensor cores (BF16 MMA, FP32 accumulate),
// out = (1 - tanh f) * dest + tanh g * msg. CTA: 64 tokens x 64 hidden columns, 4 warps of
// 16 tokens; gain / forget tiles staged in padded shared memory. hidden % 64 == 0.
// Grid: (hidden / 64, ceil(m / 64)), block 128.
#define CM_LD 72
extern "C" __global__ void __launch_bounds__(128) controller_mix_apply_prefill_f32(
    const uint16_t* __restrict__ dest_bf16,
    const float* __restrict__ dest_f32,
    const float* __restrict__ msg_f32,
    const uint16_t* __restrict__ latent_bf16,   // [m][64]
    const uint16_t* __restrict__ gain_w,        // [hidden][64]
    const uint16_t* __restrict__ forget_w,      // [hidden][64]
    int m_tokens,
    int hidden,
    float* __restrict__ out_f32
) {
    __shared__ __align__(16) uint16_t Gs[64 * CM_LD];
    __shared__ __align__(16) uint16_t Fs[64 * CM_LD];
    int i0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    int tid = threadIdx.x;
    // 64 rows x 8 chunks of 16 B per matrix: 4 + 4 per thread.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + k * 128;
        int r = idx >> 3;
        int ch = idx & 7;
        *reinterpret_cast<uint4*>(Gs + r * CM_LD + ch * 8) = __ldg(reinterpret_cast<const uint4*>(gain_w + (size_t)(i0 + r) * 64 + ch * 8));
        *reinterpret_cast<uint4*>(Fs + r * CM_LD + ch * 8) = __ldg(reinterpret_cast<const uint4*>(forget_w + (size_t)(i0 + r) * 64 + ch * 8));
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tq = lane & 3;
    int tr0 = t0 + warp * 16 + gid;
    int tr1 = tr0 + 8;
    bool l0 = tr0 < m_tokens;
    bool l1 = tr1 < m_tokens;
    if (t0 + warp * 16 >= m_tokens) return;

    // Issue the epilogue's dest / msg loads before the MMAs (they do not depend on them),
    // so their latency overlaps the gain / forget products.
    float2 dv[8][2], mv[8][2];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col = i0 + nt * 8 + tq * 2;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int t = hh ? tr1 : tr0;
            dv[nt][hh] = make_float2(0.0f, 0.0f);
            mv[nt][hh] = make_float2(0.0f, 0.0f);
            if (!(hh ? l1 : l0)) continue;
            size_t off = (size_t)t * hidden + col;
            if (dest_f32) {
                dv[nt][hh] = *reinterpret_cast<const float2*>(dest_f32 + off);
            } else {
                dv[nt][hh] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dest_bf16 + off));
            }
            mv[nt][hh] = *reinterpret_cast<const float2*>(msg_f32 + off);
        }
    }

    uint32_t a[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int kc = ks * 16 + tq * 2;
        a[ks][0] = l0 ? *reinterpret_cast<const uint32_t*>(latent_bf16 + (size_t)tr0 * 64 + kc) : 0u;
        a[ks][1] = l1 ? *reinterpret_cast<const uint32_t*>(latent_bf16 + (size_t)tr1 * 64 + kc) : 0u;
        a[ks][2] = l0 ? *reinterpret_cast<const uint32_t*>(latent_bf16 + (size_t)tr0 * 64 + kc + 8) : 0u;
        a[ks][3] = l1 ? *reinterpret_cast<const uint32_t*>(latent_bf16 + (size_t)tr1 * 64 + kc + 8) : 0u;
    }
    float g[8][4], f[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            g[nt][q] = 0.0f;
            f[nt][q] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint16_t* gr = Gs + (nt * 8 + gid) * CM_LD + ks * 16 + tq * 2;
            const uint16_t* fr = Fs + (nt * 8 + gid) * CM_LD + ks * 16 + tq * 2;
            uint32_t bg[2] = {*reinterpret_cast<const uint32_t*>(gr), *reinterpret_cast<const uint32_t*>(gr + 8)};
            uint32_t bfv[2] = {*reinterpret_cast<const uint32_t*>(fr), *reinterpret_cast<const uint32_t*>(fr + 8)};
            pm_mma_16816(g[nt], a[ks], bg);
            pm_mma_16816(f[nt], a[ks], bfv);
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col = i0 + nt * 8 + tq * 2;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int t = hh ? tr1 : tr0;
            if (!(hh ? l1 : l0)) continue;
            size_t off = (size_t)t * hidden + col;
            float2 d = dv[nt][hh];
            float2 mm = mv[nt][hh];
            float2 o;
            o.x = (1.0f - tanhf(f[nt][2 * hh])) * d.x + tanhf(g[nt][2 * hh]) * mm.x;
            o.y = (1.0f - tanhf(f[nt][2 * hh + 1])) * d.y + tanhf(g[nt][2 * hh + 1]) * mm.y;
            *reinterpret_cast<float2*>(out_f32 + off) = o;
        }
    }
}

// =======================================================================================
// Vectorized prefill RMSNorms, bit-identical to inkling2.cu's rms_norm_f32_to_bf16 /
// rms_norm_bf16 (128 threads per row) and controller_mix_norm_batch_bf16 (256 threads):
// rows are read with 16-byte loads (one thread per 8 elements) into shared memory, the
// reduction replays the scalar kernel's per-thread order and tree from there, and the
// BF16 output is written 8 elements per store.
// Block: max(n / 8, 128) threads (n % 8 == 0, n <= PM_ROW_MAX); grid: rows.
// =======================================================================================
template <bool IN_F32>
__device__ __forceinline__ void rms_norm_prefill_body(const void* x, const uint16_t* w, int n, float eps, uint16_t* out) {
    __shared__ float row_s[PM_ROW_MAX];
    __shared__ float red[8];
    int c = threadIdx.x;
    bool own = c * 8 < n;
    size_t off = (size_t)blockIdx.x * n + (size_t)c * 8;
    float v[8];
    if (own) {
        pm_load8<IN_F32>(x, off, v);
        float4* rs = reinterpret_cast<float4*>(row_s + c * 8);
        rs[0] = make_float4(v[0], v[1], v[2], v[3]);
        rs[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    __syncthreads();
    float total = pm_exact_sumsq<128>(row_s, n, red);
    float rstd = rsqrtf(total / (float)n + eps);
    if (own) pm_store_norm8(v, rstd, w, (size_t)c * 8, out + off);
}

extern "C" __global__ void __launch_bounds__(1024) rms_norm_f32_to_bf16_prefill(
    const float* __restrict__ x, const uint16_t* __restrict__ w, int n, float eps, uint16_t* __restrict__ out) {
    rms_norm_prefill_body<true>(x, w, n, eps, out);
}

// rms_norm_bf16 over rows of exactly 128 elements (per-head q / k norms), one warp per row:
// lane l holds elements l, l + 32, l + 64, l + 96, i.e. the scalar kernel's 4 warps; each is
// reduced with the warp tree and the 4 warp sums combined as warp 0 combines them there:
// (s0 + s2) + (s1 + s3). Block 256 (8 rows); grid: ceil(rows / 8).
extern "C" __global__ void __launch_bounds__(256) rms_norm_bf16_rows128_prefill(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, int rows, float eps, uint16_t* __restrict__ out) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint16_t* rx = x + (size_t)row * 128;
    float v[4];
    float s[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = bf16_to_f32(rx[lane + 32 * k]);
        float a = 0.0f;
        a += v[k] * v[k];
        s[k] = pm_warp_sum_down(a);
    }
    // Warp 0 of the scalar kernel: lanes 0..3 hold s0..s3, the shfl_down tree adds
    // lane 2 into 0 and 3 into 1 at offset 2, then lane 1 into lane 0.
    float total = (s[0] + s[2]) + (s[1] + s[3]);
    total = __shfl_sync(0xFFFFFFFFu, total, 0);
    float rstd = rsqrtf(total / 128.0f + eps);
    uint16_t* ry = out + (size_t)row * 128;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float o = v[k] * rstd;
        if (w != nullptr) o *= bf16_to_f32(w[lane + 32 * k]);
        ry[lane + 32 * k] = f32_to_bf16(o);
    }
}

// controller_mix_norm_batch_bf16 for batched prefill: concat = [bf16(d * rstd_d), bf16(m * rstd_m)]
// with dest d (F32 or BF16) and message m (F32), both reductions replayed in that kernel's
// 256-thread order. Block: max(hidden / 8, 256) threads; grid: m_tokens.
extern "C" __global__ void __launch_bounds__(1024) controller_mix_norm_prefill_bf16(
    const uint16_t* __restrict__ dest_bf16,
    const float* __restrict__ dest_f32,
    const float* __restrict__ msg_f32,
    int hidden,
    float eps,
    uint16_t* __restrict__ concat_norm_bf16
) {
    __shared__ float d_s[PM_ROW_MAX];
    __shared__ float m_s[PM_ROW_MAX];
    __shared__ float red[2][16];
    int c = threadIdx.x;
    bool own = c * 8 < hidden;
    size_t off = (size_t)blockIdx.x * hidden + (size_t)c * 8;
    float d[8], m[8];
    if (own) {
        if (dest_f32 != nullptr) pm_load8<true>(dest_f32, off, d);
        else pm_load8<false>(dest_bf16, off, d);
        pm_load8<true>(msg_f32, off, m);
        float4* ds = reinterpret_cast<float4*>(d_s + c * 8);
        float4* ms = reinterpret_cast<float4*>(m_s + c * 8);
        ds[0] = make_float4(d[0], d[1], d[2], d[3]);
        ds[1] = make_float4(d[4], d[5], d[6], d[7]);
        ms[0] = make_float4(m[0], m[1], m[2], m[3]);
        ms[1] = make_float4(m[4], m[5], m[6], m[7]);
    }
    __syncthreads();
    float d_sq = pm_exact_sumsq<256>(d_s, hidden, red[0]);
    float m_sq = pm_exact_sumsq<256>(m_s, hidden, red[1]);
    float dr = rsqrtf(d_sq / (float)hidden + eps);
    float mr = rsqrtf(m_sq / (float)hidden + eps);
    if (own) {
        uint16_t* o = concat_norm_bf16 + (size_t)blockIdx.x * (2 * hidden) + (size_t)c * 8;
        pm_store_norm8(d, dr, nullptr, 0, o);
        pm_store_norm8(m, mr, nullptr, 0, o + hidden);
    }
}

// =======================================================================================
// Native block-scaled MoE prefill (sm_121a): the checkpoint's required activation
// quantization (hf_quant_config.json) feeding single-term block-scaled tensor-core MMAs.
//
//  * NVFP4 experts (layers 0..19): activations quantized per token to NVFP4 with the
//    "fouroversix_mae" rule: unit = row_amax / 1536; for every 16-value block both E4M3
//    block scales block_max / (6 unit) and block_max / (4 unit) are tried, values rounded
//    to nearest-even E2M1, and the scale with the smaller sum |dequant - x| kept (ties keep
//    the /6 scale). MMA: m16n8k64 kind::mxf4nvf4 scale_vec::4X (ue4m3 per 16 values); the
//    FP32 epilogue multiplies by unit(row) * w_amax[e] / w_outer_denom.
//  * MXFP8 experts (layers 20..23): activations quantized per 32 values to E4M3 with the
//    smallest power-of-two UE8M0 scale that brings max |x| / 448 into range. MMA:
//    m16n8k32 kind::mxf8f6f4 scale_vec::1X (ue8m0 per 32 values).
//
// Both instructions consume 32 bytes of each A row / B column per MMA, with the same
// register layout as a 16 x 16 BF16 tile, so A and B fragments come from ldmatrix.x4 on a
// [rows][64 B] swizzled shared tile (two MMA K-chunks per pipeline stage).
// Only batched prefill (M > 8) runs these; decode / verify numerics are untouched.
// =======================================================================================
#define NQ_BM 256            // slots per work item (moe_group_experts_native): weights read once per 256 slots
#define NQ_BN 128            // weight rows per CTA; 8 warps = 2 (128-slot halves) x 4 (32 rows)
#define NQ_ROWB 64           // bytes per row per pipeline stage (2 MMA K-chunks)
#define NQ_THREADS 256
#ifndef NQ_PF_LINES
#define NQ_PF_LINES 2
#endif
#define NQ_A_STAGE (NQ_BM * NQ_ROWB)
#define NQ_B_STAGE (NQ_BN * NQ_ROWB)
template <int FMT> struct NqCfg;
template <> struct NqCfg<PM_FMT_NVFP4> { static constexpr int STAGES = 3; };   // scales staged per stage
template <> struct NqCfg<PM_FMT_MXFP8> { static constexpr int STAGES = 2; };   // scales preloaded

__device__ __forceinline__ void nq_cp_async8(void* smem, const void* gmem) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}

// Byte offset of 16-byte chunk c (0..3) of row r in a [rows][64 B] tile, XOR-swizzled so
// the 8 row addresses of every ldmatrix phase hit distinct bank groups.
__device__ __forceinline__ int nq_off(int r, int c) { return r * NQ_ROWB + ((c ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void nq_mma_mxfp8(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                             uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    __trap();
#endif
}

// ---- Activation quantizers --------------------------------------------------------------

// One 16-value fouroversix_mae block: packed e2m1 (2 words, value 2i in the low nibble of
// byte i) and its e4m3 scale byte.
__device__ __forceinline__ void nq_fos_block(const float (&x)[16], float unit, uint32_t (&packed)[2], uint8_t& sbyte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(x[i]));
    float best_err = INFINITY;
    packed[0] = packed[1] = 0u;
    sbyte = 0;
    #pragma unroll
    for (int cand = 0; cand < 2; ++cand) {
        float div = cand == 0 ? 6.0f : 4.0f;
        uint8_t s8 = 0;
        if (unit > 0.0f && bmax > 0.0f) s8 = (uint8_t)__nv_cvt_float_to_fp8(bmax / (div * unit), __NV_SATFINITE, __NV_E4M3);
        float denom = __fmul_rn(fp8_e4m3_to_f32(s8), unit);
        uint32_t w[2] = {0u, 0u};
        float err = 0.0f;
        if (denom > 0.0f) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 v = make_float2(__fdiv_rn(x[2 * i], denom), __fdiv_rn(x[2 * i + 1], denom));
                uint8_t q = (uint8_t)__nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
                float2 d = e2m1x2_to_f32x2(q);
                // Unfused (no FMA contraction): the /6 vs /4 choice is often decided by
                // last-bit differences, so keep it a fixed, reproducible rounding sequence.
                err = __fadd_rn(err, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(d.x, denom), x[2 * i])),
                                               fabsf(__fsub_rn(__fmul_rn(d.y, denom), x[2 * i + 1]))));
                w[i >> 2] |= (uint32_t)q << (8 * (i & 3));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) err = __fadd_rn(err, fabsf(x[i]));
        }
        if (err < best_err) {
            best_err = err;
            packed[0] = w[0];
            packed[1] = w[1];
            sbyte = s8;
        }
    }
}

__device__ __forceinline__ void nq_load16_bf16(const uint16_t* p, float (&x)[16]) {
    uint4 lo = *reinterpret_cast<const uint4*>(p);
    uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ float nq_block_max(float v, float* red) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) red[warp] = v;
    __syncthreads();
    float m = 0.0f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    return m;
}

// [rows][k] BF16 -> [rows][k/2] packed e2m1 + [rows][k/16] e4m3 + [rows] f32 unit.
// Grid: rows, block 128. k % 16 == 0.
extern "C" __global__ void __launch_bounds__(128) quantize_nvfp4_fouroversix_bf16(
    const uint16_t* __restrict__ src, int k, uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out, float* __restrict__ unit_out
) {
    __shared__ float red[4];
    int row = blockIdx.x;
    const uint16_t* x = src + (size_t)row * k;
    int nb = k >> 4;
    float m = 0.0f;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float v[16];
        nq_load16_bf16(x + b * 16, v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
    }
    float amax = nq_block_max(m, red);
    float unit = amax / 1536.0f;
    if (threadIdx.x == 0) unit_out[row] = unit;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float v[16];
        nq_load16_bf16(x + b * 16, v);
        uint32_t p[2];
        uint8_t sb;
        nq_fos_block(v, unit, p, sb);
        *reinterpret_cast<uint2*>(q_out + (size_t)row * (k >> 1) + b * 8) = make_uint2(p[0], p[1]);
        s_out[(size_t)row * nb + b] = sb;
    }
}

// [rows][k] BF16 -> [rows][k] e4m3 + [rows][k/32] ue8m0. Grid: rows, block 128. k % 32 == 0.
extern "C" __global__ void __launch_bounds__(128) quantize_mxfp8_bf16(
    const uint16_t* __restrict__ src, int k, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out
) {
    int row = blockIdx.x;
    const uint16_t* x = src + (size_t)row * k;
    int nb = k >> 5;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float v[32];
        nq_load16_bf16(x + b * 32, *reinterpret_cast<float(*)[16]>(v));
        nq_load16_bf16(x + b * 32 + 16, *reinterpret_cast<float(*)[16]>(v + 16));
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        // Smallest e with bmax <= 448 * 2^e (UE8M0 range 2^-127 .. 2^127).
        int e = -127;
        if (bmax > 0.0f) {
            e = ilogbf(bmax) - 8;
            while (ldexpf(448.0f, e) < bmax) ++e;
            while (e > -127 && ldexpf(448.0f, e - 1) >= bmax) --e;
            e = min(e, 127);
        }
        uint32_t w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(ldexpf(v[4 * i], -e), ldexpf(v[4 * i + 1], -e)), __NV_SATFINITE, __NV_E4M3);
            uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(ldexpf(v[4 * i + 2], -e), ldexpf(v[4 * i + 3], -e)), __NV_SATFINITE, __NV_E4M3);
            w[i] = (lo & 0xFFFFu) | (hi << 16);
        }
        uint4* dst = reinterpret_cast<uint4*>(q_out + (size_t)row * k + b * 32);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        s_out[(size_t)row * nb + b] = (uint8_t)(e + 127);
    }
}

// ---- Grouped block-scaled expert GEMMs ----------------------------------------------------

struct NqArgs {
    const uint8_t* aq;            // W13: x quantized [m][..]; W2: act quantized [slot][..]
    const uint8_t* as;            // activation block scales
    const float* aunit;           // NVFP4 per-row unit (null for MXFP8)
    const uint8_t* wq;
    const uint8_t* ws;
    const float* amax;
    const float* outer_denom;
    const int* sorted_slots;
    const int4* work;
    const int* num_work;
    const float* topk_weights;
    int hidden;
    int inter;
    float gate_cap;
    float up_cap;
    uint16_t* act_out;
    uint16_t* part_bf16;          // W2: per-slot BF16 partials [slot][hidden]
};

// Dynamic shared memory (must match nq_smem in kernels.rs).
template <int FMT>
__host__ __device__ constexpr int nq_smem_bytes(int k) {
    return NqCfg<FMT>::STAGES * (NQ_A_STAGE + NQ_B_STAGE)
        + (FMT == PM_FMT_NVFP4 ? NqCfg<FMT>::STAGES * (NQ_BM + NQ_BN) * 8 : (NQ_BM + NQ_BN) * (k / 32));
}

template <int FMT, bool W13, bool SMALL = false>
__device__ __forceinline__ void nq_body(
    const NqArgs& g, uint8_t* smem, const int* s_slot, const int* s_arow, int e, int cnt, int r0, size_t grow0
) {
    constexpr bool FP4 = FMT == PM_FMT_NVFP4;
    constexpr int STAGES = NqCfg<FMT>::STAGES;
    const int k_dim = W13 ? g.hidden : g.inter;
    const int row_bytes = FP4 ? (k_dim >> 1) : k_dim;
    const int spr = FP4 ? (k_dim >> 4) : (k_dim >> 5);      // scale bytes per row
    uint8_t* As = smem;
    uint8_t* Bs = As + STAGES * NQ_A_STAGE;
    uint8_t* Ss = Bs + STAGES * NQ_B_STAGE;   // NVFP4: per stage [A 256 | B 128] x 8 B; MXFP8: all, [A | B] x spr
    int tid = threadIdx.x;

    auto issue = [&](int stage, int kb) {
        int k0 = kb * NQ_ROWB;
        uint8_t* a = As + stage * NQ_A_STAGE;
        for (int idx = tid; idx < cnt * 4; idx += NQ_THREADS) {
            int r = idx >> 2;
            int c = idx & 3;
            pm_cp_async16(a + nq_off(r, c), g.aq + (size_t)s_arow[r] * row_bytes + k0 + c * 16, 16);
        }
        uint8_t* b = Bs + stage * NQ_B_STAGE;
        {
            // Weight rows stream 64 B per stage at a >= 576 B stride: prefetch each row's
            // 128 B line NQ_PF_LINES lines ahead into L2 (half the rows per stage).
            int line = (kb >> 1) + NQ_PF_LINES;
            if (tid < NQ_BN / 2 && line * 128 < row_bytes) {
                int r = (kb & 1) * (NQ_BN / 2) + tid;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(g.wq + (grow0 + r) * row_bytes + (size_t)line * 128));
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * NQ_THREADS;
            int r = idx >> 2;
            int c = idx & 3;
            pm_cp_async16(b + nq_off(r, c), g.wq + (grow0 + r) * row_bytes + k0 + c * 16, 16);
        }
        if constexpr (FP4) {
            uint8_t* ss = Ss + stage * (NQ_BM + NQ_BN) * 8;
            if (tid < cnt) nq_cp_async8(ss + tid * 8, g.as + (size_t)s_arow[tid] * spr + kb * 8);
            if (tid < NQ_BN) nq_cp_async8(ss + (NQ_BM + tid) * 8, g.ws + (grow0 + tid) * spr + kb * 8);
        }
    };

    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tq = lane & 3;
    int wm = warp & 1;
    int wn = warp >> 1;                // weight rows wn * 32 ..
    // Interleave 16-slot fragments for short groups so both slot warps can
    // contribute. Full groups retain their contiguous 128-slot halves.
    constexpr int fragments = SMALL ? 4 : 8;
    constexpr int stride = SMALL ? 32 : 16;
    int first = wm * (SMALL ? 16 : 128);
    int my_mi = min(max((cnt - first + stride - 1) / stride, 0), fragments);

    float acc[fragments][4][4];
    #pragma unroll
    for (int mi = 0; mi < fragments; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    int nk = row_bytes / NQ_ROWB;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < nk) issue(st, st);
        pm_cp_async_commit();
    }

    int ld_row = lane & 15;
    int ld_chk = lane >> 4;
    int sa_row = gid + (tq & 1) * 8;                         // scale-A row this lane supplies
    for (int kb = 0; kb < nk; ++kb) {
        p2_cp_async_wait<STAGES - 2>();
        __syncthreads();
        int nb = kb + STAGES - 1;
        if (nb < nk) issue(nb % STAGES, nb);
        pm_cp_async_commit();

        int st = kb % STAGES;
        uint32_t a_base = p2_smem_addr(As + st * NQ_A_STAGE);
        uint32_t b_base = p2_smem_addr(Bs + st * NQ_B_STAGE);
        const uint8_t* ss = Ss + st * (NQ_BM + NQ_BN) * 8;
        if (my_mi == 0) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            // B fragments of the warp's 32 rows: bf[h] (h = 16-row half) = {n0 lo, n1 lo, n0 hi, n1 hi}.
            uint32_t bf[2][4];
            p2_ldsm_x4(bf[0], b_base + nq_off(wn * 32 + ld_row, 2 * j + ld_chk));
            p2_ldsm_x4(bf[1], b_base + nq_off(wn * 32 + 16 + ld_row, 2 * j + ld_chk));
            uint32_t sb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn * 32 + ni * 8 + gid;
                if constexpr (FP4) sb[ni] = *reinterpret_cast<const uint32_t*>(ss + (NQ_BM + r) * 8 + j * 4);
                else sb[ni] = Ss[(NQ_BM + r) * spr + kb * 2 + j];
            }
            #pragma unroll
            for (int mi = 0; mi < fragments; ++mi) {
                if (mi < my_mi) {
                    int arow0 = first + mi * stride;
                    uint32_t af[4];
                    p2_ldsm_x4(af, a_base + nq_off(arow0 + ld_row, 2 * j + ld_chk));
                    int ar = arow0 + sa_row;
                    uint32_t sa;
                    if constexpr (FP4) sa = *reinterpret_cast<const uint32_t*>(ss + ar * 8 + j * 4);
                    else sa = Ss[ar * spr + kb * 2 + j];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t b0 = bf[ni >> 1][ni & 1];
                        uint32_t b1 = bf[ni >> 1][2 + (ni & 1)];
                        if constexpr (FP4) nq_mma_nvfp4(acc[mi][ni], af, b0, b1, sa, sb[ni]);
                        else nq_mma_mxfp8(acc[mi][ni], af, b0, b1, sa, sb[ni]);
                    }
                }
            }
        }
    }
    p2_cp_async_wait<0>();

    float gs = 1.0f;
    if constexpr (FP4) gs = g.amax[e] / g.outer_denom[0];
    #pragma unroll
    for (int mi = 0; mi < fragments; ++mi) {
        if (mi >= my_mi) continue;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int i = first + mi * stride + gid + hh * 8;
            int sl = s_slot[i];
            if (sl < 0) continue;
            float sc = gs;
            if constexpr (FP4) sc *= g.aunit[s_arow[i]];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int col = r0 + wn * 32 + ni * 8 + tq * 2;
                float v0 = acc[mi][ni][2 * hh] * sc;
                float v1 = acc[mi][ni][2 * hh + 1] * sc;
                if constexpr (W13) {
                    float sig = sigmoidf(v0);
                    float g_cap = (g.gate_cap > 0.0f) ? (g.gate_cap * tanhf(v0 / g.gate_cap)) : v0;
                    float u_cap = (g.up_cap > 0.0f) ? (g.up_cap * tanhf(v1 / g.up_cap)) : v1;
                    g.act_out[(size_t)sl * g.inter + (col >> 1)] = f32_to_bf16(g_cap * sig * u_cap * g.topk_weights[sl]);
                } else {
                    *reinterpret_cast<uint32_t*>(g.part_bf16 + (size_t)sl * g.hidden + col) =
                        (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
                }
            }
        }
    }
}

template <int FMT, bool W13>
__device__ __forceinline__ void nq_impl(const NqArgs& g) {
    if ((int)blockIdx.y >= *g.num_work) return;
    extern __shared__ __align__(128) uint8_t nq_smem[];
    __shared__ int s_slot[NQ_BM];
    __shared__ int s_arow[NQ_BM];
    const int k_dim = W13 ? g.hidden : g.inter;
    const int rows_per_expert = W13 ? 2 * g.inter : g.hidden;
    int4 wi = g.work[blockIdx.y];
    int e = wi.x;
    int cnt = wi.z;
    int tid = threadIdx.x;
    for (int i = tid; i < NQ_BM; i += NQ_THREADS) {
        int sl = (i < cnt) ? g.sorted_slots[wi.y + i] : -1;
        s_slot[i] = sl;
        s_arow[i] = sl < 0 ? 0 : (W13 ? (sl >> 3) : sl);
    }
    int r0 = blockIdx.x * NQ_BN;
    size_t grow0 = (size_t)e * rows_per_expert + r0;
    __syncthreads();
    if constexpr (FMT == PM_FMT_MXFP8) {
        // All k/32 ue8m0 scales of the item's activation rows and the CTA's weight rows
        // (k % 128 == 0: whole words); they complete with the first stage's group.
        int spr = k_dim >> 5;
        int words = spr >> 2;
        uint8_t* Ss = nq_smem + NqCfg<FMT>::STAGES * (NQ_A_STAGE + NQ_B_STAGE);
        for (int i = tid; i < (cnt + NQ_BN) * words; i += NQ_THREADS) {
            int r = i / words;
            int c = i - r * words;
            const uint8_t* src = r < cnt ? g.as + (size_t)s_arow[r] * spr : g.ws + (grow0 + (r - cnt)) * spr;
            int dr = r < cnt ? r : NQ_BM + (r - cnt);
            p2_cp_async4(Ss + dr * spr + c * 4, src + c * 4);
        }
    }
    if constexpr (FMT == PM_FMT_NVFP4) {
        if (cnt <= 128) {
            nq_body<FMT, W13, true>(g, nq_smem, s_slot, s_arow, e, cnt, r0, grow0);
            return;
        }
    }
    nq_body<FMT, W13>(g, nq_smem, s_slot, s_arow, e, cnt, r0, grow0);
}

// Expert-major slot sort into <= NQ_BM-slot work items for the native kernels.
extern "C" __global__ void __launch_bounds__(1024) moe_group_experts_native(
    const int* __restrict__ topk_ids, int m_tokens, int n_experts,
    int* __restrict__ sorted_slots, int4* __restrict__ work, int* __restrict__ num_work
) {
    moe_group_experts_impl<NQ_BM>(topk_ids, m_tokens, n_experts, sorted_slots, work, num_work);
}

#define NQ_W13_PARAMS \
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xunit, \
    const uint8_t* __restrict__ w13_weight, const uint8_t* __restrict__ w13_scale, \
    const float* __restrict__ w13_amax, const float* __restrict__ w13_outer_denom, \
    const int* __restrict__ sorted_slots, const int4* __restrict__ work, const int* __restrict__ num_work, \
    const float* __restrict__ topk_weights, int hidden, int inter, float gate_cap, float up_cap, \
    uint16_t* __restrict__ act_out
#define NQ_W13_ARGS {xq, xs, xunit, w13_weight, w13_scale, w13_amax, w13_outer_denom, sorted_slots, \
    work, num_work, topk_weights, hidden, inter, gate_cap, up_cap, act_out, nullptr}
#define NQ_W2_PARAMS \
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as, const float* __restrict__ aunit, \
    const uint8_t* __restrict__ w2_weight, const uint8_t* __restrict__ w2_scale, \
    const float* __restrict__ w2_amax, const float* __restrict__ w2_outer_denom, \
    const int* __restrict__ sorted_slots, const int4* __restrict__ work, const int* __restrict__ num_work, \
    int hidden, int inter, uint16_t* __restrict__ part_bf16
#define NQ_W2_ARGS {aq, as, aunit, w2_weight, w2_scale, w2_amax, w2_outer_denom, sorted_slots, work, \
    num_work, nullptr, hidden, inter, 0.0f, 0.0f, nullptr, part_bf16}

// Grid: (rows / 128, max_work), block 256, dynamic smem nq_smem_bytes<FMT>(k).
extern "C" __global__ void __launch_bounds__(NQ_THREADS, 1) moe_nvfp4_w13_native(NQ_W13_PARAMS) {
    nq_impl<PM_FMT_NVFP4, true>(NqArgs NQ_W13_ARGS);
}
extern "C" __global__ void __launch_bounds__(NQ_THREADS, 1) moe_nvfp4_w2_native(NQ_W2_PARAMS) {
    nq_impl<PM_FMT_NVFP4, false>(NqArgs NQ_W2_ARGS);
}
// MXFP8: xunit / aunit, amax and outer_denom unused (pass null).
extern "C" __global__ void __launch_bounds__(NQ_THREADS, 1) moe_mxfp8_w13_native(NQ_W13_PARAMS) {
    nq_impl<PM_FMT_MXFP8, true>(NqArgs NQ_W13_ARGS);
}
extern "C" __global__ void __launch_bounds__(NQ_THREADS, 1) moe_mxfp8_w2_native(NQ_W2_PARAMS) {
    nq_impl<PM_FMT_MXFP8, false>(NqArgs NQ_W2_ARGS);
}

// Top-k sum of the native W2's BF16 per-slot partials (f32 accumulation in top-k order):
// out[t][:] = bf16(sum_k part[t * 8 + k][:]). 8 columns per thread; hidden % 8 == 0.
// Grid: (ceil(hidden / 8 / 128), m_tokens), block 128.
extern "C" __global__ void __launch_bounds__(128) moe_w2_reduce_bf16parts_prefill(
    const uint16_t* __restrict__ part, int hidden, uint16_t* __restrict__ out
) {
    int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int t = blockIdx.y;
    if (c >= hidden) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint4 v = *reinterpret_cast<const uint4*>(part + (size_t)(t * 8 + k) * hidden + c);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] += __uint_as_float(w[i] << 16);
            acc[2 * i + 1] += __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
    uint32_t o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = (uint32_t)f32_to_bf16(acc[2 * i]) | ((uint32_t)f32_to_bf16(acc[2 * i + 1]) << 16);
    *reinterpret_cast<uint4*>(out + (size_t)t * hidden + c) = make_uint4(o[0], o[1], o[2], o[3]);
}

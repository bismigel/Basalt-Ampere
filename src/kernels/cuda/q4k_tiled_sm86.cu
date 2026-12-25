// src/kernels/cuda/q4k_tiled_sm86.cu - Q4_K 16-row tiled decode for sm_86 (see q4k_tiled_sm86.hpp).
//
// Adapted from Strata's MIT-licensed sm_86 Muse Glimmer kernels (glimmer_tiled_sm86.cuh and the INT8 MMA
// helpers of glimmer_tc16.cuh):
// Copyright (c) 2026 Niko1221 and the Strata contributors. MIT License.
#include "basalt/kernels/q4k_tiled_sm86.hpp"

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

struct alignas(16) Q4KTiledChunk {
    uint4 meta[16];     // exact row 0..15 GGUF Q4_K 16-byte headers
    uint4 qs[4][32];    // pair j=0..3, lane g*4+tig -> {r0_lo, r0_hi, r1_lo, r1_hi}
};
static_assert(sizeof(Q4KTiledChunk) == 2304, "16 rows of Q4_K blocks must be 2304 bytes");

struct alignas(4) Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q8_1 block must be 36 bytes");

void check_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("q4k tiled: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t a0 = (int8_t) (a & 0xff), a1 = (int8_t) ((a >> 8) & 0xff);
    const int8_t a2 = (int8_t) ((a >> 16) & 0xff), a3 = (int8_t) ((a >> 24) & 0xff);
    const int8_t b0 = (int8_t) (b & 0xff), b1 = (int8_t) ((b >> 8) & 0xff);
    const int8_t b2 = (int8_t) ((b >> 16) & 0xff), b3 = (int8_t) ((b >> 24) & 0xff);
    return c + int(a0) * int(b0) + int(a1) * int(b1) + int(a2) * int(b2) + int(a3) * int(b3);
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

// Exact int32 -> float for the bounded int8 dot sums (|x| <= 2^22).
__device__ __forceinline__ float i32_to_f32(int32_t x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ void decode_k4_pair(uint32_t sc0, uint32_t sc1, uint32_t sc2, int j,
                                               float& s_lo, float& m_lo, float& s_hi, float& m_hi) {
    if (j < 2) {
        const uint32_t sh0 = uint32_t(j * 2) * 8u, sh1 = sh0 + 8u;
        s_lo = float((sc0 >> sh0) & 63u);
        m_lo = float((sc1 >> sh0) & 63u);
        s_hi = float((sc0 >> sh1) & 63u);
        m_hi = float((sc1 >> sh1) & 63u);
    } else {
        const uint32_t sh0 = uint32_t((j - 2) * 2) * 8u, sh1 = sh0 + 8u;
        const uint32_t b0 = (sc2 >> sh0) & 0xFFu, b1 = (sc2 >> sh1) & 0xFFu;
        s_lo = float((b0 & 0x0Fu) | (((sc0 >> (sh0 + 6u)) & 0x03u) << 4));
        m_lo = float((b0 >> 4) | (((sc1 >> (sh0 + 6u)) & 0x03u) << 4));
        s_hi = float((b1 & 0x0Fu) | (((sc0 >> (sh1 + 6u)) & 0x03u) << 4));
        m_hi = float((b1 >> 4) | (((sc1 >> (sh1 + 6u)) & 0x03u) << 4));
    }
}

__global__ void __launch_bounds__(32) repack_kernel(const uint8_t* __restrict__ src, Q4KTiledChunk* __restrict__ dst,
                                                    int n_in, int n_out) {
    const int chunks = n_in >> 8, n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = size_t(chunks) * 144u;
    const int tile = int(blockIdx.x), chunk = int(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = int(threadIdx.x), g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    Q4KTiledChunk& out = dst[size_t(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        out.meta[lane] = r < n_out
            ? *reinterpret_cast<const uint4*>(src + size_t(r) * rbytes + size_t(chunk) * 144u)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    const uint8_t* p0 = r0 < n_out ? src + size_t(r0) * rbytes + size_t(chunk) * 144u + 16u : nullptr;
    const uint8_t* p1 = r1 < n_out ? src + size_t(r1) * rbytes + size_t(chunk) * 144u + 16u : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 v;
        v.x = p0 ? *reinterpret_cast<const uint32_t*>(p0 + 32 * j + tig * 4) : 0u;
        v.y = p0 ? *reinterpret_cast<const uint32_t*>(p0 + 32 * j + 16 + tig * 4) : 0u;
        v.z = p1 ? *reinterpret_cast<const uint32_t*>(p1 + 32 * j + tig * 4) : 0u;
        v.w = p1 ? *reinterpret_cast<const uint32_t*>(p1 + 32 * j + 16 + tig * 4) : 0u;
        out.qs[j][lane] = v;
    }
}

__global__ void __launch_bounds__(32) unpack_kernel(const Q4KTiledChunk* __restrict__ src, uint8_t* __restrict__ dst,
                                                    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const size_t rbytes = size_t(chunks) * 144u;
    const int tile = int(blockIdx.x), chunk = int(blockIdx.y);
    if (tile >= ((n_out + 15) >> 4) || chunk >= chunks) return;
    const int lane = int(threadIdx.x), g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const Q4KTiledChunk& in = src[size_t(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) *reinterpret_cast<uint4*>(dst + size_t(r) * rbytes + size_t(chunk) * 144u) = in.meta[lane];
    }
    uint8_t* p0 = r0 < n_out ? dst + size_t(r0) * rbytes + size_t(chunk) * 144u + 16u : nullptr;
    uint8_t* p1 = r1 < n_out ? dst + size_t(r1) * rbytes + size_t(chunk) * 144u + 16u : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 v = in.qs[j][lane];
        if (p0) {
            *reinterpret_cast<uint32_t*>(p0 + 32 * j + tig * 4) = v.x;
            *reinterpret_cast<uint32_t*>(p0 + 32 * j + 16 + tig * 4) = v.y;
        }
        if (p1) {
            *reinterpret_cast<uint32_t*>(p1 + 32 * j + tig * 4) = v.z;
            *reinterpret_cast<uint32_t*>(p1 + 32 * j + 16 + tig * 4) = v.w;
        }
    }
}

template <int BN>
__device__ __forceinline__ void stage_act(const Q81Block* __restrict__ xq_tile, int chunk, int tid, int nthreads,
                                          int nb32, int t_cur, int8_t (&sxq)[BN][272], __half (&sdx)[8][BN],
                                          float (&sxs)[8][BN]) {
    for (int idx = tid; idx < BN * 8; idx += nthreads) {
        const int tk = idx >> 3, b = idx & 7;
        if (tk < t_cur) {
            const Q81Block& blk = xq_tile[size_t(tk) * nb32 + chunk * 8 + b];
            const half2 ds = __ldg(&blk.ds);
            sdx[b][tk] = __low2half(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            *reinterpret_cast<uint4*>(&sxq[tk][b * 32]) = make_uint4(x0, x1, x2, x3);
            *reinterpret_cast<uint4*>(&sxq[tk][b * 32 + 16]) = make_uint4(x4, x5, x6, x7);
            int qsum = dp4a(0x01010101, int(x0), 0);
            qsum = dp4a(0x01010101, int(x1), qsum);
            qsum = dp4a(0x01010101, int(x2), qsum);
            qsum = dp4a(0x01010101, int(x3), qsum);
            qsum = dp4a(0x01010101, int(x4), qsum);
            qsum = dp4a(0x01010101, int(x5), qsum);
            qsum = dp4a(0x01010101, int(x6), qsum);
            qsum = dp4a(0x01010101, int(x7), qsum);
            sxs[b][tk] = __low2float(ds) * float(qsum);
        } else {
            sdx[b][tk] = __float2half(0.0f);
            sxs[b][tk] = 0.0f;
            *reinterpret_cast<uint4*>(&sxq[tk][b * 32]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sxq[tk][b * 32 + 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int NTILES>
__device__ __forceinline__ void chunk_mma(const Q4KTiledChunk& wc, const int8_t (&sxq)[NTILES * 8][272],
                                          const __half (&sdx)[8][NTILES * 8], const float (&sxs)[8][NTILES * 8],
                                          float (&acc)[NTILES][4], int g, int tig) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint4 m0v = __ldg(&wc.meta[g]);
    const uint4 m1v = __ldg(&wc.meta[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
    const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
    const float d0 = __low2float(dm0), dm0_f = __high2float(dm0);
    const float d1 = __low2float(dm1), dm1_f = __high2float(dm1);
    const int lane = (g << 2) + tig;
    uint4 q_cur = __ldg(&wc.qs[0][lane]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 q_nxt;
        if (j < 3) q_nxt = __ldg(&wc.qs[j + 1][lane]);
        float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
        decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
        decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);
        {
            const int b = 2 * j;
            const float ds0 = d0 * s0_lo, ms0 = dm0_f * mn0_lo;
            const float ds1 = d1 * s1_lo, ms1 = dm1_f * mn1_lo;
            const uint32_t a0 = q_cur.x & 0x0F0F0F0Fu, a2 = q_cur.y & 0x0F0F0F0Fu;
            const uint32_t a1 = q_cur.z & 0x0F0F0F0Fu, a3 = q_cur.w & 0x0F0F0F0Fu;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const float2 xsv = *reinterpret_cast<const float2*>(&sxs[b][t0]);
                acc[nt][0] = fmaf(ds0 * dx0, i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * dx1, i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * dx0, i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * dx1, i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[nt][3]));
            }
        }
        {
            const int b = 2 * j + 1;
            const float ds0 = d0 * s0_hi, ms0 = dm0_f * mn0_hi;
            const float ds1 = d1 * s1_hi, ms1 = dm1_f * mn1_hi;
            const uint32_t a0 = (q_cur.x >> 4) & 0x0F0F0F0Fu, a2 = (q_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = (q_cur.z >> 4) & 0x0F0F0F0Fu, a3 = (q_cur.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const float2 xsv = *reinterpret_cast<const float2*>(&sxs[b][t0]);
                acc[nt][0] = fmaf(ds0 * dx0, i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * dx1, i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * dx0, i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * dx1, i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[nt][3]));
            }
        }
        if (j < 3) q_cur = q_nxt;
    }
#else
    (void) wc; (void) sxq; (void) sdx; (void) sxs; (void) acc; (void) g; (void) tig;
#endif
}

// T <= 3: the same exact per-32-value dot and FP32 fma chain as chunk_mma, but with DP4A instead of
// m16n8k32 (which computes 8 columns where T=1 needs one) and without staging activations through shared memory.
// The four tig lanes' int32 partial dots are summed before the fma, so every output bit matches the MMA kernels
// for the same shape and window width.
__device__ __forceinline__ void q4k_tiled_chunk_dp4a_same_order(
    const Q4KTiledChunk& wc, const Q81Block* __restrict__ xq_chunk,
    float& acc0, float& acc1, int g, int tig) {
    const uint4 m0v = __ldg(&wc.meta[g]);
    const uint4 m1v = __ldg(&wc.meta[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
    const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
    const float d0 = __low2float(dm0), dm0_f = __high2float(dm0);
    const float d1 = __low2float(dm1), dm1_f = __high2float(dm1);
    const int lane = (g << 2) + tig;
    auto sub = [&](int b, uint32_t r0a, uint32_t r0b, uint32_t r1a, uint32_t r1b,
                   float s0, float mn0, float s1, float mn1) {
        const Q81Block& bx = xq_chunk[b];
        const half2 ds = __ldg(&bx.ds);
        const float dx = __low2float(ds);
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(bx.qs);
        const uint32_t x0 = __ldg(xw + tig);
        const uint32_t x1 = __ldg(xw + 4 + tig);
        int dp0 = dp4a(int(r0a), int(x0), 0);
        dp0 = dp4a(int(r0b), int(x1), dp0);
        int dp1 = dp4a(int(r1a), int(x0), 0);
        dp1 = dp4a(int(r1b), int(x1), dp1);
        int qs = dp4a(0x01010101, int(x0), 0);
        qs = dp4a(0x01010101, int(x1), qs);
        dp0 += __shfl_xor_sync(0xffffffffu, dp0, 2);
        dp0 += __shfl_xor_sync(0xffffffffu, dp0, 1);
        dp1 += __shfl_xor_sync(0xffffffffu, dp1, 2);
        dp1 += __shfl_xor_sync(0xffffffffu, dp1, 1);
        qs += __shfl_xor_sync(0xffffffffu, qs, 2);
        qs += __shfl_xor_sync(0xffffffffu, qs, 1);
        const float xsv = dx * float(qs);
        acc0 = fmaf(d0 * s0 * dx, i32_to_f32(dp0), fmaf(-dm0_f * mn0, xsv, acc0));
        acc1 = fmaf(d1 * s1 * dx, i32_to_f32(dp1), fmaf(-dm1_f * mn1, xsv, acc1));
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 q = __ldg(&wc.qs[j][lane]);
        float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
        decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
        decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);
        constexpr uint32_t kMask = 0x0F0F0F0Fu;
        sub(2 * j, q.x & kMask, q.y & kMask, q.z & kMask, q.w & kMask,
            s0_lo, mn0_lo, s1_lo, mn1_lo);
        sub(2 * j + 1, (q.x >> 4) & kMask, (q.y >> 4) & kMask, (q.z >> 4) & kMask, (q.w >> 4) & kMask,
            s0_hi, mn0_hi, s1_hi, mn1_hi);
    }
}

template <int NTILE_M, int NW_K>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) tiled_gemv_intra_kernel(
    const Q4KTiledChunk* __restrict__ weights, float* __restrict__ y,
    const Q81Block* __restrict__ xq, int n_in, int n_out) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K, wm = warp / NW_K;
    const int n_tiles = n_out >> 4;
    const int tile = int(blockIdx.x) * NTILE_M + wm;
    const bool tile_ok = tile < n_tiles;
    const int chunks = n_in >> 8;
    const Q4KTiledChunk* w_tile = tile_ok ? weights + size_t(tile) * chunks : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (tile_ok) {
        for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
            const int chunk = chunk_base + wk;
            if (chunk < chunks)
                q4k_tiled_chunk_dp4a_same_order(w_tile[chunk], xq + chunk * 8, acc0, acc1, g, tig);
        }
    }
    if constexpr (NW_K == 1) {
        if (tile_ok && tig == 0) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
            y[r0] = acc0;
            y[r1] = acc1;
        }
    } else {
        __shared__ float sred[NTILE_M][NW_K][16];
        if (tile_ok && tig == 0) {
            sred[wm][wk][g] = acc0;
            sred[wm][wk][g + 8] = acc1;
        }
        __syncthreads();
        const int tot = NTILE_M * 16;
        for (int idx = tid; idx < tot; idx += NTILE_M * NW_K * 32) {
            const int tm = idx >> 4, lr = idx & 15;
            const int gtile = int(blockIdx.x) * NTILE_M + tm;
            if (gtile < n_tiles) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < NW_K; ++k) sum += sred[tm][k][lr];
                y[gtile * 16 + lr] = sum;
            }
        }
    }
}

template <int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) tiled_intra_sk_kernel(
    const Q4KTiledChunk* __restrict__ weights, float* __restrict__ y,
    const Q81Block* __restrict__ xq, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    const int t_base = int(blockIdx.y) * BN;
    if (t_base >= T) return;
    const int T_cur = min(BN, T - t_base);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K, wm = warp / NW_K;
    const int n_tiles = n_out >> 4;
    const int gt = int(blockIdx.x) * NTILE_M + wm;
    const bool tile_ok = gt < n_tiles;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const Q81Block* const xq_tile = xq + size_t(t_base) * nb32;

    __shared__ union {
        struct {
            alignas(16) int8_t sxq[NW_K][BN][272];
            alignas(16) __half sdx[NW_K][8][BN];
            alignas(16) float sxs[NW_K][8][BN];
        } act;
        float red[NTILE_M][NW_K][BN][17];
    } u;

    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = tile_ok ? weights + size_t(gt) * chunks : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;
    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks)
            stage_act<BN>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                          u.act.sxq[wk], u.act.sdx[wk], u.act.sxs[wk]);
        __syncthreads();
        if (tile_ok && chunk < chunks)
            chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], u.act.sxs[wk], acc, g, tig);
        __syncthreads();
    }
    if (tile_ok) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            u.red[wm][wk][t0][g] = acc[nt][0];
            u.red[wm][wk][t0 + 1][g] = acc[nt][1];
            u.red[wm][wk][t0][8 + g] = acc[nt][2];
            u.red[wm][wk][t0 + 1][8 + g] = acc[nt][3];
        }
    }
    __syncthreads();
    const int tot = NTILE_M * T_cur * 16;
    for (int idx = tid; idx < tot; idx += NTHREADS) {
        const int lr = idx & 15;
        const int tmp = idx >> 4;
        const int tk = tmp % T_cur;
        const int tm = tmp / T_cur;
        const int gtile = int(blockIdx.x) * NTILE_M + tm;
        const int lrow = gtile * 16 + lr;
        if (gtile < n_tiles && lrow < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < NW_K; ++k) sum += u.red[tm][k][tk][lr];
            y[(size_t(t_base) + tk) * n_out + lrow] = sum;
        }
    }
#else
    (void) weights; (void) y; (void) xq; (void) n_in; (void) n_out; (void) T;
#endif
}

// Up to four tiled matrices in one grid: output tiles are numbered consecutively across the matrices, so a CTA's
// tiles can belong to different matrices. Every tile keeps the same per-chunk and per-K-slice accumulation order as
// q4k_tiled_mmvq's intra-CTA split path (NW_K = 4), making each output bitwise equal to its own call.
struct Q4KTiledMultiArgs {
    const Q4KTiledChunk* w[4];
    float* y[4];
    int n_out[4];
    int n_mats;
    int n_in;
    int T;
};

__device__ __forceinline__ bool map_tiled_multi_tile(const Q4KTiledMultiArgs& a, int gt, int& mi, int& ltile) {
    int base = 0;
    for (int m = 0; m < a.n_mats; ++m) {
        const int cnt = a.n_out[m] >> 4;
        if (gt < base + cnt) {
            mi = m;
            ltile = gt - base;
            return true;
        }
        base += cnt;
    }
    return false;
}

template <int NTILE_M, int NW_K>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) tiled_multi_gemv_intra_kernel(
    Q4KTiledMultiArgs a, const Q81Block* __restrict__ xq) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K, wm = warp / NW_K;
    const int gt = int(blockIdx.x) * NTILE_M + wm;
    int mi = -1, ltile = 0;
    const bool tile_ok = map_tiled_multi_tile(a, gt, mi, ltile);
    const int chunks = a.n_in >> 8;
    const Q4KTiledChunk* w_tile = tile_ok ? a.w[mi] + size_t(ltile) * chunks : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (tile_ok) {
        for (int chunk = wk; chunk < chunks; chunk += NW_K)
            q4k_tiled_chunk_dp4a_same_order(w_tile[chunk], xq + chunk * 8, acc0, acc1, g, tig);
    }
    __shared__ float sred[NTILE_M][NW_K][16];
    if (tile_ok && tig == 0) {
        sred[wm][wk][g] = acc0;
        sred[wm][wk][g + 8] = acc1;
    }
    __syncthreads();
    const int tot = NTILE_M * 16;
    for (int idx = tid; idx < tot; idx += NTILE_M * NW_K * 32) {
        const int tm = idx >> 4, lr = idx & 15;
        int mi2 = -1, ltile2 = 0;
        if (!map_tiled_multi_tile(a, int(blockIdx.x) * NTILE_M + tm, mi2, ltile2)) continue;
        const int r = ltile2 * 16 + lr;
        if (r < a.n_out[mi2]) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < NW_K; ++k) sum += sred[tm][k][lr];
            a.y[mi2][r] = sum;
        }
    }
}

template <int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) tiled_multi_intra_sk_kernel(
    Q4KTiledMultiArgs a, const Q81Block* __restrict__ xq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    const int t_base = int(blockIdx.y) * BN;
    if (t_base >= a.T) return;
    const int T_cur = min(BN, a.T - t_base);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K, wm = warp / NW_K;
    const int gt = int(blockIdx.x) * NTILE_M + wm;
    int mi = -1, ltile = 0;
    const bool tile_ok = map_tiled_multi_tile(a, gt, mi, ltile);
    const int chunks = a.n_in >> 8, nb32 = a.n_in >> 5;
    const Q81Block* const xq_tile = xq + size_t(t_base) * nb32;
    __shared__ union {
        struct {
            alignas(16) int8_t sxq[NW_K][BN][272];
            alignas(16) __half sdx[NW_K][8][BN];
            alignas(16) float sxs[NW_K][8][BN];
        } act;
        float red[NTILE_M][NW_K][BN][17];
    } u;
    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = tile_ok ? a.w[mi] + size_t(ltile) * chunks : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;
    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks)
            stage_act<BN>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                          u.act.sxq[wk], u.act.sdx[wk], u.act.sxs[wk]);
        __syncthreads();
        if (tile_ok && chunk < chunks)
            chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], u.act.sxs[wk], acc, g, tig);
        __syncthreads();
    }
    if (tile_ok) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            u.red[wm][wk][t0][g] = acc[nt][0];
            u.red[wm][wk][t0 + 1][g] = acc[nt][1];
            u.red[wm][wk][t0][8 + g] = acc[nt][2];
            u.red[wm][wk][t0 + 1][8 + g] = acc[nt][3];
        }
    }
    __syncthreads();
    const int tot = NTILE_M * T_cur * 16;
    for (int idx = tid; idx < tot; idx += NTHREADS) {
        const int lr = idx & 15;
        const int tmp = idx >> 4;
        const int tk = tmp % T_cur;
        const int tm = tmp / T_cur;
        int mi2 = -1, ltile2 = 0;
        if (!map_tiled_multi_tile(a, int(blockIdx.x) * NTILE_M + tm, mi2, ltile2)) continue;
        const int lrow = ltile2 * 16 + lr;
        if (lrow < a.n_out[mi2]) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < NW_K; ++k) sum += u.red[tm][k][tk][lr];
            a.y[mi2][size_t(t_base + tk) * a.n_out[mi2] + lrow] = sum;
        }
    }
#else
    (void) a; (void) xq;
#endif
}

// Fused gate + up + SwiGLU -> Q8_1 for two tiled matrices of the same shape. Each warp owns one 16-row tile of either
// gate or up; all four warps share the staged activation. Accumulation over the K chunks is sequential, matching the
// direct large-N tiled path's order, and each output row's BF16-rounded SwiGLU is quantized with q8_1_store's exact
// arithmetic, matching swiglu_bf16 + quantize_q8_1_rows bit for bit.
template <int NTILES>
__global__ void __launch_bounds__(128) tiled_ffn_gu_q8_kernel(
    const Q4KTiledChunk* __restrict__ wg, const Q4KTiledChunk* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ yq, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = NTILES * 8;
    const int t_base = int(blockIdx.y) * BN;
    if (t_base >= T) return;
    const int T_cur = min(BN, T - t_base);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int is_u = warp >> 1;      // 0 = gate, 1 = up
    const int half16 = warp & 1;     // 0 = rows 0..15, 1 = rows 16..31
    const int tile = int(blockIdx.x) * 2 + half16;
    const Q81Block* const xq_tile = xq + size_t(t_base) * nb32;
    __shared__ union {
        struct {
            alignas(16) int8_t sxq[BN][272];
            alignas(16) __half sdx[8][BN];
            alignas(16) float sxs[8][BN];
        } act;
        float gu[2][BN][32];
    } u;
    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = (is_u ? wu : wg) + size_t(tile) * chunks;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act<BN>(xq_tile, chunk, tid, 128, nb32, T_cur, u.act.sxq, u.act.sdx, u.act.sxs);
        __syncthreads();
        chunk_mma<NTILES>(w_tile[chunk], u.act.sxq, u.act.sdx, u.act.sxs, acc, g, tig);
        __syncthreads();
    }
    const int lr0 = half16 * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        u.gu[is_u][t0][lr0] = acc[nt][0];
        u.gu[is_u][t0 + 1][lr0] = acc[nt][1];
        u.gu[is_u][t0][lr1] = acc[nt][2];
        u.gu[is_u][t0 + 1][lr1] = acc[nt][3];
    }
    __syncthreads();
    const int nb_out = n_out >> 5;
    for (int tk = warp; tk < T_cur; tk += 4) {
        const float gv = u.gu[0][tk][lane];
        const float uv = u.gu[1][tk][lane];
        const float v_raw = (gv / (1.0f + expf(-gv))) * uv;
        const float v = __bfloat162float(__float2bfloat16_rn(v_raw));
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(v, d, amax);
        Q81Block* dst = yq + size_t(t_base + tk) * nb_out + blockIdx.x;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = q8_1_ds(d, sum);
    }
#else
    (void) wg; (void) wu; (void) xq; (void) yq; (void) n_in; (void) n_out; (void) T;
#endif
}

template <int NTILES>
__global__ void __launch_bounds__(128) tiled_tc_kernel(const Q4KTiledChunk* __restrict__ weights,
                                                       const Q81Block* __restrict__ xq, float* __restrict__ y,
                                                       int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = NTILES * 8;
    const int t_base = int(blockIdx.y) * BN;
    if (t_base >= T) return;
    const int T_cur = min(BN, T - t_base);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * 4 + warp;
    const bool tile_ok = tile < n_tiles;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const Q81Block* const xq_tile = xq + size_t(t_base) * nb32;
    float* const y_tile = y + size_t(t_base) * n_out;

    __shared__ alignas(16) int8_t sxq[BN][272];
    __shared__ alignas(16) __half sdx[8][BN];
    __shared__ alignas(16) float sxs[8][BN];
    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = weights + size_t(tile_ok ? tile : 0) * chunks;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act<BN>(xq_tile, chunk, tid, 128, nb32, T_cur, sxq, sdx, sxs);
        __syncthreads();
        if (tile_ok) chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, sxs, acc, g, tig);
        __syncthreads();
    }
    if (!tile_ok) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (r0 < n_out) {
            if (t0 < T_cur) y_tile[size_t(t0) * n_out + r0] = acc[nt][0];
            if (t1 < T_cur) y_tile[size_t(t1) * n_out + r0] = acc[nt][1];
        }
        if (r1 < n_out) {
            if (t0 < T_cur) y_tile[size_t(t0) * n_out + r1] = acc[nt][2];
            if (t1 < T_cur) y_tile[size_t(t1) * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// Medium-N large-K split-K (Strata's k_q4k_tiled_tc<..., true>): each split holds a contiguous chunk range; the
// reduction sums the splits in order. The split count and chunk ranges depend only on the shape, so every row's bits
// are the same at every T.
template <int NTILES>
__global__ void __launch_bounds__(128) tiled_tc_splitk_kernel(const Q4KTiledChunk* __restrict__ weights,
                                                             const Q81Block* __restrict__ xq, float* __restrict__ part,
                                                             int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = NTILES * 8;
    const int t_base = int(blockIdx.z) * BN;
    if (t_base >= T) return;
    const int T_cur = min(BN, T - t_base);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * 4 + warp;
    const bool tile_ok = tile < n_tiles;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int sk = int(blockIdx.y);
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per, c1 = min(chunks, c0 + c_per);
    const Q81Block* const xq_tile = xq + size_t(t_base) * nb32;
    float* const y_tile = part + (size_t(sk) * T + t_base) * n_out;
    if (c0 >= c1) {
        if (tile_ok) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                if (r0 < n_out) {
                    if (t0 < T_cur) y_tile[size_t(t0) * n_out + r0] = 0.0f;
                    if (t1 < T_cur) y_tile[size_t(t1) * n_out + r0] = 0.0f;
                }
                if (r1 < n_out) {
                    if (t0 < T_cur) y_tile[size_t(t0) * n_out + r1] = 0.0f;
                    if (t1 < T_cur) y_tile[size_t(t1) * n_out + r1] = 0.0f;
                }
            }
        }
        return;
    }
    __shared__ alignas(16) int8_t sxq[BN][272];
    __shared__ alignas(16) __half sdx[8][BN];
    __shared__ alignas(16) float sxs[8][BN];
    float acc[NTILES][4] = {};
    const Q4KTiledChunk* const w_tile = weights + size_t(tile_ok ? tile : 0) * chunks;
    for (int chunk = c0; chunk < c1; ++chunk) {
        stage_act<BN>(xq_tile, chunk, tid, 128, nb32, T_cur, sxq, sdx, sxs);
        __syncthreads();
        if (tile_ok) chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, sxs, acc, g, tig);
        __syncthreads();
    }
    if (!tile_ok) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (r0 < n_out) {
            if (t0 < T_cur) y_tile[size_t(t0) * n_out + r0] = acc[nt][0];
            if (t1 < T_cur) y_tile[size_t(t1) * n_out + r0] = acc[nt][1];
        }
        if (r1 < n_out) {
            if (t0 < T_cur) y_tile[size_t(t0) * n_out + r1] = acc[nt][2];
            if (t1 < T_cur) y_tile[size_t(t1) * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) part; (void) n_in; (void) n_out; (void) T; (void) num_splits;
#endif
}

__global__ void __launch_bounds__(256) tiled_splitk_reduce_kernel(const float* __restrict__ part, float* __restrict__ y,
                                                                   int n, int splits) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    float sum = 0.0f;
    const size_t stride = (size_t) n;
    for (int k = 0; k < splits; ++k) sum += part[size_t(k) * stride + i];
    y[i] = sum;
}

void validate_shape(int K, int N) {
    if (K <= 0 || N <= 0 || K % 256 != 0 || N % 16 != 0)
        throw std::invalid_argument("q4k tiled: shape needs K > 0 multiple of 256 and N > 0 multiple of 16");
}

}  // namespace

bool q4k_tiled_supported() {
    if (!q4k_tiled_compiled()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return major == 8 && minor == 6;
}

void q4k_tiled_repack(const void* src, void* dst, int K, int N, void* stream) {
    validate_shape(K, N);
    if (!src || !dst) throw std::invalid_argument("q4k tiled: null pointer");
    const dim3 grid(unsigned(N >> 4), unsigned(K >> 8));
    repack_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(src), static_cast<Q4KTiledChunk*>(dst), K, N);
    check_launch("repack");
}

void q4k_tiled_unpack(const void* src, void* dst, int K, int N, void* stream) {
    validate_shape(K, N);
    if (!src || !dst) throw std::invalid_argument("q4k tiled: null pointer");
    const dim3 grid(unsigned((N + 15) >> 4), unsigned(K >> 8));
    unpack_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(static_cast<const Q4KTiledChunk*>(src), static_cast<uint8_t*>(dst), K, N);
    check_launch("unpack");
}

void q4k_tiled_mmvq(const void* weights, const void* x_q8_1, float* y, int K, int N, int T, void* stream) {
    validate_shape(K, N);
    if (!weights || !x_q8_1 || !y || T <= 0) throw std::invalid_argument("q4k tiled: bad arguments");
    const auto* wt = static_cast<const Q4KTiledChunk*>(weights);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    const int chunks = K >> 8;
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned gy = unsigned((T + 15) / 16);
    // Every kernel shape keeps the same K-split count across T (NW_K = 4 for N <= 10240 with at least two chunks,
    // NW_K = 1 in sequence otherwise), so a row's FP32 accumulation order is bitwise identical at every window width.
    if (T <= 3) {
        const int nb32 = K >> 5;
        for (int t = 0; t < T; ++t) {
            const Q81Block* xt = xq + size_t(t) * nb32;
            float* yt = y + size_t(t) * N;
            if (N <= 10240 && chunks >= 2) {
                if (N <= 1536) {
                    const unsigned gx = unsigned((N + 15) / 16);
                    tiled_gemv_intra_kernel<1, 4><<<gx, 128, 0, s>>>(wt, yt, xt, K, N);
                } else {
                    const unsigned gx = unsigned((N + 31) / 32);
                    tiled_gemv_intra_kernel<2, 4><<<gx, 256, 0, s>>>(wt, yt, xt, K, N);
                }
            } else {
                const unsigned gx = unsigned((N + 63) / 64);
                tiled_gemv_intra_kernel<4, 1><<<gx, 128, 0, s>>>(wt, yt, xt, K, N);
            }
        }
    } else if (N <= 10240 && chunks >= 2) {
        if (N <= 1536) {
            const unsigned gx = unsigned((N + 15) / 16);
            if (T <= 8) tiled_intra_sk_kernel<1, 4, 1><<<dim3(gx, 1), 128, 0, s>>>(wt, y, xq, K, N, T);
            else tiled_intra_sk_kernel<1, 4, 2><<<dim3(gx, gy), 128, 0, s>>>(wt, y, xq, K, N, T);
        } else {
            const unsigned gx = unsigned((N + 31) / 32);
            if (T <= 8) tiled_intra_sk_kernel<2, 4, 1><<<dim3(gx, 1), 256, 0, s>>>(wt, y, xq, K, N, T);
            else tiled_intra_sk_kernel<2, 4, 2><<<dim3(gx, gy), 256, 0, s>>>(wt, y, xq, K, N, T);
        }
    } else if (T <= 8) {
        const unsigned gx = unsigned((N + 63) / 64);
        tiled_tc_kernel<1><<<dim3(gx, 1), 128, 0, s>>>(wt, xq, y, K, N, T);
    } else {
        const unsigned gx = unsigned((N + 63) / 64);
        tiled_tc_kernel<2><<<dim3(gx, gy), 128, 0, s>>>(wt, xq, y, K, N, T);
    }
    check_launch("mmvq");
}

void q4k_tiled_mmvq_splitk(const void* weights, const void* x_q8_1, float* y, int K, int N, int T,
                           float* partial, std::size_t partial_floats, void* stream) {
    validate_shape(K, N);
    if (!weights || !x_q8_1 || !y || T <= 0) throw std::invalid_argument("q4k tiled: bad arguments");
    const int chunks = K >> 8;
    // The split count and chunk ranges depend only on the shape (max rows 64 keeps every T bitwise equal).
    if (N <= 8192 && chunks >= 48 && partial != nullptr && (N & 3) == 0 && T > 0 &&
        partial_floats >= (size_t) 5 * 64 * (size_t) N) {
        constexpr int sk = 5;
        {
            const auto* wt = static_cast<const Q4KTiledChunk*>(weights);
            const auto* xq = static_cast<const Q81Block*>(x_q8_1);
            const cudaStream_t s = (cudaStream_t) stream;
            const unsigned gx = unsigned((N + 63) / 64);
            const unsigned gy = unsigned((T + 15) / 16);
            if (T <= 8) tiled_tc_splitk_kernel<1><<<dim3(gx, unsigned(sk), 1), 128, 0, s>>>(wt, xq, partial, K, N, T, sk);
            else tiled_tc_splitk_kernel<2><<<dim3(gx, unsigned(sk), gy), 128, 0, s>>>(wt, xq, partial, K, N, T, sk);
            const int total = T * N;
            tiled_splitk_reduce_kernel<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(partial, y, total, sk);
            check_launch("mmvq splitk");
            return;
        }
    }
    q4k_tiled_mmvq(weights, x_q8_1, y, K, N, T, stream);
}

void q4k_tiled_mmvq_multi(const Q4KTiledMat* mats, int n_mats, const void* x_q8_1, int K, int T, void* stream) {
    if (!mats || n_mats < 1 || n_mats > 4 || !x_q8_1 || T <= 0) throw std::invalid_argument("q4k tiled multi: bad arguments");
    if (K <= 0 || K % 256 != 0) throw std::invalid_argument("q4k tiled multi: shape needs K > 0 multiple of 256");
    int total_tiles = 0;
    bool combined = K >= 512;
    for (int i = 0; i < n_mats; ++i) {
        if (!mats[i].w || !mats[i].y || mats[i].n_out <= 0) throw std::invalid_argument("q4k tiled multi: bad matrix");
        validate_shape(K, mats[i].n_out);
        combined = combined && mats[i].n_out <= 10240;
        total_tiles += mats[i].n_out >> 4;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (!combined) {
        for (int i = 0; i < n_mats; ++i) q4k_tiled_mmvq(mats[i].w, x_q8_1, mats[i].y, K, mats[i].n_out, T, stream);
        return;
    }
    Q4KTiledMultiArgs args{};
    for (int i = 0; i < n_mats; ++i) {
        args.w[i] = static_cast<const Q4KTiledChunk*>(mats[i].w);
        args.y[i] = mats[i].y;
        args.n_out[i] = mats[i].n_out;
    }
    args.n_mats = n_mats;
    args.n_in = K;
    args.T = T;
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    const unsigned gx = unsigned((total_tiles + 3) / 4);
    if (T <= 3) {
        const int nb32 = K >> 5;
        for (int t = 0; t < T; ++t) {
            Q4KTiledMultiArgs row = args;
            for (int i = 0; i < n_mats; ++i) row.y[i] = mats[i].y + size_t(t) * mats[i].n_out;
            tiled_multi_gemv_intra_kernel<4, 2><<<gx, 256, 0, s>>>(row, xq + size_t(t) * nb32);
        }
    } else {
        const unsigned gy = unsigned((T + 15) / 16);
        if (T <= 8) tiled_multi_intra_sk_kernel<4, 2, 1><<<dim3(gx, 1), 256, 0, s>>>(args, xq);
        else tiled_multi_intra_sk_kernel<4, 2, 2><<<dim3(gx, gy), 256, 0, s>>>(args, xq);
    }
    check_launch("multi mmvq");
}

void q4k_tiled_ffn_gu_q8(const void* gate, const void* up, const void* x_q8_1, void* y_q8_1,
                         int K, int N, int T, void* stream) {
    if (!gate || !up || !x_q8_1 || !y_q8_1 || T <= 0) throw std::invalid_argument("q4k tiled ffn: bad arguments");
    if (K <= 0 || K % 256 != 0 || N <= 0 || N % 32 != 0)
        throw std::invalid_argument("q4k tiled ffn: shape needs K a multiple of 256 and N a multiple of 32");
    const auto* wg = static_cast<const Q4KTiledChunk*>(gate);
    const auto* wu = static_cast<const Q4KTiledChunk*>(up);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    auto* yq = static_cast<Q81Block*>(y_q8_1);
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned gx = unsigned(N / 32), gy = unsigned((T + 15) / 16);
    if (T <= 8) tiled_ffn_gu_q8_kernel<1><<<dim3(gx, 1), 128, 0, s>>>(wg, wu, xq, yq, K, N, T);
    else tiled_ffn_gu_q8_kernel<2><<<dim3(gx, gy), 128, 0, s>>>(wg, wu, xq, yq, K, N, T);
    check_launch("ffn gu q8");
}

}  // namespace basalt::kernels

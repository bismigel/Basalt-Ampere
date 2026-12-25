// tests/kernels/q4k_tiled_sm86_parity.cpp - the sm_86 tiled Q4_K decode kernel: repack is lossless, every
// row matches the existing MMVQ product within rounding and every column is bitwise equal at every window width.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q4k_tiled_sm86.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

int main(int argc, char** argv) {
    if (!bk::q4k_tiled_supported()) {
        std::printf("q4k_tiled_parity: no sm_86 device\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    const int K = 512, N = 64;   // 2 blocks per row, four 16-row tiles
    const int Tmax = 17;
    const size_t wbytes = bk::q4k_tiled_bytes(K, N);
    std::mt19937 rng(9);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = uint8_t(rng() & 0xffu);
    // finite fp16 scales (dm in the first 4 bytes of each 144-byte block): 2^-10..2^-5
    auto sane_half = [&]() {
        const uint32_t r = rng();
        return uint16_t(((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
    };
    for (int row = 0; row < N; ++row)
        for (int blk = 0; blk < K / 256; ++blk) {
            uint8_t* p = w.data() + (size_t(row) * (K / 256) + blk) * 144;
            for (int s = 0; s < 2; ++s) {
                const uint16_t h = sane_half();
                std::memcpy(p + 2 * s, &h, 2);
            }
        }
    std::vector<float> x((size_t) Tmax * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int k = 0; k < K; ++k) {
        const float v = nd(rng);
        for (int t = 0; t < Tmax; ++t) x[(size_t) t * K + k] = v;
    }

    void *dw = nullptr, *dt = nullptr, *dq = nullptr;
    float *dy_old = nullptr, *dy_new = nullptr, *dw_f32 = nullptr;
    cudaMalloc(&dw, wbytes); cudaMalloc(&dt, wbytes);
    cudaMalloc(&dq, bk::native_q8_1_bytes(K, Tmax));
    cudaMalloc(&dy_old, (size_t) Tmax * N * 4);
    cudaMalloc(&dy_new, (size_t) Tmax * N * 4);
    cudaMalloc(&dw_f32, (size_t) N * K * 4);
    cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemset(dt, 0, wbytes);
    bk::q4k_tiled_repack(dw, dt, K, N, stream);
    void* dback = nullptr; cudaMalloc(&dback, wbytes);
    bk::q4k_tiled_unpack(dt, dback, K, N, stream);
    cudaStreamSynchronize(stream);
    std::vector<uint8_t> back(wbytes);
    cudaMemcpy(back.data(), dback, wbytes, cudaMemcpyDeviceToHost);
    check(back == w, "repack, unpack are byte-identical");

    float *dx = nullptr; cudaMalloc(&dx, x.size() * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    bk::native_quantize_q8_1(dx, dq, K, Tmax, stream);
    cudaStreamSynchronize(stream);
    // reference dequantized weights on the host, using the existing validated f32 dequantizer
    bk::dequant_f32(12, dw, 0, N, K, dw_f32, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> wf((size_t) N * K);
    cudaMemcpy(wf.data(), dw_f32, wf.size() * 4, cudaMemcpyDeviceToHost);
    // Q8_1 blocks for the CPU double dot (36 bytes each: half2 ds, int8 qs[32])
    std::vector<uint8_t> xqh((size_t) Tmax * (K / 32) * 36);
    cudaMemcpy(xqh.data(), dq, xqh.size(), cudaMemcpyDeviceToHost);
    auto q8_val = [&](int t, int k) {
        const uint8_t* b = xqh.data() + ((size_t) t * (K / 32) + k / 32) * 36;
        uint16_t dsraw; std::memcpy(&dsraw, b, 2);
        const float d = __half2float(*reinterpret_cast<const __half*>(&dsraw));
        return d * float(reinterpret_cast<const int8_t*>(b + 4)[k % 32]);
    };

    // Compare the tiled product with the existing row-major MMVQ and the CPU double reference at T = 1..17.
    double max_old_abs = 0, max_old_rel = 0, max_cpu_abs = 0, max_cpu_rel = 0;
    bool bitwise_t = true;
    std::vector<float> base;
    for (int T = 1; T <= Tmax; ++T) {
        bk::q4k_tiled_mmvq(dt, dq, dy_new, K, N, T, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> got((size_t) T * N), old((size_t) T * N);
        cudaMemcpy(got.data(), dy_new, got.size() * 4, cudaMemcpyDeviceToHost);
        if (T == 1) base = got;
        if (T == 1) {
            for (int j = 0; j < (int) N; ++j) {
                const double ref = [&] {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += double(wf[(size_t) j * K + k]) * double(q8_val(0, k));
                    return s;
                }();
                max_cpu_abs = std::max(max_cpu_abs, std::abs(double(got[j]) - ref));
                if (std::abs(ref) > 1e-9) max_cpu_rel = std::max(max_cpu_rel, std::abs(double(got[j]) - ref) / std::abs(ref));
            }
        }
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < N; ++j) {
                uint32_t a, b; std::memcpy(&a, &got[(size_t) t * N + j], 4);
                std::memcpy(&b, &base[j], 4);
                if (a != b) bitwise_t = false;
            }
        bk::native_mmvq(12, dw, dq, dy_old, K, N, T, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(old.data(), dy_old, old.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < N; ++j) {
                const double a = got[(size_t) t * N + j], b = old[(size_t) t * N + j];
                max_old_abs = std::max(max_old_abs, std::abs(a - b));
                if (std::abs(b) > 1e-9) max_old_rel = std::max(max_old_rel, std::abs(a - b) / std::abs(b));
            }
    }
    std::printf("  tiled vs existing MMVQ: max abs %.3g, max rel %.3g; vs CPU double: max abs %.3g, max rel %.3g\n",
                max_old_abs, max_old_rel, max_cpu_abs, max_cpu_rel);
    check(max_old_abs < 0.05 && max_old_rel < 0.02, "tiled matches existing MMVQ within rounding");
    check(max_cpu_abs < 0.05 && max_cpu_rel < 0.02, "tiled matches CPU double reference");
    check(bitwise_t, "each row is bitwise equal at every window width T=1..17");

    // Distinct tokens: a column at T=4 must be bitwise the same as that token run alone at T=1.
    {
        std::vector<float> xd(4 * K);
        std::normal_distribution<float> nd2(0.f, 1.f);
        for (float& v : xd) v = nd2(rng);
        void* dqd = nullptr; cudaMalloc(&dqd, bk::native_q8_1_bytes(K, 4));
        void* dqs = nullptr; cudaMalloc(&dqs, bk::native_q8_1_bytes(K, 1));
        float* dyd = nullptr; cudaMalloc(&dyd, (size_t) 4 * N * 4);
        float* dys = nullptr; cudaMalloc(&dys, (size_t) N * 4);
        void* dxd = nullptr; cudaMalloc(&dxd, xd.size() * 4);
        cudaMemcpy(dxd, xd.data(), xd.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) dxd, dqd, K, 4, stream);
        bk::q4k_tiled_mmvq(dt, dqd, dyd, K, N, 4, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> got((size_t) 4 * N);
        cudaMemcpy(got.data(), dyd, got.size() * 4, cudaMemcpyDeviceToHost);
        bool same = true;
        for (int t = 0; t < 4; ++t) {
            bk::native_quantize_q8_1((const float*) dxd + (size_t) t * K, dqs, K, 1, stream);
            bk::q4k_tiled_mmvq(dt, dqs, dys, K, N, 1, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> one((size_t) N);
            cudaMemcpy(one.data(), dys, one.size() * 4, cudaMemcpyDeviceToHost);
            for (int j = 0; j < N; ++j) {
                uint32_t a, b; std::memcpy(&a, &got[(size_t) t * N + j], 4);
                std::memcpy(&b, &one[j], 4);
                if (a != b) same = false;
            }
        }
        check(same, "each distinct token is bitwise equal alone and in a T=4 window");
        cudaFree(dqd); cudaFree(dqs); cudaFree(dyd); cudaFree(dys); cudaFree(dxd);
    }
    // Direct (large-N) path: N > 10240 skips the intra-CTA split; DP4A T<=3 and MMA T>3 must agree bitwise.
    {
        const int DK = 256, DN = 10256, DTS = 17;
        const size_t dwb = bk::q4k_tiled_bytes(DK, DN);
        std::vector<uint8_t> dw_(dwb);
        for (auto& b : dw_) b = uint8_t(rng() & 0xffu);
        for (int row = 0; row < DN; ++row) {
            uint8_t* p = dw_.data() + (size_t) row * 144;
            for (int s = 0; s < 2; ++s) {
                const uint16_t h = sane_half();
                std::memcpy(p + 2 * s, &h, 2);
            }
        }
        std::vector<float> dxh((size_t) DTS * DK);
        for (int k = 0; k < DK; ++k) {
            const float v = nd(rng);
            for (int t = 0; t < DTS; ++t) dxh[(size_t) t * DK + k] = v;
        }
        void *dw2 = nullptr, *dt2 = nullptr, *dq2 = nullptr, *dx2 = nullptr;
        float *dold2 = nullptr, *dnew2 = nullptr;
        cudaMalloc(&dw2, dwb); cudaMalloc(&dt2, dwb); cudaMalloc(&dq2, bk::native_q8_1_bytes(DK, DTS));
        cudaMalloc(&dx2, dxh.size() * 4);
        cudaMalloc(&dold2, (size_t) DTS * DN * 4); cudaMalloc(&dnew2, (size_t) DTS * DN * 4);
        cudaMemcpy(dw2, dw_.data(), dwb, cudaMemcpyHostToDevice);
        cudaMemset(dt2, 0, dwb);
        bk::q4k_tiled_repack(dw2, dt2, DK, DN, stream);
        cudaMemcpy(dx2, dxh.data(), dxh.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) dx2, dq2, DK, DTS, stream);
        cudaStreamSynchronize(stream);
        bool bit = true, tol = true;
        std::vector<float> ref;
        for (int T = 1; T <= DTS; ++T) {
            bk::q4k_tiled_mmvq(dt2, dq2, dnew2, DK, DN, T, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> got((size_t) T * DN);
            cudaMemcpy(got.data(), dnew2, got.size() * 4, cudaMemcpyDeviceToHost);
            if (T == 1) ref = got;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < DN; ++j) {
                    uint32_t a, b; std::memcpy(&a, &got[(size_t) t * DN + j], 4);
                    std::memcpy(&b, &ref[j], 4);
                    if (a != b) bit = false;
                }
            bk::native_mmvq(12, dw2, dq2, dold2, DK, DN, T, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> old((size_t) T * DN);
            cudaMemcpy(old.data(), dold2, old.size() * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < old.size(); ++i)
                if (std::abs(got[i] - old[i]) > 0.05) tol = false;
        }
        check(bit, "direct large-N path is bitwise equal at T=1..17 (DP4A and MMA)");
        check(tol, "direct large-N path matches existing MMVQ within rounding");
        cudaFree(dw2); cudaFree(dt2); cudaFree(dq2); cudaFree(dx2); cudaFree(dold2); cudaFree(dnew2);
    }

    // Stable dispatch for the model's 6656-row matrices: T=1..17 must all be bitwise equal.
    {
        const int SK = 512, SN = 6656, ST = 17;
        const size_t swb = bk::q4k_tiled_bytes(SK, SN);
        std::vector<uint8_t> sw(swb);
        for (auto& b : sw) b = uint8_t(rng() & 0xffu);
        for (int row = 0; row < SN; ++row) {
            uint8_t* p = sw.data() + (size_t) row * (SK / 256) * 144;
            for (int blk = 0; blk < SK / 256; ++blk)
                for (int sc = 0; sc < 2; ++sc) {
                    const uint16_t h = sane_half();
                    std::memcpy(p + blk * 144 + 2 * sc, &h, 2);
                }
        }
        std::vector<float> sx((size_t) ST * SK);
        for (int k = 0; k < SK; ++k) {
            const float v = nd(rng);
            for (int t = 0; t < ST; ++t) sx[(size_t) t * SK + k] = v;
        }
        void *swr = nullptr, *swt = nullptr, *sx8 = nullptr, *sxf = nullptr;
        float* sy = nullptr;
        cudaMalloc(&swr, swb); cudaMalloc(&swt, swb); cudaMalloc(&sx8, bk::native_q8_1_bytes(SK, ST));
        cudaMalloc(&sxf, sx.size() * 4); cudaMalloc(&sy, (size_t) ST * SN * 4);
        cudaMemcpy(swr, sw.data(), swb, cudaMemcpyHostToDevice);
        cudaMemset(swt, 0, swb);
        bk::q4k_tiled_repack(swr, swt, SK, SN, stream);
        cudaMemcpy(sxf, sx.data(), sx.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) sxf, sx8, SK, ST, stream);
        cudaStreamSynchronize(stream);
        bool stable = true;
        std::vector<float> ref((size_t) SN);
        for (int T = 1; T <= ST; ++T) {
            bk::q4k_tiled_mmvq(swt, sx8, sy, SK, SN, T, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> got((size_t) T * SN);
            cudaMemcpy(got.data(), sy, got.size() * 4, cudaMemcpyDeviceToHost);
            if (T == 1) ref = got;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < SN; ++j) {
                    uint32_t a, b; std::memcpy(&a, &got[(size_t) t * SN + j], 4);
                    std::memcpy(&b, &ref[j], 4);
                    if (a != b) stable = false;
                }
        }
        check(stable, "dispatch is bitwise equal at T=1..17 for N=6656");
        cudaFree(swr); cudaFree(swt); cudaFree(sx8); cudaFree(sxf); cudaFree(sy);
    }
    // Multi-matrix call: each matrix equals its own q4k_tiled_mmvq bit for bit, at every T.
    {
        const int MK = 512, MT = 17;
        const int mn[4] = {512, 256, 384, 128};
        const size_t mwb = bk::q4k_tiled_bytes(MK, 1280);
        std::vector<uint8_t> mw(mwb);
        for (auto& b : mw) b = uint8_t(rng() & 0xffu);
        for (int row = 0; row < 1280; ++row) {
            uint8_t* p = mw.data() + (size_t) row * (MK / 256) * 144;
            for (int blk = 0; blk < MK / 256; ++blk)
                for (int sc = 0; sc < 2; ++sc) {
                    const uint16_t h = sane_half();
                    std::memcpy(p + blk * 144 + 2 * sc, &h, 2);
                }
        }
        std::vector<float> mx((size_t) MT * MK);
        for (int k = 0; k < MK; ++k) {
            const float v = nd(rng);
            for (int t = 0; t < MT; ++t) mx[(size_t) t * MK + k] = v;
        }
        void *mwt = nullptr, *mx8 = nullptr, *mxf = nullptr;
        float* my[4] = {};
        void* mws[4] = {};
        int roff = 0;
        void* morig = nullptr;
        cudaMalloc(&morig, mwb);
        cudaMemcpy(morig, mw.data(), mwb, cudaMemcpyHostToDevice);
        cudaMalloc(&mwt, mwb);
        cudaMemset(mwt, 0, mwb);
        // repack each slice independently into its own region of mwt (row tiles do not cross slices)
        for (int i = 0; i < 4; ++i) {
            const size_t wb = bk::q4k_tiled_bytes(MK, mn[i]);
            cudaMalloc(&mws[i], wb);
            cudaMemset(mws[i], 0, wb);
            const uint8_t* src = static_cast<const uint8_t*>(morig) + (size_t) roff * (MK / 256) * 144;
            bk::q4k_tiled_repack(src, mws[i], MK, mn[i], stream);
            cudaMalloc(&my[i], (size_t) MT * mn[i] * 4);
            roff += mn[i];
        }
        cudaMalloc(&mx8, bk::native_q8_1_bytes(MK, MT));
        cudaMalloc(&mxf, mx.size() * 4);
        cudaMemcpy(mxf, mx.data(), mx.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) mxf, mx8, MK, MT, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> mref[4];
        bool mbit = true, mrow = true;
        std::vector<float> mbase[4];
        for (int T = 1; T <= MT; ++T) {
            bk::Q4KTiledMat mats[4];
            for (int i = 0; i < 4; ++i) mats[i] = {mws[i], my[i], mn[i]};
            bk::q4k_tiled_mmvq_multi(mats, 4, mx8, MK, T, stream);
            cudaStreamSynchronize(stream);
            for (int i = 0; i < 4; ++i) {
                std::vector<float> got((size_t) T * mn[i]);
                cudaMemcpy(got.data(), my[i], got.size() * 4, cudaMemcpyDeviceToHost);
                bk::q4k_tiled_mmvq(mws[i], mx8, (float*) my[i], MK, mn[i], T, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> one((size_t) T * mn[i]);
                cudaMemcpy(one.data(), my[i], one.size() * 4, cudaMemcpyDeviceToHost);
                for (size_t j = 0; j < got.size(); ++j) {
                    uint32_t a, b; std::memcpy(&a, &got[j], 4);
                    std::memcpy(&b, &one[j], 4);
                    if (a != b) mbit = false;
                }
                if (T == 1) mbase[i] = got;
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < mn[i]; ++j) {
                        uint32_t a, b;
                        std::memcpy(&a, &got[(size_t) t * mn[i] + j], 4);
                        std::memcpy(&b, &mbase[i][j], 4);
                        if (a != b) mrow = false;
                    }
            }
        }
        check(mbit, "multi-matrix call equals each single call bitwise at T=1..17");
        check(mrow, "multi-matrix rows are bitwise equal across T=1..17");
        cudaFree(morig); cudaFree(mwt); cudaFree(mx8); cudaFree(mxf);
        for (int i = 0; i < 4; ++i) { cudaFree(mws[i]); cudaFree(my[i]); }
    }
    // Multi-matrix with more than two K chunks: NW_K = 2 fixes the reduction order across every T, and the single-call
    // path (NW_K = 4) agrees within rounding.
    {
        const int MK = 1024, MT = 17, mn[4] = {256, 256, 128, 128};
        std::vector<uint8_t> mw(bk::q4k_tiled_bytes(MK, 768));
        for (auto& b : mw) b = uint8_t(rng() & 0xffu);
        for (int row = 0; row < 768; ++row) {
            uint8_t* p = mw.data() + (size_t) row * (MK / 256) * 144;
            for (int blk = 0; blk < MK / 256; ++blk)
                for (int sc = 0; sc < 2; ++sc) {
                    const uint16_t h = sane_half();
                    std::memcpy(p + blk * 144 + 2 * sc, &h, 2);
                }
        }
        std::vector<float> mx((size_t) MT * MK);
        for (int k = 0; k < MK; ++k) {
            const float v = nd(rng);
            for (int t = 0; t < MT; ++t) mx[(size_t) t * MK + k] = v;
        }
        void *mw3 = nullptr, *mx8 = nullptr, *mxf = nullptr;
        float* my[4] = {};
        void* mws[4] = {};
        int roff = 0;
        cudaMalloc(&mw3, mw.size());
        cudaMemcpy(mw3, mw.data(), mw.size(), cudaMemcpyHostToDevice);
        for (int i = 0; i < 4; ++i) {
            const size_t wb = bk::q4k_tiled_bytes(MK, mn[i]);
            cudaMalloc(&mws[i], wb);
            const uint8_t* src = static_cast<const uint8_t*>(mw3) + (size_t) roff * (MK / 256) * 144;
            bk::q4k_tiled_repack(src, mws[i], MK, mn[i], stream);
            cudaMalloc(&my[i], (size_t) MT * mn[i] * 4);
            roff += mn[i];
        }
        cudaMalloc(&mx8, bk::native_q8_1_bytes(MK, MT));
        cudaMalloc(&mxf, mx.size() * 4);
        cudaMemcpy(mxf, mx.data(), mx.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) mxf, mx8, MK, MT, stream);
        std::vector<float> base[4];
        bool rowbit = true, close = true;
        for (int T = 1; T <= MT; ++T) {
            bk::Q4KTiledMat mats[4];
            for (int i = 0; i < 4; ++i) mats[i] = {mws[i], my[i], mn[i]};
            bk::q4k_tiled_mmvq_multi(mats, 4, mx8, MK, T, stream);
            cudaStreamSynchronize(stream);
            for (int i = 0; i < 4; ++i) {
                std::vector<float> got((size_t) T * mn[i]);
                cudaMemcpy(got.data(), my[i], got.size() * 4, cudaMemcpyDeviceToHost);
                bk::q4k_tiled_mmvq(mws[i], mx8, my[i], MK, mn[i], T, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> one((size_t) T * mn[i]);
                cudaMemcpy(one.data(), my[i], one.size() * 4, cudaMemcpyDeviceToHost);
                float dmax = 0.0f, maxabs = 0.0f;
                for (size_t j = 0; j < got.size(); ++j) {
                    dmax = fmaxf(dmax, fabsf(got[j] - one[j]));
                    maxabs = fmaxf(maxabs, fabsf(one[j]));
                }
                if (dmax > 1e-4f * fmaxf(maxabs, 1e-6f)) close = false;
                if (T == 1) base[i] = got;
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < mn[i]; ++j) {
                        uint32_t a, b; std::memcpy(&a, &got[(size_t) t * mn[i] + j], 4);
                        std::memcpy(&b, &base[i][j], 4);
                        if (a != b) rowbit = false;
                    }
            }
        }
        check(rowbit, "multi-matrix long-K rows are bitwise equal across T=1..17");
        check(close, "multi-matrix long-K agrees with the single call within rounding");
        cudaFree(mw3); cudaFree(mx8); cudaFree(mxf);
        for (int i = 0; i < 4; ++i) { cudaFree(mws[i]); cudaFree(my[i]); }
    }
    // Fused FFN gate+up+SwiGLU->Q8_1: matches the separate tiled products + swiglu_bf16 + quantize path, rows bitwise
    // equal at every T.
    {
        const int FK = 512, FN = 10272, FT = 17;   // N > 10240: sequential chunk order, as the model's 19968-row FFN
        const size_t fwb = bk::q4k_tiled_bytes(FK, FN);
        std::vector<uint8_t> fg(fwb), fu(fwb);
        for (auto& b : fg) b = uint8_t(rng() & 0xffu);
        for (auto& b : fu) b = uint8_t(rng() & 0xffu);
        for (int row = 0; row < FN; ++row) {
            for (uint8_t* base : {fg.data() + (size_t) row * (FK / 256) * 144, fu.data() + (size_t) row * (FK / 256) * 144}) {
                for (int blk = 0; blk < FK / 256; ++blk)
                    for (int sc = 0; sc < 2; ++sc) {
                        const uint16_t h = sane_half();
                        std::memcpy(base + blk * 144 + 2 * sc, &h, 2);
                    }
            }
        }
        std::vector<float> fx((size_t) FT * FK);
        for (int k = 0; k < FK; ++k) {
            const float v = nd(rng);
            for (int t = 0; t < FT; ++t) fx[(size_t) t * FK + k] = v;
        }
        void *fgr = nullptr, *fgt = nullptr, *fur = nullptr, *fut = nullptr;
        void *fx8 = nullptr, *fxf = nullptr, *fqtest = nullptr, *fqref = nullptr, *fbf = nullptr;
        float *fgf = nullptr, *fuf = nullptr, *ff32 = nullptr;
        const size_t qbytes = (size_t) FT * (FN / 32) * 36;
        cudaMalloc(&fgr, fwb); cudaMalloc(&fgt, fwb); cudaMalloc(&fur, fwb); cudaMalloc(&fut, fwb);
        cudaMalloc(&fx8, bk::native_q8_1_bytes(FK, FT)); cudaMalloc(&fxf, fx.size() * 4);
        cudaMalloc(&fqtest, qbytes); cudaMalloc(&fqref, qbytes); cudaMalloc(&fbf, (size_t) FT * FN * 2);
        cudaMalloc(&fgf, (size_t) FT * FN * 4); cudaMalloc(&fuf, (size_t) FT * FN * 4);
        cudaMalloc(&ff32, (size_t) FT * FN * 4);
        cudaMemcpy(fgr, fg.data(), fwb, cudaMemcpyHostToDevice);
        cudaMemcpy(fur, fu.data(), fwb, cudaMemcpyHostToDevice);
        cudaMemset(fgt, 0, fwb); cudaMemset(fut, 0, fwb);
        bk::q4k_tiled_repack(fgr, fgt, FK, FN, stream);
        bk::q4k_tiled_repack(fur, fut, FK, FN, stream);
        cudaMemcpy(fxf, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) fxf, fx8, FK, FT, stream);
        cudaStreamSynchronize(stream);
        bool fbit = true;
        std::vector<uint8_t> fbase(qbytes);
        for (int T = 1; T <= FT; ++T) {
            bk::q4k_tiled_mmvq(fgt, fx8, fgf, FK, FN, T, stream);
            bk::q4k_tiled_mmvq(fut, fx8, fuf, FK, FN, T, stream);
            bk::swiglu_bf16(fgf, fuf, fbf, T, FN, FN, stream);
            bk::to_f32(static_cast<const uint16_t*>(fbf), ff32, (int64_t) T * FN, stream);
            bk::quantize_q8_1_rows(ff32, T, FN, fqref, stream);
            bk::q4k_tiled_ffn_gu_q8(fgt, fut, fx8, fqtest, FK, FN, T, stream);
            cudaStreamSynchronize(stream);
            std::vector<uint8_t> got((size_t) T * (FN / 32) * 36), ref((size_t) T * (FN / 32) * 36);
            cudaMemcpy(got.data(), fqtest, got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref.data(), fqref, ref.size(), cudaMemcpyDeviceToHost);
            if (T == 1) fbase = got;
            for (size_t r = 0; r < (size_t) T * (FN / 32); ++r)
                for (size_t j = 0; j < 36; ++j) {
                    if (got[r * 36 + j] != ref[r * 36 + j]) fbit = false;
                }
        }
        // separate row invariance flag
        bool frows = true;
        for (int T = 1; T <= FT; ++T) {
            bk::q4k_tiled_ffn_gu_q8(fgt, fut, fx8, fqtest, FK, FN, T, stream);
            cudaStreamSynchronize(stream);
            std::vector<uint8_t> got((size_t) T * (FN / 32) * 36);
            cudaMemcpy(got.data(), fqtest, got.size(), cudaMemcpyDeviceToHost);
            for (int t = 0; t < T; ++t)
                for (int b = 0; b < FN / 32; ++b)
                    for (int j = 0; j < 36; ++j)
                        if (got[((size_t) t * (FN / 32) + b) * 36 + j] != fbase[(size_t) b * 36 + j]) frows = false;
        }
        check(fbit, "fused FFN gate+up+SwiGLU q8 matches the separate path bit for bit");
        check(frows, "fused FFN q8 rows are bitwise equal across T=1..17");
        cudaFree(fgr); cudaFree(fgt); cudaFree(fur); cudaFree(fut); cudaFree(fx8); cudaFree(fxf);
        cudaFree(fqtest); cudaFree(fqref); cudaFree(fbf); cudaFree(fgf); cudaFree(fuf); cudaFree(ff32);
    }
    // Split-K path on the FFN down shape family: rows bitwise across T, close to the unsplit kernel.
    {
        const int SK = 12288, SN = 256, ST = 17;   // chunks = 48 enables split-K
        const size_t wb = bk::q4k_tiled_bytes(SK, SN);
        void *bw = nullptr, *bt = nullptr, *part = nullptr, *bq = nullptr, *dx = nullptr;
        float *y0 = nullptr, *y1 = nullptr;
        cudaMalloc(&bw, wb); cudaMalloc(&bt, wb); cudaMemset(bw, 0x33, wb);
        bk::q4k_tiled_repack(bw, bt, SK, SN, stream);
        cudaMalloc(&bq, bk::native_q8_1_bytes(SK, ST));
        cudaMalloc(&dx, (size_t) ST * SK * 4);
        std::vector<float> hx((size_t) ST * SK);
        for (int k = 0; k < SK; ++k) {
            const float v = nd(rng);
            for (int t = 0; t < ST; ++t) hx[(size_t) t * SK + k] = v;
        }
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1((const float*) dx, bq, SK, ST, stream);
        cudaMalloc(&y0, (size_t) ST * SN * 4); cudaMalloc(&y1, (size_t) ST * SN * 4);
        const size_t pf = (size_t) 5 * 64 * SN;
        cudaMalloc(&part, pf * 4);
        std::vector<float> base;
        bool rowbit = true, close = true;
        for (int T = 1; T <= ST; ++T) {
            bk::q4k_tiled_mmvq_splitk(bt, bq, y1, SK, SN, T, (float*) part, pf, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(y0, y1, (size_t) T * SN * 4, cudaMemcpyDeviceToDevice);
            bk::q4k_tiled_mmvq(bt, bq, y1, SK, SN, T, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> got((size_t) T * SN), one((size_t) T * SN);
            cudaMemcpy(got.data(), y0, got.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(one.data(), y1, got.size() * 4, cudaMemcpyDeviceToHost);
            float dmax = 0.f, maxabs = 0.f;
            for (size_t j = 0; j < got.size(); ++j) {
                dmax = fmaxf(dmax, fabsf(got[j] - one[j]));
                maxabs = fmaxf(maxabs, fabsf(one[j]));
            }
            if (dmax > 1e-4f * fmaxf(maxabs, 1e-6f)) close = false;
            if (T == 1) base = got;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < SN; ++j) {
                    uint32_t a, b; std::memcpy(&a, &got[(size_t) t * SN + j], 4);
                    std::memcpy(&b, &base[j], 4);
                    if (a != b) rowbit = false;
                }
        }
        check(rowbit, "split-K down rows are bitwise equal across T=1..17");
        check(close, "split-K down agrees with the unsplit kernel within rounding");
        cudaFree(bw); cudaFree(bt); cudaFree(bq); cudaFree(dx); cudaFree(y0); cudaFree(y1); cudaFree(part);
    }
    // Direct BF16 -> Q8_1 packing matches to_f32 then quantize_q8_1_rows bit for bit.
    {
        const int rows = 4, cols = 512, n = rows * cols;
        std::vector<uint16_t> hb(n);
        for (auto& v : hb) {
            const uint16_t raw = (uint16_t) (rng() & 0xffffu);
            v = basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(raw) * 0.25f);
        }
        void *db = nullptr, *df = nullptr, *dq0 = nullptr, *dq1 = nullptr;
        const size_t qb = bk::native_q8_1_bytes(cols, rows);
        cudaMalloc(&db, (size_t) n * 2); cudaMalloc(&df, (size_t) n * 4);
        cudaMalloc(&dq0, qb); cudaMalloc(&dq1, qb);
        cudaMemcpy(db, hb.data(), (size_t) n * 2, cudaMemcpyHostToDevice);
        bk::to_f32((const uint16_t*) db, (float*) df, n, stream);
        bk::quantize_q8_1_rows((const float*) df, rows, cols, dq0, stream);
        bk::quantize_q8_1_bf16_rows((const uint16_t*) db, rows, cols, dq1, stream);
        cudaStreamSynchronize(stream);
        std::vector<uint8_t> a(qb), b(qb);
        cudaMemcpy(a.data(), dq0, qb, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), dq1, qb, cudaMemcpyDeviceToHost);
        check(std::memcmp(a.data(), b.data(), qb) == 0, "BF16 -> Q8_1 packing equals to_f32 + quantize_q8_1_rows bit for bit");
        cudaFree(db); cudaFree(df); cudaFree(dq0); cudaFree(dq1);
    }
    cudaFree(dw); cudaFree(dt); cudaFree(dq); cudaFree(dy_old); cudaFree(dy_new); cudaFree(dw_f32);
    cudaFree(dback); cudaFree(dx);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        struct Shape { int k, n; };
        const Shape shapes[] = {{6656, 1024}, {6656, 2048}, {6656, 6656}, {6656, 19968}, {19968, 6656}, {6656, 4096}};
        const int Ts[] = {1, 4, 16};
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (Shape sh : shapes) {
            const size_t wb = bk::q4k_tiled_bytes(sh.k, sh.n);
            void *bw = nullptr, *bt = nullptr, *bq = nullptr, *bs = nullptr;
            float *by0 = nullptr, *by1 = nullptr;
            cudaMalloc(&bw, wb); cudaMalloc(&bt, wb); cudaMalloc(&bs, wb);
            cudaMemset(bw, 0x5a, wb); cudaMemset(bt, 0, wb);
            bk::q4k_tiled_repack(bw, bt, sh.k, sh.n, stream);
            cudaStreamSynchronize(stream);
            for (int T : Ts) {
                cudaFree(bq); cudaFree(by0); cudaFree(by1);
                cudaMalloc(&bq, bk::native_q8_1_bytes(sh.k, T));
                cudaMalloc(&by0, (size_t) T * sh.n * 4); cudaMalloc(&by1, (size_t) T * sh.n * 4);
                void* dxb = nullptr; cudaMalloc(&dxb, (size_t) T * sh.k * 4); cudaMemset(dxb, 0, (size_t) T * sh.k * 4);
                bk::native_quantize_q8_1((const float*) dxb, bq, sh.k, T, stream);
                cudaStreamSynchronize(stream);
                auto time = [&](bool tiled) {
                    for (int w = 0; w < 3; ++w) {
                        if (tiled) bk::q4k_tiled_mmvq(bt, bq, by1, sh.k, sh.n, T, stream);
                        else bk::native_mmvq(12, bw, bq, by0, sh.k, sh.n, T, stream);
                    }
                    cudaStreamSynchronize(stream);
                    cudaEventRecord(e0, stream);
                    const int iters = 20;
                    for (int it = 0; it < iters; ++it) {
                        if (tiled) bk::q4k_tiled_mmvq(bt, bq, by1, sh.k, sh.n, T, stream);
                        else bk::native_mmvq(12, bw, bq, by0, sh.k, sh.n, T, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                    return ms / iters;
                };
                const float ms_old = time(false), ms_new = time(true);
                std::printf("bench K=%d N=%d T=%d: row-major %.1f us (%.1f GB/s), tiled %.1f us (%.1f GB/s), %.2fx\n",
                            sh.k, sh.n, T, ms_old * 1000.0, wb / (ms_old * 1e6), ms_new * 1000.0,
                            wb / (ms_new * 1e6), ms_old / ms_new);
                cudaFree(dxb);
            }
            cudaFree(bw); cudaFree(bt); cudaFree(bs);
        }
        cudaStreamDestroy(stream);
        return failures ? 1 : 0;
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

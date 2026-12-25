// include/basalt/kernels/q4k_tiled_sm86.hpp - lossless 16-row tiled Q4_K blocks for decode on sm_86.
//
// The weights keep the GGUF Q4_K bytes but a 16-row tile of each 256-value block sits together:
//   meta[16]  the 16 rows' 16-byte Q4_K headers (half2 dm + 12 scale bytes)
//   qs[4][32] four sub-block pairs, lane (g, tig) holding rows g and g+8 of both nibble planes
// This is a permutation of the row-major bytes, same size, so a model can repack in place once at load.
// The decode product uses the existing Q8_1 activations (36-byte blocks) and INT8 tensor cores; it is
// bitwise independent of the window width T and of a row's position in the window.
#pragma once
#include <cstddef>
#include <cstdint>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 0
#endif

namespace basalt::kernels {

/// True when this build targets sm_86, the architecture whose decode path uses these kernels.
constexpr bool q4k_tiled_compiled() { return BASALT_CUDA_CC == 86; }

/// Device check: the compiled path may only run on an sm_86 card.
bool q4k_tiled_supported();

/// Bytes of an [N][K] Q4_K matrix (K a multiple of 256, N a multiple of 16).
inline std::size_t q4k_tiled_bytes(int64_t K, int64_t N) {
    return std::size_t(N) * std::size_t(K / 256) * 144u;
}

/// Repack [N][K] row-major Q4_K bytes into the tiled layout (src and dst disjoint).
void q4k_tiled_repack(const void* src, void* dst, int K, int N, void* stream);
/// Inverse of repack, for the prompt path's row-major MMQ on a scratch copy of one matrix.
void q4k_tiled_unpack(const void* src, void* dst, int K, int N, void* stream);

/// y [T][N] = tiled W [N][K] times the Q8_1 rows x [T][K], FP32 accumulate. Throws on bad shapes.
void q4k_tiled_mmvq(const void* weights, const void* x_q8_1, float* y, int K, int N, int T, void* stream);
/// Same product; medium-N, large-K shapes (down) may split K across blocks with `partial` scratch (floats >= splits*T*N).
/// Rows are bitwise identical across every T and across calls; the split sum order is fixed by shape, not T.
void q4k_tiled_mmvq_splitk(const void* weights, const void* x_q8_1, float* y, int K, int N, int T,
                           float* partial, std::size_t partial_floats, void* stream);

/// One matrix of a multi-matrix call: tiled W [n_out][K], its output y [T][n_out].
struct Q4KTiledMat {
    const void* w;
    float* y;
    int n_out;
};

/// Up to four tiled Q4_K matrices sharing one Q8_1 input, one launch for the matrices whose combined row count fits the
/// intra-CTA split path (K a multiple of 256 with at least two 256-value chunks, each n_out a multiple of 16 and at most
/// 10240); other shapes fall back to q4k_tiled_mmvq per matrix. Each output is bitwise equal to its own call.
void q4k_tiled_mmvq_multi(const Q4KTiledMat* mats, int n_mats, const void* x_q8_1, int K, int T, void* stream);

/// Fused gate + up Q4_K tiled projections, SwiGLU and Q8_1 quantization for the down projection: K a multiple of 256,
/// N a multiple of 32, gate/up [N][K] tiled, x_q8_1 [T][K/32], y_q8_1 [T][N/32]. The BF16-rounded SwiGLU values are
/// quantized with the same arithmetic as native_quantize_q8_1; each row is bitwise independent of T.
void q4k_tiled_ffn_gu_q8(const void* gate, const void* up, const void* x_q8_1, void* y_q8_1,
                         int K, int N, int T, void* stream);

}  // namespace basalt::kernels

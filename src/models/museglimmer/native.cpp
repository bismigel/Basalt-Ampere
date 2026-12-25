// Native GGUF projections share the engine's Q8_1 activation and matrix-vector paths.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q4k_tiled_sm86.hpp"

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
const void* pack(const void* act, int64_t K, int rows, float* tmp, cudaStream_t st) {
    void* q = tmp + K * rows;
    bk::quantize_q8_1_bf16_rows(static_cast<const uint16_t*>(act), rows, K, q, st);
    return q;
}

void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st, float* partial = nullptr,
             std::size_t partial_floats = 0) {
    if (m.tiled)
        bk::q4k_tiled_mmvq_splitk(m.w, q, y, (int) m.K, (int) m.rows, rows, partial, partial_floats, st);
    else if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}
}  // namespace

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st) {
    product(m, pack(act, m.K, rows, ws.partial, st), y, rows, st, ws.partial, ws.partial_floats);
}

void native_products(const NativeProduct* p, int n, const void* act, int rows, const bk::wgemm::Workspace& ws,
                     cudaStream_t st) {
    if (n <= 0) return;
    const int64_t K = p[0].m->K;
    bool same_k = n <= 4;
    for (int i = 0; i < n; ++i)
        same_k = same_k && p[i].m->native() && p[i].m->K == K;
    if (!same_k) {
        for (int i = 0; i < n; ++i) native_product(*p[i].m, act, p[i].y, rows, ws, st);
        return;
    }
    const void* q = pack(act, K, rows, ws.partial, st);
    bool tiled = p[0].m->tiled && (int64_t) rows > 0;
    for (int i = 1; i < n; ++i) tiled = tiled && p[i].m->tiled;
    if (tiled) {
        bk::Q4KTiledMat mats[4];
        for (int i = 0; i < n; ++i) mats[i] = {p[i].m->w, p[i].y, (int) p[i].m->rows};
        bk::q4k_tiled_mmvq_multi(mats, n, q, (int) K, rows, st);
        for (int i = 0; i < n; ++i)
            if (p[i].m->gguf_scale != 1.0f) bk::scale_inplace(p[i].y, p[i].m->rows * rows, p[i].m->gguf_scale, st);
    } else {
        for (int i = 0; i < n; ++i) product(*p[i].m, q, p[i].y, rows, st);
    }
}

void native_product_q8(const Mat& m, const void* q, float* y, int rows, cudaStream_t st, float* partial,
                       std::size_t partial_floats) {
    product(m, q, y, rows, st, partial, partial_floats);
}

bool native_ffn_gu_q8_ok(const Mat& gate, const Mat& up) {
    return gate.tiled && up.tiled && gate.K == up.K && gate.rows == up.rows && gate.K > 0 && gate.K % 256 == 0 &&
           gate.rows > 0 && gate.rows % 32 == 0 && gate.gguf_scale == 1.0f && up.gguf_scale == 1.0f;
}

void native_ffn_gu_q8(const Mat& gate, const Mat& up, const void* act, void* q8_out, int rows,
                      const bk::wgemm::Workspace& ws, cudaStream_t st) {
    const void* q = pack(act, gate.K, rows, ws.partial, st);
    bk::q4k_tiled_ffn_gu_q8(gate.w, up.w, q, q8_out, (int) gate.K, (int) gate.rows, rows, st);
}

bool native_ffn_fused_ok(const Mat& gate, const Mat& up, const Mat& down) {
    return down.native() && native_ffn_gu_q8_ok(gate, up);
}

void native_ffn_fused(const Mat& gate, const Mat& up, const Mat& down, const void* act, void* q8_out, float* y, int rows,
                      const bk::wgemm::Workspace& ws, cudaStream_t st) {
    native_ffn_gu_q8(gate, up, act, q8_out, rows, ws, st);
    product(down, q8_out, y, rows, st, ws.partial, ws.partial_floats);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    const void* q = pack(act, gate.K, rows, u + gate.rows * rows, st);
    product(gate, q, g, rows, st);
    product(up, q, u, rows, st);
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer

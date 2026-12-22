// hash of mul_mat outputs (BF16, F16, F32, Q8_0 weights): the same numbers on master and with the item = bit-identical
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include <cstdio>
#include <random>
#include <vector>
int main() {
    uint64_t all = 1469598103934665603ull;
    for (ggml_type ty : { GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t k : { 32, 96, 512, 2560 }) for (int64_t n0 : { 8, 77, 200 }) for (int64_t n1 : { 1, 4, 13, 70 }) for (int th : { 1, 3 }) {
            std::mt19937 rng(7 + k + n0 * 31 + n1); std::vector<float> a(k*n0), b(k*n1), c(n0*n1);
            auto u = [&] { return ((int) (rng() >> 8) - (1 << 23)) / float(1 << 23); };
            for (auto & v : a) v = 0.05f*u(); for (auto & v : b) v = u();
            std::vector<char> q(ggml_row_size(ty, k)*n0); ggml_quantize_chunk(ty, a.data(), q.data(), 0, n0, k, nullptr);
            ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true }; ggml_context * ctx = ggml_init(ip);
            ggml_tensor * ta = ggml_new_tensor_2d(ctx, ty, k, n0), * tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n1), * tc = ggml_mul_mat(ctx, ta, tb);
            ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, th);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(ta, q.data(), 0, q.size()); ggml_backend_tensor_set(tb, b.data(), 0, ggml_nbytes(tb));
            ggml_cgraph * g = ggml_new_graph(ctx); ggml_build_forward_expand(g, tc); ggml_backend_graph_compute(be, g);
            ggml_backend_tensor_get(tc, c.data(), 0, ggml_nbytes(tc));
            for (size_t i = 0; i < c.size()*4; ++i) h = (h ^ ((unsigned char *) c.data())[i]) * 1099511628211ull;
            ggml_backend_buffer_free(buf); ggml_backend_free(be); ggml_free(ctx);
        }
        printf("%s %016llx\n", ggml_type_name(ty), (unsigned long long) h); all ^= h;
    }
}

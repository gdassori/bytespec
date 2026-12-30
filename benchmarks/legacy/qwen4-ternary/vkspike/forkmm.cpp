// MUL_MAT / MUL_MAT_ID with the fork weight types: Vulkan against CPU (error and time)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct shape { int K, M, n, n_exp, n_ids, n_bcast; }; // n_exp = 0: MUL_MAT; n_bcast: x columns per token (MUL_MAT_ID)

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<float> run(ggml_backend_t be, ggml_type type, const shape & s, const std::vector<uint8_t> & w,
                              const std::vector<float> & x, const std::vector<int32_t> & ids, double & ms, bool & ok) {
    ggml_init_params ip = { 16*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tw = s.n_exp ? ggml_new_tensor_3d(ctx, type, s.K, s.M, s.n_exp) : ggml_new_tensor_2d(ctx, type, s.K, s.M);
    ggml_tensor * tx = s.n_exp ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.K, s.n_bcast, s.n) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.K, s.n);
    ggml_tensor * ti = s.n_exp ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_ids, s.n) : nullptr;
    ggml_tensor * out = s.n_exp ? ggml_mul_mat_id(ctx, tw, tx, ti) : ggml_mul_mat(ctx, tw, tx);
    ggml_set_output(out);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(tw, w.data(), 0, ggml_nbytes(tw));
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    if (ti) ggml_backend_tensor_set(ti, ids.data(), 0, ggml_nbytes(ti));
    ok = ggml_backend_supports_op(be, out);
    std::vector<float> res(ggml_nelements(out));
    ms = 1e30;
    if (ok) {
        const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 3;
        for (int r = 0; r < reps; r++) {
            const double t = now();
            ggml_backend_graph_compute(be, g);
            ggml_backend_synchronize(be);
            ms = std::min(ms, now() - t);
        }
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    ggml_backend_t gpu = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!gpu) { printf("no Vulkan device\n"); return 1; }
    ggml_backend_cpu_set_n_threads(cpu, 6);

    const std::vector<shape> shapes = {
        { 2304, 256, 4, 8, 2, 1 }, { 2304, 256, 1, 8, 2, 1 }, { 1152, 256, 4, 4, 4, 4 }, { 2304, 256, 4, 128, 8, 1 },
        {  256,    77,  1, 0, 0, 1 }, { 2048,   512,  1, 0, 0, 1 }, {  512,  2048,  1, 0, 0, 1 }, { 8192, 260, 1, 0, 0, 1 },
        { 2048, 70001,  1, 0, 0, 1 }, { 2048,   512,  3, 0, 0, 1 }, {  512,  2048, 21, 0, 0, 1 }, { 4096, 128, 64, 0, 0, 1 },
        { 2048,   512,  1, 16, 8, 1 }, { 512,  2048,  1, 16, 8, 1 }, { 2048, 512,  13, 16, 8, 1 }, { 512, 96, 5, 4, 3, 3 },
        { 2048,  512, 96, 40, 8, 1 }, { 512, 700, 40, 3, 2, 1 },
    };
    const ggml_type types[] = { GGML_TYPE_T3_2, GGML_TYPE_P5_1, GGML_TYPE_U27_1, GGML_TYPE_U81_1 };
    int fails = 0;
    // BENCH=1: a few model-sized shapes, GPU time only
    const bool bench = getenv("BENCH") != nullptr;
    const std::vector<shape> big = { { 2048, 207360, 1, 0, 0, 1 }, { 2048, 12288, 1, 0, 0, 1 }, { 8192, 260, 1, 0, 0, 1 },
                                     { 2048, 512, 1, 64, 8, 1 }, { 512, 2048, 1, 64, 8, 1 } };
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (ggml_type type : types) {
        for (const shape & s : bench ? big : shapes) {
            const int ne = s.n_exp ? s.n_exp : 1;
            // T3_2 rows are 512 wide
            if (type == GGML_TYPE_T3_2 && s.K % 512 != 0) continue;
            std::vector<float> wf((size_t) s.K * s.M);
            std::vector<uint8_t> w(ggml_row_size(type, s.K) * s.M * ne);
            for (int e = 0; e < ne; e++) {
                for (float & v : wf) v = 0.02f * nd(rng);
                ggml_quantize_chunk(type, wf.data(), w.data() + e * ggml_row_size(type, s.K) * s.M, 0, s.M, s.K, nullptr);
            }
            std::vector<float> x((size_t) s.K * s.n * (s.n_exp ? s.n_bcast : 1));
            for (float & v : x) v = nd(rng);
            std::vector<int32_t> ids(s.n_exp ? (size_t) s.n_ids * s.n : 0);
            for (auto & i : ids) i = rng() % 7 == 0 ? -1 : (int) (rng() % s.n_exp); // -1: skipped slot

            double tc, tg; bool okc, okg;
            const auto a = bench ? std::vector<float>() : run(cpu, type, s, w, x, ids, tc, okc);
            const auto b = run(gpu, type, s, w, x, ids, tg, okg);
            double sum = 0, mx = 0;
            if (bench) {
                printf("%-6s K=%-5d M=%-6d exp=%-2d %8.3f ms %7.1f Gw/s\n", ggml_type_name(type), s.K, s.M, s.n_exp, tg,
                       (double) s.K * s.M * s.n * (s.n_exp ? s.n_ids : 1) / tg * 1e-6);
                continue;
            }
            for (size_t i = 0; i < a.size(); i++) { sum += (double) a[i]*a[i]; mx = std::max(mx, (double) std::fabs(a[i] - b[i])); }
            const double rel = mx / std::sqrt(sum / a.size() + 1e-30);
            double se = 0, sq = 0;
            for (size_t i = 0; i < a.size(); i++) { se += (double) (a[i]-b[i])*(a[i]-b[i]); sq += (double) a[i]*a[i]; }
            const bool pass = okg && rel < 2e-2 && se / sq < 1e-4;
            fails += !pass;
            const double gw = (double) s.K * s.M * s.n * (s.n_exp ? s.n_ids : 1);
            printf("%-6s K=%-5d M=%-6d n=%-3d exp=%-2d ids=%d  %s nmse=%.1e max|d|/rms=%.1e  cpu %8.2f ms  gpu %8.2f ms  (%.1f / %.1f Gw/s)\n",
                   ggml_type_name(type), s.K, s.M, s.n, s.n_exp, s.n_ids, !okg ? "UNSUPPORTED" : pass ? "ok  " : "FAIL",
                   se / sq, rel, tc, tg, gw / tc * 1e-6, gw / tg * 1e-6);
            fflush(stdout);
        }
    }
    printf("%d failures\n", fails);
    return fails != 0;
}

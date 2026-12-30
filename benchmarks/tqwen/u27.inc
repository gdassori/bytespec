// Inserted into the pinned x86 translation unit after the original dot.
// The profiler runs one CPU worker and holds one immutable model at a time.
#include <time.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(fork_v32) == 64, "Expected 32 signed 16-bit lanes");
_Static_assert(sizeof(block_u27_1) == 80 && QK_U27_1 == 128, "Layout changed");

typedef struct {
    const block_u27_1 *base;
    size_t packed;
    __m256i *codes;
    float *scales;
} bs_matrix;

enum { BS_TABLE_SIZE = 1024 };
static bs_matrix matrices[BS_TABLE_SIZE];
static const bs_matrix *selected;
static size_t matrix_count;
static uint64_t allocated, setup_ns, cached_rows, stock_rows;
static bool enabled;

void bs_u27_mode(int on);
void bs_u27_stats(uint64_t *out);
void bs_u27_release(void);
void bs_u27_select(const struct ggml_tensor *op);
int bs_u27_test(void);

void bs_u27_mode(int on) {
    selected = NULL;
    enabled = on != 0;
    cached_rows = stock_rows = 0;
}

void bs_u27_stats(uint64_t *out) {
    out[0] = matrix_count;
    out[1] = allocated;
    out[2] = setup_ns;
    out[3] = cached_rows;
    out[4] = stock_rows;
}

void bs_u27_release(void) {
    bs_u27_mode(0);
    while (matrix_count) free(matrices[--matrix_count].codes);
    allocated = setup_ns = 0;
}

static uint64_t bs_u27_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static void bs_u27_bind(const block_u27_1 *x, size_t size) {
    selected = NULL;
    if (!x || !size || size % sizeof(*x)) return;
    for (size_t k = 0; k < matrix_count; ++k) {
        if (matrices[k].base == x && matrices[k].packed == size) {
            selected = &matrices[k];
            return;
        }
    }
    // Codes and scales occupy two adjacent arrays without per-block padding.
    const size_t nb = size / sizeof(*x);
    const size_t stride = 4 * sizeof(__m256i) + sizeof(float);
    const uint64_t limit = UINT64_C(3) << 30;
    if (matrix_count == BS_TABLE_SIZE || nb > limit / stride) return;
    const size_t bytes = (nb * stride + 63) & ~(size_t)63;
    if (bytes > limit - allocated) return;
    const uint64_t start = bs_u27_now();
    __m256i *codes = aligned_alloc(64, bytes);
    if (!codes) return;
    float *scales = (float *)(codes + 4 * nb);
    for (size_t i = 0; i < nb; ++i) {
        scales[i] = GGML_CPU_FP16_TO_FP32(x[i].d);
        for (int c = 0; c < 4; ++c) {
            /* BS_UNPACK */
            // U27 codes are in [-13, 13]. Restore natural order after lane-local packing.
            codes[4*i + c] = _mm256_permute4x64_epi64(_mm256_packs_epi16(q.lo, q.hi), 0xd8);
        }
    }
    matrices[matrix_count] = (bs_matrix){x, size, codes, scales};
    selected = &matrices[matrix_count++];
    allocated += bytes;
    setup_ns += bs_u27_now() - start;
}

void bs_u27_select(const struct ggml_tensor *op) {
    selected = NULL;
    if (!enabled || op->op != GGML_OP_MUL_MAT) return;
    const struct ggml_tensor *w = op->src[0];
    if (!w || w->type != GGML_TYPE_U27_1 || w->op != GGML_OP_NONE ||
        w->view_src || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return;
    const size_t len = strlen(w->name);
    if (len >= 7 && !strcmp(w->name + len - 7, ".weight"))
        bs_u27_bind(w->data, ggml_nbytes(w));
}

void ggml_vec_dot_u27_1_q8_0(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,
        size_t by, int nrc) {
    const bs_matrix *m = selected;
    if (m && nrc == 1 && n > 0 && n % QK_U27_1 == 0) {
        const uintptr_t off = (uintptr_t)vx - (uintptr_t)m->base;
        const size_t nb = (size_t)n / QK_U27_1;
        if (off < m->packed && off % sizeof(block_u27_1) == 0 &&
            nb <= (m->packed - off) / sizeof(block_u27_1)) {
            const size_t start = off / sizeof(block_u27_1);
            const __m256i *codes = m->codes + 4 * start;
            const float *scales = m->scales + start;
            const block_q8_0 *y = vy;
            fork_acc acc = fork_acc_zero();
            for (size_t i = 0; i < nb; ++i) {
                fork_acc block = fork_acc_zero();
                for (int c = 0; c < 4; ++c) {
                    const __m256i v = codes[4*i+c];
                    const fork_v32 q = {
                        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)),
                        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1))
                    };
                    block = fork_v32_dot_acc(q, &y[4*i+c], block);
                }
                acc = fork_acc_fmadd(block, scales[i], acc);
            }
            *s = fork_acc_sum(acc);
            ++cached_rows;
            return;
        }
    }
    ++stock_rows;
    bs_u27_stock(n, s, bs, vx, bx, vy, by, nrc);
}

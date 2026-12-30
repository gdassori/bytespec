// Compile twice, once with -mavx2 and once with -mavxvnni. Both paths share
// the layout, activation sums, reduction order and output checks.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIDTH = 2048, BLOCKS = 8, BYTES = 66, ROWS = 24 * 5120, ROUNDS = 8 };
typedef struct {
    int8_t x[WIDTH];
    int sum[BLOCKS];
} Input;

typedef void Projection(const uint8_t *, size_t, const Input *, float *, const int *);
Projection avx2_single, avx2_pair, vnni_single, vnni_pair;

static inline int reduce(__m256i acc) {
#ifndef __AVXVNNI__
    // Eight pairs of two trits per lane, at most 8 * 2 * 2 * 128 = 4096.
    acc = _mm256_madd_epi16(acc, _mm256_set1_epi16(1));
#endif
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

static inline float scale(const uint8_t *p) {
    return _cvtsh_ss((uint16_t)(p[64] | p[65] << 8)) / 128.0f;
}

static inline __attribute__((always_inline)) void project(
        const uint8_t *weights, size_t rows, const Input *in, float *out,
        const int *reference, int lanes) {
    for (size_t r = 0; r < rows; ++r) {
        float total[2] = {0};
        for (int b = 0; b < BLOCKS; ++b) {
            const uint8_t *p = weights + (r * BLOCKS + b) * BYTES;
            __m256i acc[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int half = 0; half < 2; ++half) {
                __m256i packed = _mm256_loadu_si256((const __m256i *)(p + half * 32));
                for (int plane = 0; plane < 4; ++plane) {
                    __m256i q = _mm256_and_si256(packed, _mm256_set1_epi8(3));
                    int offset = b * 256 + half * 128 + plane * 32;
                    for (int k = 0; k < lanes; ++k) {
                        __m256i x = _mm256_loadu_si256((const __m256i *)(in[k].x + offset));
#ifdef __AVXVNNI__
                        acc[k] = _mm256_dpbusd_avx_epi32(acc[k], q, x);
#else
                        acc[k] = _mm256_add_epi16(acc[k], _mm256_maddubs_epi16(q, x));
#endif
                    }
                    packed = _mm256_srli_epi16(packed, 2);
                }
            }
            // Stored codes are 0,1,2. Subtract the activation sum once per block.
            for (int k = 0; k < lanes; ++k) {
                int dot = reduce(acc[k]) - in[k].sum[b];
                if (reference && reference[(k * rows + r) * BLOCKS + b] != dot) exit(3);
                total[k] += dot * scale(p);
            }
        }
        for (int k = 0; k < lanes; ++k) out[k * rows + r] = total[k];
    }
}

#ifdef __AVXVNNI__
#define SINGLE vnni_single
#define PAIR vnni_pair
#else
#define SINGLE avx2_single
#define PAIR avx2_pair
#endif

void SINGLE(const uint8_t *w, size_t n, const Input *x, float *y, const int *ref) {
    project(w, n, x, y, ref, 1);
}

void PAIR(const uint8_t *w, size_t n, const Input *x, float *y, const int *ref) {
    project(w, n, x, y, ref, 2);
}

#ifndef __AVXVNNI__
static void generate(Input *in, uint32_t seed) {
    for (int i = 0; i < WIDTH; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        in->x[i] = (int)(seed >> 24) - 128;
        in->sum[i / 256] += in->x[i];
    }
}

static void scalar(const uint8_t *w, size_t rows, const Input *in, float *out, int *ref) {
    for (size_t r = 0; r < rows; ++r) {
        float total = 0;
        for (int b = 0; b < BLOCKS; ++b) {
            const uint8_t *p = w + (r * BLOCKS + b) * BYTES;
            int dot = 0;
            for (int i = 0; i < 256; ++i) {
                int byte = p[(i / 128) * 32 + i % 32];
                int code = (byte >> (2 * (i / 32 % 4))) & 3;
                if (code == 3) exit(3);
                dot += (code - 1) * in->x[b * 256 + i];
            }
            ref[r * BLOCKS + b] = dot;
            total += dot * scale(p);
        }
        if (!isfinite(total)) exit(3);
        out[r] = total;
    }
}

static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(2);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp || fseek(fp, 0, SEEK_END)) return 2;
    long length = ftell(fp);
    if (length <= 0 || length % (BYTES * BLOCKS) || length > ROWS * BYTES * BLOCKS) return 2;
    size_t rows = (size_t)length / (BYTES * BLOCKS), size = rows * 2 * sizeof(float);
    uint8_t *weights = malloc(length);
    float *expected = malloc(size), *out = malloc(size);
    int *ref = malloc(rows * 2 * BLOCKS * sizeof(int));
    if (!weights || !expected || !out || !ref || fseek(fp, 0, SEEK_SET) ||
        fread(weights, 1, length, fp) != (size_t)length || fclose(fp)) return 2;
    Input in[2] = {0};
    for (int k = 0; k < 2; ++k) {
        generate(in + k, 165 + k);
        scalar(weights, rows, in + k, expected + k * rows, ref + k * rows * BLOCKS);
    }
    Projection *methods[] = {avx2_single, avx2_pair, vnni_single, vnni_pair};
    const char *order[] = {"ABDC", "BCAD", "CDBA", "DACB"};
    int vnni = __builtin_cpu_supports("avxvnni") != 0;
    if (rows == ROWS && !vnni) return 4;
    printf("{\"rows\":%zu,\"rounds\":[", rows);
    for (int r = -1; r < ROUNDS; ++r) {
        uint64_t times[4] = {0};
        const char *seq = order[r < 0 ? 0 : r % 4];
        for (int j = 0; j < 4; ++j) {
            int mode = seq[j] - 'A';
            if (!vnni && mode >= 2) continue;  // Small offline fixtures only.
            memset(out, 0xff, size);
            const int *check = r < 0 ? ref : NULL;
            uint64_t start = now();
            methods[mode](weights, rows, in, out, check);
            if (!(mode & 1))
                methods[mode](weights, rows, in + 1, out + rows, check ? check + rows * BLOCKS : NULL);
            times[mode] = now() - start;
            if (memcmp(expected, out, size)) return 3;
        }
        if (r >= 0)
            printf("%s{\"order\":\"%s\",\"ns\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]}",
                   r ? "," : "", seq, times[0], times[1], times[2], times[3]);
    }
    printf("],\"vnni\":%s,\"checked_dots\":%zu,\"checked_outputs\":%zu",
           vnni ? "true" : "false", 2 * rows * BLOCKS, 2 * rows);
    if (rows < ROWS) printf(",\"fixture_first\":[%.9g,%.9g]", out[0], out[rows]);
    puts("}");
    free(ref);
    free(out);
    free(expected);
    free(weights);
    return 0;
}
#endif

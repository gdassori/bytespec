// Maple output projection, two deterministic int8 inputs with scale 1/128.
// GGML Q4_K layout pinned to llama.cpp b13810. This is a kernel control only.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCKS = 8, BYTES = 144, WIDTH = 2048, VOCAB = 151936, ROUNDS = 8 };

typedef struct {
    int8_t x[WIDTH];
    int sum[BLOCKS][8];
} Input;

static void generate(Input *in, uint32_t seed) {
    for (int i = 0; i < WIDTH; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        in->x[i] = (int)(seed >> 24) - 128;
        in->sum[i / 256][i / 32 % 8] += in->x[i];
    }
}

static float half(const uint8_t *p) {
    return _cvtsh_ss((uint16_t)(p[0] | p[1] << 8));
}

// Decode the high bits separately, then accumulate one weight at a time.
static float reference(const uint8_t *row, const Input *in) {
    float total = 0;
    for (int b = 0; b < BLOCKS; ++b) {
        const uint8_t *p = row + b * BYTES;
        int scales[8], minima[8];
        for (int j = 0; j < 4; ++j) {
            scales[j] = p[4+j] % 64;
            minima[j] = p[8+j] % 64;
            scales[4+j] = p[12+j] % 16 + 16 * (p[4+j] / 64);
            minima[4+j] = p[12+j] / 16 + 16 * (p[8+j] / 64);
        }
        int dot = 0, correction = 0;
        for (int i = 0; i < 256; ++i) {
            int q = p[16 + (i / 64) * 32 + i % 32];
            q = (i % 64 < 32) ? q % 16 : q / 16;
            int a = in->x[256*b + i];
            dot += a * scales[i / 32] * q;
            correction += a * minima[i / 32];
        }
        total += half(p) * dot - half(p + 2) * correction;
    }
    return total / 128.0f;
}

static int reduce(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

// The two call sites specialize this loop for one or two activation vectors.
static inline __attribute__((always_inline)) void project(
        const uint8_t *weights, size_t rows, const Input *in, float *out, int lanes) {
    const __m256i mask = _mm256_set1_epi8(15);
    for (size_t r = 0; r < rows; ++r) {
        float total[2] = {0};
        for (int b = 0; b < BLOCKS; ++b) {
            const uint8_t *p = weights + (r * BLOCKS + b) * BYTES;
            const uint8_t *s = p + 4;
            __m256i acc[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            int correction[2] = {0};
            for (int j = 0; j < 8; j += 2) {
                __m256i packed = _mm256_loadu_si256((const __m256i *)(p + 16 + j * 16));
                for (int nibble = 0; nibble < 2; ++nibble) {
                    int g = j + nibble;
                    int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
                    int min = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
                    __m256i q = _mm256_and_si256(nibble ? _mm256_srli_epi16(packed, 4) : packed, mask);
                    for (int k = 0; k < lanes; ++k) {
                        const int8_t *x = in[k].x + b * 256 + g * 32;
                        // Each signed pair is bounded by 2 * 15 * 128, so no saturation.
                        __m256i pair = _mm256_maddubs_epi16(q, _mm256_loadu_si256((const __m256i *)x));
                        __m256i scaled = _mm256_madd_epi16(pair, _mm256_set1_epi16(scale));
                        acc[k] = _mm256_add_epi32(acc[k], scaled);
                        correction[k] += min * in[k].sum[b][g];
                    }
                }
            }
            float d = half(p), m = half(p + 2);
            for (int k = 0; k < lanes; ++k)
                total[k] += d * reduce(acc[k]) - m * correction[k];
        }
        for (int k = 0; k < lanes; ++k)
            out[k * rows + r] = total[k] / 128.0f;
    }
}

static uint64_t now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) exit(2);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp || fseek(fp, 0, SEEK_END)) return 2;
    long length = ftell(fp);
    if (length <= 0 || length % (BYTES * BLOCKS) || length > VOCAB * BYTES * BLOCKS) return 2;
    size_t rows = (size_t)length / (BYTES * BLOCKS), size = rows * 2 * sizeof(float);
    uint8_t *weights = malloc(length);
    float *expected = malloc(size), *out = malloc(size);
    if (!weights || !expected || !out || fseek(fp, 0, SEEK_SET) ||
        fread(weights, 1, length, fp) != (size_t)length || fclose(fp)) return 2;
    Input in[2] = {0};
    generate(in, 165);
    generate(in + 1, 166);
    for (int k = 0; k < 2; ++k) {
        for (size_t r = 0; r < rows; ++r) {
            float v = reference(weights + r * BYTES * BLOCKS, in + k);
            if (!isfinite(v)) return 3;
            expected[k * rows + r] = v;
        }
    }
    // One untimed warm-up of both paths, then alternate order within every pair.
    printf("{\"rows\":%zu,\"pairs\":[", rows);
    for (int round = -1; round < ROUNDS; ++round) {
        uint64_t elapsed[2];
        for (int step = 0; step < 2; ++step) {
            int fused = step ^ (round > 0 && round % 2);
            memset(out, 0xff, size);
            uint64_t start = now();
            if (fused) {
                project(weights, rows, in, out, 2);
            } else {
                project(weights, rows, in, out, 1);
                project(weights, rows, in + 1, out + rows, 1);
            }
            elapsed[fused] = now() - start;
            if (memcmp(expected, out, size)) return 3;
        }
        if (round >= 0)
            printf("%s{\"order\":\"%s\",\"separate_ns\":%" PRIu64 ",\"fused_ns\":%" PRIu64 "}",
                   round ? "," : "", round % 2 ? "BA" : "AB", elapsed[0], elapsed[1]);
    }
    printf("],\"verified_values_per_path\":%zu", 2 * rows);
    if (rows < VOCAB) printf(",\"fixture_first\":[%.9g,%.9g]", out[0], out[rows]);
    puts("}");
    free(out);
    free(expected);
    free(weights);
    return 0;
}

// GUI-165 study: processor twins of dense3 and of the ternary gate/up dot
// in mat.cl, for AVX2 with FMA. Two registers stand for one SIMD16 subgroup:
// lane l of a block still consumes columns l + 16*j in the order of j, as a
// product and seven fused multiply-adds, and each block is scaled into the
// lane sum with one more. Nothing is reassociated. The caller keeps MXCSR
// at its default: round to nearest, subnormals neither flushed nor zeroed.
//
// The order in which the sixteen lane sums are added is the GPU compiler's
// choice and no device run has recorded it. BS_CPU_SERIAL is the order of
// tests/mat_host.c, lanes 15 down to 0 onto zero. BS_CPU_TREE folds the
// upper half onto the lower half four times. Both are candidates only.
#ifndef BS_CPU_SPLIT_H
#define BS_CPU_SPLIT_H
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

enum { BS_CPU_SERIAL, BS_CPU_TREE };
#define BS_CPU_TARGET __attribute__((target("avx2,fma")))

// BS_CPU_FAULT breaks one property at a time, for the tests only.
#ifndef BS_CPU_FAULT
#define BS_CPU_FAULT 0
#endif

BS_CPU_TARGET static inline __m256 bs_cpu_mad(__m256 w, __m256 x, __m256 sum) {
#if BS_CPU_FAULT == 1
    return _mm256_add_ps(_mm256_mul_ps(w, x), sum);
#else
    return _mm256_fmadd_ps(w, x, sum);
#endif
}

// bs_half_load, bit for bit: F16C would quiet a signalling NaN.
static inline float bs_cpu_half(const unsigned char *addr) {
    uint16_t h;
    memcpy(&h, addr, 2);
    const uint32_t sign = (h & 0x8000u) << 16, magnitude = h & 0x7fffu;
    float value = (float)magnitude * 0x1p-24f;
    uint32_t bits;
    memcpy(&bits, &value, 4);
    if (magnitude >= 1024u) bits = (magnitude << 13) + ((magnitude < 0x7c00u ? 112u : 224u) << 23);
    bits |= sign;
    memcpy(&value, &bits, 4);
    return value;
}

BS_CPU_TARGET static inline float bs_cpu_reduce(__m256 lo, __m256 hi, int order) {
    float v[16];
    _mm256_storeu_ps(v, lo);
    _mm256_storeu_ps(v + 8, hi);
    if (order == BS_CPU_TREE) {
        for (unsigned n = 8; n; n /= 2)
            for (unsigned i = 0; i < n; ++i) v[i] += v[i + n];
        return v[0];
    }
    float sum = 0.0f;
    for (unsigned i = 16; i--;) sum += v[i];
    return sum;
}

#define BS_CPU_INLINE BS_CPU_TARGET static inline __attribute__((always_inline))

// bs_u27_weight3 for eight lanes. `hi` holds the fifth bits or, in the
// signed layout of pack.h, the top eight bits of each lane's 40.
BS_CPU_INLINE __m256 bs_cpu_u27(__m256i lo, __m256i hi, int j, int signed5) {
    if (!signed5)
        return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi32(lo, 4*j), _mm256_set1_epi32(15)),
            _mm256_and_si256(_mm256_srli_epi32(_mm256_slli_epi32(hi, 4), j), _mm256_set1_epi32(16))),
            _mm256_set1_epi32(13)));
    const __m256i bits = j < 6 ? _mm256_slli_epi32(lo, 27 - 5*j) :
        j == 6 ? _mm256_slli_epi32(_mm256_or_si256(_mm256_srli_epi32(lo, 30), _mm256_slli_epi32(hi, 2)), 27) :
        _mm256_slli_epi32(hi, 24);
    return _mm256_cvtepi32_ps(_mm256_srai_epi32(bits, 27));
}

BS_CPU_INLINE int bs_cpu_dense3_rows(float *a, const uint32_t *p, const unsigned char *w,
                                     uint32_t first, uint32_t last, int signed5, int order) {
    const uint32_t width = p[2], rows = p[3], blocks = width / 128;
    if (first > last || last > rows || rows > 248320 || p[4] != 3 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[13] ||
        (width != 256 && width != 512 && width != 2048 && width != 4096 && width != 8192)) return 0;
    for (uint32_t row = first; row < last; ++row) {
        const unsigned char *base = w + (size_t)row*p[6], *scales = base + 80*blocks;
        __m256 sum[2][3];
        for (unsigned i = 0; i < 6; ++i) sum[i/3][i%3] = _mm256_setzero_ps();
        for (uint32_t b = 0; b < blocks; b += 2) {
            const unsigned char *src = base + 80*b;
            const __m256 s0 = _mm256_set1_ps(bs_cpu_half(scales + 2*b));
            const __m256 s1 = _mm256_set1_ps(bs_cpu_half(scales + 2*b + 2));
            for (unsigned half = 0; half < 2; ++half) {
                const float *x = a + p[0] + 128*b + 8*half;
                const __m256i lo0 = _mm256_loadu_si256((const __m256i *)(src + 32*half));
                const __m256i lo1 = _mm256_loadu_si256((const __m256i *)(src + 80 + 32*half));
                const __m256i hi0 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(src + 64 + 8*half)));
                const __m256i hi1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(src + 144 + 8*half)));
                // Six chains stay in registers. The compiler must see j.
                const float *x0 = x, *x1 = x + width, *x2 = x + 2*width;
                __m256 w0 = bs_cpu_u27(lo0, hi0, 0, signed5), w1 = bs_cpu_u27(lo1, hi1, 0, signed5);
                __m256 f0 = _mm256_mul_ps(w0, _mm256_loadu_ps(x0));
                __m256 f1 = _mm256_mul_ps(w0, _mm256_loadu_ps(x1));
                __m256 f2 = _mm256_mul_ps(w0, _mm256_loadu_ps(x2));
                __m256 g0 = _mm256_mul_ps(w1, _mm256_loadu_ps(x0 + 128));
                __m256 g1 = _mm256_mul_ps(w1, _mm256_loadu_ps(x1 + 128));
                __m256 g2 = _mm256_mul_ps(w1, _mm256_loadu_ps(x2 + 128));
#define BS_CPU_STEP(j) \
                w0 = bs_cpu_u27(lo0, hi0, j, signed5); \
                w1 = bs_cpu_u27(lo1, hi1, j, signed5); \
                f0 = bs_cpu_mad(w0, _mm256_loadu_ps(x0 + 16*j), f0); \
                f1 = bs_cpu_mad(w0, _mm256_loadu_ps(x1 + 16*j), f1); \
                f2 = bs_cpu_mad(w0, _mm256_loadu_ps(x2 + 16*j), f2); \
                g0 = bs_cpu_mad(w1, _mm256_loadu_ps(x0 + 128 + 16*j), g0); \
                g1 = bs_cpu_mad(w1, _mm256_loadu_ps(x1 + 128 + 16*j), g1); \
                g2 = bs_cpu_mad(w1, _mm256_loadu_ps(x2 + 128 + 16*j), g2);
                BS_CPU_STEP(1) BS_CPU_STEP(2) BS_CPU_STEP(3) BS_CPU_STEP(4)
                BS_CPU_STEP(5) BS_CPU_STEP(6) BS_CPU_STEP(7)
#undef BS_CPU_STEP
                const __m256 first3[3] = {f0, f1, f2}, second3[3] = {g0, g1, g2};
                for (unsigned t = 0; t < 3; ++t) {
#if BS_CPU_FAULT == 2
                    sum[half][t] = _mm256_fmadd_ps(second3[t], s1, sum[half][t]);
                    sum[half][t] = _mm256_fmadd_ps(first3[t], s0, sum[half][t]);
#else
                    sum[half][t] = _mm256_fmadd_ps(first3[t], s0, sum[half][t]);
                    sum[half][t] = _mm256_fmadd_ps(second3[t], s1, sum[half][t]);
#endif
                }
            }
        }
        float *y = a + p[1] + row;
        for (unsigned t = 0; t < 3; ++t) y[t*rows] = bs_cpu_reduce(sum[0][t], sum[1][t], order);
    }
    return 1;
}

// Rows [first, last) of dense3, or of dense3_signed with `signed5`: three
// positions of one U27 matrix. The parameters, the guards and the outputs
// are those of the kernel. Returns zero without reading anything where
// the kernel would return early.
BS_CPU_TARGET static inline int bs_cpu_dense3(float *a, const uint32_t *p, const unsigned char *w,
                                              uint32_t first, uint32_t last, int signed5, int order) {
    return signed5 ? bs_cpu_dense3_rows(a, p, w, first, last, 1, order)
                   : bs_cpu_dense3_rows(a, p, w, first, last, 0, order);
}

#define bs_cpu_t3(bits, j) _mm256_cvtepi32_ps(_mm256_sub_epi32( \
    _mm256_and_si256(_mm256_srli_epi32(bits, 2*(j)), _mm256_set1_epi32(3)), _mm256_set1_epi32(1)))

// One expert row for one token, as bs_gu_dot with ternary codes: `blocks`
// blocks of 32 code bytes, then one scale code per block. `t3` holds the
// 256 values of bs_t3_scale. `out` receives gate and up.
BS_CPU_TARGET static inline void bs_cpu_gu_row(const float *x, const unsigned char *gate,
                                               const unsigned char *up, uint32_t blocks,
                                               const float *t3, int order, float *out) {
    __m256 sum[2][2] = {{_mm256_setzero_ps(), _mm256_setzero_ps()},
                        {_mm256_setzero_ps(), _mm256_setzero_ps()}};
    for (uint32_t b = 0; b < blocks; ++b) {
        const __m256 gs = _mm256_set1_ps(t3[gate[32*blocks + b]]);
        const __m256 us = _mm256_set1_ps(t3[up[32*blocks + b]]);
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned char *g = gate + 32*b + 8*half, *u = up + 32*b + 8*half;
            const __m256i gb = _mm256_or_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)g)),
                _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(g + 16))), 8));
            const __m256i ub = _mm256_or_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)u)),
                _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(u + 16))), 8));
            const float *v = x + 128*b + 8*half;
            __m256 gp = _mm256_mul_ps(bs_cpu_t3(gb, 0), _mm256_loadu_ps(v));
            __m256 upart = _mm256_mul_ps(bs_cpu_t3(ub, 0), _mm256_loadu_ps(v));
#define BS_CPU_STEP(j) \
            gp = bs_cpu_mad(bs_cpu_t3(gb, j), _mm256_loadu_ps(v + 16*j), gp); \
            upart = bs_cpu_mad(bs_cpu_t3(ub, j), _mm256_loadu_ps(v + 16*j), upart);
            BS_CPU_STEP(1) BS_CPU_STEP(2) BS_CPU_STEP(3) BS_CPU_STEP(4)
            BS_CPU_STEP(5) BS_CPU_STEP(6) BS_CPU_STEP(7)
#undef BS_CPU_STEP
            sum[half][0] = _mm256_fmadd_ps(gp, gs, sum[half][0]);
            sum[half][1] = _mm256_fmadd_ps(upart, us, sum[half][1]);
        }
    }
    out[0] = bs_cpu_reduce(sum[0][0], sum[1][0], order);
    out[1] = bs_cpu_reduce(sum[0][1], sum[1][1], order);
}
#endif

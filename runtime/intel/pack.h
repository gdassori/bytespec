#ifndef BYTESPEC_INTEL_PACK_H
#define BYTESPEC_INTEL_PACK_H

#include <stdint.h>
#include <string.h>

// All sizes are bytes. Inputs and packed fields use little-endian order.
// Invalid geometries return zero so the caller can reject them before upload.
static inline size_t original_row_bytes(uint32_t kind, uint32_t width) {
    const size_t n = width;
    switch (kind) {
        case 0: return n * 4;
        case 1: return n * 2;
        case 8: return n % 32 ? 0 : n / 32 * 34;
        case 64: return n % 128 ? 0 : n / 128 * 40;
        case 66: return n % 128 ? 0 : n / 128 * 80;
        case 67: return n % 512 ? 0 : n / 512 * 108;
        case 68: return n % 128 ? 0 : n / 128 * 108;
        default: return 0;
    }
}

static inline size_t packed_row_bytes(uint32_t kind, uint32_t width) {
    if (!original_row_bytes(kind, width)) return 0;
    const size_t n = width / 128;
    // One group of 16 lanes holds 8 digits per lane. Scales follow the
    // entire row so the coefficient planes all begin on dword boundaries.
    switch (kind) {
        case 64: return (n * 50 + 3) & ~(size_t)3;
        case 66: return (n * 82 + 3) & ~(size_t)3;
        case 67: return n * 33;
        case 68: return (n * 114 + 3) & ~(size_t)3;
        default: return original_row_bytes(kind, width);
    }
}

// Each lane's eight centered digits form a little-endian 40-bit stream.
// The row and planar layouts differ only in where those 32+8 bits land.
static inline int bs_signed_u27_block(const unsigned char *src, unsigned char *lo,
                                      unsigned char *hi) {
    for (unsigned lane = 0; lane < 16; ++lane) {
        uint32_t low;
        memcpy(&low, src + 4*lane, sizeof(low));
        const unsigned high = src[64 + lane];
        uint64_t bits = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned code = ((low >> (4*j)) & 15u) | (((high >> j) & 1u) << 4);
            if (code > 26) return 0;
            bits |= (uint64_t)((code - 13u) & 31u) << (5*j);
        }
        const uint32_t word = (uint32_t)bits;
        memcpy(lo + 4*lane, &word, sizeof(word));
        hi[lane] = (unsigned char)(bits >> 32);
    }
    return 1;
}

// Recode an already packed U27_1 matrix into a separate row-major buffer.
static inline int bs_signed_u27_rows(const unsigned char *src, unsigned char *dst,
                                     uint32_t width, size_t rows) {
    const size_t stride = packed_row_bytes(66, width);
    if (!src || !dst || !stride || !rows || rows > SIZE_MAX / stride) return 0;
    const uintptr_t a = (uintptr_t)src, b = (uintptr_t)dst;
    if ((a < b ? b-a : a-b) < rows*stride) return 0;
    const size_t end = width/128*80;
    for (size_t row = 0; row < rows; ++row, src += stride, dst += stride) {
        for (size_t block = 0; block < end; block += 80)
            if (!bs_signed_u27_block(src + block, dst + block, dst + block + 64)) return 0;
        // Keep binary16 scales and any row-alignment padding verbatim.
        memcpy(dst + end, src + end, stride - end);
    }
    return 1;
}

// Both pointers address entire matrices. Disjoint row ranges can be packed
// in parallel because each writes a separate interval in all three planes.
// As with the row encoder, discard the output if any range fails.
static inline int bs_signed_u27_planes(const unsigned char *src, unsigned char *dst,
                                      uint32_t width, size_t rows, size_t first, size_t count) {
    if (!src || !dst || (width != 256 && width != 2048) || rows < 8192 || rows > 248320 ||
        first >= rows || !count || count > rows-first) return 0;
    const size_t blocks = width/128, stride = 82*blocks;
    if (rows > SIZE_MAX/stride) return 0;
    const size_t bytes = rows*stride, total = rows*blocks;
    const uintptr_t a = (uintptr_t)src, b = (uintptr_t)dst;
    if (a > UINTPTR_MAX-(bytes-1) || b > UINTPTR_MAX-(bytes-1) ||
        (a < b ? b-a : a-b) < bytes) return 0;

    unsigned char *high = dst + 64*total, *scales = dst + 80*total;
    for (size_t row = first; row < first+count; ++row) {
        const unsigned char *input = src + row*stride;
        const size_t base = row*blocks;
        for (size_t block = 0; block < blocks; ++block) {
            const size_t index = base + block;
            if (!bs_signed_u27_block(input + 80*block, dst + 64*index, high + 16*index))
                return 0;
        }
        memcpy(scales + 2*base, input + 80*blocks, 2*blocks);
    }
    return 1;
}

// Recode packed ternary (kind 67) or five-level (kind 64) rows for the
// signed expert kernels. A lane keeps its two or three bytes in the same
// planes, but digit j becomes the two's-complement weight in bits 2j..2j+1
// or 3j..3j+2 of that lane's little-endian word. Row size, scales and
// padding are unchanged, so src may equal dst; otherwise they must not
// overlap. Digits outside 0..2 or 0..4 have no signed form: the whole call
// is rejected before anything is written.
static inline int bs_signed_code_rows(uint32_t kind, uint32_t width, size_t rows,
                                      const unsigned char *src, unsigned char *dst) {
    const size_t stride = packed_row_bytes(kind, width);
    if ((kind != 64 && kind != 67) || !src || !dst || !stride || !rows ||
        rows > SIZE_MAX / stride) return 0;
    const uintptr_t a = (uintptr_t)src, b = (uintptr_t)dst;
    if (a != b && (a < b ? b-a : a-b) < rows*stride) return 0;
    const int pentary = kind == 64;
    const unsigned bytes = pentary ? 48 : 32, bias = pentary ? 2 : 1, limit = 2*bias;
    const size_t blocks = width / 128;
    for (int write = 0; write < 2; ++write)
        for (size_t row = 0; row < rows; ++row) {
            const unsigned char *in = src + row*stride;
            unsigned char *out = dst + row*stride;
            for (size_t i = 0; i < 16*blocks; ++i) {
                const size_t at = bytes*(i/16) + i%16;
                const unsigned low = in[at] | ((unsigned)in[at+16] << 8);
                const unsigned high = pentary ? in[at+32] : 0;
                uint32_t word = 0;
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned digit = ((low >> (2*j)) & 3u) | (((high >> j) & 1u) << 2);
                    if (digit > limit) return 0;
                    word |= ((digit - bias) & (pentary ? 7u : 3u)) << ((pentary ? 3 : 2)*j);
                }
                if (!write) continue;
                out[at] = (unsigned char)word;
                out[at+16] = (unsigned char)(word >> 8);
                if (pentary) out[at+32] = (unsigned char)(word >> 16);
            }
            if (write && a != b) memcpy(out + bytes*blocks, in + bytes*blocks, stride - bytes*blocks);
        }
    return 1;
}

// Build tables once per worker, independent of weight count. For each group
// of 32 columns, table entry k contributes a disjoint set of bits to the
// sixteen packed pairs. The two fragments from columns 30..31 share a
// single source byte across two neighboring groups.
typedef struct {
    uint64_t bits[8][256];
} bs_trit_lut;

static inline void bs_init_trits(bs_trit_lut *table) {
    for (unsigned byte = 0; byte < 256; ++byte) {
        unsigned digits[5], code = byte;
        for (unsigned j = 0; j < 5; ++j) {
            digits[j] = (code * 3) >> 8;
            code = (code * 3) & 255;
        }
        for (unsigned i = 0; i < 8; ++i) {
            uint64_t word = 0;
            for (unsigned j = 0; j < 5; ++j) {
                unsigned col;
                if (i < 4) col = 4 * j + i;
                else if (i < 6) col = j < 4 ? 20 + 4 * (i - 4) + j : 28 + i - 4;
                else {
                    if (j / 2 != i - 6) continue;
                    col = 30 + j % 2;
                }
                // Each byte describes lanes k and k+8. A nibble holds
                // columns lane and lane+16, respectively.
                unsigned shift = 8 * (col % 8) + 4 * ((col / 8) % 2) + 2 * (col / 16);
                word |= (uint64_t)digits[j] << shift;
            }
            table->bits[i][byte] = word;
        }
    }
}

static inline uint64_t bs_trits32(const bs_trit_lut *t, const unsigned char *hi,
                                  const unsigned char *lo, unsigned g) {
    const unsigned char *first = lo + 4 * g;
    return t->bits[0][first[0]] | t->bits[1][first[1]]
         | t->bits[2][first[2]] | t->bits[3][first[3]]
         | t->bits[4][lo[16 + 2 * g]] | t->bits[5][lo[17 + 2 * g]]
         | t->bits[6 + (g % 2)][hi[g / 2]];
}

static inline void bs_pack_t3(const bs_trit_lut *t, const unsigned char *hi,
                              const unsigned char *lo, unsigned char *dst) {
    const uint64_t m = UINT64_C(0x0f0f0f0f0f0f0f0f);
    for (unsigned j = 0; j < 2; ++j) {
        uint64_t a = bs_trits32(t, hi, lo, 2 * j);
        uint64_t b = bs_trits32(t, hi, lo, 2 * j + 1);
        const uint64_t first = (a & m) | ((b & m) << 4);
        const uint64_t last = ((a >> 4) & m) | (b & ~m);
        memcpy(dst + 16 * j, &first, 8);
        memcpy(dst + 16 * j + 8, &last, 8);
    }
}

static inline void bs_unpack_u(const bs_trit_lut *t, const unsigned char *src,
                               unsigned parts, unsigned char values[128]) {
    const unsigned hi[] = {2, 52, 54, 104};
    const unsigned lo[] = {4, 28, 56, 80};
    const uint64_t ones = UINT64_C(0x0101010101010101);
    for (unsigned g = 0; g < 4; ++g) {
        uint64_t lanes[4] = {0};
        for (unsigned k = 0; k < parts; ++k) {
            uint64_t v = bs_trits32(t, src + hi[k], src + lo[k], g);
            // Every partial sum is <=80, so the four independent SIMD
            // streams can use ordinary integer arithmetic without carries.
            // A pair nibble spans 16 columns. Byte fields from least to
            // most significant describe offsets 0, 16, 8, 24.
            lanes[0] = 3 * lanes[0] + (v & (3 * ones));
            lanes[1] = 3 * lanes[1] + ((v >> 4) & (3 * ones));
            lanes[2] = 3 * lanes[2] + ((v >> 2) & (3 * ones));
            lanes[3] = 3 * lanes[3] + ((v >> 6) & (3 * ones));
        }
        memcpy(values + g * 32, lanes, 32);
    }
}

static inline void bs_unpack_p5(const unsigned char *src, unsigned char values[128]) {
    uint64_t high = 0;
    memcpy(&high, src + 32, 6);
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned idx = 8 * (i / 4) + i % 4;
        unsigned a = src[idx], b = src[idx + 4];
        unsigned pair = (a & 1) | ((b & 1) << 1) | ((high & 7) << 2);
        high >>= 3;
        a = ((a >> 1) * 125) >> 7;
        b = ((b >> 1) * 125) >> 7;
        pair = (pair * 25) >> 5;
        unsigned char *out = values + 32 * (i / 4) + i % 4;
        out[0] = a / 25;
        out[4] = (a / 5) % 5;
        out[8] = a % 5;
        out[12] = b / 25;
        out[16] = (b / 5) % 5;
        out[20] = b % 5;
        out[24] = pair / 5;
        out[28] = pair % 5;
    }
}

static inline void bs_store_codes(unsigned kind, const unsigned char v[128], unsigned char *dst) {
    const unsigned nbits = kind == 64 ? 2 : 4;
    const unsigned mask = (1u << nbits) - 1;
    // Byte planes store 2 or 4 consecutive digits of the same lane per
    // byte. U81 requires two additional bit planes before the top bit.
    for (unsigned lane = 0; lane < 16; ++lane) {
        unsigned low = 0, mid = 0, high = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned value = v[lane + 16 * j];
            low |= (value & mask) << (nbits * j);
            if (kind == 68) mid |= ((value >> 4) & 3) << (2 * j);
            high |= (value >> (kind == 68 ? 6 : nbits)) << j;
        }
        if (kind == 64) {
            dst[lane] = (unsigned char)low;
            dst[16 + lane] = (unsigned char)(low >> 8);
            dst[32 + lane] = (unsigned char)high;
        } else {
            memcpy(dst + 4 * lane, &low, 4);
            if (kind == 68) {
                memcpy(dst + 64 + 2 * lane, &mid, 2);
                dst[96 + lane] = (unsigned char)high;
            } else dst[64 + lane] = (unsigned char)high;
        }
    }
}

// The caller validates source and destination spans against both row sizes.
// No intermediate tensor is required. T3_2 retains the original scale code,
// and the other formats keep their binary16 scales bit-for-bit.
static inline void pack_rows(uint32_t kind, uint32_t width, size_t rows,
                             const unsigned char *src, unsigned char *dst) {
    const size_t stride = packed_row_bytes(kind, width);
    const size_t raw = original_row_bytes(kind, width);
    if (!stride || !rows || rows > SIZE_MAX / stride || rows > SIZE_MAX / raw) return;
    if (kind < 64) {
        memcpy(dst, src, raw * rows);
        return;
    }
    static _Thread_local bs_trit_lut table;
    static _Thread_local int initialized;
    if (kind != 64 && !initialized) {
        bs_init_trits(&table);
        initialized = 1;
    }
    const unsigned bytes = kind == 67 ? 32 : kind == 64 ? 48 : kind == 66 ? 80 : 112;
    const size_t blocks = width / 128;
    for (size_t row = 0; row < rows; ++row, src += raw, dst += stride) {
        unsigned char *scales = dst + bytes * blocks;
        if (kind == 67) {
            for (size_t b = 0; b < blocks; b += 4) {
                const unsigned char *s = src + b / 4 * 108;
                memcpy(scales + b, s, 4);
                for (unsigned sub = 0; sub < 4; ++sub)
                    bs_pack_t3(&table, s + 4 + 2 * sub, s + 12 + 24 * sub, dst + (b + sub) * 32);
            }
        } else {
            for (size_t b = 0; b < blocks; ++b) {
                const unsigned char *s = src + b * (kind == 64 ? 40 : kind == 66 ? 80 : 108);
                unsigned char values[128];
                if (kind == 64) bs_unpack_p5(s, values);
                else bs_unpack_u(&table, s, kind == 66 ? 3 : 4, values);
                bs_store_codes(kind, values, dst + bytes * b);
                memcpy(scales + 2 * b, s + (kind == 64 ? 38 : 0), 2);
            }
            if (blocks % 2) memset(scales + 2 * blocks, 0, 2);
        }
    }
}
#endif

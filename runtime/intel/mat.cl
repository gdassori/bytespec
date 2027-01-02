#ifndef BS_MAT_TEST
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

// One SIMD16 subgroup owns a complete row. A lane consumes columns
// lane + 16*j. Two dense positions reuse every coefficient and scale.
// The parameters are x, y, width, rows, batch, kind, packed row bytes,
// active count, selection, tier map, per-slot flag, depth and expert count.
#define BS_MAT_INLINE static inline __attribute__((always_inline))

BS_MAT_INLINE float bs_half_load(global const uchar *addr) {
    const uint h = *(global const ushort *)addr;
    const uint sign = (h & 0x8000u) << 16;
    const uint magnitude = h & 0x7fffu;
    // Binary16 subnormals are normal in FP32. Keep all arithmetic in FP32
    // so that a device with half-subnormal flushing still preserves them.
    if (magnitude < 1024u)
        return as_float(sign | as_uint((float)magnitude * 0x1p-24f));
    const uint bias = magnitude < 0x7c00u ? 112u : 224u;
    return as_float(sign | ((magnitude << 13) + (bias << 23)));
}

// Nearest binary32 of 2^((i-328)/32) for i=0..31. Scale by an exact
// power of two via the exponent field. The stored zero is a sentinel.
constant uint bs_t3_base[32] = {
    0x3a5744fdu, 0x3a5bfbb8u, 0x3a60ccdfu, 0x3a65b907u,
    0x3a6ac0c7u, 0x3a6fe4bau, 0x3a75257du, 0x3a7a83b3u,
    0x3a800000u, 0x3a82cd87u, 0x3a85aac3u, 0x3a88980fu,
    0x3a8b95c2u, 0x3a8ea43au, 0x3a91c3d3u, 0x3a94f4f0u,
    0x3a9837f0u, 0x3a9b8d3au, 0x3a9ef532u, 0x3aa27043u,
    0x3aa5fed7u, 0x3aa9a15bu, 0x3aad583fu, 0x3ab123f6u,
    0x3ab504f3u, 0x3ab8fbafu, 0x3abd08a4u, 0x3ac12c4du,
    0x3ac5672au, 0x3ac9b9beu, 0x3ace248cu, 0x3ad2a81eu
};

BS_MAT_INLINE float bs_t3_scale(uint code) {
    const uint bits = bs_t3_base[code & 31u] + ((code >> 5) << 23);
    return as_float(code ? bits : 0u);
}

// Independent raw T3_2 control. The original block stores four scale codes,
// eight high bytes and four sets of twenty-four low bytes.
BS_MAT_INLINE int bs_raw_digit(global const uchar *src, uint sub, uint col) {
    const uint group = col / 32, j = (col % 32) / 4, k = col % 4;
    const uint offset = j < 5 ? 2 + 4*group + k : j < 7 ? 18 + 2*group + j-5 :
                        k < 2 ? 18 + 2*group + k : group/2;
    const uint digit = j < 5 ? j : j < 7 ? k : k < 2 ? 4 : 2*(group%2) + k-2;
    const uint power = digit == 0 ? 1 : digit == 1 ? 3 : digit == 2 ? 9 : digit == 3 ? 27 : 81;
    const uint index = offset < 2 ? 4 + 2*sub + offset : 10 + 24*sub + offset;
    return (int)((((uint)src[index] * power) & 255u) * 3u >> 8) - 1;
}

BS_MAT_INLINE float bs_mad16(float x, float y, float sum) {
#ifdef BS_MAT_TEST
    return fma(x, y, sum);
#else
    float next;
    __asm__ volatile("mad (M1, 16) %0(0,0)<1> %1(0,0)<1;1,0> "
                     "%2(0,0)<1;1,0> %3(0,0)<1;1,0>"
                     : "=rw"(next) : "rw"(x), "rw"(y), "rw"(sum));
    return next;
#endif
}

BS_MAT_INLINE void bs_project(global float *a, global const uint *p,
                              global const uchar *w, uint kind, int raw) {
    const uint lane = get_local_id(0);
    uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint slot = get_group_id(2);
    const uint width = p[2], rows = p[3], batch = p[4], active = p[7];
    const int four_routed = kind == 64 && batch == 4 && active == 8;
    if (row >= rows || (batch != 1 && batch != 2 && !four_routed) ||
        slot >= (active ? active * batch : 1u)) return;
    uint x = p[0], y = p[1] + row;
    const int paired = batch == 2 && !active;
    if (active) {
        const float id = a[p[8] + slot];
        if (!(id >= 0.0f && id < (float)p[12]) || (float)(uint)id != id) return;
        const float local_id = a[p[9] + (uint)id];
        // The other quantization tier owns an unmapped (-1) slot.
        if (!(local_id >= 0.0f && local_id < (float)p[11]) || (float)(uint)local_id != local_id) return;
        row += (uint)local_id * rows;
        x += (p[10] ? slot : slot / active) * width;
        y += slot * rows;
    }
    global const uchar *base = w + row * p[6];
    float sum = 0.0f, second = 0.0f;
    if (kind < 64) {
        for (uint i = lane; i < width; i += 16) {
            float value;
            if (kind == 0) value = ((global const float *)base)[i];
            else if (kind == 1) value = bs_half_load(base + 2*i);
            else {
                global const uchar *q = base + (i / 32) * 34;
                value = (float)as_char(q[2 + i % 32]) * bs_half_load(q);
            }
            // Start each Q8_0 chain with a varying product for the vISA operand.
            if (kind == 8) {
                sum = i < 16 ? value * a[x + i] : bs_mad16(value, a[x + i], sum);
                if (paired) {
                    const float v = a[x + width + i];
                    second = i < 16 ? value * v : bs_mad16(value, v, second);
                }
            } else {
                sum = fma(value, a[x + i], sum);
                if (paired) second = fma(value, a[x + width + i], second);
            }
        }
    } else {
        const uint blocks = width / 128;
        const uint bytes = kind == 67 ? 32 : kind == 64 ? 48 : kind == 66 ? 80 : 112;
        for (uint b = 0; b < blocks; ++b) {
            global const uchar *src = raw ? base + (b / 4) * 108 : base + b * bytes;
            uint lo = 0, mid = 0, hi = 0;
            float scale;
            if (raw) {
                scale = bs_t3_scale(src[b % 4]);
            } else {
                global const uchar *scales = base + blocks * bytes;
                if (kind == 67 || kind == 64) {
                    lo = src[lane] | ((uint)src[16 + lane] << 8);
                    if (kind == 64) hi = src[32 + lane];
                } else {
                    lo = ((global const uint *)src)[lane];
                    if (kind == 68) mid = ((global const ushort *)(src + 64))[lane];
                    hi = src[(kind == 68 ? 96 : 64) + lane];
                }
                scale = kind == 67 ? bs_t3_scale(scales[b]) : bs_half_load(scales + 2*b);
            }

            float part = 0.0f, other = 0.0f;
            #pragma unroll 8
            for (uint j = 0; j < 8; ++j) {
                int q;
                if (raw) q = bs_raw_digit(src, b % 4, lane + 16*j);
                else if (kind == 67) q = (int)((lo >> (2*j)) & 3u) - 1;
                else if (kind == 64)
                    q = (int)(((lo >> (2*j)) & 3u) | (((hi >> j) & 1u) << 2)) - 2;
                else if (kind == 66)
                    q = (int)(((lo >> (4*j)) & 15u) | (((hi >> j) & 1u) << 4)) - 13;
                else
                    q = (int)(((lo >> (4*j)) & 15u) | (((mid >> (2*j)) & 3u) << 4)
                              | (((hi >> j) & 1u) << 6)) - 40;
                const float weight = (float)q;
                const uint pos = x + b*128 + lane + 16*j;
                // Seed with a varying value before passing registers to vISA.
                part = !j ? weight * a[pos] : raw ? fma(weight, a[pos], part)
                                                  : bs_mad16(weight, a[pos], part);
                if (paired) {
                    float v = a[pos + width];
                    other = !j ? weight * v : raw ? fma(weight, v, other) : bs_mad16(weight, v, other);
                }
            }
            sum = fma(part, scale, sum);
            if (paired) second = fma(other, scale, second);
        }
    }
    float result = sub_group_reduce_add(sum);
    if (lane == 0) a[y] = result;
    if (paired) {
        float other = sub_group_reduce_add(second);
        if (lane == 0) a[y + rows] = other;
    }
}

#define BS_MAT(name, kind, raw) \
    __attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1))) \
    kernel void name(global float *a, global const uint *p, global const uchar *w) { \
        bs_project(a, p, w, kind, raw); \
    }
BS_MAT(mat0, 0, 0)
BS_MAT(mat1, 1, 0)
BS_MAT(mat8, 8, 0)
BS_MAT(mat64, 64, 0)
BS_MAT(mat66, 66, 0)
BS_MAT(mat67, 67, 0)
BS_MAT(mat68, 68, 0)
BS_MAT(control67, 67, 1)
#undef BS_MAT

// Four HC lanes of one MTP token share the ingress matrix. Preserve the
// original mat8 lane order and first multiply; only reuse weights/scales.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void mat8_quad(global float *a, global const uint *p, global const uchar *w) {
    const uint lane = get_local_id(0);
    const uint row = get_group_id(0) + get_num_groups(0)*get_group_id(1);
    const uint width = p[2], rows = p[3];
    if (get_group_id(2) || row >= rows || p[4] != 4 || p[5] != 8 || p[7] || p[13] ||
        !width || width > 8192 || width % 32 || p[6] != 34*(width/32)) return;
    global const float *x = a + p[0];
    global const uchar *base = w + row*p[6];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0; b < width/32; ++b) {
        global const uchar *q = base + 34*b;
        const float scale = bs_half_load(q);
        #pragma unroll 2
        for (uint j = 0; j < 2; ++j) {
            const uint i = 32*b + lane + 16*j;
            const float value = (float)as_char(q[2 + lane + 16*j])*scale;
            if (!b && !j) {
                s0 = value*x[i];
                s1 = value*x[width+i];
                s2 = value*x[2*width+i];
                s3 = value*x[3*width+i];
            } else {
                s0 = bs_mad16(value, x[i], s0);
                s1 = bs_mad16(value, x[width+i], s1);
                s2 = bs_mad16(value, x[2*width+i], s2);
                s3 = bs_mad16(value, x[3*width+i], s3);
            }
        }
    }
    const float y0 = sub_group_reduce_add(s0), y1 = sub_group_reduce_add(s1);
    const float y2 = sub_group_reduce_add(s2), y3 = sub_group_reduce_add(s3);
    if (!lane) {
        global float *y = a + p[1] + row;
        y[0] = y0;
        y[rows] = y1;
        y[2*rows] = y2;
        y[3*rows] = y3;
    }
}

// A U27 lane consumes eight low nibbles and the corresponding eight
// fifth bits. Shift the entire high plane once before extracting digits.
BS_MAT_INLINE float bs_u27_weight(uint lo, uint hi, uint j) {
    return (float)((int)(((lo >> (4*j)) & 15u) | ((hi >> j) & 16u)) - 13);
}

// Three or four independent FP32 accumulators share one weight decode.
// The entry point fixes the batch at compile time so triple never loads,
// accumulates or reduces a fourth position. Keep mat66/68's block order.
typedef struct { float t0, t1, t2, t3; } bs_dense_sums;

BS_MAT_INLINE bs_dense_sums bs_dense_mad(bs_dense_sums sums, float w,
                                         global const float *x, uint width, int fourth) {
    const float x0 = x[0], x1 = x[width], x2 = x[2*width];
    const float x3 = fourth ? x[3*width] : 0.0f;
    sums.t0 = bs_mad16(w, x0, sums.t0);
    sums.t1 = bs_mad16(w, x1, sums.t1);
    sums.t2 = bs_mad16(w, x2, sums.t2);
    if (fourth) sums.t3 = bs_mad16(w, x3, sums.t3);
    return sums;
}

BS_MAT_INLINE bs_dense_sums bs_dense_float(global const float *x, global const uchar *base,
                                           uint width, int binary16, int fourth) {
    const uint lane = get_local_id(0);
    bs_dense_sums sums = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < width) {
        // Seed the vISA accumulator registers with the same first FMA as
        // mat0/mat1, preserving the rounding and sign of a zero result.
        const float w = binary16 ? bs_half_load(base + 2*lane) : ((global const float *)base)[lane];
        sums.t0 = fma(w, x[lane], 0.0f);
        sums.t1 = fma(w, x[width + lane], 0.0f);
        sums.t2 = fma(w, x[2*width + lane], 0.0f);
        if (fourth) sums.t3 = fma(w, x[3*width + lane], 0.0f);
        for (uint i = lane + 16; i < width; i += 16) {
            const float value = binary16 ? bs_half_load(base + 2*i) : ((global const float *)base)[i];
            sums = bs_dense_mad(sums, value, x + i, width, fourth);
        }
    }
    return sums;
}

BS_MAT_INLINE bs_dense_sums bs_dense_quant(global const float *x, global const uchar *base,
                                           uint width, int u81, int fourth) {
    const uint lane = get_local_id(0), blocks = width / 128, bytes = u81 ? 112 : 80;
    global const uchar *scales = base + bytes * blocks;
    bs_dense_sums sums = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0; b < blocks; ++b) {
        global const uchar *src = base + b * bytes;
        const uint lo = ((global const uint *)src)[lane];
        const uint mid = u81 ? (uint)((global const ushort *)(src + 64))[lane] << 4 : 0u;
        const uint hi = (uint)src[(u81 ? 96 : 64) + lane] << (u81 ? 6 : 4);
        const float scale = bs_half_load(scales + 2*b);
        global const float *block = x + 128*b + lane;
        bs_dense_sums part;
        #pragma unroll 8
        for (uint j = 0; j < 8; ++j) {
            const float weight = u81
                ? (float)((int)(((lo >> (4*j)) & 15u) | ((mid >> (2*j)) & 48u)
                                 | ((hi >> j) & 64u)) - 40)
                : bs_u27_weight(lo, hi, j);
            if (j == 0) {
                part.t0 = weight * block[0];
                part.t1 = weight * block[width];
                part.t2 = weight * block[2*width];
                part.t3 = fourth ? weight * block[3*width] : 0.0f;
            } else {
                part = bs_dense_mad(part, weight, block + 16*j, width, fourth);
            }
        }
        sums.t0 = fma(part.t0, scale, sums.t0);
        sums.t1 = fma(part.t1, scale, sums.t1);
        sums.t2 = fma(part.t2, scale, sums.t2);
        if (fourth) sums.t3 = fma(part.t3, scale, sums.t3);
    }
    return sums;
}

BS_MAT_INLINE void bs_dense_batch(global float *a, global const uint *p,
                                  global const uchar *w, uint batch) {
    const int fourth = batch == 4;
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint width = p[2], rows = p[3], kind = p[5];
    if (row >= rows || get_group_id(2) || !width || p[4] != batch || p[7] || p[13] ||
        (kind >= 64 && width % 128)) return;
    global const float *x = a + p[0];
    global const uchar *base = w + row*p[6];
    bs_dense_sums sums;
    if (kind == 66) sums = bs_dense_quant(x, base, width, 0, fourth);
    else if (kind == 68) sums = bs_dense_quant(x, base, width, 1, fourth);
    else if (kind == 0) sums = bs_dense_float(x, base, width, 0, fourth);
    else if (kind == 1) sums = bs_dense_float(x, base, width, 1, fourth);
    else return;
    const float y0 = sub_group_reduce_add(sums.t0);
    const float y1 = sub_group_reduce_add(sums.t1);
    const float y2 = sub_group_reduce_add(sums.t2);
    const float y3 = fourth ? sub_group_reduce_add(sums.t3) : 0.0f;
    if (!get_local_id(0)) {
        global float *y = a + p[1] + row;
        y[0] = y0;
        y[rows] = y1;
        y[2*rows] = y2;
        if (fourth) y[3*rows] = y3;
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void triple(global float *a, global const uint *p, global const uchar *w) {
    bs_dense_batch(a, p, w, 3);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void quad(global float *a, global const uint *p, global const uchar *w) {
    bs_dense_batch(a, p, w, 4);
}

typedef struct { float first, second; } bs_u27_pair;

BS_MAT_INLINE float bs_u27_input(global const float *x, uint i, int packed) {
    return packed ? vload_half(i, (global const half *)x) : x[i];
}

// Interleave two independent blocks to expose work between dependent
// MADs. Scaling and accumulation across blocks remain ordered as in mat66.
BS_MAT_INLINE bs_u27_pair bs_u27_dots(global const float *x, global const uchar *w,
                                      uint lane, uint step, int packed) {
    const uint lo0 = ((global const uint *)w)[lane];
    const uint lo1 = ((global const uint *)(w + 80*step))[lane];
    const uint hi0 = (uint)w[64 + lane] << 4;
    const uint hi1 = (uint)w[80*step + 64 + lane] << 4;
    bs_u27_pair dots;
    dots.first = bs_u27_weight(lo0, hi0, 0) * bs_u27_input(x, lane, packed);
    dots.second = bs_u27_weight(lo1, hi1, 0) * bs_u27_input(x, 128*step + lane, packed);
    #pragma unroll 7
    for (uint j = 1; j < 8; ++j) {
        const uint i = lane + 16*j;
        const float x0 = bs_u27_input(x, i, packed);
        const float x1 = bs_u27_input(x, 128*step + i, packed);
        dots.first = bs_mad16(bs_u27_weight(lo0, hi0, j), x0, dots.first);
        dots.second = bs_mad16(bs_u27_weight(lo1, hi1, j), x1, dots.second);
    }
    return dots;
}

// p[0] is always an arena offset in floats. With p[13] set, each input
// block occupies 64 float slots and is widened to FP32 on load.
BS_MAT_INLINE bs_u27_pair bs_u27_blocks(global const float *x, global const uchar *base,
                                        uint b, uint lane, uint step, uint packed) {
    if (packed) return bs_u27_dots(x + b*64, base + b*80, lane, step, 1);
    return bs_u27_dots(x + b*128, base + b*80, lane, step, 0);
}

BS_MAT_INLINE int bs_u27_single(global const uint *p, uint row) {
    return !get_group_id(2) && row < p[3] && p[4] == 1 && p[5] == 66 && !p[7] && p[13] <= 1;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense66(global float *a, global const uint *p, global const uchar *w) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint width = p[2], lane = get_local_id(0);
    if (!bs_u27_single(p, row) || !width || width % 256) return;
    const uint blocks = width / 128;
    global const uchar *base = w + row * p[6], *scales = base + blocks*80;
    global const float *x = a + p[0];
    float sum = 0.0f;
    for (uint b = 0; b < blocks; b += 2) {
        const float s0 = bs_half_load(scales + 2*b);
        const float s1 = bs_half_load(scales + 2*b + 2);
        const bs_u27_pair dots = bs_u27_blocks(x, base, b, lane, 1, p[13]);
        sum = fma(dots.first, s0, sum);
        sum = fma(dots.second, s1, sum);
    }
    const float result = sub_group_reduce_add(sum);
    if (!lane) a[p[1] + row] = result;
}

// Small row counts benefit from parallel work within the row. Each of
// eight subgroups owns every eighth block, with one SLM slot per lane.
// The first subgroup replays mat66's FP32 chain without reassociation.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
kernel void wide66(global float *a, global const uint *p, global const uchar *w) {
    local float parts[64*16], scales[64];
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint width = p[2];
    if (!bs_u27_single(p, row) || (width != 2048 && width != 8192)) return;
    const uint lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
    const uint blocks = width / 128, i = get_local_id(0);
    global const uchar *base = w + row * p[6];
    global const float *x = a + p[0];
    if (i < blocks) scales[i] = bs_half_load(base + blocks*80 + 2*i);
    for (uint b = subgroup; b < blocks; b += 16) {
        const bs_u27_pair dots = bs_u27_blocks(x, base, b, lane, 8, p[13]);
        parts[b*16 + lane] = dots.first;
        parts[(b+8)*16 + lane] = dots.second;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup) return;
    float sum = 0.0f;
    #pragma unroll 8
    for (uint b = 0; b < blocks; ++b) sum = fma(parts[b*16 + lane], scales[b], sum);
    const float result = sub_group_reduce_add(sum);
    if (!lane) a[p[1] + row] = result;
}

// The entry point fixes the layout and the unrolled dot fixes j. Signed
// lanes store eight consecutive five-bit fields across a dword and byte.
// Align the sign bit to bit 31. Only field six spans both loads.
BS_MAT_INLINE float bs_u27_weight3(uint lo, uint hi, uint j, int signed5) {
    if (!signed5) return bs_u27_weight(lo, hi << 4, j);
    const uint bits = j < 6 ? lo << (27 - 5*j) :
                      j == 6 ? ((lo >> 30) | (hi << 2)) << 27 : hi << 24;
#ifdef BS_MAT_TEST
    // Unlike OpenCL C, C11 leaves right shifts of negative numbers implementation-defined.
    return (float)((int)((bits >> 27) ^ 16u) - 16);
#else
    return (float)(as_int(bits) >> 27);
#endif
}

// Six independent vISA MAD chains share the unpacking of two adjacent
// U27 blocks across three positions. Keep only the per-lane dots live.
// Apply the two scales in the same FP32 order as the serial projection.
BS_MAT_INLINE bs_dense_sums bs_u27_pair3(bs_dense_sums sum, global const float *x,
                                          global const uchar *src, global const uchar *scales,
                                          uint width, uint lane, int signed5) {
    const uint lo0 = ((global const uint *)src)[lane];
    const uint lo1 = ((global const uint *)(src + 80))[lane];
    const uint hi0 = src[64 + lane], hi1 = src[144 + lane];
    const float s0 = bs_half_load(scales), s1 = bs_half_load(scales + 2);
    const float w0 = bs_u27_weight3(lo0, hi0, 0, signed5);
    const float w1 = bs_u27_weight3(lo1, hi1, 0, signed5);
    global const float *a = x + lane, *b = a + 128;
    bs_dense_sums first = {w0*a[0], w0*a[width], w0*a[2*width], 0.0f};
    bs_dense_sums second = {w1*b[0], w1*b[width], w1*b[2*width], 0.0f};
    #pragma unroll 7
    for (uint j = 1; j < 8; ++j) {
        first = bs_dense_mad(first, bs_u27_weight3(lo0, hi0, j, signed5), a + 16*j, width, 0);
        second = bs_dense_mad(second, bs_u27_weight3(lo1, hi1, j, signed5), b + 16*j, width, 0);
    }
    sum.t0 = fma(first.t0, s0, sum.t0);
    sum.t1 = fma(first.t1, s0, sum.t1);
    sum.t2 = fma(first.t2, s0, sum.t2);
    sum.t0 = fma(second.t0, s1, sum.t0);
    sum.t1 = fma(second.t1, s1, sum.t1);
    sum.t2 = fma(second.t2, s1, sum.t2);
    return sum;
}

BS_MAT_INLINE void bs_dense3_row(global float *a, global const uint *p, global const uchar *w,
                                 uint row, uint lane, int signed5) {
    const uint width = p[2], rows = p[3], blocks = width / 128;
    global const uchar *base = w + row*p[6];
    global const float *x = a + p[0];
    bs_dense_sums sum = {0.0f, 0.0f, 0.0f, 0.0f};
    if (width == 256) {
        // The channel mixer up projection is exactly one pair per row.
        sum = bs_u27_pair3(sum, x, base, base + 160, 256, lane, signed5);
    } else {
        global const uchar *scales = base + 80*blocks;
        #pragma unroll 1
        for (uint b = 0; b < blocks; b += 2)
            sum = bs_u27_pair3(sum, x + 128*b, base + 80*b, scales + 2*b, width, lane, signed5);
    }
    const float y0 = sub_group_reduce_add(sum.t0);
    const float y1 = sub_group_reduce_add(sum.t1);
    const float y2 = sub_group_reduce_add(sum.t2);
    if (!lane) {
        global float *y = a + p[1] + row;
        y[0] = y0;
        y[rows] = y1;
        y[2*rows] = y2;
    }
}

BS_MAT_INLINE void bs_dense3(global float *a, global const uint *p, global const uchar *w,
                             int signed5) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint width = p[2], rows = p[3], blocks = width / 128;
    if (row >= rows || rows > 248320 || get_group_id(2) || p[4] != 3 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[13] ||
        (width != 256 && width != 512 && width != 2048 && width != 4096 && width != 8192)) return;
    bs_dense3_row(a, p, w, row, get_local_id(0), signed5);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense3(global float *a, global const uint *p, global const uchar *w) {
    bs_dense3(a, p, w, 0);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense3_signed(global float *a, global const uint *p, global const uchar *w) {
    bs_dense3(a, p, w, 1);
}

// Opt-in B3 candidate for matrices with few rows. Keep dense3 as its
// control. The codes and scales of a block pair are loaded one pair ahead
// of their use, so they are in flight during the arithmetic of the pair
// before. Every load except the two scales is a subgroup block read.
#ifndef BS_MAT_TEST
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#endif
typedef struct { uint lo0, lo1; uchar hi0, hi1; float s0, s1; } bs_u27_codes;

BS_MAT_INLINE bs_u27_codes bs_u27_pair_load(global const uchar *src, global const uchar *scales) {
    bs_u27_codes c;
    c.lo0 = intel_sub_group_block_read((global const uint *)src);
    c.lo1 = intel_sub_group_block_read((global const uint *)(src + 80));
    c.hi0 = intel_sub_group_block_read_uc(src + 64);
    c.hi1 = intel_sub_group_block_read_uc(src + 144);
    c.s0 = bs_half_load(scales);
    c.s1 = bs_half_load(scales + 2);
    return c;
}

// The same six MAD chains and scale order as bs_u27_pair3. Each half of
// the pair reads four columns per lane, block and position, so that at
// most six activation reads are held in registers at a time. Component i
// of a read at 64*h holds column lane + 16*(4*h + i), as x[16*j] does.
BS_MAT_INLINE bs_dense_sums bs_u27_pair3_block(bs_dense_sums sum, global const float *x,
                                                bs_u27_codes c, uint width) {
    global const uint *a = (global const uint *)x, *b = a + 128;
    bs_dense_sums first = {0.0f, 0.0f, 0.0f, 0.0f}, second = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 2
    for (uint h = 0; h < 2; ++h) {
        const uint4 a0 = intel_sub_group_block_read4(a + 64*h);
        const uint4 a1 = intel_sub_group_block_read4(a + width + 64*h);
        const uint4 a2 = intel_sub_group_block_read4(a + 2*width + 64*h);
        const uint4 b0 = intel_sub_group_block_read4(b + 64*h);
        const uint4 b1 = intel_sub_group_block_read4(b + width + 64*h);
        const uint4 b2 = intel_sub_group_block_read4(b + 2*width + 64*h);
        #pragma unroll 4
        for (uint i = 0; i < 4; ++i) {
            const float w0 = bs_u27_weight3(c.lo0, c.hi0, 4*h + i, 0);
            const float w1 = bs_u27_weight3(c.lo1, c.hi1, 4*h + i, 0);
            if (!h && !i) {
                first.t0 = w0*as_float(a0[0]);
                first.t1 = w0*as_float(a1[0]);
                first.t2 = w0*as_float(a2[0]);
                second.t0 = w1*as_float(b0[0]);
                second.t1 = w1*as_float(b1[0]);
                second.t2 = w1*as_float(b2[0]);
            } else {
                first.t0 = bs_mad16(w0, as_float(a0[i]), first.t0);
                first.t1 = bs_mad16(w0, as_float(a1[i]), first.t1);
                first.t2 = bs_mad16(w0, as_float(a2[i]), first.t2);
                second.t0 = bs_mad16(w1, as_float(b0[i]), second.t0);
                second.t1 = bs_mad16(w1, as_float(b1[i]), second.t1);
                second.t2 = bs_mad16(w1, as_float(b2[i]), second.t2);
            }
        }
    }
    sum.t0 = fma(first.t0, c.s0, sum.t0);
    sum.t1 = fma(first.t1, c.s0, sum.t1);
    sum.t2 = fma(first.t2, c.s0, sum.t2);
    sum.t0 = fma(second.t0, c.s1, sum.t0);
    sum.t1 = fma(second.t1, c.s1, sum.t1);
    sum.t2 = fma(second.t2, c.s1, sum.t2);
    return sum;
}

// One SIMD16 subgroup per row, on the grid of dense3. Every width has an
// even number of blocks, so no read passes the end of the row.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense3_block(global float *a, global const uint *p, global const uchar *w) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint width = p[2], rows = p[3], blocks = width / 128;
    if (row >= rows || rows > 248320 || get_group_id(2) || p[4] != 3 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[10] || p[11] != 1 || p[13] ||
        (width != 512 && width != 2048 && width != 4096 && width != 8192)) return;
    global const uchar *base = w + row*p[6], *scales = base + 80*blocks;
    global const float *x = a + p[0];
    bs_dense_sums sum = {0.0f, 0.0f, 0.0f, 0.0f};
    bs_u27_codes next = bs_u27_pair_load(base, scales);
    #pragma unroll 1
    for (uint b = 0; b + 2 < blocks; b += 2) {
        const bs_u27_codes now = next;
        next = bs_u27_pair_load(base + 80*(b + 2), scales + 2*(b + 2));
        sum = bs_u27_pair3_block(sum, x + 128*b, now, width);
    }
    sum = bs_u27_pair3_block(sum, x + 128*(blocks - 2), next, width);
    const float y0 = sub_group_reduce_add(sum.t0);
    const float y1 = sub_group_reduce_add(sum.t1);
    const float y2 = sub_group_reduce_add(sum.t2);
    if (!get_local_id(0)) {
        global float *y = a + p[1] + row;
        y[0] = y0;
        y[rows] = y1;
        y[2*rows] = y2;
    }
}

// Opt-in B3 candidate for the mixer down projection, which launches alone
// with one subgroup per row. Keep dense3_block as its control. The grid has
// one Z layer per position, so three subgroups share a row and no value
// crosses a thread. Each one unpacks the row again and keeps, for its own
// position, the two MAD chains of bs_u27_pair3_block and its scale order.
BS_MAT_INLINE float bs_u27_pair1_block(float sum, global const float *x, bs_u27_codes c) {
    const uint8 a = intel_sub_group_block_read8((global const uint *)x);
    const uint8 b = intel_sub_group_block_read8((global const uint *)x + 128);
    float first = bs_u27_weight3(c.lo0, c.hi0, 0, 0) * as_float(a[0]);
    float second = bs_u27_weight3(c.lo1, c.hi1, 0, 0) * as_float(b[0]);
    #pragma unroll 7
    for (uint j = 1; j < 8; ++j) {
        first = bs_mad16(bs_u27_weight3(c.lo0, c.hi0, j, 0), as_float(a[j]), first);
        second = bs_mad16(bs_u27_weight3(c.lo1, c.hi1, j, 0), as_float(b[j]), second);
    }
    sum = fma(first, c.s0, sum);
    return fma(second, c.s1, sum);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense3_split(global float *a, global const uint *p, global const uchar *w) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint position = get_group_id(2);
    const uint width = p[2], rows = p[3], blocks = width / 128;
    if (row >= rows || rows > 248320 || position >= 3 || p[4] != 3 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[10] || p[11] != 1 || p[13] ||
        (width != 512 && width != 2048 && width != 4096 && width != 8192)) return;
    global const uchar *base = w + row*p[6], *scales = base + 80*blocks;
    global const float *x = a + p[0] + position*width;
    float sum = 0.0f;
    bs_u27_codes next = bs_u27_pair_load(base, scales);
    #pragma unroll 1
    for (uint b = 0; b + 2 < blocks; b += 2) {
        const bs_u27_codes now = next;
        next = bs_u27_pair_load(base + 80*(b + 2), scales + 2*(b + 2));
        sum = bs_u27_pair1_block(sum, x + 128*b, now);
    }
    sum = bs_u27_pair1_block(sum, x + 128*(blocks - 2), next);
    const float y = sub_group_reduce_add(sum);
    if (!get_local_id(0)) a[p[1] + position*rows + row] = y;
}

// Opt-in candidate for prompt windows wider than three positions. One
// SIMD16 subgroup owns one row for `count` consecutive positions, and Z
// selects the group of positions. The codes of a block are decoded once
// and reused by every position. Each position keeps its own accumulator
// with the multiply, MAD, scale and reduction order of mat66, so a result
// does not depend on the number of positions computed next to it.
// The codes of the next block are loaded before the current arithmetic.
BS_MAT_INLINE void bs_dense_wide(global float *a, global const uint *p,
                                 global const uchar *w, const uint count) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint first = count * get_group_id(2);
    const uint width = p[2], rows = p[3], batch = p[4], blocks = width / 128;
    if (row >= rows || rows > 248320 || !batch || batch > 256 || batch % count ||
        first >= batch || p[5] != 66 || p[6] != blocks*82 || p[7] || p[10] ||
        p[11] != 1 || p[13] ||
        (width != 256 && width != 512 && width != 2048 && width != 4096 && width != 8192)) return;
    global const uchar *base = w + row*p[6], *scales = base + 80*blocks;
    global const uint *x = (global const uint *)(a + p[0]) + first*width;
    float sum[16];
    #pragma unroll
    for (uint t = 0; t < count; ++t) sum[t] = 0.0f;
    uint next_lo = intel_sub_group_block_read((global const uint *)base);
    uint next_hi = intel_sub_group_block_read_uc(base + 64);
    float next_scale = bs_half_load(scales);
    #pragma unroll 1
    for (uint b = 0; b < blocks; ++b) {
        const uint lo = next_lo, hi = next_hi << 4;
        const float scale = next_scale;
        if (b + 1 < blocks) {
            next_lo = intel_sub_group_block_read((global const uint *)(base + 80*(b + 1)));
            next_hi = intel_sub_group_block_read_uc(base + 80*(b + 1) + 64);
            next_scale = bs_half_load(scales + 2*(b + 1));
        }
        float weight[8];
        #pragma unroll 8
        for (uint j = 0; j < 8; ++j) weight[j] = bs_u27_weight(lo, hi, j);
        #pragma unroll
        for (uint t = 0; t < count; ++t) {
            // Component j of the read holds column 128*b + lane + 16*j.
            const uint8 v = intel_sub_group_block_read8(x + t*width + 128*b);
            float part = weight[0] * as_float(v[0]);
            #pragma unroll 7
            for (uint j = 1; j < 8; ++j) part = bs_mad16(weight[j], as_float(v[j]), part);
            sum[t] = fma(part, scale, sum[t]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < count; ++t) {
        const float y = sub_group_reduce_add(sum[t]);
        if (!get_local_id(0)) a[p[1] + (first + t)*rows + row] = y;
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense_w8(global float *a, global const uint *p, global const uchar *w) {
    bs_dense_wide(a, p, w, 8);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense_w16(global float *a, global const uint *p, global const uchar *w) {
    bs_dense_wide(a, p, w, 16);
}

// GUI-248 candidate, selected by no list. One SIMD16 subgroup owns two
// adjacent rows for `count` consecutive positions, so each activation read
// of bs_dense_wide feeds two rows and each decoded weight `count`
// positions. X and Y select the row pair, Z the group of positions. Every
// row and position keeps its own two chains with the multiply, MAD, scale
// and reduction order of mat66. An odd last row runs twice and stores once.
// Live SIMD16 values: 2*count sums, 16 weights, 8 activations, 2 parts and
// the 4 code words of the next block, or 92 and 108 registers of 128.
BS_MAT_INLINE void bs_dense_rows(global float *a, global const uint *p,
                                 global const uchar *w, const uint count) {
    const uint row = 2*(get_group_id(0) + get_num_groups(0) * get_group_id(1));
    const uint first = count * get_group_id(2);
    const uint width = p[2], rows = p[3], batch = p[4], blocks = width / 128;
    if (row >= rows || rows > 248320 || !batch || batch > 256 || batch % count ||
        first >= batch || p[5] != 66 || p[6] != blocks*82 || p[7] || p[10] ||
        p[11] != 1 || p[13] ||
        (width != 256 && width != 512 && width != 2048 && width != 4096 && width != 8192)) return;
    const uint pair = row + 1 < rows;
    global const uchar *base0 = w + row*p[6], *base1 = base0 + (pair ? p[6] : 0);
    global const uchar *scales0 = base0 + 80*blocks, *scales1 = base1 + 80*blocks;
    global const uint *x = (global const uint *)(a + p[0]) + first*width;
    float sum0[12], sum1[12];
    #pragma unroll
    for (uint t = 0; t < count; ++t) sum0[t] = sum1[t] = 0.0f;
    uint next_lo0 = intel_sub_group_block_read((global const uint *)base0);
    uint next_hi0 = intel_sub_group_block_read_uc(base0 + 64);
    uint next_lo1 = intel_sub_group_block_read((global const uint *)base1);
    uint next_hi1 = intel_sub_group_block_read_uc(base1 + 64);
    float next_scale0 = bs_half_load(scales0), next_scale1 = bs_half_load(scales1);
    #pragma unroll 1
    for (uint b = 0; b < blocks; ++b) {
        const uint lo0 = next_lo0, hi0 = next_hi0 << 4, lo1 = next_lo1, hi1 = next_hi1 << 4;
        const float scale0 = next_scale0, scale1 = next_scale1;
        if (b + 1 < blocks) {
            next_lo0 = intel_sub_group_block_read((global const uint *)(base0 + 80*(b + 1)));
            next_hi0 = intel_sub_group_block_read_uc(base0 + 80*(b + 1) + 64);
            next_lo1 = intel_sub_group_block_read((global const uint *)(base1 + 80*(b + 1)));
            next_hi1 = intel_sub_group_block_read_uc(base1 + 80*(b + 1) + 64);
            next_scale0 = bs_half_load(scales0 + 2*(b + 1));
            next_scale1 = bs_half_load(scales1 + 2*(b + 1));
        }
        float weight0[8], weight1[8];
        #pragma unroll 8
        for (uint j = 0; j < 8; ++j) {
            weight0[j] = bs_u27_weight(lo0, hi0, j);
            weight1[j] = bs_u27_weight(lo1, hi1, j);
        }
        #pragma unroll
        for (uint t = 0; t < count; ++t) {
            // Component j of the read holds column 128*b + lane + 16*j.
            const uint8 v = intel_sub_group_block_read8(x + t*width + 128*b);
            float part0 = weight0[0] * as_float(v[0]);
            float part1 = weight1[0] * as_float(v[0]);
            #pragma unroll 7
            for (uint j = 1; j < 8; ++j) {
                part0 = bs_mad16(weight0[j], as_float(v[j]), part0);
                part1 = bs_mad16(weight1[j], as_float(v[j]), part1);
            }
            sum0[t] = fma(part0, scale0, sum0[t]);
            sum1[t] = fma(part1, scale1, sum1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < count; ++t) {
        const float y0 = sub_group_reduce_add(sum0[t]);
        const float y1 = sub_group_reduce_add(sum1[t]);
        if (get_local_id(0)) continue;
        a[p[1] + (first + t)*rows + row] = y0;
        if (pair) a[p[1] + (first + t)*rows + row + 1] = y1;
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense_r2w8(global float *a, global const uint *p, global const uchar *w) {
    bs_dense_rows(a, p, w, 8);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void dense_r2w12(global float *a, global const uint *p, global const uchar *w) {
    bs_dense_rows(a, p, w, 12);
}

// Two SIMD16 subgroups own four rows. Within each subgroup, a single
// activation load feeds both adjacent rows and six independent MAD chains.
// The reductions remain private to each row and preserve FP32 block order.
BS_MAT_INLINE void bs_tile3(global float *a, global const uint *p, global const uchar *w,
                            int signed5, int planar, uint fixed_width, uint fixed_rows,
                            int block_input, uint gap) {
    const uint tile = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint pair = 2*tile + get_sub_group_id(), lane = get_sub_group_local_id();
    // Pair corresponding rows in two half-planes or two pairs of quarters.
    const uint row = gap == 1 ? 2*pair : pair + (pair >= gap ? gap : 0);
    if (gap != 1) {
        const uint expected_rows = block_input ? 8192 : 12288;
        if (pair >= expected_rows/2 || p[2] != (block_input ? 256 : 2048) ||
            p[3] != expected_rows) return;
    }
    const uint width = fixed_width ? fixed_width : p[2];
    const uint rows = fixed_rows ? fixed_rows : p[3];
    const uint blocks = width / 128;
    if (p[2] != width || p[3] != rows) return;
    const int large = (width == 256 || width == 2048) && rows >= 8192;
    const int medium = rows == 2048 && (width == 512 || width == 2048 || width == 4096);
    if ((planar ? !large : (!large && !medium)) || rows > 248320 ||
        row >= rows || get_group_id(2) || p[4] != 3 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[10] || p[11] != 1 || p[13]) return;
    if (!planar && row+1 == rows) {
        bs_dense3_row(a, p, w, row, lane, signed5);
        return;
    }
    global const float *x = a + p[0] + lane;
    // Planar matrices keep every SIMD16 low-word read on one 64-byte
    // boundary. Neither per-block high bytes nor scales advance that stream.
    // Both fixed grids consist entirely of complete pairs.
    const int paired = fixed_width || !planar || row+1 < rows;
    const uint total = rows*blocks;
    const uint pitch = planar ? 64*blocks : p[6];
    global const uchar *left = w + row*pitch;
    global const uchar *right = paired ? left + gap*pitch : left;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    // Fixed shapes always have an even block count. Interleave the two
    // independent dot products while preserving the scale FMA sequence.
    const uint step = fixed_width ? 2 : 1;
    #pragma unroll 1
    for (uint first = 0; first < blocks; first += step) {
        #pragma unroll
        for (uint i = 0; i < step; ++i) {
            const uint b = first+i;
            const uint offset = (planar ? 64 : 80)*b;
            global const uchar *l = left + offset, *r = right + offset;
            const uint ll = ((global const uint *)l)[lane], rl = ((global const uint *)r)[lane];
            const uint li = row*blocks+b, ri = paired ? li+gap*blocks : li;
            const uint lh = planar ? w[64*total + 16*li + lane] : l[64+lane];
            const uint rh = planar ? w[64*total + 16*ri + lane] : r[64+lane];
            const float ls = bs_half_load(planar ? w + 80*total + 2*li : left + 80*blocks + 2*b);
            const float rs = bs_half_load(planar ? w + 80*total + 2*ri : right + 80*blocks + 2*b);
            global const float *v = x + 128*b;
            // The block address is uniform across all 16 lanes. Component
            // j corresponds to the same column as v[16*j] in the control.
            uint8 x0, x1, x2;
            if (block_input) {
                global const uint *base = (global const uint *)(a + p[0] + 128*b);
                x0 = intel_sub_group_block_read8(base);
                x1 = intel_sub_group_block_read8(base + width);
                x2 = intel_sub_group_block_read8(base + 2*width);
            }
            const float wl = bs_u27_weight3(ll, lh, 0, signed5);
            const float wr = bs_u27_weight3(rl, rh, 0, signed5);
            const float a0 = block_input ? as_float(x0[0]) : v[0];
            const float a1 = block_input ? as_float(x1[0]) : v[width];
            const float a2 = block_input ? as_float(x2[0]) : v[2*width];
            float dl0 = wl*a0, dl1 = wl*a1, dl2 = wl*a2;
            float dr0 = wr*a0, dr1 = wr*a1, dr2 = wr*a2;
            #pragma unroll 7
            for (uint j = 1; j < 8; ++j) {
                const float u0 = block_input ? as_float(x0[j]) : v[16*j];
                const float u1 = block_input ? as_float(x1[j]) : v[width+16*j];
                const float u2 = block_input ? as_float(x2[j]) : v[2*width+16*j];
                const float gl = bs_u27_weight3(ll, lh, j, signed5);
                const float gr = bs_u27_weight3(rl, rh, j, signed5);
                dl0 = bs_mad16(gl, u0, dl0);
                dr0 = bs_mad16(gr, u0, dr0);
                dl1 = bs_mad16(gl, u1, dl1);
                dr1 = bs_mad16(gr, u1, dr1);
                dl2 = bs_mad16(gl, u2, dl2);
                dr2 = bs_mad16(gr, u2, dr2);
            }
            l0 = fma(dl0, ls, l0);
            l1 = fma(dl1, ls, l1);
            l2 = fma(dl2, ls, l2);
            r0 = fma(dr0, rs, r0);
            r1 = fma(dr1, rs, r1);
            r2 = fma(dr2, rs, r2);
        }
    }
    l0 = sub_group_reduce_add(l0);
    l1 = sub_group_reduce_add(l1);
    l2 = sub_group_reduce_add(l2);
    if (paired) {
        r0 = sub_group_reduce_add(r0);
        r1 = sub_group_reduce_add(r1);
        r2 = sub_group_reduce_add(r2);
    }
    if (!lane) {
        global float *out = a + p[1] + row;
        out[0] = l0;
        out[rows] = l1;
        out[2*rows] = l2;
        if (paired) {
            out[gap] = r0;
            out[rows+gap] = r1;
            out[2*rows+gap] = r2;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 0, 0, 0, 0, 0, 1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3_signed(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 0, 0, 0, 0, 1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3_planes(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 0, 0, 0, 1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3_planes_block(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 0, 0, 1, 1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void qkv2_s3072(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 0, 0, 0, 3072);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void qkv2_s6144(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 0, 0, 0, 6144);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void mixer_s2048(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 0, 0, 1, 2048);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void mixer_s4096(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 0, 0, 1, 4096);
}

// Four output rows share each activation triplet. Keep block and lane
// reduction order identical to tile3_planes. Only the row mapping changes.
BS_MAT_INLINE void bs_qkv4(global float *a, global const uint *p,
                           global const uchar *w, uint stride) {
    const uint lane = get_sub_group_local_id();
    const uint group_index = get_group_id(0) + get_num_groups(0)*get_group_id(1);
    if (group_index >= 1536 || get_group_id(2) || p[2] != 2048 || p[3] != 12288 ||
        p[4] != 3 || p[5] != 66 || p[6] != 16*82 || p[7] || p[10] || p[11] != 1 || p[13]) return;
    const uint quad_index = 2*group_index + get_sub_group_id();
    const uint first = stride == 1 ? 4*quad_index : quad_index;
    const uint total = 12288*16;
    float sum[4][3] = {{0}};
    #pragma unroll 1
    for (uint b = 0; b < 16; ++b) {
        uint lo[4], hi[4];
        float part[4][3] = {{0}};
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint index = (first + r*stride)*16 + b;
            lo[r] = ((global const uint *)w)[16*index + lane];
            hi[r] = w[64*total + 16*index + lane];
        }
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            global const float *x = a + p[0] + 128*b + 16*j + lane;
            const float x0 = x[0], x1 = x[2048], x2 = x[4096];
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const float v = bs_u27_weight3(lo[r], hi[r], j, 1);
                part[r][0] = j ? bs_mad16(v, x0, part[r][0]) : v*x0;
                part[r][1] = j ? bs_mad16(v, x1, part[r][1]) : v*x1;
                part[r][2] = j ? bs_mad16(v, x2, part[r][2]) : v*x2;
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint index = (first + r*stride)*16 + b;
            const float scale = bs_half_load(w + 80*total + 2*index);
            #pragma unroll
            for (uint t = 0; t < 3; ++t)
                sum[r][t] = fma(part[r][t], scale, sum[r][t]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (uint t = 0; t < 3; ++t) {
            const float value = sub_group_reduce_add(sum[r][t]);
            if (!lane) a[p[1] + first + r*stride + t*12288] = value;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void qkv4_adjacent(global float *a, global const uint *p, global const uchar *w) {
    bs_qkv4(a, p, w, 1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void qkv4_striped(global float *a, global const uint *p, global const uchar *w) {
    bs_qkv4(a, p, w, 3072);
}

// Keep both plane offsets and the two row pitches constant in the hot
// loops. These are the only shapes admitted by the fixed B3 recorder.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3_qkv(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 2048, 12288, 0, 1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3_mixer(global float *a, global const uint *p, global const uchar *w) {
    bs_tile3(a, p, w, 1, 1, 256, 8192, 0, 1);
}

// Read exactly 128 FP32 values per position and subgroup. The base must
// be uniform across the full SIMD16 subgroup. A float offset preserves
// the 4-byte alignment required by cl_intel_subgroups buffer reads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile3_block(global float *a, global const uint *p, global const uchar *w) {
    const uint tile = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint row = 4*tile + 2*get_sub_group_id(), lane = get_sub_group_local_id();
    const uint width = p[2], rows = p[3], blocks = width / 128;
    if ((width != 256 && width != 2048) || rows < 8192 || rows > 248320 ||
        row >= rows || get_group_id(2) || p[4] != 3 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[10] || p[11] != 1 || p[13]) return;
    if (row+1 == rows) {
        bs_dense3_row(a, p, w, row, lane, 0);
        return;
    }
    global const uint *x = (global const uint *)(a + p[0]);
    global const uchar *left = w + row*p[6], *right = left + p[6];
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    #pragma unroll 1
    for (uint b = 0; b < blocks; ++b) {
        // Component j holds column 128*b + lane + 16*j, just as in tile3.
        const uint8 x0 = intel_sub_group_block_read8(x + 128*b);
        const uint8 x1 = intel_sub_group_block_read8(x + 128*b + width);
        const uint8 x2 = intel_sub_group_block_read8(x + 128*b + 2*width);
        global const uchar *l = left + 80*b, *r = right + 80*b;
        const uint ll = ((global const uint *)l)[lane], rl = ((global const uint *)r)[lane];
        const uint lh = (uint)l[64+lane] << 4, rh = (uint)r[64+lane] << 4;
        const float ls = bs_half_load(left + 80*blocks + 2*b);
        const float rs = bs_half_load(right + 80*blocks + 2*b);
        const float wl = bs_u27_weight(ll, lh, 0), wr = bs_u27_weight(rl, rh, 0);
        const float a0 = as_float(x0[0]), a1 = as_float(x1[0]), a2 = as_float(x2[0]);
        float dl0 = wl*a0, dl1 = wl*a1, dl2 = wl*a2;
        float dr0 = wr*a0, dr1 = wr*a1, dr2 = wr*a2;
        #pragma unroll 7
        for (uint j = 1; j < 8; ++j) {
            const float u0 = as_float(x0[j]), u1 = as_float(x1[j]), u2 = as_float(x2[j]);
            const float gl = bs_u27_weight(ll, lh, j), gr = bs_u27_weight(rl, rh, j);
            dl0 = bs_mad16(gl, u0, dl0);
            dr0 = bs_mad16(gr, u0, dr0);
            dl1 = bs_mad16(gl, u1, dl1);
            dr1 = bs_mad16(gr, u1, dr1);
            dl2 = bs_mad16(gl, u2, dl2);
            dr2 = bs_mad16(gr, u2, dr2);
        }
        l0 = fma(dl0, ls, l0);
        l1 = fma(dl1, ls, l1);
        l2 = fma(dl2, ls, l2);
        r0 = fma(dr0, rs, r0);
        r1 = fma(dr1, rs, r1);
        r2 = fma(dr2, rs, r2);
    }
    l0 = sub_group_reduce_add(l0);
    l1 = sub_group_reduce_add(l1);
    l2 = sub_group_reduce_add(l2);
    r0 = sub_group_reduce_add(r0);
    r1 = sub_group_reduce_add(r1);
    r2 = sub_group_reduce_add(r2);
    if (!lane) {
        global float *out = a + p[1] + row;
        out[0] = l0;
        out[rows] = l1;
        out[2*rows] = l2;
        out[1] = r0;
        out[rows+1] = r1;
        out[2*rows+1] = r2;
    }
}

// Four positions share each decoded coefficient across a pair of rows.
// A final odd row uses the same FP32 block order without reading a partner.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void tile4(global float *a, global const uint *p, global const uchar *w) {
    const uint tile = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint row = 4*tile + 2*get_sub_group_id(), lane = get_sub_group_local_id();
    const uint width = p[2], rows = p[3], blocks = width / 128;
    if ((width != 256 && width != 2048) || rows < 8192 || rows > 248320 ||
        row >= rows || get_group_id(2) || p[4] != 4 || p[5] != 66 ||
        p[6] != blocks*82 || p[7] || p[10] || p[11] != 1 || p[13]) return;
    const int paired = row+1 < rows;
    global const float *x = a + p[0] + lane;
    global const uchar *left = w + row*p[6];
    global const uchar *right = paired ? left + p[6] : left;
    bs_dense_sums lsum = {0.0f, 0.0f, 0.0f, 0.0f};
    bs_dense_sums rsum = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (uint b = 0; b < blocks; ++b) {
        global const uchar *l = left + 80*b, *r = right + 80*b;
        const uint ll = ((global const uint *)l)[lane];
        const uint rl = paired ? ((global const uint *)r)[lane] : 0u;
        const uint lh = (uint)l[64+lane] << 4, rh = paired ? (uint)r[64+lane] << 4 : 0u;
        const float ls = bs_half_load(left + 80*blocks + 2*b);
        const float rs = paired ? bs_half_load(right + 80*blocks + 2*b) : 0.0f;
        global const float *v = x + 128*b;
        const float wl = bs_u27_weight(ll, lh, 0), wr = paired ? bs_u27_weight(rl, rh, 0) : 0.0f;
        const float a0 = v[0], a1 = v[width], a2 = v[2*width], a3 = v[3*width];
        bs_dense_sums ld = {wl*a0, wl*a1, wl*a2, wl*a3};
        bs_dense_sums rd = {wr*a0, wr*a1, wr*a2, wr*a3};
        #pragma unroll 7
        for (uint j = 1; j < 8; ++j) {
            const float u0 = v[16*j], u1 = v[width+16*j];
            const float u2 = v[2*width+16*j], u3 = v[3*width+16*j];
            const float gl = bs_u27_weight(ll, lh, j);
            ld.t0 = bs_mad16(gl, u0, ld.t0);
            ld.t1 = bs_mad16(gl, u1, ld.t1);
            ld.t2 = bs_mad16(gl, u2, ld.t2);
            ld.t3 = bs_mad16(gl, u3, ld.t3);
            if (paired) {
                const float gr = bs_u27_weight(rl, rh, j);
                rd.t0 = bs_mad16(gr, u0, rd.t0);
                rd.t1 = bs_mad16(gr, u1, rd.t1);
                rd.t2 = bs_mad16(gr, u2, rd.t2);
                rd.t3 = bs_mad16(gr, u3, rd.t3);
            }
        }
        lsum.t0 = fma(ld.t0, ls, lsum.t0);
        lsum.t1 = fma(ld.t1, ls, lsum.t1);
        lsum.t2 = fma(ld.t2, ls, lsum.t2);
        lsum.t3 = fma(ld.t3, ls, lsum.t3);
        if (paired) {
            rsum.t0 = fma(rd.t0, rs, rsum.t0);
            rsum.t1 = fma(rd.t1, rs, rsum.t1);
            rsum.t2 = fma(rd.t2, rs, rsum.t2);
            rsum.t3 = fma(rd.t3, rs, rsum.t3);
        }
    }
    const float l0 = sub_group_reduce_add(lsum.t0), l1 = sub_group_reduce_add(lsum.t1);
    const float l2 = sub_group_reduce_add(lsum.t2), l3 = sub_group_reduce_add(lsum.t3);
    if (!lane) {
        global float *out = a + p[1] + row;
        out[0] = l0; out[rows] = l1; out[2*rows] = l2; out[3*rows] = l3;
    }
    if (paired) {
        const float r0 = sub_group_reduce_add(rsum.t0), r1 = sub_group_reduce_add(rsum.t1);
        const float r2 = sub_group_reduce_add(rsum.t2), r3 = sub_group_reduce_add(rsum.t3);
        if (!lane) {
            global float *out = a + p[1] + row+1;
            out[0] = r0; out[rows] = r1; out[2*rows] = r2; out[3*rows] = r3;
        }
    }
}

// Gate and up share the routing tables and input vector. Keep their two
// independent FP32 chains in the exact order used by mat67 and mat64.
typedef struct { float gate, up; } bs_gu_pair;

BS_MAT_INLINE uint bs_gu_codes(global const uchar *src, uint lane, int pentary) {
    uint bits = src[lane] | ((uint)src[16 + lane] << 8);
    if (pentary) bits |= (uint)src[32 + lane] << 16;
    return bits;
}

BS_MAT_INLINE float bs_gu_weight(uint bits, uint j, int pentary) {
    uint value = (bits >> (2*j)) & 3u;
    if (pentary) value |= ((bits >> (16+j)) & 1u) << 2;
    return (float)((int)value - (pentary ? 2 : 1));
}

// Opt-in signed layout. A lane's bytes occupy the same planes, but its
// eight digits are consecutive two's-complement fields of two (ternary) or
// three (five-level) bits. Load the unsigned word and use the same signed
// bit-field extraction for all eight digits. The unrolled caller gives
// constant shifts, allowing the compiler to select native extraction.
BS_MAT_INLINE uint bs_signed_codes(global const uchar *src, uint lane, int pentary) {
    const uint low = (uint)src[lane] | ((uint)src[16 + lane] << 8);
    return pentary ? low | ((uint)src[32 + lane] << 16) : low;
}

BS_MAT_INLINE float bs_signed_weight(uint bits, uint j, int pentary) {
    const uint size = pentary ? 3 : 2;
    return (float)((int)(bits << (32 - size*(j+1))) >> (32 - size));
}

BS_MAT_INLINE uint bs_row_codes(global const uchar *src, uint lane, int pentary, int recoded) {
    return recoded ? bs_signed_codes(src, lane, pentary) : bs_gu_codes(src, lane, pentary);
}

BS_MAT_INLINE float bs_row_weight(uint bits, uint j, int pentary, int recoded) {
    return recoded ? bs_signed_weight(bits, j, pentary) : bs_gu_weight(bits, j, pentary);
}

// The caller specializes the format once per subgroup, outside both loops.
BS_MAT_INLINE bs_gu_pair bs_gu_dot(global const float *x, global const uchar *gate,
                                   global const uchar *up, uint blocks, int pentary) {
    const uint lane = get_local_id(0), bytes = pentary ? 48 : 32;
    global const uchar *gs = gate + bytes * blocks;
    global const uchar *us = up + bytes * blocks;
    bs_gu_pair sum = {0.0f, 0.0f};
    for (uint b = 0; b < blocks; ++b) {
        const uint g = bs_gu_codes(gate + bytes*b, lane, pentary);
        const uint u = bs_gu_codes(up + bytes*b, lane, pentary);
        const float gate_scale = pentary ? bs_half_load(gs + 2*b) : bs_t3_scale(gs[b]);
        const float up_scale = pentary ? bs_half_load(us + 2*b) : bs_t3_scale(us[b]);
        const float first = x[128*b + lane];
        float gp = bs_gu_weight(g, 0, pentary) * first;
        float upart = bs_gu_weight(u, 0, pentary) * first;
        #pragma unroll 7
        for (uint j = 1; j < 8; ++j) {
            const float v = x[128*b + lane + 16*j];
            gp = bs_mad16(bs_gu_weight(g, j, pentary), v, gp);
            upart = bs_mad16(bs_gu_weight(u, j, pentary), v, upart);
        }
        sum.gate = fma(gp, gate_scale, sum.gate);
        sum.up = fma(upart, up_scale, sum.up);
    }
    return sum;
}

// p[0..12] describes the low gate. The remaining fields are the high
// map, high stride, high depth and the output offset for up, respectively.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void route_gu(global float *a, global const uint *p,
                     global const uchar *gate_lo, global const uchar *gate_hi,
                     global const uchar *up_lo, global const uchar *up_hi) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint slot = get_group_id(2);
    const uint width = p[2], rows = p[3], batch = p[4], active = p[7];
    if (row >= rows || (batch != 1 && batch != 2 && !(batch == 4 && active == 8)) ||
        !active || slot >= active*batch ||
        !width || width % 512 || p[5] != 67 || p[10]) return;
    const float id = a[p[8] + slot];
    if (!(id >= 0.0f && id < (float)p[12]) || (float)(uint)id != id) return;
    const float low = a[p[9] + (uint)id];
    const uint token = batch == 4 ? slot / 8 : (uint)(slot >= active);
    global const float *x = a + p[0] + token * width;
    bs_gu_pair sum;
    if (low == -1.0f) {
        const float high = a[p[13] + (uint)id];
        if (!(high >= 0.0f && high < (float)p[15]) || (float)(uint)high != high) return;
        const uint offset = ((uint)high * rows + row) * p[14];
        sum = bs_gu_dot(x, gate_hi + offset, up_hi + offset, width / 128, 1);
    } else {
        if (!(low >= 0.0f && low < (float)p[11]) || (float)(uint)low != low) return;
        const uint offset = ((uint)low * rows + row) * p[6];
        sum = bs_gu_dot(x, gate_lo + offset, up_lo + offset, width / 128, 0);
    }
    const float gate = sub_group_reduce_add(sum.gate);
    const float up = sub_group_reduce_add(sum.up);
    if (get_local_id(0) == 0) {
        const uint out = slot * rows + row;
        a[p[1] + out] = gate;
        a[p[16] + out] = up;
    }
}

// Each byte is one plus the original slot. At most one slot per token
// can be present. Compact B3/B4 words are indexed by rank, so recover the
// original leader from byte zero before reading the selector.
BS_MAT_INLINE uint bs_member_count(uint word, uint z, uint slots, uint compact) {
    const uint leader = (word & 255u) - 1u;
    if (leader >= slots || (compact ? (compact != 1 || (slots != 24 && slots != 32) || leader < z)
                                   : leader != z)) return 0;
    uint previous = leader / 8;
    #pragma unroll 3
    for (uint t = 1; t < 4; ++t) {
        word >>= 8;
        if (!word) return t;
        const uint slot = (word & 255u) - 1u;
        if (slot >= slots || slot / 8 <= previous) return 0;
        previous = slot / 8;
    }
    return 4;
}

// The number of members, projection count and quantizer are constant at
// each inlined call. A lane holds up to four gate/up pairs. Decode each
// weight once, then interleave independent MADs in original token order.
// The recoded flag selects the signed digit layout. It changes how a weight
// is extracted, never its value or the order of the FP32 operations.
BS_MAT_INLINE void bs_reuse_row(global float *a, global const uint *p,
                                global const uchar *gate, global const uchar *up,
                                uint row, uint word, uint count, int gate_up, int pentary, uint rows,
                                int block_input, uint gap, int recoded) {
    // The two input pointers address separate projections for gate/up,
    // or the first and second halves of one down tile. Each adjacent
    // row has its own codes, scales, accumulator and SIMD16 reduction.
    const int dual = gate_up || rows > 1;
    const int four = gate_up ? rows == 2 : rows == 4;
    const uint pitch = gap * (gate_up ? (pentary ? 800 : 528) : 200);
    const uint lane = get_sub_group_local_id(), bytes = pentary ? 48 : 32;
    const uint blocks = gate_up ? 16 : 4;
    global const uchar *gs = gate + bytes * blocks;
    global const uchar *us = up + bytes * blocks;
    uint src[4], dst[4];
    bs_gu_pair sums[4] = {{0.0f, 0.0f}};
    bs_gu_pair adjacent[4] = {{0.0f, 0.0f}};
    #pragma unroll 4
    for (uint t = 0; t < count; ++t) {
        const uint slot = ((word >> (8*t)) & 255u) - 1u;
        src[t] = p[0] + (gate_up ? (slot / 8) * 2048 : slot * 512) + lane;
        dst[t] = slot * (gate_up ? 512 : 2048) + row;
    }
    for (uint b = 0; b < blocks; ++b) {
        const uint g = bs_row_codes(gate + bytes*b, lane, pentary, recoded);
        const uint u = dual ? bs_row_codes(up + bytes*b, lane, pentary, recoded) : 0;
        const float scale = pentary ? bs_half_load(gs + 2*b) : bs_t3_scale(gs[b]);
        const float up_scale = !dual ? 0.0f : pentary ? bs_half_load(us + 2*b) : bs_t3_scale(us[b]);
        const uint g1 = four ? bs_row_codes(gate + pitch + bytes*b, lane, pentary, recoded) : 0;
        const uint u1 = four ? bs_row_codes(up + pitch + bytes*b, lane, pentary, recoded) : 0;
        const float sg1 = !four ? 0.0f : pentary ? bs_half_load(gs + pitch + 2*b) : bs_t3_scale(gs[pitch+b]);
        const float su1 = !four ? 0.0f : pentary ? bs_half_load(us + pitch + 2*b) : bs_t3_scale(us[pitch+b]);
        // Each SIMD16 member reads its eight activation columns from a
        // subgroup-uniform base. Preserve each independent MAD chain.
        uint8 input[4];
        if (block_input) {
            #pragma unroll 4
            for (uint t = 0; t < count; ++t)
                input[t] = intel_sub_group_block_read8((global const uint *)(a + src[t] - lane + 128*b));
        }
#ifdef BS_MAT_TEST
        // Host compilers cannot always prove that j == 0 seeds every chain.
        bs_gu_pair parts[4] = {{0.0f, 0.0f}}, next[4] = {{0.0f, 0.0f}};
#else
        bs_gu_pair parts[4], next[4];
#endif
        #pragma unroll 8
        for (uint j = 0; j < 8; ++j) {
            const float wg = bs_row_weight(g, j, pentary, recoded);
            const float wu = dual ? bs_row_weight(u, j, pentary, recoded) : 0.0f;
            const float wg1 = four ? bs_row_weight(g1, j, pentary, recoded) : 0.0f;
            const float wu1 = four ? bs_row_weight(u1, j, pentary, recoded) : 0.0f;
            #pragma unroll 4
            for (uint t = 0; t < count; ++t) {
                const float v = block_input ? as_float(input[t][j]) : a[src[t] + 128*b + 16*j];
                parts[t].gate = !j ? wg*v : bs_mad16(wg, v, parts[t].gate);
                if (dual) parts[t].up = !j ? wu*v : bs_mad16(wu, v, parts[t].up);
                if (four) {
                    next[t].gate = !j ? wg1*v : bs_mad16(wg1, v, next[t].gate);
                    next[t].up = !j ? wu1*v : bs_mad16(wu1, v, next[t].up);
                }
            }
        }
        #pragma unroll 4
        for (uint t = 0; t < count; ++t) {
            sums[t].gate = fma(parts[t].gate, scale, sums[t].gate);
            if (dual) sums[t].up = fma(parts[t].up, up_scale, sums[t].up);
            if (four) {
                adjacent[t].gate = fma(next[t].gate, sg1, adjacent[t].gate);
                adjacent[t].up = fma(next[t].up, su1, adjacent[t].up);
            }
        }
    }
    #pragma unroll 4
    for (uint t = 0; t < count; ++t) {
        const float y = sub_group_reduce_add(sums[t].gate);
        const float z = dual ? sub_group_reduce_add(sums[t].up) : 0.0f;
        const float y1 = four ? sub_group_reduce_add(adjacent[t].gate) : 0.0f;
        const float z1 = four ? sub_group_reduce_add(adjacent[t].up) : 0.0f;
        if (lane == 0) {
            const uint first = p[1] + dst[t];
            const uint second = gate_up ? p[16] + dst[t] : first + rows/2;
            if (four) {
                a[first + gap] = y1;
                a[second + gap] = z1;
            }
            a[first] = y;
            if (dual) a[second] = z;
        }
    }
}

BS_MAT_INLINE void bs_reuse_dispatch(global float *a, global const uint *p,
                                     global const uchar *g, global const uchar *u,
                                     uint row, uint word, uint count, int gate_up, int pentary, uint rows,
                                     int block_input, uint gap, int recoded) {
    if (count == 1) bs_reuse_row(a, p, g, u, row, word, 1, gate_up, pentary, rows, block_input, gap, recoded);
    else if (count == 2) bs_reuse_row(a, p, g, u, row, word, 2, gate_up, pentary, rows, block_input, gap, recoded);
    else if (count == 3) bs_reuse_row(a, p, g, u, row, word, 3, gate_up, pentary, rows, block_input, gap, recoded);
    else if (rows == 1) bs_reuse_row(a, p, g, u, row, word, 4, gate_up, pentary, rows, block_input, gap, recoded);
}

// Compact B3/B4 launches pair ranks Z and Z+4*batch. Sparse launches
// still assign one workgroup to every original slot.
BS_MAT_INLINE uint bs_reuse_stride(uint batch, uint compact) {
    if (compact) return compact == 1 && (batch == 3 || batch == 4) &&
                        get_num_groups(2) == 4*batch ? 4*batch : 0;
    return batch >= 2 && batch <= 4 ? 8*batch : 0;
}

BS_MAT_INLINE void bs_reuse_down(global float *a, global const uint *p, global const uchar *w,
                                  global const uint *members, uint rows, int recoded) {
    const uint row_group = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint row = rows*row_group;
    const uint z = get_group_id(2), batch = p[4], compact = p[20];
    if (rows > 1 && (batch != 3 || compact != 1 || p[6] != 200 ||
                     get_num_groups(0) != 2048/rows || get_num_groups(1) != 1)) return;
    const uint stride = bs_reuse_stride(batch, compact);
    if (z >= stride || row >= 2048 || p[2] != 512 || p[3] != 2048 || p[5] != 64 ||
        p[7] != 8 || p[10] != 1 || p[11] != 256 || p[12] != 256) return;
    #pragma unroll 1
    for (uint slot = z; slot < 8*batch; slot += stride) {
        const uint word = members[slot];
        if (!word) continue;
        const uint count = bs_member_count(word, slot, 8*batch, compact);
        if (!count) continue;
        const uint leader = (word & 255u) - 1u;
        const float id = a[p[8] + leader];
        if (!(id >= 0.0f && id < 256.0f) || (float)(uint)id != id) continue;
        const float index = a[p[9] + (uint)id];
        if (!(index >= 0.0f && index < 256.0f) || (float)(uint)index != index) continue;
        global const uchar *base = w + ((uint)index * 2048 + row) * p[6];
        global const uchar *next = base + (rows/2)*p[6];
        bs_reuse_dispatch(a, p, base, next, row, word, count, 0, 1, rows, 0, 1, recoded);
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_down(global float *a, global const uint *p, global const uchar *w,
                       global const uint *members) {
    bs_reuse_down(a, p, w, members, 1, 0);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_down2(global float *a, global const uint *p, global const uchar *w,
                       global const uint *members) {
    bs_reuse_down(a, p, w, members, 2, 0);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_down4(global float *a, global const uint *p, global const uchar *w,
                       global const uint *members) {
    bs_reuse_down(a, p, w, members, 4, 0);
}

// Opt-in B3 candidate for weights recoded by bs_signed_code_rows.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_down4_signed(global float *a, global const uint *p, global const uchar *w,
                               global const uint *members) {
    bs_reuse_down(a, p, w, members, 4, 1);
}

BS_MAT_INLINE void bs_reuse_gu(global float *a, global const uint *p,
                     global const uchar *gate_lo, global const uchar *gate_hi,
                     global const uchar *up_lo, global const uchar *up_hi,
                     global const uint *members, int paired, int block_input, uint subgroups, uint gap,
                     int recoded) {
    const uint index = subgroups*(get_group_id(0) + get_num_groups(0)*get_group_id(1)) +
                       get_sub_group_id();
    const uint rows = paired ? 2 : 1;
    const uint row = gap == 256 ? index : rows*index;
    if (gap == 256 && index >= 256) return;
    if (paired && (p[4] != 3 || p[20] != 1 || p[6] != 528 || p[14] != 800 ||
                   get_num_groups(0) != 256/subgroups || get_num_groups(1) != 1)) return;
    const uint z = get_group_id(2), batch = p[4], compact = p[20];
    const uint stride = bs_reuse_stride(batch, compact);
    if (z >= stride || row >= 512 || p[2] != 2048 || p[3] != 512 || p[5] != 67 ||
        p[7] != 8 || p[10] || p[12] != 256 || !p[11] || p[11] >= 256 || p[15] != 256-p[11]) return;
    #pragma unroll 1
    for (uint slot = z; slot < 8*batch; slot += stride) {
        const uint word = members[slot];
        if (!word) continue;
        const uint count = bs_member_count(word, slot, 8*batch, compact);
        if (!count) continue;
        const uint leader = (word & 255u) - 1u;
        const float id = a[p[8] + leader];
        if (!(id >= 0.0f && id < 256.0f) || (float)(uint)id != id) continue;
        const float low = a[p[9] + (uint)id];
        if (low == -1.0f) {
            const float high = a[p[13] + (uint)id];
            if (!(high >= 0.0f && high < (float)p[15]) || (float)(uint)high != high) continue;
            const uint offset = ((uint)high * 512 + row) * p[14];
            bs_reuse_dispatch(a, p, gate_hi + offset, up_hi + offset, row, word, count, 1, 1, rows, block_input, gap, recoded);
        } else {
            if (!(low >= 0.0f && low < (float)p[11]) || (float)(uint)low != low) continue;
            const uint offset = ((uint)low * 512 + row) * p[6];
            bs_reuse_dispatch(a, p, gate_lo + offset, up_lo + offset, row, word, count, 1, 0, rows, block_input, gap, recoded);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_gu(global float *a, global const uint *p,
                     global const uchar *gate_lo, global const uchar *gate_hi,
                     global const uchar *up_lo, global const uchar *up_hi,
                     global const uint *members) {
    bs_reuse_gu(a, p, gate_lo, gate_hi, up_lo, up_hi, members, 0, 0, 1, 1, 0);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_gu2(global float *a, global const uint *p,
                     global const uchar *gate_lo, global const uchar *gate_hi,
                     global const uchar *up_lo, global const uchar *up_hi,
                     global const uint *members) {
    bs_reuse_gu(a, p, gate_lo, gate_hi, up_lo, up_hi, members, 1, 0, 1, 1, 0);
}
// Opt-in B3 candidate. Keep the paired scalar kernel as its control.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_gu2_block(global float *a, global const uint *p,
                     global const uchar *gate_lo, global const uchar *gate_hi,
                     global const uchar *up_lo, global const uchar *up_hi,
                     global const uint *members) {
    bs_reuse_gu(a, p, gate_lo, gate_hi, up_lo, up_hi, members, 1, 1, 1, 1, 0);
}
// Opt-in B3 candidate. All four planes hold rows recoded by
// bs_signed_code_rows; the paired scalar kernel remains its control.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_gu2_signed(global float *a, global const uint *p,
                     global const uchar *gate_lo, global const uchar *gate_hi,
                     global const uchar *up_lo, global const uchar *up_hi,
                     global const uint *members) {
    bs_reuse_gu(a, p, gate_lo, gate_hi, up_lo, up_hi, members, 1, 0, 1, 1, 1);
}
// Two independent SIMD16 row pairs share one workgroup. Each subgroup
// retains its own activation columns, weight rows and reduction order.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(32, 1, 1)))
kernel void reuse_gu2_wg32(global float *a, global const uint *p,
                          global const uchar *gate_lo, global const uchar *gate_hi,
                          global const uchar *up_lo, global const uchar *up_hi,
                          global const uint *members) {
    bs_reuse_gu(a, p, gate_lo, gate_hi, up_lo, up_hi, members, 1, 0, 2, 1, 0);
}
// Opt-in candidates for the routed experts of a prompt window wider than
// four positions. Only the wide prompt list of target.c uses them.
//
// `expert_items` groups the 8*batch slots of one layer. A slot leads an
// item if the number of earlier slots with its expert is a multiple of
// eight. Its four words then hold up to eight one-based slot numbers of
// that expert in ascending order, sixteen bits each, zero padded. Every
// other slot gets four zero words, so an expert that serves more than
// eight positions has several items. p[0] is the selection, p[2] the
// number of slots and p[20] is 2, the tag of this layout. With 4 in p[3]
// an item holds up to four slots and a slot leads at every multiple of
// four (GUI-248). The chains of a slot do not depend on its item.
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void expert_items(global const float *a, global const uint *p, global uint *items) {
    const uint slot = 16*get_group_id(0) + get_local_id(0), slots = p[2], most = p[3] ? p[3] : 8;
    if (p[20] != 2 || !slots || slots > 2048 || slots % 8 || slot >= slots || (most != 4 && most != 8) ||
        get_group_id(1) || get_group_id(2)) return;
    global const float *ids = a + p[0];
    const float id = ids[slot];
    uint words[4] = {0, 0, 0, 0};
    if (id >= 0.0f && id < 256.0f && (float)(uint)id == id) {
        uint earlier = 0;
        for (uint i = 0; i < slot; ++i) earlier += ids[i] == id;
        if (earlier % most == 0) {
            uint count = 0;
            for (uint i = slot; i < slots && count < most; ++i) {
                if (ids[i] != id) continue;
                words[count/2] |= (i+1) << (16*(count%2));
                ++count;
            }
        }
    }
    #pragma unroll 4
    for (uint k = 0; k < 4; ++k) items[4*slot + k] = words[k];
}

BS_MAT_INLINE uint bs_item_member(global const uint *item, uint t) {
    return (item[t/2] >> (16*(t%2))) & 0xffffu;
}

// The number of members of the item that `slot` leads, or zero. Members
// belong to later positions in ascending order, select the expert of the
// leader, and only zeros follow the last one.
BS_MAT_INLINE uint bs_item_count(global const uint *item, uint slot, uint slots,
                                 global const float *ids) {
    if ((item[0] & 0xffffu) != slot+1) return 0;
    const float id = ids[slot];
    uint count = 1, previous = slot/8, ended = 0;
    #pragma unroll 7
    for (uint t = 1; t < 8; ++t) {
        const uint member = bs_item_member(item, t);
        if (!member) {
            ended = 1;
            continue;
        }
        if (ended || member > slots || (member-1)/8 <= previous || ids[member-1] != id) return 0;
        previous = (member-1)/8;
        ++count;
    }
    return count;
}

// One SIMD16 subgroup owns one row of one expert for `live` positions.
// `n` is constant at each inlined call and at least `live`. The codes of
// a block are loaded and decoded once. The chains of all members advance
// together, each with the multiply, MAD, scale and reduction order of the
// serial kernels, and each result goes to the address of its own slot.
// A member beyond `live` repeats the input of the leader and stores nothing.
BS_MAT_INLINE void bs_wide_row(global float *a, global const uint *p,
                               global const uchar *gate, global const uchar *up, uint row,
                               global const uint *item, uint live, const uint n,
                               int gate_up, int pentary) {
    const uint bytes = pentary ? 48 : 32, blocks = gate_up ? 16 : 4;
    global const uchar *gs = gate + bytes*blocks, *us = up + bytes*blocks;
    uint src[8], dst[8];
    bs_gu_pair sums[8], parts[8];
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        const uint slot = bs_item_member(item, t < live ? t : 0) - 1u;
        src[t] = p[0] + (gate_up ? (slot/8)*2048 : slot*512);
        dst[t] = slot*(gate_up ? 512 : 2048) + row;
        sums[t].gate = sums[t].up = 0.0f;
        parts[t] = sums[t];
    }
    uint next_g = intel_sub_group_block_read_uc(gate) |
                  ((uint)intel_sub_group_block_read_uc(gate + 16) << 8);
    if (pentary) next_g |= (uint)intel_sub_group_block_read_uc(gate + 32) << 16;
    uint next_u = 0;
    if (gate_up) {
        next_u = intel_sub_group_block_read_uc(up) |
                 ((uint)intel_sub_group_block_read_uc(up + 16) << 8);
        if (pentary) next_u |= (uint)intel_sub_group_block_read_uc(up + 32) << 16;
    }
    #pragma unroll 1
    for (uint b = 0; b < blocks; ++b) {
        const uint g = next_g, u = next_u;
        // The codes of the next block are in flight during this arithmetic.
        if (b+1 < blocks) {
            global const uchar *q = gate + bytes*(b+1);
            next_g = intel_sub_group_block_read_uc(q) |
                     ((uint)intel_sub_group_block_read_uc(q + 16) << 8);
            if (pentary) next_g |= (uint)intel_sub_group_block_read_uc(q + 32) << 16;
            if (gate_up) {
                q = up + bytes*(b+1);
                next_u = intel_sub_group_block_read_uc(q) |
                         ((uint)intel_sub_group_block_read_uc(q + 16) << 8);
                if (pentary) next_u |= (uint)intel_sub_group_block_read_uc(q + 32) << 16;
            }
        }
        const float scale = pentary ? bs_half_load(gs + 2*b) : bs_t3_scale(gs[b]);
        const float up_scale = !gate_up ? 0.0f : pentary ? bs_half_load(us + 2*b) : bs_t3_scale(us[b]);
        #pragma unroll 8
        for (uint j = 0; j < 8; ++j) {
            const float wg = bs_gu_weight(g, j, pentary);
            const float wu = gate_up ? bs_gu_weight(u, j, pentary) : 0.0f;
            #pragma unroll
            for (uint t = 0; t < n; ++t) {
                // One read supplies column 128*b + 16*j + lane to each lane.
                const float v = as_float(intel_sub_group_block_read(
                    (global const uint *)(a + src[t] + 128*b + 16*j)));
                parts[t].gate = !j ? wg*v : bs_mad16(wg, v, parts[t].gate);
                if (gate_up) parts[t].up = !j ? wu*v : bs_mad16(wu, v, parts[t].up);
            }
        }
        #pragma unroll
        for (uint t = 0; t < n; ++t) {
            sums[t].gate = fma(parts[t].gate, scale, sums[t].gate);
            if (gate_up) sums[t].up = fma(parts[t].up, up_scale, sums[t].up);
        }
    }
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        if (t >= live) continue;
        const float y = sub_group_reduce_add(sums[t].gate);
        const float z = gate_up ? sub_group_reduce_add(sums[t].up) : 0.0f;
        if (!get_sub_group_local_id()) {
            a[p[1] + dst[t]] = y;
            if (gate_up) a[p[16] + dst[t]] = z;
        }
    }
}

// Items of three members run the code for four, and five to seven the
// code for eight.
BS_MAT_INLINE void bs_wide_dispatch(global float *a, global const uint *p,
                                    global const uchar *g, global const uchar *u, uint row,
                                    global const uint *item, uint live, int gate_up, int pentary) {
    if (live == 1) bs_wide_row(a, p, g, u, row, item, live, 1, gate_up, pentary);
    else if (live == 2) bs_wide_row(a, p, g, u, row, item, live, 2, gate_up, pentary);
    else if (live <= 4) bs_wide_row(a, p, g, u, row, item, live, 4, gate_up, pentary);
    else bs_wide_row(a, p, g, u, row, item, live, 8, gate_up, pentary);
}

// X and Y select one of the 512 rows. A group with Z index z visits the
// slots z, z + G, z + 2G and so on, where G is the number of Z groups, and
// projects the items that they lead. The parameters are those of
// `reuse_gu` with 1 to 256 positions in p[4] and the tag 2 in p[20].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void wide_gu(global float *a, global const uint *p,
                    global const uchar *gate_lo, global const uchar *gate_hi,
                    global const uchar *up_lo, global const uchar *up_hi,
                    global const uint *items) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint batch = p[4], stride = get_num_groups(2);
    if (row >= 512 || !batch || batch > 256 || p[20] != 2 || p[2] != 2048 || p[3] != 512 ||
        p[5] != 67 || p[6] != 528 || p[7] != 8 || p[10] || p[12] != 256 || p[14] != 800 ||
        !p[11] || p[11] >= 256 || p[15] != 256-p[11]) return;
    #pragma unroll 1
    for (uint slot = get_group_id(2); slot < 8*batch; slot += stride) {
        global const uint *item = items + 4*slot;
        const uint live = bs_item_count(item, slot, 8*batch, a + p[8]);
        if (!live) continue;
        const float id = a[p[8] + slot];
        if (!(id >= 0.0f && id < 256.0f) || (float)(uint)id != id) continue;
        const float low = a[p[9] + (uint)id];
        if (low == -1.0f) {
            const float high = a[p[13] + (uint)id];
            if (!(high >= 0.0f && high < (float)p[15]) || (float)(uint)high != high) continue;
            const uint offset = ((uint)high * 512 + row) * 800;
            bs_wide_dispatch(a, p, gate_hi + offset, up_hi + offset, row, item, live, 1, 1);
        } else {
            if (!(low >= 0.0f && low < (float)p[11]) || (float)(uint)low != low) continue;
            const uint offset = ((uint)low * 512 + row) * 528;
            bs_wide_dispatch(a, p, gate_lo + offset, up_lo + offset, row, item, live, 1, 0);
        }
    }
}

// The same for the 2,048 rows of the down projection, with the parameters
// of `reuse_down`.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void wide_down(global float *a, global const uint *p, global const uchar *w,
                      global const uint *items) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint batch = p[4], stride = get_num_groups(2);
    if (row >= 2048 || !batch || batch > 256 || p[20] != 2 || p[2] != 512 || p[3] != 2048 ||
        p[5] != 64 || p[6] != 200 || p[7] != 8 || p[10] != 1 || p[11] != 256 ||
        p[12] != 256) return;
    #pragma unroll 1
    for (uint slot = get_group_id(2); slot < 8*batch; slot += stride) {
        global const uint *item = items + 4*slot;
        const uint live = bs_item_count(item, slot, 8*batch, a + p[8]);
        if (!live) continue;
        const float id = a[p[8] + slot];
        if (!(id >= 0.0f && id < 256.0f) || (float)(uint)id != id) continue;
        const float index = a[p[9] + (uint)id];
        if (!(index >= 0.0f && index < 256.0f) || (float)(uint)index != index) continue;
        global const uchar *base = w + ((uint)index * 2048 + row) * 200;
        bs_wide_dispatch(a, p, base, base, row, item, live, 0, 1);
    }
}
#undef BS_MAT_INLINE

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void reuse_gu2_s256(global float *a, global const uint *p,
                          global const uchar *gate_lo, global const uchar *gate_hi,
                          global const uchar *up_lo, global const uchar *up_hi,
                          global const uint *members) {
    bs_reuse_gu(a, p, gate_lo, gate_hi, up_lo, up_hi, members, 1, 0, 1, 256, 0);
}
#undef BS_MAT_INLINE

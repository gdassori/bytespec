// Concatenated after mat.cl. One SIMD16 subgroup scores one router row
// for all three positions. Each block read supplies eight successive
// columns per lane, so loads do not depend on the preceding MAD chain.
#ifndef BS_MAT_TEST
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

static inline __attribute__((always_inline))
void bs_router_row(global float *a, global const uint *p, global const uchar *w,
                   uint row, int binary16) {
    const uint lane = get_local_id(0);
    global const float *x = a + p[0];
    global const uchar *base = w + row * p[6];
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f;
    for (uint b = 0; b < 2048; b += 128) {
        const uint8 x0 = intel_sub_group_block_read8((global const uint *)(x + b));
        const uint8 x1 = intel_sub_group_block_read8((global const uint *)(x + 2048 + b));
        const uint8 x2 = intel_sub_group_block_read8((global const uint *)(x + 4096 + b));
        float weight[8];
        if (binary16) {
            // Widen subnormals exactly, independently of device half-float mode.
            #pragma unroll 8
            for (uint j = 0; j < 8; ++j)
                weight[j] = bs_half_load(base + 2 * (b + 16*j + lane));
        } else {
            const uint8 raw = intel_sub_group_block_read8((global const uint *)base + b);
            #pragma unroll 8
            for (uint j = 0; j < 8; ++j) weight[j] = as_float(raw[j]);
        }
        // Match triple's first FMA with positive zero, including its sign.
        if (!b) {
            y0 = fma(weight[0], as_float(x0[0]), 0.0f);
            y1 = fma(weight[0], as_float(x1[0]), 0.0f);
            y2 = fma(weight[0], as_float(x2[0]), 0.0f);
        } else {
            y0 = bs_mad16(weight[0], as_float(x0[0]), y0);
            y1 = bs_mad16(weight[0], as_float(x1[0]), y1);
            y2 = bs_mad16(weight[0], as_float(x2[0]), y2);
        }
        #pragma unroll 7
        for (uint j = 1; j < 8; ++j) {
            y0 = bs_mad16(weight[j], as_float(x0[j]), y0);
            y1 = bs_mad16(weight[j], as_float(x1[j]), y1);
            y2 = bs_mad16(weight[j], as_float(x2[j]), y2);
        }
    }
    const float r0 = sub_group_reduce_add(y0);
    const float r1 = sub_group_reduce_add(y1);
    const float r2 = sub_group_reduce_add(y2);
    if (!lane) {
        global float *out = a + p[1] + row;
        out[0] = r0;
        out[p[3]] = r1;
        out[2*p[3]] = r2;
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void router3(global float *a, global const uint *p, global const uchar *w) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    if (row >= p[3] || get_group_id(2) || p[2] != 2048 || p[4] != 3 ||
        p[7] || p[10] || p[11] != 1 || p[13]) return;
    if (p[5] == 0 && p[3] == 1 && p[6] == 8192) bs_router_row(a, p, w, row, 0);
    else if (p[5] == 1 && p[3] == 256 && p[6] == 4096) bs_router_row(a, p, w, row, 1);
}

// Opt-in candidate for prompt windows wider than three positions. Z selects
// the position, with 1 to 256 positions in p[4]. One SIMD16 subgroup scores
// one router row for that position with the chain of bs_router_row, so the
// result does not depend on the window.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void router_wide(global float *a, global const uint *p, global const uchar *w) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint t = get_group_id(2), lane = get_local_id(0);
    const int binary16 = p[5] == 1 && p[3] == 256 && p[6] == 4096;
    if (row >= p[3] || !p[4] || p[4] > 256 || t >= p[4] || p[2] != 2048 ||
        p[7] || p[10] || p[11] != 1 || p[13] ||
        (!binary16 && !(p[5] == 0 && p[3] == 1 && p[6] == 8192))) return;
    global const float *x = a + p[0] + t*2048;
    global const uchar *base = w + row * p[6];
    float y = 0.0f;
    for (uint b = 0; b < 2048; b += 128) {
        const uint8 v = intel_sub_group_block_read8((global const uint *)(x + b));
        float weight[8];
        if (binary16) {
            #pragma unroll 8
            for (uint j = 0; j < 8; ++j)
                weight[j] = bs_half_load(base + 2 * (b + 16*j + lane));
        } else {
            const uint8 raw = intel_sub_group_block_read8((global const uint *)base + b);
            #pragma unroll 8
            for (uint j = 0; j < 8; ++j) weight[j] = as_float(raw[j]);
        }
        y = !b ? fma(weight[0], as_float(v[0]), 0.0f) : bs_mad16(weight[0], as_float(v[0]), y);
        #pragma unroll 7
        for (uint j = 1; j < 8; ++j) y = bs_mad16(weight[j], as_float(v[j]), y);
    }
    const float r = sub_group_reduce_add(y);
    if (!lane) a[p[1] + t*p[3] + row] = r;
}

// Opt-in B3 candidate for the binary16 router. Keep router3 as its control.
// One block read supplies the 128 weights of a block, and the weights of
// the two following blocks are in flight during the arithmetic of this one.
#ifndef BS_MAT_TEST
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#endif

// The value of bs_half_load for a binary16 pattern that is already loaded.
static inline __attribute__((always_inline))
float bs_half_widen(uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint magnitude = h & 0x7fffu;
    const uint bias = magnitude < 0x7c00u ? 112u : 224u;
    const uint subnormal = as_uint((float)magnitude * 0x1p-24f);
    return as_float(sign | (magnitude < 1024u ? subnormal : (magnitude << 13) + (bias << 23)));
}

// The same MAD order as one block of bs_router_row. Component j of each
// read holds column b + lane + 16*j.
static inline __attribute__((always_inline))
bs_dense_sums bs_router_block(bs_dense_sums y, global const float *x, ushort8 codes, uint b) {
    const uint8 x0 = intel_sub_group_block_read8((global const uint *)(x + b));
    const uint8 x1 = intel_sub_group_block_read8((global const uint *)(x + 2048 + b));
    const uint8 x2 = intel_sub_group_block_read8((global const uint *)(x + 4096 + b));
    #pragma unroll 8
    for (uint j = 0; j < 8; ++j) {
        const float weight = bs_half_widen(codes[j]);
        if (!b && !j) {
            y.t0 = fma(weight, as_float(x0[0]), 0.0f);
            y.t1 = fma(weight, as_float(x1[0]), 0.0f);
            y.t2 = fma(weight, as_float(x2[0]), 0.0f);
        } else {
            y.t0 = bs_mad16(weight, as_float(x0[j]), y.t0);
            y.t1 = bs_mad16(weight, as_float(x1[j]), y.t1);
            y.t2 = bs_mad16(weight, as_float(x2[j]), y.t2);
        }
    }
    return y;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void router3_block(global float *a, global const uint *p, global const uchar *w) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    if (row >= p[3] || get_group_id(2) || p[2] != 2048 || p[4] != 3 ||
        p[7] || p[10] || p[11] != 1 || p[13] ||
        p[5] != 1 || p[3] != 256 || p[6] != 4096) return;
    global const float *x = a + p[0];
    global const ushort *base = (global const ushort *)(w + row * p[6]);
    bs_dense_sums y = {0.0f, 0.0f, 0.0f, 0.0f};
    ushort8 next = intel_sub_group_block_read_us8(base);
    ushort8 later = intel_sub_group_block_read_us8(base + 128);
    #pragma unroll 1
    for (uint b = 0; b < 2048 - 256; b += 128) {
        const ushort8 now = next;
        next = later;
        later = intel_sub_group_block_read_us8(base + b + 256);
        y = bs_router_block(y, x, now, b);
    }
    y = bs_router_block(y, x, next, 2048 - 256);
    y = bs_router_block(y, x, later, 2048 - 128);
    const float r0 = sub_group_reduce_add(y.t0);
    const float r1 = sub_group_reduce_add(y.t1);
    const float r2 = sub_group_reduce_add(y.t2);
    if (!get_local_id(0)) {
        global float *out = a + p[1] + row;
        out[0] = r0;
        out[p[3]] = r1;
        out[2*p[3]] = r2;
    }
}

// Opt-in B3 candidate: bring a packed matrix into the cache before the
// kernel that reads it starts. It runs beside a kernel with few rows and
// loads one byte of every 64-byte line: offsets 0, 64 and so on, then the
// last byte, which covers the final line of a matrix that starts off a
// line boundary. Each lane issues eight loads. p[0] is the size of the
// matrix in bytes and p[1] the number of groups. The sums go to a sink of
// sixteen words per group that no other kernel reads. The stores keep the
// loads alive, and no result depends on them.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void prefetch_lines(global uint *sink, global const uint *p, global const uchar *w) {
    const uint bytes = p[0], g = get_group_id(0), lane = get_sub_group_local_id();
    // At most 2,048 groups: the sink holds that many, and 16 MiB need one more.
    if (!bytes || p[1] > 2048u || p[1] != ((bytes-1)/64 + 129)/128 ||
        g >= p[1] || get_group_id(1) || get_group_id(2)) return;
    uint sum = 0;
    #pragma unroll 8
    for (uint i = 0; i < 8; ++i) {
        const uint at = 64u*(16u*(8u*g + i) + lane);
        sum += w[at < bytes ? at : bytes-1];
    }
    sink[16u*g + lane] = sum;
}

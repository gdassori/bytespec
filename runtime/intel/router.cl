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

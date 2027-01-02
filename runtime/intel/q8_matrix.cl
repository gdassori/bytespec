// GUI-252, probe only: the gate/up product with rounded inputs through
// cl_intel_subgroup_matrix_multiply_accumulate. It follows q8_probe.cl and
// is built only where the compiler accepts the extension.
//
// The built-in multiplies an M x 32 matrix `a`, of which lane k of a SIMD8
// subgroup holds the elements 4k to 4k+3 of every row, with a 32 x 8
// matrix `b`, of which every lane holds one column, and adds the M x 8
// result to `acc`. Here a row of `a` is one position: a block read of its
// rounded bytes gives lane k the columns 128*b + 16*j + 4k to + 4k+3, so
// the 32 elements are the digits j and j+1 of a weight block. A column of
// `b` is one weight row: each of the eight lanes owns a row of the expert
// and decodes those 32 weights. M is the number of chains, 1, 2, 4 or 8.
#ifndef BS_MAT_TEST
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
BS_Q8_INLINE void bs_mm_step(const uint *x, const uint *w, int *acc, const uint n) {
    const int8 b = (int8)((int)w[0], (int)w[1], (int)w[2], (int)w[3], (int)w[4], (int)w[5], (int)w[6], (int)w[7]);
    if (n == 1) {
        acc[0] = intel_sub_group_i8_i8_matrix_mad_k32((int)x[0], b, acc[0]);
    } else if (n == 2) {
        const int2 r = intel_sub_group_i8_i8_matrix_mad_k32((int2)((int)x[0], (int)x[1]), b, (int2)(acc[0], acc[1]));
        acc[0] = r.s0; acc[1] = r.s1;
    } else if (n == 4) {
        const int4 r = intel_sub_group_i8_i8_matrix_mad_k32(
            (int4)((int)x[0], (int)x[1], (int)x[2], (int)x[3]), b, (int4)(acc[0], acc[1], acc[2], acc[3]));
        acc[0] = r.s0; acc[1] = r.s1; acc[2] = r.s2; acc[3] = r.s3;
    } else {
        const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(
            (int8)((int)x[0], (int)x[1], (int)x[2], (int)x[3], (int)x[4], (int)x[5], (int)x[6], (int)x[7]), b,
            (int8)(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]));
        acc[0] = r.s0; acc[1] = r.s1; acc[2] = r.s2; acc[3] = r.s3;
        acc[4] = r.s4; acc[5] = r.s5; acc[6] = r.s6; acc[7] = r.s7;
    }
}
#endif

// One digit of four lane codes, with its third bits, as four signed bytes.
BS_Q8_INLINE uint bs_mm_weights(uint codes, uint thirds, int pentary) {
    uint d = codes & 0x03030303u;
    if (pentary) d |= (thirds & 0x01010101u) << 2;
    return bs_q8_signed(d, pentary);
}

// Every lane owns its own `row` with the codes at `gate` and `up`. The
// integer sums of a block, or of a half with one scale per 64 inputs,
// are converted once. No lane leaves the loops early, because every lane
// must execute each call of the built-in.
BS_Q8_INLINE void bs_mm_row(global float *a, global const uint *p,
                            global const uchar *gate, global const uchar *up, uint row,
                            global const uint *item, uint live, const uint n, int pentary, int wide,
                            global const uchar *q, global const float *s) {
    const uint bytes = pentary ? 48 : 32;
    global const uchar *gs = gate + bytes*16, *us = up + bytes*16;
    uint src[8], dst[8];
    float sg[8], su[8];
    int ag[8], au[8];
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        const uint slot = bs_item_member(item, t < live ? t : 0) - 1u;
        src[t] = slot/8;
        dst[t] = slot*512 + row;
        sg[t] = su[t] = 0.0f;
        ag[t] = au[t] = 0;
    }
    #pragma unroll 1
    for (uint b = 0; b < 16; ++b) {
        const float scale = pentary ? bs_half_load(gs + 2*b) : bs_t3_scale(gs[b]);
        const float up_scale = pentary ? bs_half_load(us + 2*b) : bs_t3_scale(us[b]);
        #pragma unroll
        for (uint half = 0; half < 2; ++half) {
            uint cg[4], cu[4], tg[4] = {0, 0, 0, 0}, tu[4] = {0, 0, 0, 0};
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                cg[c] = *(global const uint *)(gate + bytes*b + 16*half + 4*c);
                cu[c] = *(global const uint *)(up + bytes*b + 16*half + 4*c);
                if (pentary) {
                    tg[c] = *(global const uint *)(gate + bytes*b + 32 + 4*c);
                    tu[c] = *(global const uint *)(up + bytes*b + 32 + 4*c);
                }
            }
            #pragma unroll
            for (uint pair = 0; pair < 2; ++pair) {
                const uint j = 4*half + 2*pair;
                uint wg[8], wu[8], x[8];
                #pragma unroll
                for (uint c = 0; c < 4; ++c) {
                    wg[c] = bs_mm_weights(cg[c] >> (4*pair), tg[c] >> j, pentary);
                    wg[4+c] = bs_mm_weights(cg[c] >> (4*pair + 2), tg[c] >> (j+1), pentary);
                    wu[c] = bs_mm_weights(cu[c] >> (4*pair), tu[c] >> j, pentary);
                    wu[4+c] = bs_mm_weights(cu[c] >> (4*pair + 2), tu[c] >> (j+1), pentary);
                }
                #pragma unroll
                for (uint t = 0; t < n; ++t)
                    x[t] = intel_sub_group_block_read((global const uint *)(q + src[t]*2048 + 128*b + 16*j));
                bs_mm_step(x, wg, ag, n);
                bs_mm_step(x, wu, au, n);
            }
            if (wide && !half) continue;
            #pragma unroll
            for (uint t = 0; t < n; ++t) {
                const float sx = s[src[t]*32 + 2*b + half];
                sg[t] = fma((float)ag[t], sx*scale, sg[t]);
                su[t] = fma((float)au[t], sx*up_scale, su[t]);
                ag[t] = au[t] = 0;
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        if (t >= live || row >= p[22]) continue;
        a[p[1] + dst[t]] = sg[t];
        a[p[16] + dst[t]] = su[t];
    }
}

BS_Q8_INLINE void bs_mm_dispatch(global float *a, global const uint *p,
                                 global const uchar *g, global const uchar *u, uint row,
                                 global const uint *item, uint live, int pentary, int wide,
                                 global const uchar *q, global const float *s) {
    if (live == 1) bs_mm_row(a, p, g, u, row, item, live, 1, pentary, wide, q, s);
    else if (live == 2) bs_mm_row(a, p, g, u, row, item, live, 2, pentary, wide, q, s);
    else if (live <= 4) bs_mm_row(a, p, g, u, row, item, live, 4, pentary, wide, q, s);
    else bs_mm_row(a, p, g, u, row, item, live, 8, pentary, wide, q, s);
}

// X and Y select eight of the 512 rows, one per lane, and rows from p[22]
// on store nothing. The Z groups and the items are those of `wide_gu`.
__attribute__((intel_reqd_sub_group_size(8), reqd_work_group_size(8, 1, 1)))
kernel void wide_gu_mm(global float *a, global const uint *p,
                       global const uchar *gate_lo, global const uchar *gate_hi,
                       global const uchar *up_lo, global const uchar *up_hi,
                       global const uint *items, global const uchar *q, global const float *s) {
    const uint first = 8*(get_group_id(0) + get_num_groups(0) * get_group_id(1));
    const uint row = first + get_sub_group_local_id();
    const uint batch = p[4], stride = get_num_groups(2);
    if (first >= 512 || !batch || batch > 256 || p[20] != 2 || p[2] != 2048 || p[3] != 512 ||
        p[5] != 67 || p[6] != 528 || p[7] != 8 || p[10] || p[12] != 256 || p[14] != 800 ||
        !p[11] || p[11] >= 256 || p[15] != 256-p[11] || (p[21] != 64 && p[21] != 128) || p[22] > 512) return;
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
            if (p[21] == 128) bs_mm_dispatch(a, p, gate_hi + offset, up_hi + offset, row, item, live, 1, 1, q, s);
            else bs_mm_dispatch(a, p, gate_hi + offset, up_hi + offset, row, item, live, 1, 0, q, s);
        } else {
            if (!(low >= 0.0f && low < (float)p[11]) || (float)(uint)low != low) continue;
            const uint offset = ((uint)low * 512 + row) * 528;
            if (p[21] == 128) bs_mm_dispatch(a, p, gate_lo + offset, up_lo + offset, row, item, live, 0, 1, q, s);
            else bs_mm_dispatch(a, p, gate_lo + offset, up_lo + offset, row, item, live, 0, 0, q, s);
        }
    }
}

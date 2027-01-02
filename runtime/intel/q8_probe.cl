// GUI-252, probe only: the gate/up product of `wide_gu` with its inputs
// rounded to 8 bits. No runtime list uses these kernels and their outputs
// are not those of the engine. The file follows mat.cl in the build of the
// probe and uses its items, scales and parameters.
//
//   q8_round    grid (16 blocks, positions). A SIMD16 subgroup rounds the
//     128 inputs of one block of one position, with one scale per 64 or
//     per 128 inputs in p[21]: scale = largest magnitude / 127. With p[23]
//     zero a lane stores its columns 128*b + 64*h + lane + 16*j, j < 4, in
//     one word per half h, so that one block read gives every lane of the
//     product its four columns. With p[23] one it stores one byte per
//     column, the layout of the matrix kernel.
//   wide_gu_q8  the grid and the items of `wide_gu`. A lane decodes its
//     eight weights of a block into two words of four signed bytes and
//     multiplies each with the word of its four inputs by the integer dot
//     product of OpenCL. Weight bytes and layout are those of `wide_gu`.
#define BS_Q8_INLINE static inline __attribute__((always_inline))

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void q8_round(global const float *a, global const uint *p, global uint *q, global float *s) {
    const uint b = get_group_id(0), pos = get_group_id(1);
    if (b >= 16 || pos >= p[4] || p[2] != 2048 || (p[21] != 64 && p[21] != 128) || p[23] > 1) return;
    global const uint *x = (global const uint *)(a + p[0] + pos*2048 + 128*b);
    float v[8], top[2] = {0.0f, 0.0f};
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        v[j] = as_float(intel_sub_group_block_read(x + 16*j));
        top[j/4] = fmax(top[j/4], fabs(v[j]));
    }
    top[0] = sub_group_reduce_max(top[0]);
    top[1] = sub_group_reduce_max(top[1]);
    if (p[21] == 128) top[0] = top[1] = fmax(top[0], top[1]);
    uint word[2] = {0, 0};
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const float inv = top[j/4] > 0.0f ? 127.0f / top[j/4] : 0.0f;
        word[j/4] |= ((uint)(int)rint(v[j] * inv) & 0xffu) << (8*(j%4));
    }
    if (p[23]) {
        global uchar *out = (global uchar *)q + pos*2048 + 128*b;
        #pragma unroll
        for (uint j = 0; j < 8; ++j)
            intel_sub_group_block_write_uc(out + 16*j, (uchar)(word[j/4] >> (8*(j%4))));
    } else {
        intel_sub_group_block_write(q + pos*512 + 32*b, word[0]);
        intel_sub_group_block_write(q + pos*512 + 32*b + 16, word[1]);
    }
    if (!get_sub_group_local_id()) {
        s[pos*32 + 2*b] = top[0] / 127.0f;
        s[pos*32 + 2*b + 1] = top[1] / 127.0f;
    }
}

// Four bytes with the digits 0 to 2 or 0 to 4 become four signed weights.
// No byte borrows from its neighbour.
BS_Q8_INLINE uint bs_q8_signed(uint digits, int pentary) {
    return ((digits | 0x80808080u) - (pentary ? 0x02020202u : 0x01010101u)) ^ 0x80808080u;
}

// The weights of the digits 4*half to 4*half + 3 of one lane code.
BS_Q8_INLINE uint bs_q8_weights(uint code, uint half, int pentary) {
    uint d = (code >> (8*half)) & 0xffu;
    d = (d | (d << 12)) & 0x000f000fu;
    d = (d | (d << 6)) & 0x03030303u;
    if (pentary) {
        uint t = (code >> (16 + 4*half)) & 0xfu;
        t = (t | (t << 7) | (t << 14) | (t << 21)) & 0x01010101u;
        d |= t << 2;
    }
    return bs_q8_signed(d, pentary);
}

// bs_wide_row for gate and up with rounded inputs. `wide` is constant at
// each inlined call: one scale per 128 inputs lets a block stay integer
// until one conversion, one per 64 needs a conversion per half.
BS_Q8_INLINE void bs_q8_row(global float *a, global const uint *p,
                            global const uchar *gate, global const uchar *up, uint row,
                            global const uint *item, uint live, const uint n, int pentary, int wide,
                            global const uint *q, global const float *s) {
    const uint bytes = pentary ? 48 : 32;
    global const uchar *gs = gate + bytes*16, *us = up + bytes*16;
    uint src[8], dst[8];
    float sg[8], su[8];
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        const uint slot = bs_item_member(item, t < live ? t : 0) - 1u;
        src[t] = slot/8;
        dst[t] = slot*512 + row;
        sg[t] = su[t] = 0.0f;
    }
    #pragma unroll 1
    for (uint b = 0; b < 16; ++b) {
        global const uchar *cg = gate + bytes*b, *cu = up + bytes*b;
        uint g = intel_sub_group_block_read_uc(cg) | ((uint)intel_sub_group_block_read_uc(cg + 16) << 8);
        uint u = intel_sub_group_block_read_uc(cu) | ((uint)intel_sub_group_block_read_uc(cu + 16) << 8);
        if (pentary) {
            g |= (uint)intel_sub_group_block_read_uc(cg + 32) << 16;
            u |= (uint)intel_sub_group_block_read_uc(cu + 32) << 16;
        }
        const float scale = pentary ? bs_half_load(gs + 2*b) : bs_t3_scale(gs[b]);
        const float up_scale = pentary ? bs_half_load(us + 2*b) : bs_t3_scale(us[b]);
        const uint g0 = bs_q8_weights(g, 0, pentary), g1 = bs_q8_weights(g, 1, pentary);
        const uint u0 = bs_q8_weights(u, 0, pentary), u1 = bs_q8_weights(u, 1, pentary);
        #pragma unroll
        for (uint t = 0; t < n; ++t) {
            const uint x0 = intel_sub_group_block_read(q + src[t]*512 + 32*b);
            const uint x1 = intel_sub_group_block_read(q + src[t]*512 + 32*b + 16);
            const float s0 = s[src[t]*32 + 2*b], s1 = s[src[t]*32 + 2*b + 1];
            if (wide) {
                const int y = dot_acc_sat_4x8packed_ss_int(x1, g1, dot_4x8packed_ss_int(x0, g0));
                const int z = dot_acc_sat_4x8packed_ss_int(x1, u1, dot_4x8packed_ss_int(x0, u0));
                sg[t] = fma((float)y, s0*scale, sg[t]);
                su[t] = fma((float)z, s0*up_scale, su[t]);
            } else {
                const float y = fma((float)dot_4x8packed_ss_int(x1, g1), s1, (float)dot_4x8packed_ss_int(x0, g0)*s0);
                const float z = fma((float)dot_4x8packed_ss_int(x1, u1), s1, (float)dot_4x8packed_ss_int(x0, u0)*s0);
                sg[t] = fma(y, scale, sg[t]);
                su[t] = fma(z, up_scale, su[t]);
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        if (t >= live) continue;
        const float y = sub_group_reduce_add(sg[t]), z = sub_group_reduce_add(su[t]);
        if (!get_sub_group_local_id()) {
            a[p[1] + dst[t]] = y;
            a[p[16] + dst[t]] = z;
        }
    }
}

// The chain counts of bs_wide_dispatch.
BS_Q8_INLINE void bs_q8_dispatch(global float *a, global const uint *p,
                                 global const uchar *g, global const uchar *u, uint row,
                                 global const uint *item, uint live, int pentary, int wide,
                                 global const uint *q, global const float *s) {
    if (live == 1) bs_q8_row(a, p, g, u, row, item, live, 1, pentary, wide, q, s);
    else if (live == 2) bs_q8_row(a, p, g, u, row, item, live, 2, pentary, wide, q, s);
    else if (live <= 4) bs_q8_row(a, p, g, u, row, item, live, 4, pentary, wide, q, s);
    else bs_q8_row(a, p, g, u, row, item, live, 8, pentary, wide, q, s);
}

// The grid, the guards and the item rules of `wide_gu`, with the packed
// inputs in `q`, their scales in `s` and the inputs per scale in p[21].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void wide_gu_q8(global float *a, global const uint *p,
                       global const uchar *gate_lo, global const uchar *gate_hi,
                       global const uchar *up_lo, global const uchar *up_hi,
                       global const uint *items, global const uint *q, global const float *s) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint batch = p[4], stride = get_num_groups(2);
    if (row >= 512 || !batch || batch > 256 || p[20] != 2 || p[2] != 2048 || p[3] != 512 ||
        p[5] != 67 || p[6] != 528 || p[7] != 8 || p[10] || p[12] != 256 || p[14] != 800 ||
        !p[11] || p[11] >= 256 || p[15] != 256-p[11] || (p[21] != 64 && p[21] != 128)) return;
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
            if (p[21] == 128) bs_q8_dispatch(a, p, gate_hi + offset, up_hi + offset, row, item, live, 1, 1, q, s);
            else bs_q8_dispatch(a, p, gate_hi + offset, up_hi + offset, row, item, live, 1, 0, q, s);
        } else {
            if (!(low >= 0.0f && low < (float)p[11]) || (float)(uint)low != low) continue;
            const uint offset = ((uint)low * 512 + row) * 528;
            if (p[21] == 128) bs_q8_dispatch(a, p, gate_lo + offset, up_lo + offset, row, item, live, 0, 1, q, s);
            else bs_q8_dispatch(a, p, gate_lo + offset, up_lo + offset, row, item, live, 0, 0, q, s);
        }
    }
}

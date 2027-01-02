// GUI-248, probe only: the gate/up product of the wide prompt lists when
// one expert serves many positions. No runtime list uses these kernels.
// The file follows mat.cl in the build of the probe and uses its items,
// weights, scales and parameters, with windows of up to 1,024 positions.
// Every chain keeps the multiply, MAD, scale and reduction order of
// `bs_wide_row`, so every output has the bits of the serial kernel.
//
//   many_control  the slots and the rows of `wide_gu`, for items of four
//     or of eight.
//   many_read8    the same items of four. The weights of a block are
//     decoded once and the chains follow one after the other, each with one
//     read of its 128 inputs of the block in place of eight reads.
//   many_sharedN  a workgroup of N/16 subgroups for one row of one item of
//     up to N/4 members. The subgroups decode the row once into shared
//     local memory, then each serves four members as `many_read8` does,
//     with one read per block and plane for its sixteen weights. The items
//     come as a list without gaps: sixteen words per item, p[21] items.
//   many_serial   one chain per subgroup, the code of `route_gu`.
#define BS_MANY_INLINE static inline __attribute__((always_inline))

// The parameters of `wide_gu` with 1 to 1,024 positions in p[4].
BS_MANY_INLINE int bs_many_params(global const uint *p, uint row) {
    return row < 512 && p[4] && p[4] <= 1024 && p[20] == 2 && p[2] == 2048 && p[3] == 512 &&
           p[5] == 67 && p[6] == 528 && p[7] == 8 && !p[10] && p[12] == 256 && p[14] == 800 &&
           p[11] && p[11] < 256 && p[15] == 256-p[11];
}

// The expert that `slot` selects: 0 none, 1 ternary, 2 five-level, and
// the offset of its row in the planes of that format.
BS_MANY_INLINE uint bs_many_expert(global const float *a, global const uint *p, uint slot, uint row,
                                   uint *offset) {
    const float id = a[p[8] + slot];
    if (!(id >= 0.0f && id < 256.0f) || (float)(uint)id != id) return 0;
    const float low = a[p[9] + (uint)id];
    if (low == -1.0f) {
        const float high = a[p[13] + (uint)id];
        if (!(high >= 0.0f && high < (float)p[15]) || (float)(uint)high != high) return 0;
        *offset = ((uint)high * 512 + row) * 800;
        return 2;
    }
    if (!(low >= 0.0f && low < (float)p[11]) || (float)(uint)low != low) return 0;
    *offset = ((uint)low * 512 + row) * 528;
    return 1;
}

// The codes of one block of one plane, as `bs_wide_row` loads them.
BS_MANY_INLINE uint bs_many_codes(global const uchar *q, int pentary) {
    uint bits = intel_sub_group_block_read_uc(q) | ((uint)intel_sub_group_block_read_uc(q + 16) << 8);
    if (pentary) bits |= (uint)intel_sub_group_block_read_uc(q + 32) << 16;
    return bits;
}

// One SIMD16 subgroup owns one row of one expert for the `live` members
// of an item from member `from` on. `n` is constant at each inlined call,
// at most four and at least `live`. A lane holds its sixteen weights of a
// block, decoded here or loaded from `store`, eight per plane. The chains
// then take their turns: one read gives a lane its eight inputs of the
// block, and the products, the scale and the sums are those of
// `bs_wide_row`. A member beyond `live` repeats the first input and
// stores nothing.
BS_MANY_INLINE void bs_many_row(global float *a, global const uint *p,
                                global const uchar *gate, global const uchar *up, uint row,
                                global const uint *item, uint from, uint live, const uint n,
                                int pentary, __local const float *store, const int stored) {
    const uint bytes = pentary ? 48 : 32, lane = get_sub_group_local_id();
    global const uchar *gs = gate + 16*bytes, *us = up + 16*bytes;
    uint src[4], dst[4];
    bs_gu_pair sums[4];
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        const uint slot = bs_item_member(item, from + (t < live ? t : 0)) - 1u;
        src[t] = p[0] + (slot/8)*2048;
        dst[t] = slot*512 + row;
        sums[t].gate = sums[t].up = 0.0f;
    }
    uint next_g = 0, next_u = 0;
    if (!stored) {
        next_g = bs_many_codes(gate, pentary);
        next_u = bs_many_codes(up, pentary);
    }
    #pragma unroll 1
    for (uint b = 0; b < 16; ++b) {
        float wg[8], wu[8];
        if (stored) {
            const float8 g = vload8(16*b + lane, store), u = vload8(256 + 16*b + lane, store);
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                wg[j] = g[j];
                wu[j] = u[j];
            }
        } else {
            const uint g = next_g, u = next_u;
            // The codes of the next block are in flight during this arithmetic.
            if (b+1 < 16) {
                next_g = bs_many_codes(gate + bytes*(b+1), pentary);
                next_u = bs_many_codes(up + bytes*(b+1), pentary);
            }
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                wg[j] = bs_gu_weight(g, j, pentary);
                wu[j] = bs_gu_weight(u, j, pentary);
            }
        }
        const float scale = pentary ? bs_half_load(gs + 2*b) : bs_t3_scale(gs[b]);
        const float up_scale = pentary ? bs_half_load(us + 2*b) : bs_t3_scale(us[b]);
        #pragma unroll
        for (uint t = 0; t < n; ++t) {
            // Component j of the read holds column 128*b + 16*j + lane.
            const uint8 v = intel_sub_group_block_read8((global const uint *)(a + src[t] + 128*b));
            float gp = wg[0] * as_float(v[0]), upart = wu[0] * as_float(v[0]);
            #pragma unroll 7
            for (uint j = 1; j < 8; ++j) {
                gp = bs_mad16(wg[j], as_float(v[j]), gp);
                upart = bs_mad16(wu[j], as_float(v[j]), upart);
            }
            sums[t].gate = fma(gp, scale, sums[t].gate);
            sums[t].up = fma(upart, up_scale, sums[t].up);
        }
    }
    #pragma unroll
    for (uint t = 0; t < n; ++t) {
        if (t >= live) continue;
        const float y = sub_group_reduce_add(sums[t].gate);
        const float z = sub_group_reduce_add(sums[t].up);
        if (!lane) {
            a[p[1] + dst[t]] = y;
            a[p[16] + dst[t]] = z;
        }
    }
}

// `joined` selects the chains that take turns. They serve items of at
// most four members, and an item of three runs the code for four.
BS_MANY_INLINE void bs_many_dispatch(global float *a, global const uint *p,
                                     global const uchar *g, global const uchar *u, uint row,
                                     global const uint *item, uint live, int pentary, const int joined) {
    if (!joined) bs_wide_dispatch(a, p, g, u, row, item, live, 1, pentary);
    else if (live == 1) bs_many_row(a, p, g, u, row, item, 0, live, 1, pentary, 0, 0);
    else if (live == 2) bs_many_row(a, p, g, u, row, item, 0, live, 2, pentary, 0, 0);
    else if (live <= 4) bs_many_row(a, p, g, u, row, item, 0, live, 4, pentary, 0, 0);
}

// The grid, the items and the slot order of `wide_gu`.
BS_MANY_INLINE void bs_many_slots(global float *a, global const uint *p,
                                  global const uchar *gate_lo, global const uchar *gate_hi,
                                  global const uchar *up_lo, global const uchar *up_hi,
                                  global const uint *items, const int joined) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint batch = p[4], stride = get_num_groups(2);
    if (!bs_many_params(p, row)) return;
    #pragma unroll 1
    for (uint slot = get_group_id(2); slot < 8*batch; slot += stride) {
        global const uint *item = items + 4*slot;
        const uint live = bs_item_count(item, slot, 8*batch, a + p[8]);
        if (!live) continue;
        uint offset = 0;
        const uint kind = bs_many_expert(a, p, slot, row, &offset);
        if (kind == 2) bs_many_dispatch(a, p, gate_hi + offset, up_hi + offset, row, item, live, 1, joined);
        else if (kind) bs_many_dispatch(a, p, gate_lo + offset, up_lo + offset, row, item, live, 0, joined);
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void many_control(global float *a, global const uint *p,
                         global const uchar *gate_lo, global const uchar *gate_hi,
                         global const uchar *up_lo, global const uchar *up_hi,
                         global const uint *items) {
    bs_many_slots(a, p, gate_lo, gate_hi, up_lo, up_hi, items, 0);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void many_read8(global float *a, global const uint *p,
                       global const uchar *gate_lo, global const uchar *gate_hi,
                       global const uchar *up_lo, global const uchar *up_hi,
                       global const uint *items) {
    bs_many_slots(a, p, gate_lo, gate_hi, up_lo, up_hi, items, 1);
}

// The members `from` to `from + 3` of an item of the list: how many of
// them one subgroup serves, or zero. As in `bs_item_count` they belong to
// later positions in ascending order, select the expert `id` of the
// leader, and only zeros follow the last one.
BS_MANY_INLINE uint bs_many_share(global const uint *item, uint from, uint slots,
                                  global const float *ids, float id) {
    uint after = 0, count = 0, ended = 0;
    if (from) {
        const uint before = bs_item_member(item, from-1);
        if (!before || before > slots) return 0;
        after = (before-1)/8 + 1;
    }
    #pragma unroll 4
    for (uint t = 0; t < 4; ++t) {
        const uint member = bs_item_member(item, from + t);
        if (!member) {
            ended = 1;
            continue;
        }
        if (ended || member > slots || (member-1)/8 < after || ids[member-1] != id) return 0;
        after = (member-1)/8 + 1;
        ++count;
    }
    return count;
}

// One row of one item in a workgroup of `subgroups` subgroups. Subgroup s
// decodes the blocks s, s + subgroups and so on: a lane stores its eight
// weights of a block next to each other, gate before up. After the barrier
// subgroup s serves the members 4*s to 4*s + 3. A subgroup whose members
// break a rule stores nothing. The second barrier frees the store.
BS_MANY_INLINE void bs_many_item(global float *a, global const uint *p,
                                 global const uchar *gate, global const uchar *up, uint row,
                                 global const uint *item, float id, __local float *store,
                                 const uint subgroups, int pentary) {
    const uint bytes = pentary ? 48 : 32, lane = get_sub_group_local_id(), own = get_sub_group_id();
    #pragma unroll 1
    for (uint b = own; b < 16; b += subgroups) {
        const uint g = bs_many_codes(gate + bytes*b, pentary), u = bs_many_codes(up + bytes*b, pentary);
        float wg[8], wu[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            wg[j] = bs_gu_weight(g, j, pentary);
            wu[j] = bs_gu_weight(u, j, pentary);
        }
        vstore8(vload8(0, wg), 16*b + lane, store);
        vstore8(vload8(0, wu), 256 + 16*b + lane, store);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint live = bs_many_share(item, 4*own, 8*p[4], a + p[8], id);
    if (live) bs_many_row(a, p, gate, up, row, item, 4*own, live, 4, pentary, store, 1);
    barrier(CLK_LOCAL_MEM_FENCE);
}

// X and Y select the row as in `wide_gu`. A group with Z index z visits
// the items z, z + G and so on of the list. Whether an item runs depends
// on its leader alone, so every subgroup of the group meets the same
// barriers.
BS_MANY_INLINE void bs_many_list(global float *a, global const uint *p,
                                 global const uchar *gate_lo, global const uchar *gate_hi,
                                 global const uchar *up_lo, global const uchar *up_hi,
                                 global const uint *list, __local float *store, const uint subgroups) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const uint count = p[21], stride = get_num_groups(2);
    if (!bs_many_params(p, row) || count > 8*p[4]) return;
    #pragma unroll 1
    for (uint k = get_group_id(2); k < count; k += stride) {
        global const uint *item = list + 16*k;
        const uint leader = bs_item_member(item, 0);
        if (!leader || leader > 8*p[4]) continue;
        const float id = a[p[8] + leader-1];
        uint offset = 0;
        const uint kind = bs_many_expert(a, p, leader-1, row, &offset);
        if (kind == 2) bs_many_item(a, p, gate_hi + offset, up_hi + offset, row, item, id, store, subgroups, 1);
        else if (kind) bs_many_item(a, p, gate_lo + offset, up_lo + offset, row, item, id, store, subgroups, 0);
    }
}

// Two planes of 16 blocks, 16 lanes and 8 weights: 16 KiB per workgroup.
#define BS_MANY_SHARED(name, lanes) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(lanes, 1, 1))) \
kernel void name(global float *a, global const uint *p, \
                 global const uchar *gate_lo, global const uchar *gate_hi, \
                 global const uchar *up_lo, global const uchar *up_hi, \
                 global const uint *list) { \
    local float store[2*16*16*8]; \
    bs_many_list(a, p, gate_lo, gate_hi, up_lo, up_hi, list, store, lanes/16); \
}
BS_MANY_SHARED(many_shared16, 16)
BS_MANY_SHARED(many_shared32, 32)
BS_MANY_SHARED(many_shared64, 64)
BS_MANY_SHARED(many_shared128, 128)
#undef BS_MANY_SHARED

// X and Y select the row and Z the slot, as in `route_gu`.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void many_serial(global float *a, global const uint *p,
                        global const uchar *gate_lo, global const uchar *gate_hi,
                        global const uchar *up_lo, global const uchar *up_hi) {
    const uint row = get_group_id(0) + get_num_groups(0) * get_group_id(1), slot = get_group_id(2);
    if (!bs_many_params(p, row) || slot >= 8*p[4]) return;
    uint offset = 0;
    const uint kind = bs_many_expert(a, p, slot, row, &offset);
    if (!kind) return;
    global const float *x = a + p[0] + (slot/8)*2048;
    bs_gu_pair sum;
    if (kind == 2) sum = bs_gu_dot(x, gate_hi + offset, up_hi + offset, 16, 1);
    else sum = bs_gu_dot(x, gate_lo + offset, up_lo + offset, 16, 0);
    const float y = sub_group_reduce_add(sum.gate);
    const float z = sub_group_reduce_add(sum.up);
    if (!get_local_id(0)) {
        a[p[1] + slot*512 + row] = y;
        a[p[16] + slot*512 + row] = z;
    }
}
#undef BS_MANY_INLINE

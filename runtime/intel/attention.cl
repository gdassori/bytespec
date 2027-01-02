// Opt-in attention for long contexts, with the parameters, the caches and
// the output bits of op12. It follows ops.cl in the build and takes one
// more argument: a private scratch of BS_ATTENTION_SCRATCH floats.
//
// op12 loads every key and every value once per query head, one element
// per lane and load, and scans the scores of a query in one lane. Here one
// SIMD16 subgroup shares each load among the eight query heads of a KV
// head, and two launches replace the workgroup barriers:
//
//   attention_scores  grid (positions/16, batch, KV heads). The lanes are
//     16 consecutive positions. Each key element is gathered once and
//     feeds eight serial sums over j, one per query head.
//   attention_values  grid (8*KV heads, batch, 1). A subgroup owns 32
//     channels of eight query heads. It repeats the softmax of op12 from
//     the scores and reads every value row with one block read.
//
// Every float keeps the operand order of op12: a score is a serial sum
// over j, the peak a serial fmax over the positions, the mass the 128
// stripes of op12 folded by the tree of bs_sum, and a value component a
// serial sum over the positions. The scale reads p[5] as in op12, before
// any test of it, so that no compiler folds the reciprocal square root.
//
// attention_scores_wide and attention_values_wide are the same code for the
// 16 positions of a wide prompt window, on a scratch of
// BS_ATTENTION_WIDE_SCRATCH floats. The kernels for three positions do not
// change: `slots` is a constant in each kernel. attention_scores_group and
// attention_values_group are the same code again for a group of 128
// positions (GUI-248), on BS_ATTENTION_GROUP_SCRATCH floats.
#define BS_ATTENTION_CONTEXT 2048u
// Scores of 16 queries per position of the window, by context position,
// then 16 floats per context position and (token, KV head): the scores of
// its eight heads and eight unused floats. That is 48 rows per position.
#define BS_ATTENTION_PEAKS(slots) (16u * (slots) * BS_ATTENTION_CONTEXT)
#define BS_ATTENTION_SCRATCH (144u * BS_ATTENTION_CONTEXT)
#define BS_ATTENTION_WIDE_SCRATCH (768u * BS_ATTENTION_CONTEXT)
#define BS_ATTENTION_GROUP_SCRATCH (6144u * BS_ATTENTION_CONTEXT)
#define BS_ATTENTION __attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1))) kernel void
#define BS_ATTENTION_INLINE static inline __attribute__((always_inline))

// The conversion of vload_half, applied to the low 16 bits of a block read.
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
BS_ATTENTION_INLINE float bs_attention_half(uint bits) {
    const ushort h = (ushort)bits;
#ifdef cl_khr_fp16
    return (float)as_half(h);
#else
    return vload_half(0, (const half *)&h);
#endif
}

// All loads of a 16-column step are issued before the first sum needs one.
// Lanes past the last visible position repeat it and store nothing.
BS_ATTENTION_INLINE void bs_attention_scores(global float *a, global const uint *p,
                                             global float *scratch, float scale, const uint compact,
                                             const uint slots) {
    const uint d = p[5], heads = p[6], kv = p[7];
    const uint slot = get_group_id(1), group = get_group_id(2);
    const uint count = (uint)a[0] + slot + 1u;
    const uint i = 16u * (uint)get_group_id(0) + (uint)get_local_id(0);
    const uint row = (min(i, count - 1u) * kv + group) * d;
    const uint query = slot * heads + 8u * group;
    global const uint *q = (global const uint *)(a + p[0] + query * d);
    float score[8];
    #pragma unroll
    for (uint h = 0; h < 8; ++h) score[h] = 0.0f;
    #pragma unroll 1
    for (uint j = 0; j < d; j += 16) {
        float key[16], block[8];
        #pragma unroll
        for (uint n = 0; n < 16; ++n) key[n] = bs_kv_load(a + p[2], row + j + n, compact);
        #pragma unroll
        for (uint h = 0; h < 8; ++h) block[h] = as_float(intel_sub_group_block_read(q + h * d + j));
        #pragma unroll
        for (uint n = 0; n < 16; ++n) {
            #pragma unroll
            for (uint h = 0; h < 8; ++h)
                score[h] += intel_sub_group_shuffle(block[h], n) * key[n];
        }
    }
    if (i >= count) return;
    global float *peaks = scratch + BS_ATTENTION_PEAKS(slots) + ((slot * kv + group) * BS_ATTENTION_CONTEXT + i) * 16u;
    #pragma unroll
    for (uint h = 0; h < 8; ++h) {
        const float s = score[h] * scale;
        scratch[(query + h) * BS_ATTENTION_CONTEXT + i] = s;
        peaks[h] = s;
    }
}

BS_ATTENTION attention_scores(global float *a, global const uint *p, global float *scratch) {
    const float scale = rsqrt((float)p[5]);
    const uint count = (uint)a[0] + (uint)get_group_id(1) + 1u;
    if (p[5] != 256u || p[6] != 8u * p[7] || get_group_id(2) >= p[7] || get_group_id(1) >= 3u ||
        count > BS_ATTENTION_CONTEXT || 16u * (uint)get_group_id(0) >= count) return;
    if (p[8]) bs_attention_scores(a, p, scratch, scale, 1u, 3u);
    else bs_attention_scores(a, p, scratch, scale, 0u, 3u);
}

BS_ATTENTION attention_scores_wide(global float *a, global const uint *p, global float *scratch) {
    const float scale = rsqrt((float)p[5]);
    const uint count = (uint)a[0] + (uint)get_group_id(1) + 1u;
    if (p[5] != 256u || p[6] != 8u * p[7] || get_group_id(2) >= p[7] || get_group_id(1) >= 16u ||
        count > BS_ATTENTION_CONTEXT || 16u * (uint)get_group_id(0) >= count) return;
    if (p[8]) bs_attention_scores(a, p, scratch, scale, 1u, 16u);
    else bs_attention_scores(a, p, scratch, scale, 0u, 16u);
}

BS_ATTENTION attention_scores_group(global float *a, global const uint *p, global float *scratch) {
    const float scale = rsqrt((float)p[5]);
    const uint count = (uint)a[0] + (uint)get_group_id(1) + 1u;
    if (p[5] != 256u || p[6] != 8u * p[7] || get_group_id(2) >= p[7] || get_group_id(1) >= 128u ||
        count > BS_ATTENTION_CONTEXT || 16u * (uint)get_group_id(0) >= count) return;
    if (p[8]) bs_attention_scores(a, p, scratch, scale, 1u, 128u);
    else bs_attention_scores(a, p, scratch, scale, 0u, 128u);
}

// Four value rows are in flight at a time.
BS_ATTENTION_INLINE void bs_attention_values(global float *a, global const uint *p,
                                             global const float *scratch, const uint compact,
                                             const uint slots) {
    const uint d = p[5], heads = p[6], kv = p[7];
    const uint slot = get_group_id(1), self = get_local_id(0);
    const uint group = (uint)get_group_id(0) / 8u, part = (uint)get_group_id(0) % 8u;
    const uint count = (uint)a[0] + slot + 1u;
    const uint query = slot * heads + 8u * group;
    global const uint *scores = (global const uint *)(scratch + query * BS_ATTENTION_CONTEXT);
    global const uint *peaks = (global const uint *)(scratch + BS_ATTENTION_PEAKS(slots) +
                                                     (slot * kv + group) * BS_ATTENTION_CONTEXT * 16u);
    // Lane h follows the serial peak of head h. The upper lanes are unused.
    float peak = 0.0f;
    #pragma unroll 1
    for (uint i0 = 0; i0 < count; i0 += 8) {
        const uint8 r = intel_sub_group_block_read8(peaks + 16u * i0);
        #pragma unroll
        for (uint c = 0; c < 8; ++c) {
            const float x = as_float(r[c]);
            if (i0 + c < count) peak = i0 + c ? fmax(peak, x) : x;
        }
    }
    // Lane h keeps the mass of head h. Register c of `stripe` holds the
    // lanes 16*c to 16*c+15 of op12, which the tree of bs_sum then folds.
    float mass = 0.0f;
    #pragma unroll
    for (uint h = 0; h < 8; ++h) {
        const float top = intel_sub_group_shuffle(peak, h);
        float stripe[8], x[16];
        #pragma unroll
        for (uint c = 0; c < 8; ++c) stripe[c] = 0.0f;
        #pragma unroll 1
        for (uint i0 = 0; i0 < count; i0 += 128) {
            const uint8 r = intel_sub_group_block_read8(scores + h * BS_ATTENTION_CONTEXT + i0);
            #pragma unroll
            for (uint c = 0; c < 8; ++c) {
                const float weight = exp(as_float(r[c]) - top);
                if (i0 + 16u * c + self < count) stripe[c] += weight;
            }
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) stripe[c] += stripe[c + 4];
        stripe[0] += stripe[2];
        stripe[1] += stripe[3];
        stripe[0] += stripe[1];
        #pragma unroll
        for (uint n = 0; n < 16; ++n) x[n] = intel_sub_group_shuffle(stripe[0], n);
        #pragma unroll
        for (uint n = 0; n < 8; ++n) x[n] += x[n + 8];
        #pragma unroll
        for (uint n = 0; n < 4; ++n) x[n] += x[n + 4];
        x[0] += x[2];
        x[1] += x[3];
        x[0] += x[1];
        if (self == h) mass = x[0];
    }
    // Lane n of weight[h] belongs to position i0+n. The channels of a lane
    // are 32*part + 2*lane + k in FP16 and 32*part + 16*k + lane in FP32.
    global const float *values = a + p[3];
    float sum[8][2];
    #pragma unroll
    for (uint h = 0; h < 8; ++h) sum[h][0] = sum[h][1] = 0.0f;
    #pragma unroll 1
    for (uint i0 = 0; i0 < count; i0 += 16) {
        float weight[8];
        #pragma unroll
        for (uint h = 0; h < 8; ++h)
            weight[h] = exp(as_float(intel_sub_group_block_read(scores + h * BS_ATTENTION_CONTEXT + i0)) -
                            intel_sub_group_shuffle(peak, h)) / intel_sub_group_shuffle(mass, h);
        #pragma unroll
        for (uint n0 = 0; n0 < 16; n0 += 4) {
            uint raw[4][2];
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                const uint at = (min(i0 + n0 + k, count - 1u) * kv + group) * d + 32u * part;
                if (compact) {
                    raw[k][0] = intel_sub_group_block_read((global const uint *)((global const half *)values + at));
                    raw[k][1] = 0u;
                } else {
                    const uint2 x = intel_sub_group_block_read2((global const uint *)(values + at));
                    raw[k][0] = x[0];
                    raw[k][1] = x[1];
                }
            }
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                if (i0 + n0 + k >= count) continue;
                const float v0 = compact ? bs_attention_half(raw[k][0]) : as_float(raw[k][0]);
                const float v1 = compact ? bs_attention_half(raw[k][0] >> 16) : as_float(raw[k][1]);
                #pragma unroll
                for (uint h = 0; h < 8; ++h) {
                    const float w = intel_sub_group_shuffle(weight[h], n0 + k);
                    sum[h][0] += w * v0;
                    sum[h][1] += w * v1;
                }
            }
        }
    }
    #pragma unroll
    for (uint h = 0; h < 8; ++h) {
        const uint start = (query + h) * d;
        #pragma unroll
        for (uint k = 0; k < 2; ++k) {
            const uint j = 32u * part + (compact ? 2u * self + k : 16u * k + self);
            a[p[4] + start + j] = sum[h][k] * bs_sigmoid(a[p[1] + 2u * start + d + j]);
        }
    }
}

BS_ATTENTION attention_values(global float *a, global const uint *p, global const float *scratch) {
    const uint count = (uint)a[0] + (uint)get_group_id(1) + 1u;
    if (p[5] != 256u || p[6] != 8u * p[7] || get_group_id(0) >= p[6] || get_group_id(1) >= 3u ||
        get_group_id(2) || count > BS_ATTENTION_CONTEXT) return;
    if (p[8]) bs_attention_values(a, p, scratch, 1u, 3u);
    else bs_attention_values(a, p, scratch, 0u, 3u);
}

BS_ATTENTION attention_values_wide(global float *a, global const uint *p, global const float *scratch) {
    const uint count = (uint)a[0] + (uint)get_group_id(1) + 1u;
    if (p[5] != 256u || p[6] != 8u * p[7] || get_group_id(0) >= p[6] || get_group_id(1) >= 16u ||
        get_group_id(2) || count > BS_ATTENTION_CONTEXT) return;
    if (p[8]) bs_attention_values(a, p, scratch, 1u, 16u);
    else bs_attention_values(a, p, scratch, 0u, 16u);
}

BS_ATTENTION attention_values_group(global float *a, global const uint *p, global const float *scratch) {
    const uint count = (uint)a[0] + (uint)get_group_id(1) + 1u;
    if (p[5] != 256u || p[6] != 8u * p[7] || get_group_id(0) >= p[6] || get_group_id(1) >= 128u ||
        get_group_id(2) || count > BS_ATTENTION_CONTEXT) return;
    if (p[8]) bs_attention_values(a, p, scratch, 1u, 128u);
    else bs_attention_values(a, p, scratch, 0u, 128u);
}

#undef BS_ATTENTION_INLINE
#undef BS_ATTENTION
#undef BS_ATTENTION_GROUP_SCRATCH
#undef BS_ATTENTION_WIDE_SCRATCH
#undef BS_ATTENTION_SCRATCH
#undef BS_ATTENTION_PEAKS
#undef BS_ATTENTION_CONTEXT

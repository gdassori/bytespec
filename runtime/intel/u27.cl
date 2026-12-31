#pragma OPENCL EXTENSION cl_khr_subgroups : enable

static inline float coefficient(uint low, uint high, uint j) {
    const uint code = ((low >> (4 * j)) & 15u) | (((high >> j) & 1u) << 4);
    return (float)((int)code - 13);
}

// Both entry points use one SIMD16 subgroup per 2048-column row.
__attribute__((always_inline))
static inline void project(global const uint *low, global const uchar *high,
                           global const float *scales, global float *out,
                           global const float *x, int use_visa) {
    const uint lane = get_local_id(0);
    const uint row = get_group_id(0) + 256 * get_group_id(1);
    float total = 0.0f;
    for (uint block = 0; block < 16; ++block) {
        const uint group = row * 16 + block;
        const uint i = group * 16 + lane;
        const uint lo = low[i], hi = high[i];
        const uint base = block * 128 + lane;
        // Seed with varying operands so the vISA accumulator is a full vector.
        float sum = coefficient(lo, hi, 0) * x[base];
        #pragma unroll 7
        for (uint j = 1; j < 8; ++j) {
            const float weight = coefficient(lo, hi, j);
            const float value = x[base + 16 * j];
            if (use_visa) {
                float next;
                __asm__ volatile("mad (M1, 16) %0(0,0)<1> %1(0,0)<1;1,0> "
                                 "%2(0,0)<1;1,0> %3(0,0)<1;1,0>"
                                 : "=rw"(next) : "rw"(weight), "rw"(value), "rw"(sum));
                sum = next;
            } else {
                sum = fma(weight, value, sum);
            }
        }
        total = fma(scales[group], sum, total);
    }
    const float dot = sub_group_reduce_add(total);
    if (lane == 0) out[row] = dot;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void control(global const uint *low, global const uchar *high,
                    global const float *scales, global float *out, global const float *x) {
    project(low, high, scales, out, x, 0);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void visa(global const uint *low, global const uchar *high,
                 global const float *scales, global float *out, global const float *x) {
    project(low, high, scales, out, x, 1);
}

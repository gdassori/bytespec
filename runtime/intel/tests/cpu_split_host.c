// GUI-165: run the processor kernels of cpu_split.h beside the OpenCL
// kernels of mat.cl, which this build compiles with fmaf for every
// multiply-add.
#include "mat_host.c"
#include "../cpu_split.h"

int cpu_dense3(float *arena, const uint *p, const uchar *weights, uint first, uint last,
               int signed5, int order) {
    return bs_cpu_dense3(arena, p, weights, first, last, signed5, order);
}

// The sixteen lane sums of each of the three positions of one row, before
// any reduction, through the kernel code itself.
void dense3_lanes(float *arena, const uint *p, const uchar *weights, uint row, float *out) {
    uint q[32];
    memcpy(q, p, sizeof(q));
    group[0] = row;
    group[1] = group[2] = 0;
    grid[0] = q[3];
    for (uint lane = 0; lane < 16; ++lane) {
        memset(accumulators, 0, sizeof(accumulators));
        active_lane = lane;
        result_index = 0;
        // Lane zero would store the row. Send it to a scratch row instead.
        float keep[3];
        for (uint t = 0; t < 3; ++t) keep[t] = arena[q[1] + t*q[3] + row];
        dense3(arena, q, weights);
        for (uint t = 0; t < 3; ++t) {
            out[16*t + lane] = accumulators[t];
            arena[q[1] + t*q[3] + row] = keep[t];
        }
    }
}

// bs_gu_dot with ternary codes, reduced in the order of this simulator.
void gu_row(const float *x, const uchar *gate, const uchar *up, uint blocks, float *out, float *lanes) {
    out[0] = out[1] = 0.0f;
    for (active_lane = 16; active_lane--;) {
        const bs_gu_pair sum = bs_gu_dot(x, gate, up, blocks, 0);
        lanes[active_lane] = sum.gate;
        lanes[16 + active_lane] = sum.up;
        out[0] += sum.gate;
        out[1] += sum.up;
    }
}

void cpu_gu_row(const float *x, const uchar *gate, const uchar *up, uint blocks, int order, float *out) {
    float t3[256];
    for (uint code = 0; code < 256; ++code) t3[code] = bs_t3_scale(code);
    bs_cpu_gu_row(x, gate, up, blocks, t3, order, out);
}

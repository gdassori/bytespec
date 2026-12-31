// Offline simulator for the storage and arithmetic surrounding the vISA
// intrinsic. Only the physical ThinkPad run tests the instruction itself.
#include "../pack.h"
#include <math.h>

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef uint32_t uint;
#define BS_MAT_TEST
#define kernel
#define global
#define constant const
#define fma fmaf
#define as_char(v) ((int8_t)(v))
#define get_local_id(i) active_lane
#define get_group_id(i) group[i]
#define get_num_groups(i) grid[i]
static uint active_lane, group[3], grid[3], result_index;
static float accumulators[2];
static float as_float(uint bits) {
    float value;
    memcpy(&value, &bits, 4);
    return value;
}
static uint as_uint(float value) {
    uint bits;
    memcpy(&bits, &value, 4);
    return bits;
}
static float sub_group_reduce_add(float value) {
    return accumulators[result_index++] += value;
}
#include "../mat.cl"

size_t packed_bytes(uint kind, uint width) {
    return packed_row_bytes(kind, width);
}

void pack(uint kind, uint width, uint rows, const uchar *src, uchar *dst) {
    pack_rows(kind, width, rows, src, dst);
}

float t3_scale(uint code) {
    return bs_t3_scale(code);
}

static void simulate_groups(float *arena, uint *p, const uchar *gate_lo, uint raw,
                            const uchar *gate_hi, const uchar *up_lo, const uchar *up_hi) {
    grid[0] = 2;
    grid[1] = (p[3] + 1) / 2;
    grid[2] = p[7] ? p[7] * p[4] : 1;
    // Extra X, Y and Z groups exercise the out-of-range guards.
    for (group[2] = 0; group[2] <= grid[2]; ++group[2])
        for (group[1] = 0; group[1] <= grid[1]; ++group[1])
            for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
                accumulators[0] = accumulators[1] = 0;
                // Lane zero consumes the result, so execute it last.
                for (active_lane = 16; active_lane--;) {
                    result_index = 0;
                    if (up_lo) route_gu(arena, p, gate_lo, gate_hi, up_lo, up_hi);
                    else bs_project(arena, p, gate_lo, p[5], raw);
                }
            }
}

void simulate(float *arena, uint *p, const uchar *weights, uint raw) {
    simulate_groups(arena, p, weights, raw, NULL, NULL, NULL);
}

void simulate_gu(float *arena, uint *p, const uchar *gate_lo, const uchar *gate_hi,
                 const uchar *up_lo, const uchar *up_hi) {
    simulate_groups(arena, p, gate_lo, 0, gate_hi, up_lo, up_hi);
}

// One frame holds a 2048-element U27_1 token row followed by 16 Q8_0
// n-gram heads. The sparse gathers happen before submission. All
// dequantization and HC replication happen on the device.
static inline int bs_digit(uchar code, uint power) {
    return (int)((((uint)code * power) & 255u) * 3u >> 8) - 1;
}

__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void embed(global float *a, global const uint *p, global const uchar *frames) {
    const uint t = get_group_id(1), i = get_global_id(0);
    global const uchar *raw = frames + 3456u * t;
    const uint c = i / 32 % 4, j = i / 4 % 8, k = i % 4;
    const uint b = j < 5 ? 2 + 4*c + k : j < 7 ? 18 + 2*c + j-5 :
                   k < 2 ? 18 + 2*c + k : c/2;
    const uint digit = j < 5 ? j : j < 7 ? k : k < 2 ? 4 : 2*(c%2) + k-2;
    const uint power = digit == 0 ? 1 : digit == 1 ? 3 : digit == 2 ? 9 : digit == 3 ? 27 : 81;
    global const uchar *w = raw + 80u * (i / 128u);
    int value = bs_digit(w[b+2], power);
    value = 3*value + bs_digit(w[b < 2 ? 52+b : 26+b], power);
    value = 3*value + bs_digit(w[b+54], power);
    const float x = (float)value * bs_half_load(w);
    for (uint lane_id = 0; lane_id < 4; ++lane_id)
        a[p[0] + (t*4 + lane_id)*2048 + i] = x;

    global const uchar *q = raw + 1280 + 34*(i/32);
    float v = (float)as_char(q[2 + i%32]) * bs_half_load(q);
    a[p[1] + t*2048 + i] = v * as_float(p[2]);
}

// op15 has already applied the vocabulary permutation and reduced each tile.
__attribute__((reqd_work_group_size(1, 1, 1)))
kernel void winner(global float *a, global const uint *p) {
    uint base = p[0] + 512 * get_group_id(1);
    float best = -INFINITY, id = INFINITY;
    for (uint i = 0; i < 256; ++i) {
        const float score = a[base + 2*i], token = a[base + 2*i+1];
        if (score > best || (score == best && token < id)) {
            best = score;
            id = token;
        }
    }
    a[base] = best;
    a[base+1] = id;
}

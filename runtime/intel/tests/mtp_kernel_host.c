// Compile the real embedding and MTP kernels with the same cooperative
// workgroup execution used by the attention and rollback tests.
#include "kv_host.c"

typedef uint8_t uchar;
typedef uint16_t ushort;
#define as_char(v) ((int8_t)(v))
static uint as_uint(float x) {
    uint bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

#include "mtp_io_host.inc"

static uchar *frames;

static void pair(float *a, const uint *p) {
    mtp_pair(a, p, frames);
}

void ingress(float *a, const uint *p, uchar *raw) {
    frames = raw;
    run_groups(pair, 4, 1, a, p);
}

static const float *staged;

static void stage_row(float *a, const uint *p) {
    mtp_stage(a, p, staged);
}

// One group more than the recorded grid, to exercise the guard.
void stage(float *a, const uint *p, const float *states) {
    staged = states;
    run_groups(stage_row, 65, 1, a, p);
}

void embeddings(float *a, const uint *p, const uchar *raw, uint batch) {
    for (token = 0; token < batch; ++token)
        for (current_group = 0; current_group < 16; ++current_group)
            for (lane = 0; lane < 128; ++lane)
                embed(a, p, raw);
}

void select_tokens(float *a, const uint *p, uint batch) {
    run_groups(op15, 256, batch, a, p);
    for (token = 0; token < batch; ++token) winner(a, p + 3);
}

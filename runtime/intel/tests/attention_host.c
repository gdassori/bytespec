// CPU execution of attention.cl beside op12 of kv_host.c. A SIMD16 subgroup
// has no barrier, so its lanes run one after the other. A lane reads the
// others only through intel_sub_group_shuffle, and no branch or address
// depends on a shuffled value. The subgroup is therefore run again until
// every shuffle returns what the other lane passed at the same call.
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#include "kv_host.c"

typedef uint16_t ushort;
typedef uint32_t uint2 __attribute__((vector_size(8)));
typedef uint32_t uint8 __attribute__((vector_size(32)));
enum { CALLS = 1 << 16, PASSES = 8 };
static float passed[2][16][CALLS];
static uint plane, pass, calls;

// Component i of a block read holds word 16*i + lane.
static uint block_read(const uint *x) { return x[lane]; }
static uint2 block_read2(const uint *x) { return (uint2){x[lane], x[16 + lane]}; }

#define block_read8(x) ((uint8){(x)[lane], (x)[16+lane], (x)[32+lane], (x)[48+lane], \
                                (x)[64+lane], (x)[80+lane], (x)[96+lane], (x)[112+lane]})

static float replayed_shuffle(float value, uint from) {
    assert(from < 16 && calls < CALLS);
    passed[pass & 1][lane][calls] = value;
    return passed[~pass & 1][from][calls++];
}

static half as_half(ushort bits) {
    half value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

#define cl_khr_fp16 1
#undef get_group_id
#define get_group_id(i) ((i) == 2 ? plane : (i) == 1 ? token : current_group)
#define intel_sub_group_block_read block_read
#define intel_sub_group_block_read2 block_read2
#define intel_sub_group_block_read8 block_read8
#define intel_sub_group_shuffle replayed_shuffle
#include "attention_host.inc"

static void run_subgroups(void (*fn)(float *, const uint *, float *), uint x, uint y, uint z,
                          float *a, const uint *p, float *scratch) {
    for (plane = 0; plane < z; ++plane)
        for (token = 0; token < y; ++token)
            for (current_group = 0; current_group < x; ++current_group) {
                // Whatever an earlier subgroup left in the log, a pass that
                // repeats the log of the pass before it is consistent.
                uint used = 0;
                for (pass = 0; ; ++pass) {
                    assert(pass < PASSES);
                    for (lane = 0; lane < 16; ++lane) {
                        calls = 0;
                        fn(a, p, scratch);
                        if (calls > used) used = calls;
                    }
                    int same = 1;
                    for (uint i = 0; i < 16 && same; ++i)
                        same = !memcmp(passed[0][i], passed[1][i], used*sizeof(float));
                    if (same) break;
                }
            }
    lane = current_group = token = plane = 0;
}

static void values_entry(float *a, const uint *p, float *scratch) {
    attention_values(a, p, scratch);
}

// The two launches of one layer, on the grids that target.c records.
void attention_long(uint context, uint batch, float *a, const uint *p, float *scratch) {
    run_subgroups(attention_scores, (context + 15) / 16, batch, p[7], a, p, scratch);
    run_subgroups(values_entry, p[6], batch, 1, a, p, scratch);
}

static void wide_values_entry(float *a, const uint *p, float *scratch) {
    attention_values_wide(a, p, scratch);
}

// The same two launches of a wide prompt window, as bs_record_wide records them.
void attention_wide(uint context, uint batch, float *a, const uint *p, float *scratch) {
    run_subgroups(attention_scores_wide, (context + 15) / 16, batch, p[7], a, p, scratch);
    run_subgroups(wide_values_entry, p[6], batch, 1, a, p, scratch);
}

static void group_values_entry(float *a, const uint *p, float *scratch) {
    attention_values_group(a, p, scratch);
}

// The same two launches of a group of 128 positions, as bs_record_group records them.
void attention_group(uint context, uint batch, float *a, const uint *p, float *scratch) {
    run_subgroups(attention_scores_group, (context + 15) / 16, batch, p[7], a, p, scratch);
    run_subgroups(group_values_entry, p[6], batch, 1, a, p, scratch);
}

// `floats` floats that end at an inaccessible page.
float *guarded(size_t floats) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE), bytes = floats*sizeof(float);
    const size_t span = (bytes + page - 1) / page * page;
    unsigned char *base = mmap(NULL, span + 2*page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(base != MAP_FAILED && !mprotect(base + page, span, PROT_READ | PROT_WRITE));
    return (float *)(base + page + span - bytes);
}

void unguard(float *data, size_t floats) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE), bytes = floats*sizeof(float);
    const size_t span = (bytes + page - 1) / page * page;
    assert(!munmap((unsigned char *)data + bytes - span - page, span + 2*page));
}

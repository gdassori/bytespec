// Linux-only CPU execution of the Intel kernels. Cooperatively switch
// between 128 lanes at each workgroup barrier, with one shared scratch array.
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ucontext.h>

typedef uint32_t uint;
typedef _Float16 half;
static uint current_group, token, lane, groups, finished;
static ucontext_t caller, lanes[128];
static unsigned char stacks[128][16384];

static void sync_lanes(void) {
    assert(!finished);
    uint prev = lane;
    lane = (lane + 1) % 128;
    swapcontext(lanes + prev, lanes + lane);
}

static float as_float(uint x) {
    float value;
    memcpy(&value, &x, sizeof(value));
    return value;
}

static float vload_half(uint i, const half *x) { return (float)x[i]; }
static void vstore_half_rte(float v, uint i, half *x) { x[i] = (half)v; }

#define global
#define local
#define kernel
#define min(a,b) ((a)<(b)?(a):(b))
#define barrier(flags) sync_lanes()
#define get_group_id(i) ((i) ? token : current_group)
#define get_local_id(i) lane
#define get_global_id(i) (128 * current_group + lane)
#define get_num_groups(i) groups
#define rsqrt(v) (1.0f / sqrtf(v))
#define exp expf
#define pow powf
#define cos cosf
#define sin sinf
#define log logf
#define sqrt sqrtf
#define fmax fmaxf
#define fabs fabsf
#define sign(x) ((x)>0?1.0f:(x)<0?-1.0f:0.0f)

#include "ops_host.inc"

static float *arena;
static const uint *params;
static void (*entry)(float *, const uint *);

static void run_lane(void) {
    entry(arena, params);
    if (++finished == 128) setcontext(&caller);
    setcontext(lanes + ++lane);
}

static void run_groups(void (*fn)(float *, const uint *), uint count, uint batch, float *a, const uint *p) {
    entry = fn;
    arena = a;
    params = p;
    groups = count;
    for (token = 0; token < batch; ++token) {
        for (current_group = 0; current_group < count; ++current_group) {
            for (lane = 0; lane < 128; ++lane) {
                ucontext_t *ctx = lanes + lane;
                getcontext(ctx);
                ctx->uc_link = &caller;
                ctx->uc_stack.ss_sp = stacks[lane];
                ctx->uc_stack.ss_size = sizeof(stacks[lane]);
                ctx->uc_stack.ss_flags = 0;
                makecontext(ctx, run_lane, 0);
            }
            finished = lane = 0;
            swapcontext(&caller, lanes);
            assert(finished == 128);
        }
    }
}

void execute(uint op, uint count, uint batch, float *a, const uint *p) {
    static void (*const stateful[])(float *, const uint *) = {op8, op9, op10, op11, op12, op13, op14};
    assert(op >= 8 && op <= 14);
    run_groups(stateful[op-8], count, batch, a, p);
}

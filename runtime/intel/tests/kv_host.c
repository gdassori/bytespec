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
static uint lane_count = 128, first_group;
static ucontext_t caller, lanes[128];
static unsigned char stacks[128][16384];

static void sync_lanes(void) {
    assert(!finished);
    uint prev = lane;
    lane = (lane + 1) % lane_count;
    swapcontext(lanes + prev, lanes + lane);
}

// Simulate lockstep SIMD16 reads. Wait for all lanes before consuming
// values, and again before another shuffle can overwrite the buffer.
static float intel_sub_group_shuffle(float value, uint from) {
    static float values[16];
    assert(lane_count == 16 && from < 16);
    values[lane] = value;
    sync_lanes();
    float result = values[from];
    sync_lanes();
    return result;
}

static float intel_sub_group_shuffle_xor(float value, uint mask) {
    return intel_sub_group_shuffle(value, lane ^ mask);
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
#define get_group_id(i) ((i) ? token : first_group + current_group)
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
    if (++finished == lane_count) setcontext(&caller);
    setcontext(lanes + ++lane);
}

static void run_groups(void (*fn)(float *, const uint *), uint count, uint batch, float *a, const uint *p) {
    entry = fn;
    arena = a;
    params = p;
    groups = count;
    for (token = 0; token < batch; ++token) {
        for (current_group = 0; current_group < count; ++current_group) {
            for (lane = 0; lane < lane_count; ++lane) {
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
            assert(finished == lane_count);
        }
    }
}

void execute(uint op, uint count, uint batch, float *a, const uint *p) {
    static void (*const stateful[])(float *, const uint *) = {op8, op9, op10, op11, op12, op13, op14};
    assert(op >= 8 && op <= 14);
    run_groups(stateful[op-8], count, batch, a, p);
}

/* Run the query-free draft repair with the production workgroup geometry. */
void execute_kv_prime(uint count, float *a, const uint *p) {
    run_groups(mtp_kv_prime, count, 1, a, p);
}

// The 65-slot attention kernel before long contexts, kept as the bitwise
// reference. One lane scores one visible position.
static void op12_slots65(float *a, const uint *p) {
    static float s[257];
    const uint group_id = first_group + current_group;
    uint d = p[5], heads = p[6], kv = p[7];
    uint group = group_id / (heads / kv), count = (uint)a[0] + token + 1u;
    uint start = (token * heads + group_id) * d;
    if (lane < count) {
        uint k = (lane * kv + group) * d;
        float score = 0.0f;
        for (uint j = 0; j < d; ++j)
            score += a[p[0] + start + j] * bs_kv_load(a + p[2], k + j, p[8]);
        s[128 + lane] = score * rsqrt((float)d);
    }
    sync_lanes();
    if (lane == 0) {
        float peak = s[128];
        for (uint j = 1; j < count; ++j) peak = fmax(peak, s[128 + j]);
        s[256] = peak;
    }
    sync_lanes();
    float weight = lane < count ? exp(s[128 + lane] - s[256]) : 0.0f;
    float mass = bs_sum(s, weight);
    if (lane < count) s[128 + lane] = weight / mass;
    sync_lanes();
    for (uint j = lane; j < d; j += 128) {
        float value = 0.0f;
        for (uint i = 0; i < count; ++i)
            value += s[128 + i] * bs_kv_load(a + p[3], (i * kv + group) * d + j, p[8]);
        a[p[4] + start + j] = value * bs_sigmoid(a[p[1] + 2 * start + d + j]);
    }
}

void attention65(uint count, uint batch, float *a, const uint *p) {
    run_groups(op12_slots65, count, batch, a, p);
}

// Exercise production-size head and state strides at selected channels.
void delta_row(uint optimized, uint channel, float *a, const uint *p) {
    assert(optimized <= 3);
    first_group = channel;
    lane_count = optimized ? 16 : 128;
    run_groups(optimized == 3 ? delta16_wide : optimized == 2 ? delta16_b3 : optimized ? delta16 : op9,
               1, 1, a, p);
    lane_count = 128;
    first_group = 0;
}

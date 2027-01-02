// Compile with the Level Zero headers, -fopenmp -ffunction-sections and
// -Wl,--gc-sections. No device, model or driver library is needed.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

_Static_assert(ARENA == 66u*1024*1024, "Four recurrent state slots must fit");
_Static_assert(GROUP_DOWN4 == 110 && GROUP_GU2_BLOCK == 111, "Expert kernel ABI changed");
_Static_assert(MAT8_QUAD == 112 && DELTA16_B3 == 113 && TILE3_PLANES_BLOCK == 114 && GROUP_GU_WG32 == 115 && QKV4_ADJACENT == 116 && QKV4_STRIPED == 117 && QKV2_S3072 == 118 && QKV2_S6144 == 119 && MIX_S2048 == 120 && MIX_S4096 == 121 && GROUP_GU_S256 == 122 && DENSE3_BLOCK == 123 && ROUTER3_BLOCK == 124 && DENSE3_SPLIT == 125 && PREFETCH_LINES == 126 && MTP_KV_PRIME_KERNEL == 127 && ATTENTION_SCORES == 128 && ATTENTION_VALUES == 129, "Draft kernel ABI changed");
_Static_assert(DENSE_W8 == 130 && DENSE_W16 == 131 && EXPERT_ITEMS == 132 && WIDE_GU == 133 && WIDE_DOWN == 134 &&
               DELTA16_WIDE == 135 && ROUTER_WIDE == 136 && ATTENTION_SCORES_WIDE == 137 &&
               ATTENTION_VALUES_WIDE == 138 && MTP_STAGE == 139 && DENSE_R2W8 == 140 && ATTENTION_SCORES_GROUP == 141 && KERNELS == ATTENTION_VALUES_GROUP, "Wide kernel ABI changed");
_Static_assert(TILE3_QKV == 108 && TILE3_MIXER == 109, "Fixed kernel ABI changed");
_Static_assert(REUSE_TRIPLE == 22 && REUSE_PAIR == 23, "Verification ABI changed");
_Static_assert(TRIPLE_BASE == 24 && TRIPLE_DOWN2 == 25 && TRIPLE_SIGNED == 26 &&
               TRIPLE_BOTH == 27, "Triple ABI changed");
_Static_assert(TRACE_BASE3 == 28 && TRACE_DOWN2 == 29 && TRACE_SIGNED == 30 &&
               TRACE_TRIPLE_BOTH == 31, "Triple trace ABI changed");
_Static_assert(QUAD_DELTA == 32 && QUAD_BOTH == 33 && TRACE_QUAD_BOTH == 34 &&
               TRACE_QUAD_DELTA == 35 && TRIPLE_GU2 == 36 && TRIPLE_BLOCK == 37 &&
               TRIPLE_EXPERTS2 == 38 && TRIPLE_FUSED3 == 39 && TRACE_GU2 == 40 &&
               TRACE_BLOCK == 41 && TRACE_EXPERTS2 == 42 && TRACE_FUSED3 == 43 &&
               TRIPLE_SIBLINGS == 44 && TRACE_SIBLINGS == 45 &&
               TRIPLE_FIXED == 46 && TRACE_FIXED == 47 && TRIPLE_DOWN4 == 48 &&
               TRACE_DOWN4 == 49 && TRIPLE_SELECTIVE == 50 && TRACE_SELECTIVE == 51 &&
               TRIPLE_SELECTIVE4 == 52 && TRACE_SELECTIVE4 == 53 &&
               TRIPLE_QKV_PLANES == 54 && TRACE_QKV_PLANES == 55 &&
               TRIPLE_QKV_TILE == 56 && TRACE_QKV_TILE == 57 &&
               TRIPLE_GU2_BLOCK == 58 && TRACE_GU2_BLOCK == 59 &&
               TRIPLE_QKV_DELTA == 60 && TRACE_QKV_DELTA == 61 &&
               TRIPLE_QKV_READS == 62 && TRACE_QKV_READS == 63 &&
               TRIPLE_MIXER_READS == 64 && TRACE_MIXER_READS == 65 &&
               TRIPLE_DELTA_MIXER == 66 && TRACE_DELTA_MIXER == 67 &&
               TRIPLE_GU_WG32 == 68 && TRIPLE_DM_QKV_FIXED == 69 && TRIPLE_DM_QKV_BLOCK == 70 &&
               TRIPLE_QKV4_ADJACENT == 71 && TRIPLE_QKV4_STRIPED == 72 && TRIPLE_QKV2_S3072 == 73 && TRIPLE_QKV2_S6144 == 74 && TRIPLE_MIX_S2048 == 75 && TRIPLE_MIX_S4096 == 76 && TRIPLE_QGU_BLOCK == 77 && TRIPLE_QGU_S256 == 78 && TRIPLE_JOIN_SHARED == 79 && TRIPLE_JOIN_ALL == 80 && TRIPLE_POOL_UP == 81 && TRIPLE_POOL_BOTH == 82 && TRIPLE_POOL_SHARED == 83 && TRIPLE_POOL_SSM == 84 && TRIPLE_OVERLAP == 85 && TRIPLE_OVERLAP_ONCE == 86 && TRIPLE_POOL_ROUTER == 87 && TRIPLE_NARROW_BLOCK == 88 && TRIPLE_NARROW_ROUTER == 89 && TRIPLE_NARROW_SPLIT == 90 && TRIPLE_PREFETCH == 91 && TRIPLE_ATTENTION == 92 && LISTS == 93 && MTP_FULL == LISTS &&
               MTP_PRIME == LISTS+1 && MTP_QUAD_FULL == LISTS+2 &&
               MTP_QUAD_PRIME == LISTS+3 && MTP_POOL_FULL == LISTS+4 &&
               MTP_POOL_PRIME == LISTS+5 && MTP_POOL_KV_PRIME == LISTS+6 && HEADLESS == LISTS+7 && HEADLESS_ATTENTION == LISTS+8 && WIDE16 == LISTS+9 && MTP_PRIME_ROWS == LISTS+10 && WIDE16_TRACE == LISTS+11 && BLOCK_TRACE == LISTS+12 && MTP_ROWS_TRACE == LISTS+13 && WIDE_ARM2_TRACE == LISTS+17 && GROUP128 == LISTS+18 && ALL_LISTS == LISTS+20, "Quad and draft lists overlap");

static Engine engine;
static float arena[ARENA], hidden[4*HIDDEN+1];
static unsigned char raw[4*FRAME], frames[4*FRAME];
static U ids[5], accepted, position, selected, batch, keep, launches;
enum { OK, BAD_SCORE, BAD_TOKEN, BAD_HIDDEN };
static int fault;

// Supply deterministic GPU outputs through the actual synchronous queue ABI.
// Invalid speculative rows must never leak into the returned hidden prefix.
static U waits;
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t queue, uint64_t timeout) {
    assert(queue == engine.verifier_queue && timeout == UINT64_MAX);
    ++waits;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t queue, U count,
                                              ze_command_list_handle_t *lists,
                                              ze_fence_handle_t fence) {
    assert(queue == (engine.wait_mode && selected == TRIPLE_DELTA_MIXER ? engine.verifier_queue : engine.queue) && count == 1 && !fence && *lists == engine.lists[selected]);
    assert(engine.cursor == position && arena[0] == position && arena[1] == position%4);
    assert(!memcmp(raw, frames, batch*FRAME));
    if (batch < 4) assert(frames[batch*FRAME] == 0xff);
    for (U i=0; i<batch; ++i) {
        float *winner = arena + engine.winners + i*512;
        // The headless list leaves old winners, here invalid ones.
        winner[0] = selected == HEADLESS || selected == HEADLESS_ATTENTION ? NAN : 0.5f;
        winner[1] = (float)(700+position+i);
        for (U j=0; j<HIDDEN; ++j)
            arena[engine.hidden+i*HIDDEN+j] = i < keep ? (float)((position+i)*HIDDEN+j) : NAN;
    }
    if (fault == BAD_SCORE) arena[engine.winners+(batch-1)*512] = INFINITY;
    if (fault == BAD_TOKEN) arena[engine.winners+(batch-1)*512+1] = 1.5f;
    if (fault == BAD_HIDDEN) arena[engine.hidden+keep*HIDDEN-1] = NAN;
    launches++;
    return ZE_RESULT_SUCCESS;
}

static void prepare(U variant, U width, U committed) {
    selected = variant;
    batch = width;
    keep = committed;
    launches = 0;
    memset(frames, 0xff, sizeof(frames));
    memset(raw, (int)position, sizeof(raw));
    memset(ids, 0xff, sizeof(ids));
    accepted = 0;
    for (U i=0; i<=4*HIDDEN; ++i) hidden[i] = -1;
}

static void check(int copied) {
    assert(launches == 1 && engine.cursor == position+keep);
    for (U i=0; i<batch; ++i) assert(ids[i] == 700+position+i);
    assert(ids[batch] == UINT32_MAX);
    for (U i=0; i<=4*HIDDEN; ++i)
        assert(hidden[i] == (copied && i<keep*HIDDEN ? (float)(position*HIDDEN+i) : -1.f));
    position += keep;
}

static const unsigned char *upload(void) {
    U bytes;
    if (engine.chosen == QUAD_BOTH || engine.chosen == TRACE_QUAD_BOTH ||
        engine.chosen == TRACE_QUAD_DELTA) bytes = 4*FRAME;
    else if ((engine.chosen >= TRIPLE_BASE && engine.chosen <= TRACE_TRIPLE_BOTH) ||
             (engine.chosen >= TRIPLE_GU2 && engine.chosen <= TRIPLE_ATTENTION)) bytes = 3*FRAME;
    else return raw;
    unsigned char *direct = bs_frames(&engine, bytes);
    assert(direct == frames);
    memcpy(direct, raw, batch*FRAME);
    return direct;
}

static void seed(U variant) {
    const float initial[] = {0, 0, 1};
    bs_reset(&engine, initial, 3, variant);
    assert(!engine.verifying && !engine.cursor && arena[2] == 1 && arena[ARENA-1] == 0);
    position = 0;
    prepare(variant == PAIRED ? BASELINE : KV16, 1, 1);
    bs_step(&engine, 1, UINT32_MAX, upload(), ids, hidden);
    check(1);
}

static void verify(U width, U committed) {
    prepare(width == 1 ? KV16 : engine.chosen, width, committed);
    U drafts[] = {700+position, 701+position, 702+position};
    if (committed < width) drafts[committed-1] = VOCAB-1; // Later matches cannot reopen the prefix.
    int copy = position % 7 != 0;
    const unsigned char *input = (width == 1 || position % 2) ? upload() : raw;
    bs_verify4(&engine, width, width == 1 ? NULL : drafts, input, ids, copy ? hidden : NULL, &accepted);
    assert(accepted == committed);
    check(copy);
}

// The worker deliberately exits on malformed input. Distinguish that exit
// from a failed assertion or invalid memory access in the child process.
#define MUST_FAIL(...) do { \
    pid_t child = fork(); \
    assert(child >= 0); \
    if (!child) { \
        assert(freopen("/dev/null", "w", stderr)); \
        __VA_ARGS__; \
        _Exit(0); \
    } \
    int status; \
    assert(waitpid(child, &status, 0) == child); \
    assert(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE); \
} while (0)

static void delta_geometry(U width) {
    Command c = {.op=9, .x=4096, .y=1, .z=1,
                 .p={2, 32770, 32802, 64, 33026, 33058, 33090, ARENA-width*4096, 128, 16, 32, width}};
    check_delta16(&c, width, ARENA);
    MUST_FAIL(c.op = DELTA16; check_delta16(&c, width, ARENA));
    MUST_FAIL(c.x--; check_delta16(&c, width, ARENA));
    MUST_FAIL(c.y++; check_delta16(&c, width, ARENA));
    MUST_FAIL(c.z++; check_delta16(&c, width, ARENA));
    MUST_FAIL(c.p[11] = 7-width; check_delta16(&c, width, ARENA));
    MUST_FAIL(c.p[11] = 2; check_delta16(&c, 2, ARENA));
    for (U i=0; i<12; ++i) {
        MUST_FAIL(c.p[i] = UINT32_MAX; check_delta16(&c, width, ARENA));
    }
    // Each operand must fit through the last head of the last position,
    // even when the other half of a fused control row is not read.
    for (U stride=32; stride<=64; stride+=32) {
        c.p[3] = stride;
        const U controls = (width-1)*stride+32;
        const U lengths[] = {width*8192, controls, controls, 0, 32, 32, 4*4096*128, width*4096};
        for (U i=0; i<8; ++i) {
            if (i == 3) continue;
            Command edge = c;
            edge.p[i] = ARENA-lengths[i];
            check_delta16(&edge, width, ARENA);
            MUST_FAIL(edge.p[i]++; check_delta16(&edge, width, ARENA));
            MUST_FAIL(edge.p[i] = 1; check_delta16(&edge, width, ARENA));
        }
    }
}

// Force a short final packing chunk and keep the mock destination distinct
// from the normal weights. The second list must reuse this allocation.
enum { SIGNED_ROWS = 65, SIGNED_STRIDE = 164 };
static _Alignas(64) unsigned char signed_dst[SIGNED_ROWS*SIGNED_STRIDE+1];
enum { PLANE_ROWS = 8193, PLANE_BLOCKS = 2*PLANE_ROWS };
static _Alignas(64) unsigned char plane_dst[PLANE_ROWS*SIGNED_STRIDE+1];
static _Alignas(64) unsigned char mixer_dst[8192*SIGNED_STRIDE];
static _Alignas(64) unsigned char qkv_dst[12288*1312];
static U allocations, plane_allocations, mixer_allocations, qkv_allocations;

enum { ROUTER_BYTES = 2048*256*2 };
static unsigned char router_src[LAYERS][ROUTER_BYTES];
static _Alignas(2097152) unsigned char router_dst[LAYERS*ROUTER_BYTES];
static float grown;
static void *freed;

ze_result_t zeMemFree(ze_context_handle_t ctx, void *ptr) {
    assert(!ctx && !freed);
    freed = ptr;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, const ze_device_mem_alloc_desc_t *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    assert(!ctx && !dev && device && host);
    if (bytes == sizeof(router_dst)) {
        assert(alignment == 2097152);
        *ptr = router_dst;
        return ZE_RESULT_SUCCESS;
    }
    assert(alignment == 64);
    if (bytes == sizeof(float)*((size_t)ARENA+7)) {
        *ptr = &grown;
    } else if (bytes == sizeof(qkv_dst)) {
        assert(!qkv_allocations++);
        *ptr = qkv_dst;
    } else if (bytes == sizeof(mixer_dst)) {
        assert(!mixer_allocations++);
        *ptr = mixer_dst;
    } else if (bytes == sizeof(plane_dst)-1) {
        assert(!plane_allocations++);
        *ptr = plane_dst;
    } else {
        assert(bytes == sizeof(signed_dst)-1 && !allocations++);
        *ptr = signed_dst;
    }
    return ZE_RESULT_SUCCESS;
}

static void signed_cache(void) {
    Engine test = {0};
    unsigned char src[SIGNED_ROWS*SIGNED_STRIDE], original[sizeof(src)], values[128];
    for (U row=0; row<SIGNED_ROWS; ++row) {
        unsigned char *base = src+row*SIGNED_STRIDE;
        for (U b=0; b<2; ++b) {
            for (U j=0; j<128; ++j) values[j] = (row+b+j)%27;
            bs_store_codes(66, values, base+80*b);
        }
        memset(base+160, (int)row, 4);
    }
    memcpy(original, src, sizeof(src));
    signed_dst[sizeof(src)] = 0xf1;
    assert(!bs_signed_u27_rows(src, src, 256, 1));
    assert(!bs_signed_u27_rows(src, src+1, 256, 1));
    assert(!bs_signed_u27_rows(src, signed_dst, 255, 1));
    assert(!bs_signed_u27_rows(src, signed_dst, 256, SIZE_MAX));
    assert(!bs_signed_u27_rows(src, signed_dst, 256, 0));
    test.count = 1;
    test.props.maxMemAllocSize = sizeof(src);
    test.matrices[0] = (Matrix){src, 66, 256, SIGNED_ROWS, 1, SIGNED_STRIDE};
    test.resident = sizeof(src);
    Command c = {.op=16, .x=SIGNED_ROWS, .y=1, .z=1,
                 .p={2, 770, 256, SIGNED_ROWS, 3, 66}};
    MUST_FAIL(c.weight = 1; cache_signed(&test, &c));
    MUST_FAIL(c.p[4] = 4; cache_signed(&test, &c));
    MUST_FAIL(c.p[7] = 8; cache_signed(&test, &c));
    MUST_FAIL(test.matrices[0].kind = 68; cache_signed(&test, &c));
    MUST_FAIL(test.matrices[0].depth++; cache_signed(&test, &c));
    MUST_FAIL(test.matrices[0].stride++; cache_signed(&test, &c));
    MUST_FAIL(test.matrices[0].data = NULL; cache_signed(&test, &c));
    MUST_FAIL(test.props.maxMemAllocSize--; cache_signed(&test, &c));
    MUST_FAIL(test.signed_bytes = SIGNED_LIMIT-sizeof(src)+1; cache_signed(&test, &c));
    MUST_FAIL(test.signed_bytes = UINT64_MAX; cache_signed(&test, &c));
    MUST_FAIL(src[0] = 255; src[64] = 255; cache_signed(&test, &c));
    assert(bs_signed_bytes(&test) == 0);
    cache_signed(&test, &c);
    cache_signed(&test, &c);
    assert(allocations == 1 && test.signed_weights[0] == signed_dst);
    assert(test.resident == sizeof(src) && bs_signed_bytes(&test) == sizeof(src));
    assert(!memcmp(src, original, sizeof(src)) && signed_dst[sizeof(src)] == 0xf1);
    for (U row=0; row<SIGNED_ROWS; ++row) {
        const unsigned char *base = signed_dst+row*SIGNED_STRIDE;
        assert(!memcmp(base+160, src+row*SIGNED_STRIDE+160, 4));
        for (U b=0; b<2; ++b, base+=80) {
            for (U lane=0; lane<16; ++lane) {
                U low;
                memcpy(&low, base+4*lane, sizeof(low));
                uint64_t bits = low | ((uint64_t)base[64+lane] << 32);
                for (U j=0; j<8; ++j, bits>>=5) {
                    int digit = (int)(bits & 31);
                    if (digit >= 16) digit -= 32;
                    assert(digit == (int)((row+b+lane+16*j)%27)-13);
                }
            }
        }
    }
}

// The final one-row chunk must use global block indices, even when the
// preceding chunks have been distributed among several packing threads.
static void planar_cache(void) {
    static unsigned char src[PLANE_ROWS*SIGNED_STRIDE], original[sizeof(src)];
    unsigned char values[128], reference[SIGNED_STRIDE];
    for (U row=0; row<PLANE_ROWS; ++row) {
        unsigned char *base = src + row*SIGNED_STRIDE;
        for (U b=0; b<2; ++b) {
            for (U j=0; j<128; ++j) values[j] = (row+11*b+j)%27;
            bs_store_codes(66, values, base+80*b);
            uint16_t scale = (uint16_t)(2*row+b);
            memcpy(base+160+2*b, &scale, sizeof(scale));
        }
    }
    memcpy(original, src, sizeof(src));
    memset(plane_dst, 0xf1, sizeof(plane_dst));
    Engine test = {0};
    test.props.maxMemAllocSize = sizeof(src);
    test.count = 2;
    test.signed_weights[0] = signed_dst;
    test.signed_bytes = sizeof(signed_dst)-1;
    test.resident = test.signed_bytes+sizeof(src);
    test.matrices[1] = (Matrix){src, 66, 256, PLANE_ROWS, 1, SIGNED_STRIDE};
    Command c = {.op=16, .x=PLANE_ROWS, .y=1, .z=1, .weight=1,
                 .p={2, 770, 256, PLANE_ROWS, 3, 66}};
    MUST_FAIL(test.props.maxMemAllocSize--; cache_signed(&test, &c));
    MUST_FAIL(test.signed_bytes = SIGNED_LIMIT-sizeof(src)+1; cache_signed(&test, &c));
    MUST_FAIL(test.matrices[1].stride--; cache_signed(&test, &c));
    MUST_FAIL(c.p[1] = 769; cache_signed(&test, &c));
    unsigned char *last = src + (PLANE_ROWS-1)*SIGNED_STRIDE + 80;
    MUST_FAIL(last[63] |= 0xf0; last[79] |= 0x80; cache_signed(&test, &c));
    cache_signed(&test, &c);
    cache_signed(&test, &c);
    assert(plane_allocations == 1 && test.signed_weights[1] == plane_dst);
    assert(test.signed_weights[0] == signed_dst && allocations == 1);
    assert(bs_signed_bytes(&test) == sizeof(src)+sizeof(signed_dst)-1);
    assert(test.resident == sizeof(src)+sizeof(signed_dst)-1);
    assert(!memcmp(src, original, sizeof(src)) && plane_dst[sizeof(src)] == 0xf1);
    for (U row=0; row<PLANE_ROWS; ++row) {
        assert(bs_signed_u27_rows(src+row*SIGNED_STRIDE, reference, 256, 1));
        for (U b=0; b<2; ++b) {
            U index = 2*row+b;
            assert(!memcmp(plane_dst+64*index, reference+80*b, 64));
            assert(!memcmp(plane_dst+64*PLANE_BLOCKS+16*index, reference+80*b+64, 16));
            assert(!memcmp(plane_dst+80*PLANE_BLOCKS+2*index, reference+160+2*b, 2));
        }
    }
}

// In either recording order the mixer shares its planar copy with siblings.
// A nearby tiled shape and a small dense matrix are unsigned on selective lists.
static void selective_cache(void) {
    static unsigned char src[PLANE_ROWS*SIGNED_STRIDE];
    const U rows[] = {8192, PLANE_ROWS, SIGNED_ROWS};
    const U orders[][6] = {
        {TRACE_SELECTIVE4, TRIPLE_SELECTIVE, TRACE_SELECTIVE, TRIPLE_SELECTIVE4,
         TRIPLE_SIBLINGS, TRACE_SIBLINGS},
        {TRACE_SIBLINGS, TRIPLE_SELECTIVE4, TRACE_SELECTIVE, TRACE_SELECTIVE4,
         TRIPLE_SELECTIVE, TRIPLE_SIBLINGS},
    };
    for (U i=0; i<sizeof(orders)/sizeof(*orders); ++i) {
        Engine test = {0};
        Command commands[3];
        allocations = plane_allocations = mixer_allocations = 0;
        test.count = 3;
        test.props.maxMemAllocSize = sizeof(src);
        for (U j=0; j<3; ++j) {
            test.matrices[j] = (Matrix){src, 66, 256, rows[j], 1, SIGNED_STRIDE};
            commands[j] = (Command){16, rows[j], 1, 1, j, {2, 770, 256, rows[j], 3, 66}};
        }
        cache_projections(&test, TRIPLE_FUSED3, 3, commands);
        assert(!bs_signed_bytes(&test));
        U full = 0;
        for (U j=0; j<6; ++j) {
            U v = orders[i][j];
            cache_projections(&test, v, 3, commands);
            if (v == TRIPLE_SIBLINGS || v == TRACE_SIBLINGS) full = 1;
            assert(mixer_allocations == 1 && allocations == full && plane_allocations == full);
            assert(test.signed_weights[0] == mixer_dst);
            assert(test.signed_weights[1] == (full ? plane_dst : NULL));
            assert(test.signed_weights[2] == (full ? signed_dst : NULL));
            assert(bs_signed_bytes(&test) == sizeof(mixer_dst)+
                   full*(PLANE_ROWS+SIGNED_ROWS)*SIGNED_STRIDE);
        }
    }
}

// Raw QKV lists must not allocate the planar copy, even if recorded first.
// The planes lists reuse the same copy as the original signed control.
static void qkv_cache(void) {
    static unsigned char src[sizeof(qkv_dst)];
    const U orders[][8] = {
        {TRIPLE_DELTA_MIXER, TRACE_DELTA_MIXER, TRIPLE_QKV_PLANES, TRACE_QKV_READS,
         TRIPLE_MIXER_READS, TRACE_QKV_PLANES, TRIPLE_SIBLINGS, TRACE_SIBLINGS},
        {TRACE_DELTA_MIXER, TRIPLE_DELTA_MIXER, TRIPLE_QKV_PLANES, TRACE_QKV_READS,
         TRIPLE_MIXER_READS, TRACE_QKV_PLANES, TRIPLE_SIBLINGS, TRACE_SIBLINGS},
        {TRIPLE_QKV_READS, TRACE_MIXER_READS, TRIPLE_QKV_PLANES, TRACE_QKV_READS,
         TRIPLE_MIXER_READS, TRACE_QKV_PLANES, TRIPLE_SIBLINGS, TRACE_SIBLINGS},
        {TRIPLE_QKV_TILE, TRACE_QKV_TILE, TRIPLE_SELECTIVE4, TRACE_SELECTIVE4,
         TRACE_QKV_PLANES, TRIPLE_QKV_PLANES, TRIPLE_SIBLINGS, TRACE_SIBLINGS},
        {TRACE_SIBLINGS, TRIPLE_QKV_PLANES, TRIPLE_QKV_TILE, TRACE_SELECTIVE4,
         TRIPLE_SIBLINGS, TRIPLE_SELECTIVE4, TRACE_QKV_TILE, TRACE_QKV_PLANES},
    };
    for (U i=0; i<sizeof(orders)/sizeof(*orders); ++i) {
        Engine test = {0};
        test.count = 1;
        test.props.maxMemAllocSize = sizeof(src);
        test.matrices[0] = (Matrix){src, 66, 2048, 12288, 1, 1312};
        Command c = {16, 12288, 1, 1, 0, {2, 6146, 2048, 12288, 3, 66}};
        qkv_allocations = 0;
        U packed = 0;
        for (U j=0; j<8; ++j) {
            U v = orders[i][j];
            cache_projections(&test, v, 1, &c);
            if (v == TRIPLE_SIBLINGS || v == TRACE_SIBLINGS ||
                v == TRIPLE_QKV_PLANES || v == TRACE_QKV_PLANES || v == TRIPLE_QKV_READS ||
                v == TRIPLE_DELTA_MIXER || v == TRACE_DELTA_MIXER || v == TRIPLE_GU_WG32 || (v >= TRIPLE_DM_QKV_FIXED && v <= TRIPLE_ATTENTION)) packed = 1;
            assert(qkv_allocations == packed && bs_signed_bytes(&test) == packed*sizeof(src));
            assert(test.signed_weights[0] == (packed ? qkv_dst : NULL));
            assert(test.matrices[0].data == src);
        }
    }
}

static void projection_geometry(void) {
    const U widths[] = {256, 512, 2048, 4096, 8192};
    U p[PARAMS] = {2, ARENA-3*8192};
    Matrix m = {.kind=66, .depth=1, .rows=8192};
    for (U i=0; i<sizeof(widths)/sizeof(*widths); ++i) {
        m.width = widths[i];
        m.stride = packed_row_bytes(m.kind, m.width);
        U op = (m.width == 256 || m.width == 2048) ? TILE3 : DENSE3;
        assert(triple_projection(TRIPLE_BASE, m, p) == DENSE3);
        assert(triple_projection(TRIPLE_DOWN2, m, p) == op);
        assert(triple_projection(TRIPLE_SIGNED, m, p) == (op == TILE3 ? TILE3_PLANES : DENSE3_SIGNED));
        assert(triple_projection(TRIPLE_BOTH, m, p) == op);
        for (U rows=2047; rows<=2049; ++rows) {
            m.rows = rows;
            assert(triple_projection(TRIPLE_BASE, m, p) == DENSE3);
            assert(triple_projection(TRIPLE_DOWN2, m, p) == DENSE3);
            assert(triple_projection(TRIPLE_BOTH, m, p) == DENSE3);
            assert(triple_projection(TRIPLE_SIGNED, m, p) == DENSE3_SIGNED);
        }
        m.rows = 8191;
        assert(triple_projection(TRIPLE_BOTH, m, p) == DENSE3);
        assert(triple_projection(TRIPLE_SIGNED, m, p) == DENSE3_SIGNED);
        m.rows = 8192;
    }
    MUST_FAIL(m.stride--; triple_projection(TRIPLE_DOWN2, m, p));
    MUST_FAIL(p[1]++; triple_projection(TRIPLE_DOWN2, m, p));
    MUST_FAIL(p[0] = p[1]-1; triple_projection(TRIPLE_DOWN2, m, p));
    MUST_FAIL(m.width = 1024; m.stride = packed_row_bytes(66, 1024);
              triple_projection(TRIPLE_BOTH, m, p));
    m.width = 2048;
    for (m.kind=0; m.kind<=1; ++m.kind) {
        m.stride = packed_row_bytes(m.kind, m.width);
        m.rows = m.kind ? 256 : 1;
        assert(triple_projection(TRIPLE_BASE, m, p) == ROUTER3);
        assert(triple_projection(TRIPLE_DOWN2, m, p) == ROUTER3);
        assert(triple_projection(TRIPLE_SIGNED, m, p) == ROUTER3);
        assert(triple_projection(TRIPLE_BOTH, m, p) == ROUTER3);
        MUST_FAIL(p[10] = 1; triple_projection(TRIPLE_SIGNED, m, p));
        MUST_FAIL(m.rows++; triple_projection(TRIPLE_SIGNED, m, p));
        MUST_FAIL(m.width--; triple_projection(TRIPLE_SIGNED, m, p));
        MUST_FAIL(p[0] = ARENA-1; triple_projection(TRIPLE_BOTH, m, p));
        MUST_FAIL(p[1] = 1; triple_projection(TRIPLE_BOTH, m, p));
    }
    m.kind = 68;
    m.stride = packed_row_bytes(m.kind, m.width);
    m.rows = 40960;
    assert(triple_projection(TRIPLE_BOTH, m, p) == TRIPLE_MAT);
    assert(triple_projection(TRIPLE_SIGNED, m, p) == TRIPLE_MAT);
}

// Check the actual entry point, group size and arena binding for each
// tested kernel. These calls require neither a module nor a GPU.
static U binding_op, binding_calls;
static const char *binding_name;

ze_result_t zeKernelCreate(ze_module_handle_t module, const ze_kernel_desc_t *desc,
                           ze_kernel_handle_t *handle) {
    assert(!module && !strcmp(desc->pKernelName, binding_name));
    *handle = (ze_kernel_handle_t)(uintptr_t)binding_op;
    ++binding_calls;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t handle, U x, U y, U z) {
    U size = binding_op == GROUP_DOWN2 || binding_op == GROUP_DOWN4 ? 16 : 32;
    assert((uintptr_t)handle == binding_op && x == size && y == 1 && z == 1);
    ++binding_calls;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t handle, U index, size_t size,
                                     const void *value) {
    assert((uintptr_t)handle == binding_op && !index && size == sizeof(engine.arena));
    assert(!memcmp(value, &engine.arena, size));
    ++binding_calls;
    return ZE_RESULT_SUCCESS;
}

static void fixed_geometry(void) {
    const struct { U width, rows, op; const char *name; } tiles[] = {
        {2048, 12288, TILE3_QKV, "tile3_qkv"},
        {256, 8192, TILE3_MIXER, "tile3_mixer"},
        {2048, 8192, TILE3_PLANES, "tile3_planes"},
    };
    U p[PARAMS] = {2, 8192};
    for (U i=0; i<sizeof(tiles)/sizeof(*tiles); ++i) {
        Matrix m = {.kind=66, .depth=1, .width=tiles[i].width, .rows=tiles[i].rows};
        m.stride = packed_row_bytes(m.kind, m.width);
        binding_op = tiles[i].op;
        binding_name = tiles[i].name;
        binding_calls = 0;
        assert(planar_tile3(binding_op) && tiled_triple(binding_op));
        ze_kernel_handle_t k = get_kernel(&engine, binding_op);
        assert((uintptr_t)k == binding_op && get_kernel(&engine, binding_op) == k);
        assert(binding_calls == 3);
        ze_group_count_t grid = tile_grid(m.rows);
        assert(grid.groupCountX == m.rows/4 && grid.groupCountY == 1 && grid.groupCountZ == 1);
        for (U v=TRIPLE_SIGNED; v<LISTS; ++v) {
            if (triple_mode(v) != TRIPLE_SIGNED) continue;
            U expected = (v == TRIPLE_FIXED || v == TRACE_FIXED ||
                          v == TRIPLE_DOWN4 || v == TRACE_DOWN4) ? tiles[i].op : TILE3_PLANES;
            assert(triple_projection(v, m, p) == expected);
        }
        MUST_FAIL(m.stride--; triple_projection(TRIPLE_FIXED, m, p));
        MUST_FAIL(p[1] = p[0]+3*m.width-1; triple_projection(TRACE_FIXED, m, p));
        m.rows++;
        assert(triple_projection(TRIPLE_FIXED, m, p) == TILE3_PLANES);
        m.rows -= 2;
        assert(triple_projection(TRACE_FIXED, m, p) ==
               (m.rows < 8192 ? DENSE3_SIGNED : TILE3_PLANES));
        m.rows++;
        m.kind = 68;
        assert(triple_projection(TRIPLE_FIXED, m, p) == TRIPLE_MAT);
        m.kind = 66;
        m.width = 512;
        m.stride = packed_row_bytes(m.kind, m.width);
        assert(triple_projection(TRACE_FIXED, m, p) == DENSE3_SIGNED);
    }
}

static void selective_geometry(void) {
    const struct { U kind, width, rows, op; } shapes[] = {
        {66, 256, 8191, DENSE3}, {66, 256, 8192, TILE3_PLANES},
        {66, 256, 8193, TILE3_BLOCK}, {66, 512, 8192, DENSE3},
        {66, 2048, 8192, TILE3_BLOCK}, {66, 2048, 12287, TILE3_BLOCK},
        {66, 2048, 12288, TILE3_BLOCK}, {66, 2048, 12289, TILE3_BLOCK},
        {66, 256, 12288, TILE3_BLOCK},
        {66, 2048, 207360, TILE3_BLOCK}, {66, 8192, 2048, DENSE3},
        {68, 2048, 40960, TRIPLE_MAT}, {0, 2048, 1, ROUTER3}, {1, 2048, 256, ROUTER3},
    };
    binding_op = TILE3_BLOCK;
    binding_name = "tile3_block";
    binding_calls = 0;
    assert((uintptr_t)get_kernel(&engine, binding_op) == binding_op && binding_calls == 3);
    binding_op = TILE3;
    binding_name = "tile3";
    binding_calls = 0;
    assert((uintptr_t)get_kernel(&engine, binding_op) == binding_op && binding_calls == 3);
    for (U i=0; i<sizeof(shapes)/sizeof(*shapes); ++i) {
        Matrix m = {.kind=shapes[i].kind, .width=shapes[i].width, .rows=shapes[i].rows, .depth=1};
        m.stride = packed_row_bytes(m.kind, m.width);
        U p[PARAMS] = {2, ARENA-3*m.rows, m.width, m.rows, 3, m.kind};
        U op = shapes[i].op;
        assert(triple_projection(TRIPLE_FUSED3, m, p) == (op == TILE3_PLANES ? TILE3_BLOCK : op));
        for (U v=TRIPLE_SELECTIVE; v<= TRIPLE_ATTENTION; ++v) {
            U expected = op;
            const int mixer = v == TRIPLE_MIXER_READS || v == TRACE_MIXER_READS ||
                              v == TRIPLE_DELTA_MIXER || v == TRACE_DELTA_MIXER || v == TRIPLE_GU_WG32 || (v >= TRIPLE_DM_QKV_FIXED && v <= TRIPLE_ATTENTION);
            if (mixer && op == TILE3_PLANES) expected = TILE3_PLANES_BLOCK;
            if (m.width == 256 && m.rows == 8192) {
                if (v == TRIPLE_MIX_S2048) expected = MIX_S2048;
                if (v == TRIPLE_MIX_S4096) expected = MIX_S4096;
            }
            if (m.width == 2048 && m.rows == 12288) {
                if (v == TRIPLE_QKV_PLANES || v == TRACE_QKV_PLANES ||
                    v == TRIPLE_QKV_DELTA || v == TRACE_QKV_DELTA ||
                    v == TRIPLE_GU2_BLOCK || v == TRACE_GU2_BLOCK) expected = TILE3_PLANES;
                if (mixer) expected = TILE3_PLANES;
                if (v == TRIPLE_QKV2_S3072 || v == TRIPLE_MIX_S2048 || v == TRIPLE_MIX_S4096 ||
                    v == TRIPLE_QGU_BLOCK || v == TRIPLE_QGU_S256 || (v >= TRIPLE_JOIN_SHARED && v <= TRIPLE_ATTENTION)) expected = QKV2_S3072;
                if (v == TRIPLE_QKV2_S6144) expected = QKV2_S6144;
                if (v == TRIPLE_QKV4_ADJACENT) expected = QKV4_ADJACENT;
                if (v == TRIPLE_QKV4_STRIPED) expected = QKV4_STRIPED;
                if (v == TRIPLE_DM_QKV_FIXED) expected = TILE3_QKV;
                if (v == TRIPLE_DM_QKV_BLOCK) expected = TILE3_PLANES_BLOCK;
                if (v == TRIPLE_QKV_READS || v == TRACE_QKV_READS) expected = TILE3_PLANES_BLOCK;
                if (v == TRIPLE_QKV_TILE || v == TRACE_QKV_TILE) expected = TILE3;
            }
            assert(triple_projection(v, m, p) == expected);
            if (expected == MIX_S2048 || expected == MIX_S4096 || expected == QKV2_S3072 || expected == QKV2_S6144 || expected == QKV4_ADJACENT || expected == QKV4_STRIPED || expected == TILE3_QKV || expected == TILE3_PLANES_BLOCK || expected == TILE3_PLANES || expected == TILE3) {
                MUST_FAIL(m.stride--; triple_projection(v, m, p));
                MUST_FAIL(p[1]++; triple_projection(v, m, p));
                MUST_FAIL(p[10] = 1; triple_projection(v, m, p));
            }
        }
    }
}

static void tile4_geometry(void) {
    const U widths[] = {256, 2048};
    const U rows[] = {8192, 8193, 8194, 8195, 131071, 131072, 131073, 207360, VOCAB};
    for (U i=0; i<sizeof(widths)/sizeof(*widths); ++i) {
        for (U j=0; j<sizeof(rows)/sizeof(*rows); ++j) {
            Matrix m = {.kind=66, .depth=1, .width=widths[i], .rows=rows[j]};
            m.stride = packed_row_bytes(m.kind, m.width);
            U p[PARAMS] = {2, ARENA-4*m.rows, m.width, m.rows, 4, 66};
            assert(tile4_projection(m, p));
            p[1] = p[0]+4*m.width;
            assert(tile4_projection(m, p));
            MUST_FAIL(p[1]--; tile4_projection(m, p));
            p[1] = ARENA-4*m.rows;
            MUST_FAIL(p[1]++; tile4_projection(m, p));
            MUST_FAIL(p[0] = 1; tile4_projection(m, p));
            MUST_FAIL(p[0] = UINT32_MAX; tile4_projection(m, p));
            MUST_FAIL(p[2]++; tile4_projection(m, p));
            MUST_FAIL(p[3]++; tile4_projection(m, p));
            MUST_FAIL(p[4] = 3; tile4_projection(m, p));
            MUST_FAIL(p[5] = 68; tile4_projection(m, p));
            MUST_FAIL(p[7] = 8; tile4_projection(m, p));
            MUST_FAIL(p[10] = 1; tile4_projection(m, p));
            MUST_FAIL(p[13] = 1; tile4_projection(m, p));
            MUST_FAIL(m.stride--; tile4_projection(m, p));
            MUST_FAIL(m.depth++; tile4_projection(m, p));
            MUST_FAIL(m.rows = VOCAB+1; p[3] = m.rows; tile4_projection(m, p));
            m.rows = 8191;
            assert(!tile4_projection(m, NULL));
            m.rows = VOCAB;
            m.kind = 68;
            assert(!tile4_projection(m, NULL));
            m.kind = 66;
            m.width = 512;
            assert(!tile4_projection(m, NULL));
        }
    }
}

static void grid_geometry(void) {
    const U rows[] = {8192, 8193, 12288, 131072, 131073, 207360, VOCAB};
    for (U i = 0; i < sizeof(rows)/sizeof(*rows); ++i) {
        ze_group_count_t grid = tile_grid(rows[i]);
        U covered = 4*grid.groupCountX*grid.groupCountY;
        assert(grid.groupCountX <= 32768 && grid.groupCountY <= 2 && grid.groupCountZ == 1);
        assert(covered >= rows[i] && covered < rows[i]+8);
        if (rows[i] == 207360) assert(covered == rows[i]);
    }
    MUST_FAIL(tile_grid(2048));
    MUST_FAIL(tile_grid(8191));
    MUST_FAIL(tile_grid(VOCAB+1));
    Matrix m = {NULL, 64, 512, 2048, 256, 200};
    const U ops[] = {GROUP_DOWN2, GROUP_DOWN4};
    for (U i=0; i<sizeof(ops)/sizeof(*ops); ++i) {
        U op = ops[i];
        binding_op = op;
        binding_name = i ? "reuse_down4" : "reuse_down2";
        binding_calls = 0;
        ze_kernel_handle_t k = get_kernel(&engine, op);
        assert((uintptr_t)k == op && get_kernel(&engine, op) == k && binding_calls == 3);
        ze_group_count_t grid = {2048, 1, 12};
        MUST_FAIL(multirow_down_grid(&grid, 3, m, GROUP_DOWN));
        MUST_FAIL(multirow_down_grid(&grid, 2, m, op));
        MUST_FAIL(multirow_down_grid(&grid, 4, m, op));
        MUST_FAIL(m.kind++; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(m.width++; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(m.rows--; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(m.depth--; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(m.stride++; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(grid.groupCountX--; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(grid.groupCountY++; multirow_down_grid(&grid, 3, m, op));
        MUST_FAIL(grid.groupCountZ++; multirow_down_grid(&grid, 3, m, op));
        multirow_down_grid(&grid, 3, m, op);
        assert(grid.groupCountX == (i ? 512u : 1024u) && grid.groupCountY == 1 && grid.groupCountZ == 12);
        MUST_FAIL(multirow_down_grid(&grid, 3, m, op));
    }
    for (U batch = 3; batch <= 4; ++batch) {
        for (U rows = 512; rows <= 2048; rows *= 4) {
            ze_group_count_t grid = {rows, 1, 8*batch};
            MUST_FAIL(grid.groupCountX++; fold_experts(&grid, rows, batch));
            MUST_FAIL(grid.groupCountY++; fold_experts(&grid, rows, batch));
            MUST_FAIL(grid.groupCountZ--; fold_experts(&grid, rows, batch));
            MUST_FAIL(grid.groupCountX = 1024; fold_experts(&grid, 1024, batch));
            MUST_FAIL(fold_experts(&grid, rows, 2));
            MUST_FAIL(fold_experts(&grid, rows, 5));
            fold_experts(&grid, rows, batch);
            assert(grid.groupCountX == rows && grid.groupCountY == 1 && grid.groupCountZ == 4*batch);
            MUST_FAIL(fold_experts(&grid, rows, batch));
        }
    }
}

static void invalid_frames(void) {
    MUST_FAIL(bs_frames(NULL, 3*FRAME));
    MUST_FAIL(bs_frames(&engine, 3*FRAME));
    seed(TRIPLE_BASE);
    MUST_FAIL(bs_frames(&engine, 3*FRAME-1));
    MUST_FAIL(bs_frames(&engine, 3*FRAME+1));
    MUST_FAIL(bs_frames(&engine, MTP_ROW));
    MUST_FAIL(engine.frames = NULL; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.lists[KV16] = NULL; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.lists[TRIPLE_BASE] = NULL; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.chosen = REUSE_TRIPLE; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.chosen = REUSE_PAIR; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.chosen = TRACE_REUSE; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.chosen = QUAD_DELTA; bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.chosen = QUAD_BOTH; bs_frames(&engine, 3*FRAME));
    unsigned char *stale = bs_frames(&engine, 3*FRAME);
    bs_reset(&engine, NULL, 0, KV16);
    MUST_FAIL(bs_frames(&engine, 3*FRAME));
    MUST_FAIL(bs_step(&engine, 1, UINT32_MAX, stale, ids, hidden));
    seed(QUAD_BOTH);
    assert(bs_frames(&engine, 4*FRAME) == frames);
    MUST_FAIL(bs_frames(&engine, 0));
    MUST_FAIL(bs_frames(&engine, 3*FRAME));
    MUST_FAIL(bs_frames(&engine, 4*FRAME-1));
    MUST_FAIL(bs_frames(&engine, 4*FRAME+1));
    MUST_FAIL(engine.frames = NULL; bs_frames(&engine, 4*FRAME));
    MUST_FAIL(engine.lists[KV16] = NULL; bs_frames(&engine, 4*FRAME));
    MUST_FAIL(engine.lists[QUAD_BOTH] = NULL; bs_frames(&engine, 4*FRAME));
    MUST_FAIL(engine.chosen = QUAD_DELTA; bs_frames(&engine, 4*FRAME));
    MUST_FAIL(engine.chosen = REUSE_BOTH; bs_frames(&engine, 4*FRAME));
    MUST_FAIL(engine.chosen = TRIPLE_BOTH; bs_frames(&engine, 4*FRAME));
    stale = bs_frames(&engine, 4*FRAME);
    bs_reset(&engine, NULL, 0, KV16);
    MUST_FAIL(bs_step(&engine, 1, UINT32_MAX, stale, ids, hidden));
}

static void trace_reads(void) {
    uint64_t ticks[] = {11, 22, 33}, out[3];
    engine.timestamps = ticks;
    U routes[ROUTE_WORDS], records[ROUTE_WORDS];
    engine.routes = routes;
    for (U i=0; i<ROUTE_WORDS; ++i) routes[i] = i;
    const U traces[] = {TRACE_BASE3, TRACE_DOWN2, TRACE_SIGNED, TRACE_TRIPLE_BOTH,
                        TRACE_QUAD_BOTH, TRACE_QUAD_DELTA, TRACE_GU2, TRACE_BLOCK,
                        TRACE_EXPERTS2, TRACE_FUSED3, TRACE_SIBLINGS, TRACE_FIXED, TRACE_DOWN4,
                        TRACE_SELECTIVE, TRACE_SELECTIVE4, TRACE_QKV_PLANES, TRACE_QKV_TILE,
                        TRACE_GU2_BLOCK, TRACE_QKV_DELTA, TRACE_QKV_READS, TRACE_MIXER_READS, TRACE_DELTA_MIXER};
    for (U i=0; i<sizeof(traces)/sizeof(*traces); ++i) {
        U v = traces[i];
        U width = (v == TRACE_QUAD_BOTH || v == TRACE_QUAD_DELTA) ? 4 : 3;
        engine.dispatches[v] = 2;
        seed(v);
        assert(bs_frames(&engine, width*FRAME) == frames);
        MUST_FAIL(bs_frames(&engine, (7-width)*FRAME));
        MUST_FAIL(engine.lists[v] = NULL; bs_frames(&engine, width*FRAME));
        MUST_FAIL(bs_step(&engine, 4, UINT32_MAX, raw, ids, hidden));
        MUST_FAIL(bs_timestamps(&engine, out, 3));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
        verify(width, 1);
        memset(records, 0xff, sizeof(records));
        bs_routes(&engine, records, ROUTE_WORDS);
        assert(!memcmp(records, routes, sizeof(routes)));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS-1));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS+1));
        MUST_FAIL(bs_routes(&engine, NULL, ROUTE_WORDS));
        bs_timestamps(&engine, out, 3);
        assert(!memcmp(ticks, out, sizeof(ticks)));
        MUST_FAIL(bs_timestamps(&engine, out, 2));
        verify(1, 1);
        MUST_FAIL(bs_timestamps(&engine, out, 3));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
        verify(width, width);
        bs_timestamps(&engine, out, 3);
        bs_routes(&engine, records, ROUTE_WORDS);
        bs_reset(&engine, NULL, 0, v);
        MUST_FAIL(bs_timestamps(&engine, out, 3));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
    }
    const U timed[] = {TRIPLE_BASE, TRIPLE_SIGNED, TRIPLE_SIBLINGS, TRIPLE_FIXED, TRIPLE_DOWN4,
                       TRIPLE_SELECTIVE, TRIPLE_SELECTIVE4, TRIPLE_QKV_PLANES, TRIPLE_QKV_TILE,
                       TRIPLE_GU2_BLOCK, TRIPLE_QKV_DELTA, TRIPLE_QKV_READS, TRIPLE_MIXER_READS, TRIPLE_DELTA_MIXER};
    for (U i=0; i<sizeof(timed)/sizeof(*timed); ++i) {
        seed(timed[i]);
        verify(3, 3);
        MUST_FAIL(bs_timestamps(&engine, out, 1));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
    }
    for (U v=QUAD_DELTA; v<=QUAD_BOTH; ++v) {
        seed(v);
        verify(4, 4);
        MUST_FAIL(bs_timestamps(&engine, out, 1));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
    }
    seed(TRACE_REUSE);
    MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
    prepare(TRACE_REUSE, 4, 4);
    bs_step(&engine, 4, UINT32_MAX, raw, ids, hidden);
    check(1);
    bs_routes(&engine, records, ROUTE_WORDS);
    assert(!memcmp(records, routes, sizeof(routes)));
    engine.routes = NULL;
    engine.timestamps = NULL;
}

static void invalid_calls(void) {
    seed(ORACLE4);
    prepare(ORACLE4, 4, 1);
    U drafts[] = {10, 11, 12};
    #define VERIFY bs_verify4(&engine, 4, drafts, raw, ids, NULL, &accepted)
    MUST_FAIL(engine.cursor = 0; VERIFY);
    MUST_FAIL(engine.chosen = KV16; VERIFY);
    MUST_FAIL(engine.chosen = TRACE_ORACLE4; VERIFY);
    MUST_FAIL(engine.chosen = TRACE_REUSE; VERIFY);
    MUST_FAIL(bs_verify4(&engine, 2, drafts, raw, ids, NULL, &accepted));
    MUST_FAIL(bs_verify4(&engine, 1, drafts, raw, ids, NULL, &accepted));
    MUST_FAIL(bs_verify4(&engine, 4, NULL, raw, ids, NULL, &accepted));
    MUST_FAIL(bs_verify4(&engine, 4, drafts, NULL, ids, NULL, &accepted));
    MUST_FAIL(bs_verify4(&engine, 4, drafts, raw, NULL, NULL, &accepted));
    MUST_FAIL(bs_verify4(&engine, 4, drafts, raw, ids, NULL, NULL));
    MUST_FAIL(drafts[2] = VOCAB; VERIFY);
    MUST_FAIL(fault = BAD_SCORE; VERIFY);
    MUST_FAIL(fault = BAD_TOKEN; VERIFY);
    MUST_FAIL(fault = BAD_HIDDEN; VERIFY);
    MUST_FAIL(bs_step(&engine, 1, UINT32_MAX, raw, ids, hidden));
    MUST_FAIL(bs_step(&engine, 4, 0, raw, ids, hidden));
    VERIFY;
    MUST_FAIL(bs_state(&engine, 2, 1));
    MUST_FAIL(bs_step(&engine, 4, UINT32_MAX, raw, ids, NULL));
    MUST_FAIL(engine.cursor = 62; VERIFY);
    #undef VERIFY
}

// Enter the final pair with rejected B3 rows still in scratch. The list
// changes for one submission only. The direct upload retains B3 capacity.
static void verify_final_pair(U variant, U committed) {
    seed(variant);
    while (position < 61) verify(3, 3);
    if (committed == 2) verify(3, 1);
    verify(3, 63-position);
    assert(position == 63 && engine.verifying && engine.last_target == variant);
    prepare(REUSE_PAIR, 2, committed);
    U draft = committed == 2 ? 700+position : VOCAB-1;
    #define PAIR_CALL bs_verify4(&engine, 2, &draft, raw, ids, hidden, &accepted)
    if (committed == 1) {
        MUST_FAIL(engine.cursor--; PAIR_CALL);
        MUST_FAIL(engine.cursor++; PAIR_CALL);
        MUST_FAIL(engine.verifying = 0; PAIR_CALL);
        MUST_FAIL(engine.lists[REUSE_PAIR] = NULL; PAIR_CALL);
        MUST_FAIL(draft = VOCAB; PAIR_CALL);
        MUST_FAIL(fault = BAD_SCORE; PAIR_CALL);
        MUST_FAIL(fault = BAD_TOKEN; PAIR_CALL);
        MUST_FAIL(fault = BAD_HIDDEN; PAIR_CALL);
        MUST_FAIL(bs_verify4(&engine, 2, NULL, raw, ids, hidden, &accepted));
        MUST_FAIL(bs_verify4(&engine, 2, &draft, raw, ids, hidden, NULL));
        MUST_FAIL(bs_step(&engine, 2, draft, raw, ids, hidden));
        MUST_FAIL(bs_frames(&engine, 2*FRAME));
        for (U v=0; v<LISTS; ++v) {
            if (v == TRIPLE_BOTH || v == TRIPLE_SIBLINGS || v == TRIPLE_FIXED ||
                v == TRIPLE_DOWN4 || v == REUSE_PAIR) continue;
            MUST_FAIL(engine.chosen = v; PAIR_CALL);
        }
    }
    if (committed == 1) PAIR_CALL;
    else bs_verify4(&engine, 2, &draft, upload(), ids, hidden, &accepted);
    assert(engine.chosen == variant && engine.last_target == REUSE_PAIR);
    assert(engine.verifying && accepted == committed);
    check(1);
    MUST_FAIL(PAIR_CALL);
    #undef PAIR_CALL
    if (committed == 1) {
        MUST_FAIL(bs_state(&engine, 2, 1));
        verify(1, 1);
        assert(engine.last_target == KV16 && engine.chosen == variant);
    }
    assert(position == 65 && bs_state(&engine, 2, 1) == arena+2);
}

static void mixed_rejections(U variant, U width) {
    seed(variant);
    U drafts[] = {10, 11, 12};
    prepare(variant, width, 1);
    MUST_FAIL(engine.lists[KV16] = NULL; bs_reset(&engine, NULL, 0, variant));
    for (U wrong=0; wrong<=5; ++wrong) {
        if (wrong == 1 || wrong == width) continue;
        MUST_FAIL(bs_verify4(&engine, wrong, drafts, raw, ids, NULL, &accepted));
    }
    MUST_FAIL(drafts[width-2] = VOCAB;
              bs_verify4(&engine, width, drafts, raw, ids, NULL, &accepted));
    MUST_FAIL(engine.cursor = 66-width; engine.verifying = 1;
              bs_verify4(&engine, width, drafts, raw, ids, NULL, &accepted));
    if (width < 4) {
        MUST_FAIL(bs_step(&engine, 1, UINT32_MAX, raw, ids, hidden));
        MUST_FAIL(bs_step(&engine, 2, 0, raw, ids, hidden));
        MUST_FAIL(bs_step(&engine, width, UINT32_MAX, raw, ids, hidden));
        MUST_FAIL(bs_step(&engine, 4, UINT32_MAX, raw, ids, hidden));
    }

    // Cycle through every acceptance length, then reject at the last
    // legal window and finish with single-position KV16 submissions.
    for (U n=1; position < 65-width; n=n%width+1) {
        U left = 65-width-position;
        verify(width, n < left ? n : left);
    }
    verify(width, 1);
    while (position < 65) verify(1, 1);
    assert(bs_state(&engine, 2, ARENA-2) == arena+2);
    assert(bs_state(&engine, ARENA-1, 1) == arena+ARENA-1);
}

// Each pair shares no written span unless one field is changed on purpose.
static void overlap_rules(void) {
    const U v = TRIPLE_OVERLAP;
    Command c[3] = {
        {.op=16, .p={1000, 20000, 2048, 256, 3, 1}},
        {.op=16, .p={1000, 30000, 2048, 512, 3, 66, [29]=1}},
        {.op=16, .p={1000, 40000, 2048, 512, 3, 66, [31]=1}},
    };
    U first = 0;
    assert(!join_level(v, c, 0, &first) && !first);
    assert(join_level(v, c, 1, &first) && join_level(v, c, 2, &first) && !first);
    // Other lists ignore the hint and keep their barriers.
    assert(!join_level(TRIPLE_POOL_SHARED, c, 1, &first) && first == 1);
    first = 0;
    Command x[2] = {c[0], c[1]};
    x[1].p[1] = 20000+3*256-1; // Write after write.
    MUST_FAIL(join_level(v, x, 1, &first));
    x[1].p[1] = 20000+3*256;   // Adjacent spans do not overlap.
    assert(join_level(v, x, 1, &first));
    x[1].p[0] = 20000-6143;    // Read after write.
    MUST_FAIL(join_level(v, x, 1, &first));
    x[1] = c[1];
    x[1].p[1] = 1000;          // Write after read.
    MUST_FAIL(join_level(v, x, 1, &first));
    x[1] = c[1];
    x[1].p[7] = 8;             // Routed experts need their own barrier.
    MUST_FAIL(join_level(v, x, 1, &first));
    x[1] = (Command){.op=9, .p={[29]=1}};
    MUST_FAIL(join_level(v, x, 1, &first));
    // A dependency on an earlier command of the level is also rejected.
    Command far[3] = {c[0], c[1], c[2]};
    far[2].p[0] = 20000;
    assert(join_level(v, far, 1, &first));
    MUST_FAIL(join_level(v, far, 2, &first));
    // Grouping writes the routing table that gate/up reads.
    Command route[2] = {{.op=GROUP, .p={500, 3, 24}},
                        {.op=ROUTE_GU, .p={1000, 50000, 2048, 512, 3, 67, 0, 8, 500, 600, 0, 182, 256,
                                           900, 0, 74, 70000, [29]=1}}};
    MUST_FAIL(join_level(v, route, 1, &first));
    Access a;
    assert(command_access(&route[1], &a) && a.writes[1].start == 70000 && a.writes[1].length == 24*512);
}

static void prefill(U width) {
    prepare(width == 1 ? KV16 : engine.chosen, width, width);
    bs_prefill(&engine, width, upload(), ids, hidden);
    check(1);
}

// The hidden states and the cursor advance as in a full window. The mock
// leaves invalid winners, so reading one would exit.
static void headless_prefill(void) {
    const U twin = engine.chosen == TRIPLE_ATTENTION ? HEADLESS_ATTENTION : HEADLESS;
    prepare(twin, 3, 3);
    bs_prefill(&engine, 3, upload(), NULL, hidden);
    assert(launches == 1 && engine.cursor == position+3 && engine.verifying);
    assert(engine.last_target == twin);
    for (U i=0; i<3; ++i) assert(ids[i] == UINT32_MAX);
    for (U i=0; i<=4*HIDDEN; ++i)
        assert(hidden[i] == (i<3*HIDDEN ? (float)(position*HIDDEN+i) : -1.f));
    position += 3;
}

static void headless_windows(void) {
    engine.context = 131;
    seed(TRIPLE_OVERLAP);
    MUST_FAIL(headless_prefill()); // Not recorded.
    engine.lists[HEADLESS] = (ze_command_list_handle_t)(uintptr_t)(HEADLESS+1);
    engine.headless_base = TRIPLE_OVERLAP;
    MUST_FAIL(engine.headless_base = TRIPLE_NARROW_BLOCK; headless_prefill());
    MUST_FAIL(engine.chosen = TRIPLE_NARROW_BLOCK; headless_prefill());
    MUST_FAIL(engine.cursor = 0; bs_prefill(&engine, 3, raw, NULL, hidden));
    MUST_FAIL(bs_prefill(&engine, 1, raw, NULL, hidden));
    MUST_FAIL(bs_prefill(&engine, 2, raw, NULL, hidden));
    MUST_FAIL(bs_prefill(&engine, 3, NULL, NULL, hidden));
    MUST_FAIL(fault = BAD_HIDDEN; headless_prefill());
    MUST_FAIL(bs_reset(&engine, NULL, 0, HEADLESS));
    U drafts[] = {1, 2};
    MUST_FAIL(bs_verify4(&engine, 3, drafts, raw, NULL, hidden, &accepted));
    headless_prefill();
    headless_prefill();
    prefill(3);
    headless_prefill();
    prefill(1);
    verify(3, 2);
    while (position <= 131-3) headless_prefill();
    MUST_FAIL(headless_prefill());
    // The attention list runs its own twin and never the other one.
    seed(TRIPLE_ATTENTION);
    MUST_FAIL(headless_prefill());
    engine.lists[HEADLESS_ATTENTION] = (ze_command_list_handle_t)(uintptr_t)(HEADLESS_ATTENTION+1);
    MUST_FAIL(bs_reset(&engine, NULL, 0, HEADLESS_ATTENTION));
    headless_prefill();
    prefill(3);
    headless_prefill();
    engine.lists[HEADLESS] = NULL;
    headless_prefill();
    seed(TRIPLE_OVERLAP);
    MUST_FAIL(headless_prefill());
    engine.lists[HEADLESS_ATTENTION] = NULL;
    engine.context = 0;
}

// A 131-slot context. Prompt windows commit whole, verification continues
// to the last slot, and every 65-slot guard moves with the capacity.
static void long_context(void) {
    Engine fresh = {.arena = arena};
    MUST_FAIL(bs_context(NULL, 131, 0));
    MUST_FAIL(bs_context(&fresh, SLOTS-1, 0));
    MUST_FAIL(bs_context(&fresh, MAX_CONTEXT+1, 0));
    MUST_FAIL(bs_context(&fresh, 131, 131*ROW_FLOATS+GROUP_EXTRA+1));
    MUST_FAIL(bs_context(&engine, 131, 0)); // Lists are already recorded.
    assert(context_rows(&fresh) == SLOTS);
    bs_context(&fresh, 131, 0);
    assert(context_rows(&fresh) == 131 && arena_floats(&fresh) == ARENA);
    MUST_FAIL(bs_context(&fresh, 131, 0));
    // Extra position rows replace the arena once, before any recording.
    Engine wide = {.arena = arena, .props.maxMemAllocSize = sizeof(float)*((size_t)ARENA+7)};
    MUST_FAIL(wide.props.maxMemAllocSize--; bs_context(&wide, 131, 7));
    bs_context(&wide, 131, 7);
    assert(freed == arena && wide.arena == &grown && arena_floats(&wide) == (size_t)ARENA+7);

    // K/V spans follow the capacity and may use the extra floats.
    for (U compact=0; compact<2; ++compact) {
        const U tg64 = 33280u >> compact, span = (131u*512u) >> compact;
        Command rotate = {.op=11, .x=18, .y=3, .z=1,
                          .p={[6]=ARENA-2*tg64, [7]=ARENA-tg64, [8]=256, 16, 2, [14]=compact}};
        Command attend = {.op=12, .x=16, .y=3, .z=1,
                          .p={[2]=ARENA-2*tg64, [3]=ARENA-tg64, [5]=256, 16, 2, [8]=compact}};
        fresh.context = fresh.extra = 0;
        check_kv(&fresh, &rotate, 3, compact);
        check_kv(&fresh, &attend, 3, compact);
        MUST_FAIL(check_kv(&fresh, &rotate, 1, compact));
        MUST_FAIL(check_kv(&fresh, &rotate, 3, !compact));
        MUST_FAIL(rotate.p[6]++; rotate.p[7]++; check_kv(&fresh, &rotate, 3, compact));
        MUST_FAIL(fresh.context = 131; check_kv(&fresh, &rotate, 3, compact));
        MUST_FAIL(fresh.context = 131; check_kv(&fresh, &attend, 3, compact));
        fresh.context = 131;
        fresh.extra = 2*span;
        rotate.p[6] = attend.p[2] = ARENA;
        rotate.p[7] = attend.p[3] = ARENA+span;
        check_kv(&fresh, &rotate, 3, compact);
        check_kv(&fresh, &attend, 3, compact);
        MUST_FAIL(fresh.extra--; check_kv(&fresh, &rotate, 3, compact));
        MUST_FAIL(fresh.extra--; check_kv(&fresh, &attend, 3, compact));
        MUST_FAIL(rotate.p[7] = ARENA+tg64; check_kv(&fresh, &rotate, 3, compact));
        MUST_FAIL(fresh.context = 0; check_kv(&fresh, &attend, 3, compact));
    }

    engine.context = 131;
    bs_reset(&engine, NULL, 0, TRIPLE_DELTA_MIXER);
    MUST_FAIL(bs_prefill(&engine, 1, raw, ids, hidden)); // Not seeded.
    seed(TRIPLE_DELTA_MIXER);
    MUST_FAIL(bs_prefill(NULL, 3, raw, ids, hidden));
    MUST_FAIL(bs_prefill(&engine, 2, raw, ids, hidden));
    MUST_FAIL(bs_prefill(&engine, 4, raw, ids, hidden));
    MUST_FAIL(bs_prefill(&engine, 3, NULL, ids, hidden));
    MUST_FAIL(bs_prefill(&engine, 3, raw, NULL, hidden));
    MUST_FAIL(engine.chosen = KV16; bs_prefill(&engine, 1, raw, ids, hidden));
    MUST_FAIL(engine.chosen = QUAD_BOTH; bs_prefill(&engine, 1, raw, ids, hidden));
    MUST_FAIL(engine.chosen = TRACE_DELTA_MIXER; bs_prefill(&engine, 3, raw, ids, hidden));
    MUST_FAIL(fault = BAD_HIDDEN; prefill(3));
    for (U i=0; i<20; ++i) prefill(3);
    prefill(1);
    assert(position == 62 && engine.verifying);
    prefill(3);
    // The next window ends past the 65 slots of TG64.
    MUST_FAIL(engine.context = 0; prefill(3));
    MUST_FAIL(engine.context = 0; verify(3, 1));
    prefill(3);
    while (position < 131-3) verify(3, 1+position%3);
    assert(position == 128);
    verify(3, 2);
    MUST_FAIL(verify(3, 1));
    MUST_FAIL(prefill(3));
    MUST_FAIL(bs_state(&engine, 2, 1));
    prefill(1);
    assert(position == 131 && bs_state(&engine, 2, 1) == arena+2);
    MUST_FAIL(prefill(1));
    MUST_FAIL(verify(1, 1));
    MUST_FAIL(engine.context = 0; bs_state(&engine, 2, 1));
    engine.context = 0;
}

static void router_pool_layout(void) {
    static Engine test;
    test.count = LAYERS + 1;
    test.props.maxMemAllocSize = sizeof(router_dst);
    Command commands[LAYERS+1] = {0};
    // Reverse the index order so the test also checks the binding map.
    for (U i=0; i<LAYERS; ++i) {
        memset(router_src[i], i+1, ROUTER_BYTES);
        test.matrices[i] = (Matrix){router_src[i], 1, 2048, 256, 1, 4096};
        commands[i] = (Command){.op=16, .weight=LAYERS-1-i};
    }
    test.matrices[LAYERS] = (Matrix){router_src[0], 0, 2048, 1, 1, 8192};
    commands[LAYERS] = (Command){.op=16, .weight=LAYERS};
    MUST_FAIL(prepare_router_pool(&test, LAYERS-1, commands));
    MUST_FAIL(commands[1].weight = commands[0].weight; prepare_router_pool(&test, LAYERS, commands));
    MUST_FAIL(commands[0].weight = test.count; prepare_router_pool(&test, LAYERS, commands));
    MUST_FAIL(test.matrices[0].depth++; prepare_router_pool(&test, LAYERS, commands));
    MUST_FAIL(test.matrices[0].stride--; prepare_router_pool(&test, LAYERS, commands));
    MUST_FAIL(test.props.maxMemAllocSize--; prepare_router_pool(&test, LAYERS, commands));
    prepare_router_pool(&test, LAYERS+1, commands);
    assert(test.router_pool == router_dst && !test.pooled[LAYERS]);
    for (U i=0; i<LAYERS; ++i) {
        assert(test.matrices[i].data == router_src[i]);
        assert(test.pooled[i] == router_dst + (LAYERS-1-i)*ROUTER_BYTES);
        assert(!memcmp(test.pooled[i], router_src[i], ROUTER_BYTES));
    }
    test.props.maxMemAllocSize = 0;
    prepare_router_pool(&test, LAYERS, commands);
    MUST_FAIL(test.pooled[0] = NULL; prepare_router_pool(&test, LAYERS, commands));
    MUST_FAIL(commands[0].weight = LAYERS-2; commands[1].weight = LAYERS-1;
              prepare_router_pool(&test, LAYERS, commands));
}

// The prefetch beside a mixer down names the mixer up that follows it,
// stays inside that matrix and uses parameter rows above the program.
static void prefetch_rules(void) {
    static Engine test;
    static U rows[ALL_LISTS*MAX_OP*PARAMS];
    static unsigned char up_data[8192*164];
    const U v = TRIPLE_PREFETCH;
    test.params = rows;
    test.count = 4;
    test.matrices[0] = (Matrix){up_data, 66, 8192, 260, 1, 5248};
    test.matrices[1] = (Matrix){up_data, 66, 256, 8192, 1, 164};
    test.matrices[2] = (Matrix){up_data, 66, 8192, 256, 1, 5248};
    test.matrices[3] = (Matrix){up_data, 1, 2048, 256, 1, 4096};
    test.pooled[1] = up_data;
    Command c[6] = {{.op=0}, {.op=16, .weight=0}, {.op=1}, {.op=4}, {.op=16, .weight=1}, {.op=2}};
    assert(prefetch_target(&test, v, 6, c, 1) == c+4);
    c[1].weight = 2; // The output head has 256 rows.
    assert(prefetch_target(&test, v, 6, c, 1) == c+4);
    assert(prefetch_target(&test, v, 5, c, 1) == c+4);
    // Only mixer down commands of the prefetch list get a target.
    for (U i=0; i<6; ++i) if (i != 1) assert(!prefetch_target(&test, v, 6, c, i));
    for (U other=0; other<LISTS; ++other)
        if (other != v) assert(!prefetch_target(&test, other, 6, c, 1));
    c[1].weight = 3;
    assert(!prefetch_target(&test, v, 6, c, 1));
    c[1].weight = 4;
    assert(!prefetch_target(&test, v, 6, c, 1));
    c[1].weight = 0;
    // Anything else between the two mixers is a schedule error.
    MUST_FAIL(prefetch_target(&test, v, 4, c, 1));
    MUST_FAIL(c[2].op = 4; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(c[3].op = 1; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(c[4].op = 9; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(c[4].weight = 0; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(c[4].weight = 3; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(c[4].weight = 4; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(test.pooled[1] = NULL; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(test.matrices[1].stride++; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(test.matrices[1].depth++; prefetch_target(&test, v, 6, c, 1));
    MUST_FAIL(test.matrices[1].kind = 68; prefetch_target(&test, v, 6, c, 1));

    // Line starts 0, 64, ... and one more load for the last byte.
    assert(prefetch_groups(1) == 1 && prefetch_groups(64) == 1 && prefetch_groups(64*126) == 1);
    assert(prefetch_groups(64*126+1) == 1 && prefetch_groups(64*127) == 1);
    assert(prefetch_groups(64*127+1) == 2 && prefetch_groups(sizeof(up_data)) == 165);
    assert(prefetch_groups(PREFETCH_BYTES) == PREFETCH_GROUPS+1);
    MUST_FAIL(prefetch_groups(0));
    MUST_FAIL(prefetch_groups((size_t)PREFETCH_BYTES+1));

    // 81 prefetches of a 1,535-command list take the top 81 rows.
    for (U index=0; index<2*LAYERS+1; ++index) {
        const U *q = prefetch_params(&test, v, 1535, index, c+4);
        assert(q == rows + (v*MAX_OP + MAX_OP-1-index)*PARAMS);
        assert(q[0] == sizeof(up_data) && q[1] == 165);
        for (U j=2; j<PARAMS; ++j) assert(!q[j]);
    }
    assert(prefetch_params(&test, v, MAX_OP-1, 0, c+4));
    MUST_FAIL(prefetch_params(&test, v, MAX_OP, 0, c+4));
    MUST_FAIL(prefetch_params(&test, v, MAX_OP-1, 1, c+4));
    MUST_FAIL(prefetch_params(&test, v, 2, MAX_OP, c+4));
    // A matrix too large for the sink is rejected, not truncated.
    MUST_FAIL(test.matrices[1].rows = PREFETCH_BYTES/164+1; prefetch_params(&test, v, 1535, 0, c+4));
    MUST_FAIL(test.matrices[1].rows = PREFETCH_BYTES/164; prefetch_params(&test, v, 1535, 0, c+4));
}

static void prime_layout(void) {
    Engine e = {.hidden=2, .winners=9000};
    Command c[MTP_PREFIX] = {0};
    c[8].p[0] = c[9].p[0] = c[10].p[0] = 10000;
    c[8].p[1] = c[11].p[0] = 13000;
    c[9].p[1] = c[11].p[1] = 22000;
    c[10].p[1] = c[11].p[2] = 23000;
    c[11].p[4] = 24000;
    c[11].p[5] = 25000;
    c[11].p[6] = 30000;
    c[11].p[7] = 30000 + SLOTS*512;
    assert(mtp_prime_layout(&e, c));
    c[9].p[0] = c[10].p[0] = c[8].p[0] = 13000;
    assert(!mtp_prime_layout(&e, c));
    c[9].p[0] = c[10].p[0] = c[8].p[0] = 10000;
    c[11].p[5] = c[11].p[6];
    assert(!mtp_prime_layout(&e, c));
    c[11].p[5] = 25000;
    c[11].p[14] = 1;
    assert(!mtp_prime_layout(&e, c));
    c[11].p[14] = 0;
    c[11].p[1]++;
    assert(!mtp_prime_layout(&e, c));
}

int main(void) {
    prime_layout();
    router_pool_layout();
    prefetch_rules();
    overlap_rules();
    Matrix shared_gate = {.kind=66, .depth=1, .width=2048, .rows=512};
    // Only the narrow list rebinds, and only these three projections.
    const Matrix down = {.kind=66, .depth=1, .width=8192, .rows=260};
    const Matrix router = {.kind=1, .depth=1, .width=2048, .rows=256};
    const U narrow = TRIPLE_NARROW_BLOCK;
    assert(narrow_block(narrow, DENSE3, down, 0) == DENSE3_BLOCK);
    assert(narrow_block(narrow, DENSE3, shared_gate, 1) == DENSE3_BLOCK);
    assert(narrow_block(narrow, ROUTER3, router, 0) == ROUTER3_BLOCK);
    assert(narrow_block(narrow, DENSE3, shared_gate, 0) == DENSE3);
    assert(narrow_block(narrow, DENSE3, (Matrix){.kind=66, .depth=1, .width=512, .rows=2048}, 1) == DENSE3);
    assert(narrow_block(narrow, ROUTER3, (Matrix){.kind=0, .depth=1, .width=2048, .rows=1}, 0) == ROUTER3);
    assert(narrow_block(narrow, TILE3_PLANES_BLOCK, down, 0) == TILE3_PLANES_BLOCK);
    assert(uses_router_pool(TRIPLE_NARROW_ROUTER) && !uses_router_pool(narrow));
    assert(narrow_block(TRIPLE_NARROW_ROUTER, ROUTER3, router, 0) == ROUTER3_BLOCK);
    assert(narrow_block(TRIPLE_NARROW_ROUTER, DENSE3, down, 0) == DENSE3_BLOCK);
    // The split list differs from it only in both mixer down shapes.
    const U split = TRIPLE_NARROW_SPLIT;
    assert(narrow_block(split, DENSE3, down, 0) == DENSE3_SPLIT);
    assert(narrow_block(split, DENSE3, (Matrix){.kind=66, .depth=1, .width=8192, .rows=256}, 0) == DENSE3_SPLIT);
    assert(narrow_block(split, DENSE3, shared_gate, 1) == DENSE3_BLOCK);
    assert(narrow_block(split, DENSE3, shared_gate, 0) == DENSE3);
    assert(narrow_block(split, ROUTER3, router, 0) == ROUTER3_BLOCK);
    assert(narrow_block(split, TILE3_PLANES_BLOCK, down, 0) == TILE3_PLANES_BLOCK);
    // The prefetch list keeps all three rebindings of the narrow list.
    assert(narrow_block(TRIPLE_PREFETCH, DENSE3, down, 0) == DENSE3_BLOCK);
    assert(narrow_block(TRIPLE_PREFETCH, DENSE3, shared_gate, 1) == DENSE3_BLOCK);
    assert(narrow_block(TRIPLE_PREFETCH, ROUTER3, router, 0) == ROUTER3_BLOCK);
    assert(narrow_block(TRIPLE_PREFETCH, DENSE3, shared_gate, 0) == DENSE3);
    // So does the attention list, which only replaces op12.
    assert(narrow_block(TRIPLE_ATTENTION, DENSE3, down, 0) == DENSE3_BLOCK);
    assert(narrow_block(TRIPLE_ATTENTION, DENSE3, shared_gate, 1) == DENSE3_BLOCK);
    assert(narrow_block(TRIPLE_ATTENTION, ROUTER3, router, 0) == ROUTER3_BLOCK);
    assert(narrow_block(TRIPLE_ATTENTION, DENSE3, shared_gate, 0) == DENSE3);
    for (U v=0; v<LISTS; ++v)
        assert(headless_list(v) == (v == TRIPLE_ATTENTION ? HEADLESS_ATTENTION : HEADLESS));
    for (U v=0; v<LISTS; ++v) if (!uses_narrow(v))
        assert(narrow_block(v, DENSE3, down, 1) == DENSE3 && narrow_block(v, ROUTER3, router, 0) == ROUTER3);
    U level = 0;
    const Command joined[2] = {{.op=16, .p={1000, 20000, 2048, 256, 3, 1}},
                               {.op=16, .p={1000, 30000, 2048, 512, 3, 66, [29]=1}}};
    assert(join_level(narrow, joined, 1, &level) && !level);
    assert(join_level(split, joined, 1, &level) && !level);
    assert(extra_shape(1, shared_gate) && !extra_shape(2, shared_gate));
    assert(extra_shape(2, (Matrix){.kind=66, .depth=1, .width=4096, .rows=2048}));
    assert(!extra_shape(3, shared_gate));
    Command siblings[2] = {{.op=16, .p={2, 7682, 2048, 512, 3, 66}},
                           {.op=16, .p={2, 6146, 2048, 512, 3, 66, [31]=1}}};
    assert(!join_projection(TRIPLE_JOIN_ALL, siblings, 0));
    assert(!join_projection(TRIPLE_QKV2_S3072, siblings, 1));
    assert(join_projection(TRIPLE_JOIN_SHARED, siblings, 1));
    siblings[1].p[31] = 2;
    assert(!join_projection(TRIPLE_JOIN_SHARED, siblings, 1));
    assert(join_projection(TRIPLE_JOIN_ALL, siblings, 1));
    assert(join_projection(TRIPLE_POOL_UP, siblings, 1));
    assert(join_projection(TRIPLE_POOL_BOTH, siblings, 1));
    assert(mixer_down((Matrix){.width=8192, .rows=256}));
    assert(mixer_down((Matrix){.width=8192, .rows=260}));
    assert(!mixer_down((Matrix){.width=8192, .rows=512}));
    siblings[1].p[1]++;
    assert(!join_projection(TRIPLE_JOIN_ALL, siblings, 1));
    siblings[1].p[1] -= 2;
    assert(!join_projection(TRIPLE_JOIN_ALL, siblings, 1));
    engine.arena = arena;
    engine.frames = frames;
    engine.hidden = 2;
    engine.winners = 2+4*HIDDEN;
    for (U i=0; i<LISTS; ++i) engine.lists[i] = (ze_command_list_handle_t)(uintptr_t)(i+1);
    for (U v=0; v<ALL_LISTS; ++v) {
        U expected = (v == QUAD_DELTA || v == QUAD_BOTH ||
                      v == TRACE_QUAD_BOTH || v == TRACE_QUAD_DELTA) ? 4 :
                     (v >= TRIPLE_BASE && v <= TRACE_TRIPLE_BOTH) ||
                     (v >= TRIPLE_GU2 && v <= TRIPLE_ATTENTION) ? 3 : 0;
        assert(delta16_width(v) == expected);
        assert(uses_fixed_delta(v) == (v == TRIPLE_QKV_DELTA || v == TRACE_QKV_DELTA ||
                                       v == TRIPLE_DELTA_MIXER || v == TRACE_DELTA_MIXER || v == TRIPLE_GU_WG32 || (v >= TRIPLE_DM_QKV_FIXED && v <= TRIPLE_ATTENTION)));
        int qkv = (v >= TRIPLE_QKV_READS && v <= TRIPLE_ATTENTION) ||
                  uses_fixed_delta(v) || v == TRIPLE_QKV_PLANES || v == TRACE_QKV_PLANES ||
                  v == TRIPLE_QKV_TILE || v == TRACE_QKV_TILE ||
                  v == TRIPLE_GU2_BLOCK || v == TRACE_GU2_BLOCK;
        assert(is_block_gate_up(v) == (v == TRIPLE_GU2_BLOCK || v == TRACE_GU2_BLOCK || v == TRIPLE_QGU_BLOCK));
        assert(is_down4(v) == (v == TRIPLE_DOWN4 || v == TRACE_DOWN4 ||
                               v == TRIPLE_SELECTIVE4 || v == TRACE_SELECTIVE4 || qkv));
        assert(is_selective(v) == (v == TRIPLE_SELECTIVE || v == TRACE_SELECTIVE ||
                                   v == TRIPLE_SELECTIVE4 || v == TRACE_SELECTIVE4 || qkv));
    }
    assert(is_quad(QUAD_DELTA) && !is_trace(QUAD_DELTA));
    assert(is_quad(QUAD_BOTH) && !is_trace(QUAD_BOTH));
    assert(is_quad(TRACE_QUAD_BOTH) && is_trace(TRACE_QUAD_BOTH));
    assert(is_quad(TRACE_QUAD_DELTA) && is_trace(TRACE_QUAD_DELTA));
    assert(is_quad_both(QUAD_BOTH) && is_quad_both(TRACE_QUAD_BOTH));
    assert(!is_quad_both(QUAD_DELTA) && !is_quad_both(TRACE_QUAD_DELTA));
    delta_geometry(3);
    delta_geometry(4);
    signed_cache();
    projection_geometry();
    fixed_geometry();
    selective_geometry();
    tile4_geometry();
    grid_geometry();
    invalid_frames();
    trace_reads();
    invalid_calls();
    for (U committed=1; committed<=2; ++committed) {
        verify_final_pair(TRIPLE_BOTH, committed);
        verify_final_pair(TRIPLE_SIBLINGS, committed);
        verify_final_pair(TRIPLE_FIXED, committed);
        verify_final_pair(TRIPLE_DOWN4, committed);
    }
    const U variants[] = {ORACLE4, REUSE_DOWN, REUSE_GU, REUSE_BOTH, QUAD_DELTA, QUAD_BOTH};
    for (U v=0; v<sizeof(variants)/sizeof(*variants); ++v) mixed_rejections(variants[v], 4);
    mixed_rejections(TRACE_QUAD_BOTH, 4);
    mixed_rejections(TRACE_QUAD_DELTA, 4);
    mixed_rejections(REUSE_TRIPLE, 3);
    for (U v=TRIPLE_BASE; v<=TRACE_TRIPLE_BOTH; ++v) mixed_rejections(v, 3);
    for (U v=TRIPLE_GU2; v<=TRACE_FUSED3; ++v) {
        assert(triple_mode(v) == TRIPLE_GU2 + (v-TRIPLE_GU2)%4);
        assert(is_trace(v) == (v >= TRACE_GU2));
        mixed_rejections(v, 3);
    }
    assert(triple_mode(TRIPLE_SIGNED) == TRIPLE_SIGNED);
    assert(triple_mode(TRACE_SIGNED) == TRIPLE_SIGNED);
    for (U v=TRIPLE_SIBLINGS; v<=TRACE_DOWN4; ++v) {
        assert(triple_mode(v) == TRIPLE_SIGNED);
        assert(is_trace(v) == (v == TRACE_SIBLINGS || v == TRACE_FIXED || v == TRACE_DOWN4));
        mixed_rejections(v, 3);
    }
    for (U v=TRIPLE_SELECTIVE; v<= TRIPLE_ATTENTION; ++v) {
        assert(triple_mode(v) == TRIPLE_FUSED3 && !is_fixed(v));
        assert(is_trace(v) == (v == TRACE_SELECTIVE || v == TRACE_SELECTIVE4 ||
                               v == TRACE_QKV_PLANES || v == TRACE_QKV_TILE || v == TRACE_GU2_BLOCK ||
                               v == TRACE_QKV_DELTA || v == TRACE_QKV_READS ||
                               v == TRACE_MIXER_READS || v == TRACE_DELTA_MIXER));
        mixed_rejections(v, 3);
    }
    assert(!waits);
    engine.verifier_queue = (ze_command_queue_handle_t)(uintptr_t)42;
    engine.wait_mode = 1;
    mixed_rejections(TRIPLE_DELTA_MIXER, 3);
    assert(waits > 0);
    engine.wait_mode = 0;
    mixed_rejections(REUSE_PAIR, 2);
    MUST_FAIL(bs_verify4(&engine, 1, NULL, raw, ids, NULL, &accepted));
    MUST_FAIL(bs_state(&engine, ARENA-1, 2));
    MUST_FAIL(bs_state(&engine, 1, 1));
    MUST_FAIL(bs_state(&engine, 2, 0));

    // Legacy replay and paired rejection retain their original schedules.
    seed(ORACLE4);
    while (position < 65) {
        prepare(ORACLE4, 4, 4);
        bs_step(&engine, 4, UINT32_MAX, raw, ids, hidden);
        check(1);
        if (position == 5) MUST_FAIL(bs_verify4(&engine, 1, NULL, raw, ids, NULL, &accepted));
    }
    MUST_FAIL(bs_state(&engine, 2, 1));
    seed(PAIRED);
    for (U n=1; n<=2; ++n) {
        prepare(PAIRED, 2, n);
        bs_step(&engine, 2, n == 1 ? 0 : 700+position, raw, ids, hidden);
        check(1);
    }
    long_context();
    headless_windows();
    // Do not fork further guard checks after the parallel cache build.
    planar_cache();
    selective_cache();
    qkv_cache();
    puts("Verified 2/3/4-position acceptance, serial tails, planar cache and legacy replays.");
    return 0;
}

// Compile with the Level Zero headers, -fopenmp -ffunction-sections and
// -Wl,--gc-sections. No device, model or driver library is needed.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

_Static_assert(ARENA == 66u*1024*1024, "Four recurrent state slots must fit");
_Static_assert(REUSE_TRIPLE == 22 && REUSE_PAIR == 23, "Verification ABI changed");
_Static_assert(TRIPLE_BASE == 24 && TRIPLE_TILE == 25 && TRIPLE_EXTENDED == 26 &&
               TRIPLE_BOTH == 27, "Triple ABI changed");
_Static_assert(TRACE_BASE3 == 28 && TRACE_TILE == 29 && TRACE_EXTENDED == 30 &&
               TRACE_TRIPLE_BOTH == 31, "Triple trace ABI changed");
_Static_assert(QUAD_DELTA == 32 && LISTS == 33 && MTP_FULL == LISTS &&
               MTP_PRIME == LISTS+1 && ALL_LISTS == LISTS+2, "Quad and draft lists overlap");

static Engine engine;
static float arena[ARENA], hidden[4*HIDDEN+1];
static unsigned char raw[4*FRAME], frames[4*FRAME];
static U ids[5], accepted, position, selected, batch, keep, launches;
enum { OK, BAD_SCORE, BAD_TOKEN, BAD_HIDDEN };
static int fault;

// Supply deterministic GPU outputs through the actual synchronous queue ABI.
// Invalid speculative rows must never leak into the returned hidden prefix.
ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t queue, U count,
                                              ze_command_list_handle_t *lists,
                                              ze_fence_handle_t fence) {
    assert(queue == engine.queue && count == 1 && !fence && *lists == engine.lists[selected]);
    assert(engine.cursor == position && arena[0] == position && arena[1] == position%4);
    assert(!memcmp(raw, frames, batch*FRAME));
    if (batch < 4) assert(frames[batch*FRAME] == 0xff);
    for (U i=0; i<batch; ++i) {
        float *winner = arena + engine.winners + i*512;
        winner[0] = 0.5f;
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
    if (engine.chosen < TRIPLE_BASE || engine.chosen > TRACE_TRIPLE_BOTH) return raw;
    unsigned char *direct = bs_frames(&engine, 3*FRAME);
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
    check_delta16(&c, width);
    MUST_FAIL(c.op = DELTA16; check_delta16(&c, width));
    MUST_FAIL(c.x--; check_delta16(&c, width));
    MUST_FAIL(c.y++; check_delta16(&c, width));
    MUST_FAIL(c.z++; check_delta16(&c, width));
    MUST_FAIL(c.p[11] = 7-width; check_delta16(&c, width));
    MUST_FAIL(c.p[11] = 2; check_delta16(&c, 2));
    for (U i=0; i<12; ++i) {
        MUST_FAIL(c.p[i] = UINT32_MAX; check_delta16(&c, width));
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
            check_delta16(&edge, width);
            MUST_FAIL(edge.p[i]++; check_delta16(&edge, width));
            MUST_FAIL(edge.p[i] = 1; check_delta16(&edge, width));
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
        assert(triple_projection(TRIPLE_TILE, m, p) == op);
        assert(triple_projection(TRIPLE_EXTENDED, m, p) == op);
        assert(triple_projection(TRIPLE_BOTH, m, p) == op);
        for (U rows=2047; rows<=2049; ++rows) {
            m.rows = rows;
            const U extended = rows == 2048 && (m.width == 512 || m.width == 2048 || m.width == 4096)
                               ? TILE3 : DENSE3;
            assert(triple_projection(TRIPLE_BASE, m, p) == DENSE3);
            assert(triple_projection(TRIPLE_TILE, m, p) == DENSE3);
            assert(triple_projection(TRIPLE_BOTH, m, p) == DENSE3);
            assert(triple_projection(TRIPLE_EXTENDED, m, p) == extended);
        }
        m.rows = 8191;
        assert(triple_projection(TRIPLE_BOTH, m, p) == DENSE3);
        assert(triple_projection(TRIPLE_EXTENDED, m, p) == DENSE3);
        m.rows = 8192;
    }
    MUST_FAIL(m.stride--; triple_projection(TRIPLE_TILE, m, p));
    MUST_FAIL(p[1]++; triple_projection(TRIPLE_TILE, m, p));
    MUST_FAIL(p[0] = p[1]-1; triple_projection(TRIPLE_TILE, m, p));
    MUST_FAIL(m.width = 1024; m.stride = packed_row_bytes(66, 1024);
              triple_projection(TRIPLE_BOTH, m, p));
    m.width = 2048;
    for (m.kind=0; m.kind<=1; ++m.kind) {
        m.stride = packed_row_bytes(m.kind, m.width);
        m.rows = m.kind ? 256 : 1;
        assert(triple_projection(TRIPLE_BASE, m, p) == ROUTER3);
        assert(triple_projection(TRIPLE_TILE, m, p) == ROUTER3);
        assert(triple_projection(TRIPLE_EXTENDED, m, p) == ROUTER3);
        assert(triple_projection(TRIPLE_BOTH, m, p) == ROUTER3);
        MUST_FAIL(p[10] = 1; triple_projection(TRIPLE_EXTENDED, m, p));
        MUST_FAIL(m.rows++; triple_projection(TRIPLE_EXTENDED, m, p));
        MUST_FAIL(m.width--; triple_projection(TRIPLE_EXTENDED, m, p));
        MUST_FAIL(p[0] = ARENA-1; triple_projection(TRIPLE_BOTH, m, p));
        MUST_FAIL(p[1] = 1; triple_projection(TRIPLE_BOTH, m, p));
    }
    m.kind = 68;
    m.stride = packed_row_bytes(m.kind, m.width);
    m.rows = 40960;
    assert(triple_projection(TRIPLE_BOTH, m, p) == TRIPLE_MAT);
}

static void grid_geometry(void) {
    const U rows[] = {2048, 8192, 8193, 12288, 131072, 131073, 207360, VOCAB};
    for (U i = 0; i < sizeof(rows)/sizeof(*rows); ++i) {
        ze_group_count_t grid = tile_grid(rows[i]);
        U covered = 4*grid.groupCountX*grid.groupCountY;
        assert(grid.groupCountX <= 32768 && grid.groupCountY <= 2 && grid.groupCountZ == 1);
        assert(covered >= rows[i] && covered < rows[i]+8);
        if (rows[i] == 2048) assert(grid.groupCountX == 512 && grid.groupCountY == 1);
        if (rows[i] == 207360) assert(covered == rows[i]);
    }
    MUST_FAIL(tile_grid(2047));
    MUST_FAIL(tile_grid(2049));
    MUST_FAIL(tile_grid(8191));
    MUST_FAIL(tile_grid(VOCAB+1));
    for (U rows = 512; rows <= 2048; rows *= 4) {
        ze_group_count_t grid = {rows, 1, 24};
        MUST_FAIL(grid.groupCountX++; fold_experts(&grid, rows));
        MUST_FAIL(grid.groupCountY++; fold_experts(&grid, rows));
        MUST_FAIL(grid.groupCountZ--; fold_experts(&grid, rows));
        MUST_FAIL(grid.groupCountX = 1024; fold_experts(&grid, 1024));
        fold_experts(&grid, rows);
        assert(grid.groupCountX == rows && grid.groupCountY == 1 && grid.groupCountZ == 12);
        MUST_FAIL(fold_experts(&grid, rows));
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
    unsigned char *stale = bs_frames(&engine, 3*FRAME);
    bs_reset(&engine, NULL, 0, KV16);
    MUST_FAIL(bs_frames(&engine, 3*FRAME));
    MUST_FAIL(bs_step(&engine, 1, UINT32_MAX, stale, ids, hidden));
}

static void trace_reads(void) {
    uint64_t ticks[] = {11, 22, 33}, out[3];
    engine.timestamps = ticks;
    U routes[ROUTE_WORDS], records[ROUTE_WORDS];
    engine.routes = routes;
    for (U i=0; i<ROUTE_WORDS; ++i) routes[i] = i;
    for (U v=TRACE_BASE3; v<=TRACE_TRIPLE_BOTH; ++v) {
        engine.dispatches[v] = 2;
        seed(v);
        MUST_FAIL(bs_timestamps(&engine, out, 3));
        MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
        verify(3, 1);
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
        verify(3, 3);
        bs_timestamps(&engine, out, 3);
        bs_reset(&engine, NULL, 0, v);
        MUST_FAIL(bs_timestamps(&engine, out, 3));
    }
    seed(TRIPLE_BASE);
    verify(3, 3);
    MUST_FAIL(bs_timestamps(&engine, out, 1));
    MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
    seed(QUAD_DELTA);
    verify(4, 4);
    MUST_FAIL(bs_timestamps(&engine, out, 1));
    MUST_FAIL(bs_routes(&engine, records, ROUTE_WORDS));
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

int main(void) {
    engine.arena = arena;
    engine.frames = frames;
    engine.hidden = 2;
    engine.winners = 2+4*HIDDEN;
    for (U i=0; i<LISTS; ++i) engine.lists[i] = (ze_command_list_handle_t)(uintptr_t)(i+1);
    for (U v=0; v<ALL_LISTS; ++v) {
        U expected = v == QUAD_DELTA ? 4 : v >= TRIPLE_BASE && v <= TRACE_TRIPLE_BOTH ? 3 : 0;
        assert(delta16_width(v) == expected);
    }
    assert(is_quad(QUAD_DELTA) && !is_trace(QUAD_DELTA));
    delta_geometry(3);
    delta_geometry(4);
    projection_geometry();
    grid_geometry();
    invalid_frames();
    trace_reads();
    invalid_calls();
    const U variants[] = {ORACLE4, REUSE_DOWN, REUSE_GU, REUSE_BOTH, QUAD_DELTA};
    for (U v=0; v<sizeof(variants)/sizeof(*variants); ++v) mixed_rejections(variants[v], 4);
    mixed_rejections(REUSE_TRIPLE, 3);
    for (U v=TRIPLE_BASE; v<=TRACE_TRIPLE_BOTH; ++v) mixed_rejections(v, 3);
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
    puts("Verified 2/3/4-position acceptance, serial tails, malformed inputs and legacy replays.");
    return 0;
}

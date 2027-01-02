// Compile with the Level Zero headers, -fopenmp -ffunction-sections and
// -Wl,--gc-sections. The driver stubs record bindings without launching a GPU.
// The fixture models the B3 specialization counts and command-list length.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

static Engine engine;
static U params[ALL_LISTS*MAX_OP*PARAMS], routes[ROUTE_WORDS];
static uint64_t ticks[MAX_OP+1];
static unsigned char raw[4*FRAME];
static U recording, dispatch, barriers, stamps;
// The headless twin gets its own handle and counters.
enum { TWIN = 0x1000 };
static U open_lists, twin_barriers, twin_launches, twin_closed;
static U tiles, deltas, sel, ups, downs, dense, routers, changes;
_Static_assert(TRIPLE_DOWN2 == 25 && TRIPLE_BOTH == 27 &&
               TRACE_DOWN2 == 29 && TRACE_TRIPLE_BOTH == 31, "B3 ABI");
_Static_assert(TRIPLE_GU2 == 36 && TRIPLE_BLOCK == 37 &&
               TRIPLE_EXPERTS2 == 38 && TRIPLE_FUSED3 == 39 &&
               TRACE_GU2 == 40 && TRACE_BLOCK == 41 &&
               TRACE_EXPERTS2 == 42 && TRACE_FUSED3 == 43, "Extended B3 ABI");
static unsigned char source_weights[11][64], signed_weights[2][64];
static int selective_panel;
static float arena[256];

// Expectations are independent of the production variant predicates.
typedef struct {
    U timed, trace, gu2, down2, block;
} ListCase;
static const ListCase cases[] = {
    {TRIPLE_BOTH,     TRACE_TRIPLE_BOTH, 0, 0, 0},
    {TRIPLE_DOWN2,    TRACE_DOWN2,       0, 1, 0},
    {TRIPLE_GU2,      TRACE_GU2,         1, 0, 0},
    {TRIPLE_BLOCK,    TRACE_BLOCK,       0, 0, 1},
    {TRIPLE_EXPERTS2, TRACE_EXPERTS2,    1, 1, 0},
    {TRIPLE_FUSED3,   TRACE_FUSED3,      1, 1, 1},
};
static const ListCase selective_cases[] = {
    {TRIPLE_QKV_PLANES, TRACE_QKV_PLANES, 1, 1, 1},
    {TRIPLE_QKV_READS, TRACE_QKV_READS, 1, 1, 1},
    {TRIPLE_MIXER_READS, TRACE_MIXER_READS, 1, 1, 1},
    {TRIPLE_DELTA_MIXER, TRACE_DELTA_MIXER, 1, 1, 1},
    {TRIPLE_QKV_DELTA, TRACE_QKV_DELTA, 1, 1, 1},
    {TRIPLE_GU2_BLOCK, TRACE_GU2_BLOCK, 1, 1, 1},
};
static const ListCase *expected;

enum { DISPATCHES = 1625 };
static Command commands[DISPATCHES];
typedef struct {
    char name[32];
    U size;
    void *args[7];
} Kernel;
static Kernel kernels[KERNELS+1];
static U created;

ze_result_t zeKernelCreate(ze_module_handle_t module, const ze_kernel_desc_t *desc,
                           ze_kernel_handle_t *handle) {
    assert(!module && created <= KERNELS && strlen(desc->pKernelName) < sizeof(kernels[0].name));
    Kernel *k = kernels+created++;
    strcpy(k->name, desc->pKernelName);
    *handle = (ze_kernel_handle_t)k;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t handle, U x, U y, U z) {
    assert(y == 1 && z == 1);
    ((Kernel *)handle)->size = x;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t handle, U i, size_t size, const void *value) {
    assert(i < 7 && size == sizeof(void *));
    memcpy(((Kernel *)handle)->args+i, value, size);
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListCreate(ze_context_handle_t ctx, ze_device_handle_t dev,
                                const ze_command_list_desc_t *desc, ze_command_list_handle_t *list) {
    assert(!ctx && !dev && desc->commandQueueGroupOrdinal == engine.ordinal);
    if (open_lists++) {
        assert(open_lists == 2 && !dispatch);
        twin_barriers = twin_launches = twin_closed = 0;
        *list = (ze_command_list_handle_t)(uintptr_t)(recording+TWIN);
        return ZE_RESULT_SUCCESS;
    }
    dispatch = barriers = stamps = 0;
    tiles = deltas = sel = ups = downs = dense = routers = changes = 0;
    *list = (ze_command_list_handle_t)(uintptr_t)recording;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t list, ze_event_handle_t event,
                                      U count, ze_event_handle_t *wait) {
    assert(!event && !count && !wait);
    if ((uintptr_t)list == recording+TWIN) {
        ++twin_barriers;
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == recording);
    ++barriers;
    return ZE_RESULT_SUCCESS;
}

static int traced(void) { return recording == expected->trace; }

typedef struct {
    U size, x, y, z, p[PARAMS];
    void *args[5];
    char name[32];
} Snapshot;
static Snapshot control[DISPATCHES];

ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t list, uint64_t *dst,
                 ze_event_handle_t event, U count, ze_event_handle_t *wait) {
    assert(traced() && (uintptr_t)list == recording && !count && !event && !wait);
    assert(dispatch == stamps && dst == ticks + stamps && barriers == 2*dispatch+1);
    ++stamps;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t handle,
                  const ze_group_count_t *groups, ze_event_handle_t event, U count, ze_event_handle_t *wait) {
    static Kernel last;
    static ze_group_count_t grid;
    assert(!event && !count && !wait);
    Kernel *k = (Kernel *)handle;
    // The twin repeats the launch that the base list has just recorded.
    if ((uintptr_t)list == recording+TWIN) {
        assert(++twin_launches == dispatch);
        assert(!memcmp(k, &last, sizeof(last)) && !memcmp(groups, &grid, sizeof(grid)));
        return ZE_RESULT_SUCCESS;
    }
    last = *k;
    grid = *groups;
    assert((uintptr_t)list == recording && dispatch < DISPATCHES);
    if (recording == TRIPLE_OVERLAP) {
        ++dispatch;
        return ZE_RESULT_SUCCESS;
    }
    assert(barriers == (dispatch+1)*(traced() ? 2 : 1) && stamps == (traced() ? dispatch+1 : 0));
    const Command *c = commands+dispatch;
    U *p = params+(recording*MAX_OP+dispatch)*PARAMS;
    assert(k->args[0] == engine.arena && k->args[1] == p);
    if (c->op == 16 && !c->p[7]) {
        void *weight = source_weights[c->weight];
        if (selective_panel && (c->weight == 0 || c->weight == 9))
            weight = signed_weights[c->weight == 9];
        assert(k->args[2] == weight);
        assert(groups->groupCountY == 1 && groups->groupCountZ == 1);
        if (selective_panel && (c->weight == 0 || c->weight == 9 || c->weight == 10)) {
            const int reads = (expected->timed == TRIPLE_QKV_READS && c->weight == 9) ||
                              ((expected->timed == TRIPLE_MIXER_READS ||
                                expected->timed == TRIPLE_DELTA_MIXER) && c->weight == 0);
            assert(!strcmp(k->name, reads ? "tile3_planes_block" :
                                    c->weight == 10 ? "tile3_block" : "tile3_planes"));
            assert(groups->groupCountX == c->x/4 && k->size == 32);
            ++tiles;
        } else if (c->weight == 0) {
            assert(!strcmp(k->name, expected->block ? "tile3_block" : "tile3"));
            assert(groups->groupCountX == 2048 && k->size == 32);
            ++tiles;
        } else if (c->weight == 4) {
            assert(!strcmp(k->name, "dense3") && groups->groupCountX == c->x && k->size == 16);
            ++dense;
        } else {
            assert(c->weight == 5 || c->weight == 6);
            assert(!strcmp(k->name, "router3") && groups->groupCountX == c->x && k->size == 16);
            ++routers;
        }
    } else if (c->op == GROUP) {
        assert(!strcmp(k->name, "expert_groups") && p[20] == 1 && p[2] == 24);
        assert(k->args[2] == routes+64*sel);
        ++sel;
    } else if (c->op == 9) {
        const char *name = (expected->timed == TRIPLE_QKV_DELTA ||
                            expected->timed == TRIPLE_DELTA_MIXER) ? "delta16_b3" : "delta16";
        assert(!strcmp(k->name, name) && p[11] == 3 && k->size == 16);
        ++deltas;
    } else if (c->op == ROUTE_GU || c->op == 16) {
        const int gu = c->op == ROUTE_GU;
        const U paired = gu ? expected->gu2 : expected->down2;
        U *index = gu ? &ups : &downs;
        assert(p[20] == 1 && p[4] == 3 && groups->groupCountZ == 12 && groups->groupCountY == 1);
        const U divisor = selective_panel && !gu ? 4 : paired ? 2 : 1;
        assert(k->size == 16 && groups->groupCountX == (gu ? 512u : 2048u) / divisor);
        assert(k->args[gu ? 6 : 3] == routes+64*(*index)+32);
        assert(k->args[2] == source_weights[c->weight]);
        if (gu) {
            const char *name = expected->timed == TRIPLE_GU2_BLOCK ? "reuse_gu2_block" :
                               paired ? "reuse_gu2" : "reuse_gu";
            assert(!strcmp(k->name, name));
            assert(p[2] == 2048 && p[3] == 512 && p[6] == 528 && p[14] == 800);
            for (U j=0; j<3; ++j) assert(k->args[j+3] == source_weights[c->p[j+17]]);
        } else {
            assert(!strcmp(k->name, selective_panel ? "reuse_down4" :
                                    paired ? "reuse_down2" : "reuse_down"));
            assert(p[2] == 512 && p[3] == 2048 && p[6] == 200 && p[7] == 8);
            assert(p[10] == 1 && p[11] == 256 && p[12] == 256);
        }
        ++*index;
    }
    // Only paired experts change X. The block kernel keeps the tile grid.
    // Each parameter pointer is list-local, so compare the pointed-to words.
    Snapshot *ref = control + dispatch;
    if (recording == TRIPLE_BOTH || recording == TRIPLE_QKV_PLANES) {
        ref->size = k->size;
        ref->x = groups->groupCountX;
        ref->y = groups->groupCountY;
        ref->z = groups->groupCountZ;
        strcpy(ref->name, k->name);
        memcpy(ref->p, p, sizeof(ref->p));
        memcpy(ref->args, k->args+2, sizeof(ref->args));
    } else {
        if (selective_panel) {
            const int changed = expected->timed == TRIPLE_GU2_BLOCK && c->op == ROUTE_GU;
            const int delta = (expected->timed == TRIPLE_QKV_DELTA ||
                               expected->timed == TRIPLE_DELTA_MIXER) && c->op == 9;
            const int reads = !strcmp(k->name, "tile3_planes_block");
            assert(!strcmp(ref->name, reads ? "tile3_planes" : delta ? "delta16" : changed ? "reuse_gu2" : k->name));
            assert(groups->groupCountX == ref->x);
            changes += changed || delta || reads;
        } else if ((expected->gu2 && c->op == ROUTE_GU) ||
            (expected->down2 && c->op == 16 && c->p[7])) {
            assert(!strcmp(ref->name, c->op == ROUTE_GU ? "reuse_gu" : "reuse_down"));
            assert(groups->groupCountX*2 == ref->x);
            ++changes;
        } else if (expected->block && c->op == 16 && c->weight == 0) {
            assert(!strcmp(ref->name, "tile3") && groups->groupCountX == ref->x);
            ++changes;
        } else {
            assert(!strcmp(ref->name, k->name) && groups->groupCountX == ref->x);
        }
        assert(k->size == ref->size && groups->groupCountY == ref->y && groups->groupCountZ == ref->z);
        assert(!memcmp(ref->p, p, sizeof(ref->p)));
        for (U j=0; j<5; ++j) assert(k->args[j+2] == ref->args[j]);
    }
    ++dispatch;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListClose(ze_command_list_handle_t list) {
    if ((uintptr_t)list == recording+TWIN) {
        ++twin_closed;
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == recording && dispatch == DISPATCHES);
    open_lists = 0;
    if (recording == TRIPLE_OVERLAP) return ZE_RESULT_SUCCESS;
    assert(stamps == (traced() ? DISPATCHES+1 : 0));
    assert(barriers == (traced() ? DISPATCHES*2+1 : DISPATCHES+1));
    assert(tiles == 123 && dense == 292 && routers == 80 && deltas == 30);
    assert(sel == LAYERS && ups == LAYERS && downs == LAYERS);
    if (expected->timed == TRIPLE_DELTA_MIXER) assert(changes == 111);
    else if (expected->timed == TRIPLE_MIXER_READS) assert(changes == 81);
    else if (expected->timed == TRIPLE_QKV_DELTA || expected->timed == TRIPLE_QKV_READS)
        assert(changes == 30);
    else if (selective_panel) assert(changes == (expected->timed == TRIPLE_GU2_BLOCK ? LAYERS : 0));
    else assert(changes == (expected->gu2 + expected->down2)*LAYERS + expected->block*123);
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, const ze_device_mem_alloc_desc_t *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    (void)ctx; (void)device; (void)host; (void)bytes; (void)alignment; (void)dev; (void)ptr;
    abort();
}

static void matrix(U kind, U width, U rows, U depth) {
    U id = engine.count++;
    assert(id < sizeof(source_weights)/sizeof(source_weights[0]));
    engine.matrices[id] = (Matrix){source_weights[id], kind, width, rows, depth,
                                   packed_row_bytes(kind, width)};
}

static void prepare(void) {
    engine.params = params;
    engine.frames = raw;
    engine.routes = routes;
    engine.timestamps = ticks;
    engine.hidden = 2;
    engine.winners = 40000;
    engine.arena = arena;
    matrix(66, 256, 8192, 1);
    matrix(67, 2048, 512, 128);
    matrix(64, 2048, 512, 128);
    matrix(64, 512, 2048, 256);
    matrix(66, 512, 2048, 1);
    matrix(0, 2048, 1, 1);
    matrix(1, 2048, 256, 1);
    matrix(67, 2048, 512, 128);
    matrix(64, 2048, 512, 128);

    U n = 0;
    commands[n++] = (Command){EMBED, 16, 3, 1, 0, {2}};
    for (U i=0; i<30; ++i)
        commands[n++] = (Command){9, 4096, 1, 1, 0,
            {2,32770,32802,64,33026,33058,33090,ARENA-3*4096,128,16,32,3}};
    for (U i=0; i<123; ++i)
        commands[n++] = (Command){16, 8192, 1, 1, 0, {2,2048,256,8192,3,66}};
    for (U i=0; i<292; ++i)
        commands[n++] = (Command){16, 2048, 1, 1, 4, {2,2048,512,2048,3,66}};
    for (U i=0; i<LAYERS; ++i) {
        commands[n++] = (Command){16, 1, 1, 1, 5, {2,8192,2048,1,3,0}};
        commands[n++] = (Command){16, 256, 1, 1, 6, {2,8192,2048,256,3,1}};
        commands[n++] = (Command){5, 1, 3, 1, 0, {0,64,0,256,8}};
        commands[n++] = (Command){GROUP, 1, 1, 1, 0, {64,i,24}};
        commands[n++] = (Command){ROUTE_GU, 512, 1, 24, 1,
            {2,9000,2048,512,3,67,0,8,64,0,0,128,256,0,0,128,0,2,7,8}};
        commands[n++] = (Command){16, 2048, 1, 24, 3, {2,9000,512,2048,3,64,0,8,64,0,1}};
    }
    // Unrelated operations are placeholders. Only graph recording is tested.
    while (n < DISPATCHES-1) commands[n++] = (Command){0, 1, 1, 1, 0, {0}};
    assert(n == DISPATCHES-1);
    commands[n] = (Command){WINNER, 1, 3, 1, 0, {40000}};
}

// Exercise the real record-list binding with the selective projection counts.
// Signed buffers are distinct mock addresses; no model data is read by this test.
static void selective_binding(void) {
    selective_panel = 1;
    matrix(66, 2048, 12288, 1);
    matrix(66, 2048, 8192, 1);
    engine.signed_weights[0] = signed_weights[0];
    engine.signed_weights[9] = signed_weights[1];
    for (U i=0; i<123; ++i) {
        const U id = i < 30 ? 9 : i < 111 ? 0 : 10;
        const Matrix m = engine.matrices[id];
        commands[31+i] = (Command){16, m.rows, 1, 1, id, {2,8192,m.width,m.rows,3,66}};
    }
    for (U i=0; i<sizeof(selective_cases)/sizeof(*selective_cases); ++i) {
        expected = selective_cases+i;
        for (U trace=0; trace<2; ++trace) {
            recording = trace ? expected->trace : expected->timed;
            assert(bs_record(&engine, recording, DISPATCHES, commands) == LAYERS);
            printf("Selective list %u: %u dispatches, %u changed bindings\n", recording, dispatch, changes);
        }
    }
}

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

// Skip a tail that holds one mixer and one vocabulary tile. Both still
// count in the schedule guards, and the base list does not change.
static void headless_recording(void) {
    const U keep = DISPATCHES-9;
    #define RECORD(v, n) (recording = (v), bs_record_prefill(&engine, recording, (n), DISPATCHES, commands))
    commands[keep-1] = (Command){3, 64, 3, 1, 0, {2}};
    const Command idle = commands[keep];
    commands[keep+2] = commands[31+110];
    commands[keep+5] = commands[31+122];
    commands[31+110] = commands[31+122] = idle;
    expected = selective_cases;
    engine.context = 131;
    engine.lists[TRIPLE_QKV_PLANES] = NULL;
    MUST_FAIL(engine.context = 0; RECORD(TRIPLE_QKV_PLANES, keep));
    MUST_FAIL(engine.context = SLOTS; RECORD(TRIPLE_QKV_PLANES, keep));
    MUST_FAIL(RECORD(TRIPLE_QKV_PLANES, 0));
    MUST_FAIL(RECORD(TRIPLE_QKV_PLANES, keep-1));
    MUST_FAIL(RECORD(TRIPLE_QKV_PLANES, keep+1));
    MUST_FAIL(RECORD(TRIPLE_QKV_PLANES, DISPATCHES));
    MUST_FAIL(engine.hidden++; RECORD(TRIPLE_QKV_PLANES, keep));
    MUST_FAIL(engine.lists[TRACE_QKV_PLANES] = NULL; RECORD(TRACE_QKV_PLANES, keep));
    MUST_FAIL(RECORD(KV16, keep));
    // Stateful operations and injections cannot be skipped.
    const U ops[] = {3, 5, 7, 8, 9, 11, 12, 13, 14, EMBED, GROUP, ROUTE_GU};
    for (U i=0; i<sizeof(ops)/sizeof(*ops); ++i)
        MUST_FAIL(commands[keep+1].op = ops[i]; RECORD(TRIPLE_QKV_PLANES, keep));
    // The guards still cover the commands that are not launched.
    MUST_FAIL(commands[keep+2] = idle; RECORD(TRIPLE_QKV_PLANES, keep));
    MUST_FAIL(commands[keep+5] = idle; RECORD(TRIPLE_QKV_PLANES, keep));
    MUST_FAIL(commands[keep+2].weight = engine.count; RECORD(TRIPLE_QKV_PLANES, keep));
    MUST_FAIL(commands[DISPATCHES-1].p[0]++; RECORD(TRIPLE_QKV_PLANES, keep));
    // The reference snapshot, then the same binding checks with a twin.
    recording = TRIPLE_QKV_PLANES;
    assert(bs_record(&engine, recording, DISPATCHES, commands) == LAYERS && !engine.lists[HEADLESS]);
    expected = selective_cases+3;
    engine.lists[TRIPLE_DELTA_MIXER] = NULL;
    assert(RECORD(TRIPLE_DELTA_MIXER, keep) == LAYERS);
    assert(twin_launches == keep && twin_barriers == keep+1 && twin_closed == 1);
    assert(engine.dispatches[HEADLESS] == keep && engine.headless_base == TRIPLE_DELTA_MIXER);
    assert(engine.dispatches[TRIPLE_DELTA_MIXER] == DISPATCHES);
    assert((uintptr_t)engine.lists[HEADLESS] == TRIPLE_DELTA_MIXER+TWIN);
    MUST_FAIL(RECORD(TRIPLE_OVERLAP, keep)); // One headless list only.
    // The overlap list of the milestone also keeps its joined barriers.
    engine.lists[HEADLESS] = NULL;
    engine.mix_pool = engine.extra_pool = source_weights[0];
    engine.pooled[0] = source_weights[0];
    commands[31+200].p[1] = 20000;
    commands[31+201].p[1] = 30000;
    commands[31+201].p[29] = 1;
    assert(RECORD(TRIPLE_OVERLAP, keep) == LAYERS);
    assert(dispatch == DISPATCHES && barriers == DISPATCHES);
    assert(twin_launches == keep && twin_barriers == keep && twin_closed == 1);
    printf("Headless list: %u of %u dispatches\n", twin_launches, dispatch);
    #undef RECORD
}

int main(void) {
    prepare();
    for (U i=0; i<sizeof(cases)/sizeof(cases[0]); ++i) {
        expected = cases+i;
        for (U trace=0; trace<2; ++trace) {
            recording = trace ? expected->trace : expected->timed;
            U fused = bs_record(&engine, recording, DISPATCHES, commands);
            assert(fused == LAYERS && engine.dispatches[recording] == DISPATCHES);
            assert((uintptr_t)engine.lists[recording] == recording);
            printf("List %u: %u dispatches, %u timestamps, %u barriers, %u kernel changes\n",
                   recording, dispatch, stamps, barriers, changes);
        }
    }
    selective_binding();
    headless_recording();
    return 0;
}

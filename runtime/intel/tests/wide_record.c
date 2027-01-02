// Record the wide prompt list of one synthetic 16-position graph with
// driver stubs, and run its windows on a stub queue. Compile like
// down_record.c. Every command must launch once, behind its own barrier,
// on the kernel and the grid of a window of WINDOW positions.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

enum { DOWN = 0, UP = 80, SHARED = 160, SSM = 280, QKV = 310, BLOCK, KEY, OUTPUT, SCORE, ROUTER,
       GATE_LO, GATE_HI, UP_LO, UP_HI, EXPERT_DOWN, VOCABULARY, MATRICES,
       WIDE = 1000000, LOOKUP = WIDE+WINDOW*HIDDEN, X = 2000000, Y = 3000000, SELECTION = 4000000,
       ROWS = 1256, KEYS = ARENA, SPAN = ROWS*256, POSITION = 40 };
static Engine engine;
static unsigned char frames[WINDOW*FRAME], raw[WINDOW*FRAME], zero[12288*1312];
static unsigned char pool[3][64];
static float arena[WIDE+WINDOW*HIDDEN], hidden[WINDOW*HIDDEN+1];
static Command commands[MAX_OP];
static U count, created, recorded, barriers, launches, closed, submitted, fault;
// The twin list of the profile: its events in order, as 'b', 't' and 'l'.
static char events[4*MAX_OP];
static U traced, trace_launches, stamps, trace_closed, profiled;
static uint64_t timestamps[MAX_OP+1];
// The lists of the other arms, as created: list and twin of arm 1, then of
// arm 2. Each repeats arm 0 but for the kernel and grid of a dense launch.
enum { EXTRA = 4 };
static U extra_launches[EXTRA], extra_barriers[EXTRA], extra_stamps[EXTRA], extra_closed[EXTRA];
static U extra_events[EXTRA], swapped[WIDE_ARMS];
static char extra_log[EXTRA][4*MAX_OP];
static size_t allocated;

typedef struct {
    char name[32];
    U size;
    void *args[7];
} Kernel;
static Kernel kernels[KERNELS+1];

typedef struct {
    const char *name;
    U size, barriers, x, y, z;
    const U *p;
    void *args[7];
} Launch;
static Launch logs[MAX_OP];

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
    assert(!ctx && !dev && desc->commandQueueGroupOrdinal == engine.ordinal && recorded < 2+EXTRA);
    *list = (ze_command_list_handle_t)(uintptr_t)++recorded;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t list, ze_event_handle_t event,
                                      U waits, ze_event_handle_t *wait) {
    assert(!event && !waits && !wait);
    if ((uintptr_t)list > 2) {
        const U x = (U)(uintptr_t)list-3;
        assert(x < EXTRA && !extra_closed[x]);
        ++extra_barriers[x];
        extra_log[x][extra_events[x]++] = 'b';
        return ZE_RESULT_SUCCESS;
    }
    if ((uintptr_t)list == 2) {
        assert(!trace_closed && traced < sizeof(events));
        events[traced++] = 'b';
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == 1 && !closed);
    ++barriers;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t list, uint64_t *dst,
                 ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    if ((uintptr_t)list > 2) {
        // Only the twins are stamped, with the timestamps of arm 0.
        const U x = (U)(uintptr_t)list-3;
        assert(x < EXTRA && x % 2 && !extra_closed[x] && dst == timestamps + extra_stamps[x]++);
        extra_log[x][extra_events[x]++] = 't';
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == 2 && !trace_closed && !event && !waits && !wait);
    assert(dst == timestamps + stamps++ && traced < sizeof(events));
    events[traced++] = 't';
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t handle,
                  const ze_group_count_t *groups, ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    assert(!event && !waits && !wait);
    const Kernel *k = (const Kernel *)handle;
    if ((uintptr_t)list > 2) {
        // The launch that arm 0 has at this place, with its bindings.
        const U x = (U)(uintptr_t)list-3, arm = 1+x/2;
        assert(x < EXTRA && !extra_closed[x] && extra_launches[x] < launches);
        const Launch *l = logs + extra_launches[x]++;
        assert(l->p == k->args[1] && !memcmp(l->args, k->args, sizeof(l->args)));
        assert(x % 2 || extra_barriers[x] == l->barriers);
        extra_log[x][extra_events[x]++] = 'l';
        const U rows = l->p[3], dense = !strcmp(l->name, "dense_r2w8");
        if (dense && (arm == 2 || rows <= 512)) {
            // One row per subgroup: 16 positions in arm 2, 8 for few rows in arm 1.
            assert(!strcmp(k->name, arm == 2 ? "dense_w16" : "dense_w8") && k->size == 16);
            assert(groups->groupCountX == rows && groups->groupCountY == 1 &&
                   groups->groupCountZ == (arm == 2 ? WINDOW/16 : WINDOW/8));
            swapped[arm] += !(x % 2);
            return ZE_RESULT_SUCCESS;
        }
        assert(l->name == k->name);
        assert(l->x == groups->groupCountX && l->y == groups->groupCountY && l->z == groups->groupCountZ);
        return ZE_RESULT_SUCCESS;
    }
    if ((uintptr_t)list == 2) {
        // The same launch as the one just appended to the timed list.
        assert(!trace_closed && traced < sizeof(events) && trace_launches+1 == launches);
        const Launch *l = logs + trace_launches++;
        assert(l->name == k->name && l->p == k->args[1] && !memcmp(l->args, k->args, sizeof(l->args)));
        assert(l->x == groups->groupCountX && l->y == groups->groupCountY && l->z == groups->groupCountZ);
        events[traced++] = 'l';
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == 1 && !closed && launches < MAX_OP);
    Launch *l = logs + launches++;
    *l = (Launch){k->name, k->size, barriers, groups->groupCountX, groups->groupCountY,
                  groups->groupCountZ, k->args[1], {0}};
    memcpy(l->args, k->args, sizeof(l->args));
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListClose(ze_command_list_handle_t list) {
    if ((uintptr_t)list > 2) {
        const U x = (U)(uintptr_t)list-3;
        assert(x < EXTRA && trace_closed && !extra_closed[x]++ && extra_launches[x] == launches);
        // The twin has the events of the twin of arm 0, the list its barriers.
        if (x % 2) assert(extra_events[x] == traced && !memcmp(extra_log[x], events, traced));
        else assert(extra_barriers[x] == barriers && !extra_stamps[x]);
        return ZE_RESULT_SUCCESS;
    }
    if ((uintptr_t)list == 2) {
        assert(closed && !trace_closed);
        trace_closed = 1;
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == 1 && !closed);
    closed = 1;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, const ze_device_mem_alloc_desc_t *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    assert(!ctx && !dev && device && host && bytes && alignment >= 64);
    assert(!posix_memalign(ptr, alignment, bytes));
    allocated = bytes;
    return ZE_RESULT_SUCCESS;
}

// The window reads the frames of the caller and the cursor, and leaves
// WINDOW hidden rows where the wide program keeps them.
ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t queue, U n,
                                              ze_command_list_handle_t *lists, ze_fence_handle_t fence) {
    assert(queue == engine.queue && n == 1 && !fence &&
           *lists == engine.lists[wide_list(engine.wide_arm, engine.wide_profile != 0)]);
    // Command i takes i+1 ticks of a 32-bit clock that wraps on the way.
    if (engine.wide_profile) {
        uint64_t tick = 0xffffff00u;
        for (U i=0; i<=count; tick += ++i) timestamps[i] = tick & 0xffffffffu;
        ++profiled;
    }
    assert(arena[0] == (float)engine.cursor && arena[1] == (float)(engine.cursor % 4));
    assert(!memcmp(frames, raw, sizeof(raw)));
    for (U i=0; i<WINDOW*HIDDEN; ++i) arena[WIDE+i] = (float)(engine.cursor*HIDDEN + i);
    if (fault) arena[WIDE+WINDOW*HIDDEN-1] = NAN;
    ++submitted;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t queue, uint64_t timeout) {
    (void)queue; (void)timeout;
    abort();
}

static void matrix(U id, U kind, U width, U rows, U depth) {
    assert(id == engine.count && id < MATRICES);
    assert((size_t)rows*packed_row_bytes(kind, width) <= sizeof(zero) || depth > 1 || id == VOCABULARY);
    engine.matrices[engine.count++] = (Matrix){zero, kind, width, rows, depth,
                                               packed_row_bytes(kind, width)};
}

static void project(U id, U input, U output) {
    const Matrix m = engine.matrices[id];
    commands[count++] = (Command){16, m.rows, 1, 1, id, {input, output, m.width, m.rows, WINDOW, m.kind}};
}

static void operation(U op, U x, U y) {
    commands[count++] = (Command){op, x, y, 1, 0, {0}};
}

// Mixer down, the two fixed operations after it, and mixer up.
static void mixer(U index) {
    operation(0, 4, WINDOW);
    project(DOWN+index, X, Y);
    operation(1, 2, WINDOW);
    operation(4, 2, WINDOW);
    project(UP+index, X, Y);
    operation(2, 16, WINDOW);
}

static void prepare(void) {
    engine.frames = frames;
    engine.hidden = 2;
    engine.winners = 40000;
    engine.arena = arena;
    engine.props.maxMemAllocSize = SIZE_MAX;
    engine.context = ROWS;
    engine.extra = 2*SPAN;
    engine.timestamps = timestamps;
    engine.props.timestampValidBits = 32;
    // All zero codes and scales are valid packed rows.
    for (U i=0; i<2*LAYERS; ++i) matrix(DOWN+i, 66, 8192, 260, 1);
    for (U i=0; i<2*LAYERS; ++i) matrix(UP+i, 66, 256, 8192, 1);
    for (U i=0; i<3*LAYERS; ++i) matrix(SHARED+i, 66, i%3 == 2 ? 512 : 2048, i%3 == 2 ? 2048 : 512, 1);
    for (U i=0; i<30; ++i) matrix(SSM+i, 66, 4096, 2048, 1);
    matrix(QKV, 66, 2048, 12288, 1);
    matrix(BLOCK, 66, 2048, 8192, 1);
    matrix(KEY, 66, 2048, 512, 1);
    matrix(OUTPUT, 66, 4096, 2048, 1);
    matrix(SCORE, 0, 2048, 1, 1);
    matrix(ROUTER, 1, 2048, 256, 1);
    matrix(GATE_LO, 67, 2048, 512, 128);
    matrix(GATE_HI, 64, 2048, 512, 128);
    matrix(UP_LO, 67, 2048, 512, 128);
    matrix(UP_HI, 64, 2048, 512, 128);
    matrix(EXPERT_DOWN, 64, 512, 2048, 256);
    matrix(VOCABULARY, 68, 2048, 40960, 1);
    // Pooled copies of a mixer down, a mixer up and a shared projection.
    engine.pooled[DOWN+3] = pool[0];
    engine.pooled[UP+3] = pool[1];
    engine.pooled[SHARED+7] = pool[2];

    commands[count++] = (Command){EMBED, 16, WINDOW, 1, 0, {WIDE, LOOKUP}};
    for (U layer=0; layer<LAYERS; ++layer) {
        if (!layer) {
            operation(13, 4, WINDOW);
            operation(14, 64, WINDOW);
        }
        mixer(2*layer);
        if (layer < 30) {
            project(QKV, X, Y);
            commands[count++] = (Command){8, 64, 1, 1, 0, {[9]=WINDOW}};
            commands[count++] = (Command){9, 4096, 1, 1, 0,
                {2,32770,32802,64,33826,33858,33890,ARENA-WINDOW*4096,128,16,32,WINDOW}};
            operation(10, 32, WINDOW);
            project(SSM+layer, X, Y);
        } else {
            project(BLOCK, X, Y);
            project(KEY, X, Y);
            project(KEY, X, Y);
            commands[count++] = (Command){11, 18, WINDOW, 1, 0,
                {3000, 4000, 5000, 6000, 7000, 8000, KEYS, KEYS+SPAN, 256, 16, 2, 64, 0, 0, 1}};
            commands[count++] = (Command){12, 16, WINDOW, 1, 0,
                {8000, 3000, KEYS, KEYS+SPAN, 20000, 256, 16, 2, 1}};
            project(OUTPUT, X, Y);
        }
        operation(3, 64, WINDOW);
        mixer(2*layer+1);
        project(ROUTER, X, Y);
        commands[count++] = (Command){5, 1, WINDOW, 1, 0, {Y,SELECTION,0,256,8}};
        commands[count++] = (Command){GROUP, 1, 1, 1, 0, {SELECTION,layer,8*WINDOW}};
        operation(4, 16, WINDOW);
        commands[count++] = (Command){ROUTE_GU, 512, 1, 8*WINDOW, GATE_LO,
            {X,9000,2048,512,WINDOW,67,0,8,SELECTION,0,0,128,256,0,0,128,0,GATE_HI,UP_LO,UP_HI}};
        operation(6, 4, 8*WINDOW);
        operation(4, 4, 8*WINDOW);
        commands[count++] = (Command){16, 2048, 1, 8*WINDOW, EXPERT_DOWN,
            {X,9000,512,2048,WINDOW,64,0,8,SELECTION,0,1}};
        project(SHARED+3*layer, X, Y);
        project(SHARED+3*layer+1, X, Y);
        operation(6, 4, WINDOW);
        project(SHARED+3*layer+2, X, Y);
        project(SCORE, X, Y);
        operation(7, 16, WINDOW);
        commands[count++] = (Command){3, 64, WINDOW, 1, 0, {layer == LAYERS-1 ? WIDE : 0}};
    }
}

// Record in a child after `edit`. The worker exits on a malformed graph.
// Tell that exit from a crash.
#define REJECTED(edit) ({ \
    fflush(stdout); \
    const pid_t child = fork(); \
    assert(child >= 0); \
    if (!child) { \
        assert(freopen("/dev/null", "w", stderr)); \
        edit; \
        bs_record_wide(&engine, WIDE, count, commands); \
        _Exit(0); \
    } \
    int status; \
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status)); \
    assert(WEXITSTATUS(status) == EXIT_FAILURE || !WEXITSTATUS(status)); \
    WEXITSTATUS(status) == EXIT_FAILURE; })

// A window in a child that must exit.
#define MUST_FAIL(call) do { \
    fflush(stdout); \
    const pid_t child = fork(); \
    assert(child >= 0); \
    if (!child) { \
        assert(freopen("/dev/null", "w", stderr)); \
        call; \
        _Exit(0); \
    } \
    int status; \
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status)); \
    assert(WEXITSTATUS(status) == EXIT_FAILURE); \
} while (0)

static U find(U op, U skip) {
    for (U i=0; i<count; ++i) if (commands[i].op == op && !skip--) return i;
    abort();
}

static void window(void) {
    const U before = engine.cursor;
    memset(raw, (int)before, sizeof(raw));
    for (U i=0; i<=WINDOW*HIDDEN; ++i) hidden[i] = -1;
    bs_prefill_wide(&engine, raw, hidden);
    assert(engine.cursor == before+WINDOW && engine.verifying && engine.last_target == WIDE16);
    for (U i=0; i<WINDOW*HIDDEN; ++i) assert(hidden[i] == (float)(before*HIDDEN + i));
    assert(hidden[WINDOW*HIDDEN] == -1);
}

int main(void) {
    prepare();
    assert(count <= MAX_OP);
    const U dense = find(16, 0), router = find(5, 0)-1, down = find(ROUTE_GU, 0)+3;
    assert(commands[router].weight == ROUTER && commands[down].weight == EXPERT_DOWN);
    assert(!REJECTED((void)0));
    // Another width, a missing or foreign command, and the output head.
    assert(REJECTED(commands[0].y = 3) && REJECTED(commands[0].p[0] = 2));
    assert(REJECTED(commands[dense].p[4] = 3) && REJECTED(commands[dense].weight = VOCABULARY));
    assert(REJECTED(commands[dense].p[1] = X) && REJECTED(commands[dense].p[13] = 1));
    assert(REJECTED(commands[router].p[4] = 3) && REJECTED(commands[router].p[10] = 1));
    assert(REJECTED(commands[find(9, 0)].p[11] = 3) && REJECTED(commands[find(8, 0)].p[9] = 3));
    assert(REJECTED(commands[find(9, 29)].op = 10));
    assert(REJECTED(commands[find(GROUP, 0)].p[2] = 24) && REJECTED(commands[find(GROUP, 5)].p[1] = 4));
    assert(REJECTED(commands[find(GROUP, 0)].op = 1) && REJECTED(commands[find(ROUTE_GU, 39)].op = 1));
    assert(REJECTED(commands[down].z = 24) && REJECTED(commands[down].p[8] = Y));
    assert(REJECTED(commands[find(11, 0)].y = 3) && REJECTED(commands[find(12, 0)].p[8] = 0));
    assert(REJECTED(commands[find(12, 9)].op = 10));
    assert(REJECTED(commands[find(5, 0)].y = 3) && REJECTED(commands[find(6, 0)].y = 24));
    assert(REJECTED(commands[find(7, 0)].op = 15) && REJECTED(commands[find(7, 0)].op = WINNER));
    assert(REJECTED(commands[count-1].p[0] = 2) && REJECTED(commands[count-1].op = WINNER));
    assert(REJECTED(engine.context = 0) && REJECTED(engine.lists[MTP_FULL] = (void *)1));

    assert(bs_record_wide(&engine, WIDE, count, commands) == LAYERS);
    assert(recorded == 2+EXTRA && closed && engine.lists[WIDE16] && engine.dispatches[WIDE16] == count);
    for (U x=0; x<EXTRA; ++x)
        assert(extra_closed[x] == 1 && (uintptr_t)engine.lists[wide_list(1+x/2, x % 2)] == 3+x);
    assert(trace_closed && (uintptr_t)engine.lists[WIDE16_TRACE] == 2 && trace_launches == launches);
    // Two launches stand in the place of every op12.
    assert(engine.wide_hidden == WIDE && launches == count+ATTENTION_LAYERS && barriers == launches+1);
    // The scratch was allocated last, for the scores of WINDOW positions.
    assert(allocated == 48*WINDOW*2048*sizeof(float) && WIDE_ATTENTION_SCRATCH == 48*WINDOW*MAX_CONTEXT);
    U layer = 0, names[8] = {0};
    for (U i=0, n=0; i<count; ++i, ++n) {
        const Command *c = commands+i;
        const Launch *l = logs+n;
        const Matrix m = engine.matrices[c->weight];
        const U *items = engine.items + ITEM_WORDS*layer;
        // One barrier before every launch, and the parameters of the command.
        assert(l->barriers == n+1 && l->args[0] == arena && l->p == engine.wide_params + i*PARAMS);
        for (U j=0; j<PARAMS; ++j)
            if (j != 6 && j != 11 && j != 12 && j != 14 && j != 20) assert(l->p[j] == c->p[j]);
        if (c->op == 16 && !c->p[7] && m.kind == 66) {
            // Two rows per subgroup and two groups of eight positions,
            // whatever the number of rows.
            const U narrow = m.rows <= 512;
            assert(!strcmp(l->name, "dense_r2w8") && l->size == 16);
            assert(l->x == (m.rows+1)/2 && l->y == 1 && l->z == WINDOW/8);
            assert(l->p[6] == m.stride && l->p[11] == 1 && l->p[12] == 256);
            // A pooled copy, but never the signed planes of mixer up.
            const U id = c->weight;
            assert(l->args[2] == (id == DOWN+3 ? pool[0] : id == SHARED+7 ? pool[2] : zero));
            ++names[narrow];
        } else if (c->op == 16 && !c->p[7]) {
            assert(!strcmp(l->name, "router_wide") && l->size == 16 && l->args[2] == zero);
            assert(l->x == m.rows && l->y == 1 && l->z == WINDOW && l->p[6] == m.stride);
            ++names[2];
        } else if (c->op == 16) {
            assert(!strcmp(l->name, "wide_down") && l->size == 16 && l->args[2] == zero);
            assert(l->x == 2048 && l->y == 1 && l->z == WINDOW_Z && l->args[3] == items-ITEM_WORDS);
            assert(l->p[6] == 200 && l->p[11] == 256 && l->p[12] == 256 && l->p[20] == 2);
            ++names[3];
        } else if (c->op == GROUP) {
            assert(!strcmp(l->name, "expert_items") && l->size == 16 && l->args[2] == items);
            assert(l->x == 8 && l->y == 1 && l->z == 1 && l->p[2] == 8*WINDOW && l->p[20] == 2);
            ++layer;
        } else if (c->op == ROUTE_GU) {
            assert(!strcmp(l->name, "wide_gu") && l->size == 16 && l->args[6] == items-ITEM_WORDS);
            assert(l->x == 512 && l->y == 1 && l->z == WINDOW_Z);
            assert(l->p[6] == 528 && l->p[14] == 800 && l->p[20] == 2);
            for (U a=2; a<6; ++a) assert(l->args[a] == zero);
            ++names[4];
        } else if (c->op == 9) {
            assert(!strcmp(l->name, "delta16_wide") && l->size == 16);
            assert(l->x == 4096 && l->y == 1 && l->z == 1 && l->p[11] == WINDOW);
            ++names[5];
        } else if (c->op == 12) {
            // The scores of every visible position, a barrier, the values.
            const Launch *values = logs + ++n;
            assert(!strcmp(l->name, "attention_scores_wide") && l->size == 16);
            assert(l->x == (ROWS+15)/16 && l->y == WINDOW && l->z == 2);
            assert(!strcmp(values->name, "attention_values_wide") && values->size == 16);
            assert(values->x == 16 && values->y == WINDOW && values->z == 1 && values->barriers == n+1);
            assert(values->p == l->p && values->args[0] == arena);
            assert(l->args[2] == engine.wide_attention && values->args[2] == engine.wide_attention);
            ++names[7];
        } else {
            // Every other operation keeps its kernel, with WINDOW positions.
            char name[8];
            snprintf(name, sizeof(name), "op%u", c->op);
            assert(!strcmp(l->name, c->op == EMBED ? "embed" : name) && l->size == 128);
            assert(l->x == c->x && l->y == c->y && l->z == 1);
            if (c->op == EMBED) assert(l->args[2] == frames);
            ++names[6];
        }
    }
    assert(layer == LAYERS && names[2] == 2*LAYERS && names[3] == LAYERS && names[4] == LAYERS);
    assert(names[7] == ATTENTION_LAYERS && names[5] == 30 && names[0]+names[1] == 2*2*LAYERS + 3*LAYERS + 30*2 + 10*4);
    // Mixer down, shared gate and up, attention keys and values.
    assert(names[1] == 2*LAYERS + 2*LAYERS + 10*2);
    assert(REJECTED((void)0)); // One wide list.
    // Arm 1 gives the matrices of few rows one subgroup per row, arm 2
    // all of them.
    assert(swapped[1] == names[1] && swapped[2] == names[0]+names[1]);
    // The twin list: a timestamp between two barriers before every
    // command, the same launches, and a last timestamp behind a barrier.
    U at = 0, classes[WIDE_CLASSES] = {0}, shapes[SHAPES] = {0}, per_shape[SHAPES];
    uint64_t expected[WIDE_CLASSES] = {0}, shape_ticks[SHAPES] = {0}, by_shape[SHAPES];
    for (U i=0; i<count; ++i) {
        const U op = commands[i].op, weight = commands[i].weight;
        const char *want = op == 12 ? "btblbl" : "btbl";
        assert(!strncmp(events+at, want, strlen(want)));
        at += (U)strlen(want);
        const U class = op == GROUP || op == ROUTE_GU || (op == 16 && commands[i].p[7]) ? WIDE_EXPERTS :
            op == 16 ? (engine.matrices[weight].kind == 66 ? WIDE_DENSE : WIDE_ROUTER) :
            op == 11 || op == 12 ? WIDE_ATTENTION :
            op == 8 || op == 9 || op == 13 || op == 14 ? WIDE_STATE : WIDE_SMALL;
        assert(engine.wide_class[i] == class);
        classes[class] += 1 + (op == 12);
        expected[class] += i+1;
        // The finer classes: dense shapes, the shared expert after the
        // routed down of its layer, and the operation number otherwise.
        const Matrix m = engine.matrices[weight];
        const U shape = op == GROUP ? SHAPE_ITEMS : op == ROUTE_GU ? SHAPE_GU : op != 16 ? SHAPE_OP+op :
            commands[i].p[7] ? SHAPE_DOWN : m.kind != 66 ? SHAPE_ROUTER :
            weight == QKV ? SHAPE_QKV : weight < UP ? SHAPE_MIXER_DOWN : weight < SHARED ? SHAPE_MIXER_UP :
            weight < SSM ? SHAPE_SHARED : weight < QKV || weight == OUTPUT ? SHAPE_SSM : SHAPE_ATTENTION;
        assert(engine.wide_shape[i] == shape && shape < SHAPES);
        shapes[shape] += 1 + (op == 12);
        shape_ticks[shape] += i+1;
    }
    assert(shapes[SHAPE_QKV] == 30 && shapes[SHAPE_MIXER_DOWN] == 2*LAYERS && shapes[SHAPE_SHARED] == 3*LAYERS);
    assert(shapes[SHAPE_ATTENTION] == 30 && shapes[SHAPE_SSM] == 40 && !shapes[SHAPE_REST]);
    assert(shapes[SHAPE_OP+12] == 2*ATTENTION_LAYERS && shapes[SHAPE_OP+EMBED] == 1);
    assert(!strcmp(events+at, "bt") && stamps == count+1 && at+2 == traced);
    assert(classes[WIDE_DENSE] == names[0]+names[1] && classes[WIDE_ROUTER] == names[2]);
    assert(classes[WIDE_EXPERTS] == 3*LAYERS && classes[WIDE_ATTENTION] == 3*ATTENTION_LAYERS);
    assert(classes[WIDE_STATE] > names[5] && classes[WIDE_SMALL] > 0);

    // Windows run between the windows of the chosen B3 list, after the seed.
    engine.chosen = TRIPLE_NARROW_BLOCK;
    engine.lists[TRIPLE_NARROW_BLOCK] = (ze_command_list_handle_t)(uintptr_t)2;
    MUST_FAIL(bs_prefill_wide(&engine, raw, hidden));
    engine.cursor = 1;
    MUST_FAIL(bs_prefill_wide(&engine, frames, hidden));
    MUST_FAIL(bs_prefill_wide(&engine, NULL, hidden));
    MUST_FAIL(engine.chosen = KV16; bs_prefill_wide(&engine, raw, hidden));
    MUST_FAIL(engine.cursor = 2; bs_prefill_wide(&engine, raw, hidden));
    MUST_FAIL(engine.lists[WIDE16] = NULL; bs_prefill_wide(&engine, raw, hidden));
    window();
    engine.cursor = POSITION;
    window();
    assert(submitted == 2 && !profiled);
    // The profile is off by default. While it is on, a window runs the twin
    // list, commits the same rows and adds its ticks to the sums.
    uint64_t ticks[WIDE_CLASSES+1];
    U per_window[WIDE_CLASSES];
    assert(!bs_wide_profile_read(&engine, ticks, per_window));
    for (U i=0; i<=WIDE_CLASSES; ++i) assert(!ticks[i]);
    assert(!memcmp(per_window, classes, sizeof(classes)));
    MUST_FAIL(bs_wide_profile(&engine, 2));
    MUST_FAIL(bs_wide_profile(NULL, 1));
    MUST_FAIL(engine.lists[WIDE16_TRACE] = NULL; bs_wide_profile(&engine, 1));
    MUST_FAIL(engine.props.timestampValidBits = 0; bs_wide_profile(&engine, 1));
    MUST_FAIL(bs_wide_profile_read(&engine, NULL, per_window));
    bs_wide_profile(&engine, 1);
    window();
    window();
    assert(bs_wide_profile_read(&engine, ticks, per_window) == 2 && profiled == 2 && submitted == 4);
    for (U i=0; i<WIDE_CLASSES; ++i) assert(ticks[i] == 2*expected[i]);
    MUST_FAIL(bs_wide_shapes_read(&engine, NULL, per_shape));
    assert(bs_wide_shapes_read(&engine, by_shape, per_shape) == SHAPES);
    for (U i=0; i<SHAPES; ++i) assert(by_shape[i] == 2*shape_ticks[i] && per_shape[i] == shapes[i]);
    bs_wide_profile(&engine, 0);
    window();
    assert(bs_wide_profile_read(&engine, ticks, per_window) == 2 && profiled == 2 && submitted == 5);
    bs_wide_profile(&engine, 1);
    assert(!bs_wide_profile_read(&engine, ticks, per_window) && !ticks[WIDE_DENSE]);
    assert(bs_wide_shapes_read(&engine, by_shape, per_shape) == SHAPES && !by_shape[SHAPE_QKV]);
    bs_wide_profile(&engine, 0);
    // Each arm runs its own list and twin, and commits the same rows.
    MUST_FAIL(bs_wide_arm(&engine, WIDE_ARMS));
    MUST_FAIL(engine.lists[WIDE16] = NULL; bs_wide_arm(&engine, 1));
    for (U arm=1; arm<WIDE_ARMS; ++arm) {
        bs_wide_arm(&engine, arm);
        assert(wide_list(arm, 0) != WIDE16 && wide_list(arm, 1) != WIDE16_TRACE);
        window();
        bs_wide_profile(&engine, 1);
        window();
        assert(bs_wide_profile_read(&engine, ticks, per_window) == 1 && ticks[WIDE_DENSE] == expected[WIDE_DENSE]);
        bs_wide_profile(&engine, 0);
    }
    bs_wide_arm(&engine, 0);
    engine.cursor = POSITION+WINDOW;
    submitted = 2;
    // A nonfinite row is an error, and a window must fit the context.
    MUST_FAIL(fault = 1; bs_prefill_wide(&engine, raw, hidden));
    engine.cursor = ROWS-WINDOW;
    window();
    MUST_FAIL(bs_prefill_wide(&engine, raw, hidden));
    engine.cursor = ROWS-WINDOW+1;
    MUST_FAIL(bs_prefill_wide(&engine, raw, hidden));
    printf("Wide list: %u launches, %u barriers, %u dense and %u narrow projections, %u windows\n",
           launches, barriers, names[0], names[1], submitted);
    return 0;
}

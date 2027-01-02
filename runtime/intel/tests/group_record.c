// Record the wide prompt list and then the list of a prompt group in
// layer-major order (GUI-248) from one synthetic graph, lowered for 16 and
// for 128 positions, with driver stubs. Compile like wide_record.c. The
// group list must repeat the wide list command by command, on the
// grids of 128 positions, with rows above the base arena.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

enum { DOWN = 0, UP = 80, SHARED = 160, SSM = 280, QKV = 310, BLOCK, KEY, OUTPUT, SCORE, ROUTER,
       GATE_LO, GATE_HI, UP_LO, UP_HI, EXPERT_DOWN, MATRICES,
       ROWS = 1256, SPAN = ROWS*256, KEYS = ARENA, X = 2000000, Y = 3000000, SELECTION = 4000000,
       // The rows of a window. Those of a group, its inputs, outputs,
       // recurrence steps and selection lie behind the caches.
       WIDE = 1000000, HIGH = ARENA+2*SPAN, GX = HIGH+GROUP_WIDTH*(HIDDEN+2048), GY = GX+GROUP_WIDTH*8192,
       STEPS = GY+GROUP_WIDTH*12288, CHOICE = STEPS+GROUP_WIDTH*4096, TOP = CHOICE+8*GROUP_WIDTH,
       LISTS_MADE = 4, LOGS = 2*MAX_OP };
static Engine engine;
static unsigned char frames[WINDOW*FRAME], raw[GROUP_WIDTH*FRAME], zero[12288*1312];
static float *arena, hidden[GROUP_WIDTH*HIDDEN+1];
static Command commands[2][MAX_OP];
static U count[2], created, recorded, submitted, profiled, fault;
static uint64_t timestamps[MAX_OP+1];
static size_t allocated;

typedef struct {
    char name[32];
    U size;
    void *args[7];
} Kernel;
static Kernel kernels[KERNELS+1];

typedef struct {
    const char *name;
    U size, barriers, stamps, x, y, z;
    const U *p;
    void *args[7];
} Launch;
// The launches of every list, with the barriers and timestamps before each.
static Launch logs[LISTS_MADE][LOGS];
static U launches[LISTS_MADE], barriers[LISTS_MADE], stamps[LISTS_MADE], closed[LISTS_MADE];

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

static U index_of(ze_command_list_handle_t list) {
    const U x = (U)(uintptr_t)list-1;
    assert(x < recorded && !closed[x]);
    return x;
}

ze_result_t zeCommandListCreate(ze_context_handle_t ctx, ze_device_handle_t dev,
                                const ze_command_list_desc_t *desc, ze_command_list_handle_t *list) {
    assert(!ctx && !dev && desc->commandQueueGroupOrdinal == engine.ordinal && recorded < LISTS_MADE);
    *list = (ze_command_list_handle_t)(uintptr_t)++recorded;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t list, ze_event_handle_t event,
                                      U waits, ze_event_handle_t *wait) {
    assert(!event && !waits && !wait);
    ++barriers[index_of(list)];
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t list, uint64_t *dst,
                 ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    const U x = index_of(list);
    assert(!event && !waits && !wait && dst == timestamps + stamps[x]++);
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t handle,
                  const ze_group_count_t *groups, ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    const U x = index_of(list);
    const Kernel *k = (const Kernel *)handle;
    assert(!event && !waits && !wait && launches[x] < LOGS);
    Launch *l = logs[x] + launches[x]++;
    *l = (Launch){k->name, k->size, barriers[x], stamps[x], groups->groupCountX, groups->groupCountY,
                  groups->groupCountZ, k->args[1], {0}};
    memcpy(l->args, k->args, sizeof(l->args));
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListClose(ze_command_list_handle_t list) {
    closed[index_of(list)] = 1;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, ze_device_mem_alloc_desc_t const *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    assert(!ctx && !dev && device && host && bytes && alignment >= 64);
    assert(!posix_memalign(ptr, alignment, bytes));
    allocated += bytes;
    return ZE_RESULT_SUCCESS;
}

// A group reads its own frames and the cursor, and leaves 128 hidden rows
// where the group program keeps them.
ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t queue, U n,
                                              ze_command_list_handle_t *lists, ze_fence_handle_t fence) {
    assert(queue == engine.queue && n == 1 && !fence &&
           *lists == engine.lists[engine.group_profile ? GROUP128_TRACE : GROUP128]);
    // Command i takes i+1 ticks of a 32-bit clock that wraps on the way.
    if (engine.group_profile) {
        uint64_t tick = 0xffffff00u;
        for (U i=0; i<=count[1]; tick += ++i) timestamps[i] = tick & 0xffffffffu;
        ++profiled;
    }
    assert(arena[0] == (float)engine.cursor && arena[1] == (float)(engine.cursor % 4));
    assert(!memcmp(engine.group_frames, raw, sizeof(raw)) && engine.group_frames != frames);
    for (U i=0; i<GROUP_WIDTH*HIDDEN; ++i) arena[HIGH+i] = (float)(engine.cursor*HIDDEN + i);
    if (fault) arena[HIGH+GROUP_WIDTH*HIDDEN-1] = NAN;
    ++submitted;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t queue, uint64_t timeout) {
    (void)queue; (void)timeout;
    abort();
}

static void matrix(U id, U kind, U width, U rows, U depth) {
    assert(id == engine.count && id < MATRICES);
    engine.matrices[engine.count++] = (Matrix){zero, kind, width, rows, depth,
                                               packed_row_bytes(kind, width)};
}

// The graph of wide_record.c for `w` positions, with its rows at `rows`,
// the steps of a recurrence at `steps`, and inputs, outputs and selection
// at `gx`, `gy` and `choice`.
static Command *out;
static U n, w, gx, gy;

static void project(U id, U input, U output) {
    const Matrix m = engine.matrices[id];
    out[n++] = (Command){16, m.rows, 1, 1, id, {input == X ? gx : input, output == Y ? gy : output,
                                                m.width, m.rows, w, m.kind}};
}

static void operation(U op, U x, U y) {
    out[n++] = (Command){op, x, y, 1, 0, {0}};
}

static void mixer(U index) {
    operation(0, 4, w);
    project(DOWN+index, X, Y);
    operation(1, 2, w);
    operation(4, 2, w);
    project(UP+index, X, Y);
    operation(2, 16, w);
}

static U graph(Command *to, U width, U rows, U steps, U x, U y, U choice) {
    out = to;
    n = 0;
    w = width;
    gx = x;
    gy = y;
    out[n++] = (Command){EMBED, 16, w, 1, 0, {rows, rows+w*HIDDEN}};
    for (U layer=0; layer<LAYERS; ++layer) {
        if (!layer) {
            operation(13, 4, w);
            operation(14, 64, w);
        }
        mixer(2*layer);
        if (layer < 30) {
            project(QKV, X, Y);
            out[n++] = (Command){8, 64, 1, 1, 0, {[9]=w}};
            out[n++] = (Command){9, 4096, 1, 1, 0,
                {gx,gy,gy+w*64,64,33826,33858,33890,steps,128,16,32,w}};
            operation(10, 32, w);
            project(SSM+layer, X, Y);
        } else {
            project(BLOCK, X, Y);
            project(KEY, X, Y);
            project(KEY, X, Y);
            out[n++] = (Command){11, 18, w, 1, 0,
                {3000, 4000, 5000, 6000, 7000, 8000, KEYS, KEYS+SPAN, 256, 16, 2, 64, 0, 0, 1}};
            out[n++] = (Command){12, 16, w, 1, 0, {8000, 3000, KEYS, KEYS+SPAN, 20000, 256, 16, 2, 1}};
            project(OUTPUT, X, Y);
        }
        operation(3, 64, w);
        mixer(2*layer+1);
        project(ROUTER, X, Y);
        out[n++] = (Command){5, 1, w, 1, 0, {gy,choice,0,256,8}};
        out[n++] = (Command){GROUP, 1, 1, 1, 0, {choice,layer,8*w}};
        operation(4, 16, w);
        out[n++] = (Command){ROUTE_GU, 512, 1, 8*w, GATE_LO,
            {gx,9000,2048,512,w,67,0,8,choice,0,0,128,256,0,0,128,0,GATE_HI,UP_LO,UP_HI}};
        operation(6, 4, 8*w);
        operation(4, 4, 8*w);
        out[n++] = (Command){16, 2048, 1, 8*w, EXPERT_DOWN, {gx,9000,512,2048,w,64,0,8,choice,0,1}};
        project(SHARED+3*layer, X, Y);
        project(SHARED+3*layer+1, X, Y);
        operation(6, 4, w);
        project(SHARED+3*layer+2, X, Y);
        project(SCORE, X, Y);
        operation(7, 16, w);
        out[n++] = (Command){3, 64, w, 1, 0, {layer == LAYERS-1 ? rows : 0}};
    }
    assert(n <= MAX_OP);
    return n;
}

static void prepare(void) {
    arena = calloc(TOP, sizeof(float));
    assert(arena);
    engine.frames = frames;
    engine.hidden = 2;
    engine.winners = 40000;
    engine.arena = arena;
    engine.props.maxMemAllocSize = SIZE_MAX;
    engine.context = ROWS;
    engine.extra = TOP-ARENA;
    engine.timestamps = timestamps;
    engine.props.timestampValidBits = 32;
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
    count[0] = graph(commands[0], WINDOW, WIDE, ARENA-WINDOW*4096, X, Y, SELECTION);
    count[1] = graph(commands[1], GROUP_WIDTH, HIGH, STEPS, GX, GY, CHOICE);
}

// A call in a child that must exit with the failure of the worker.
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
    for (U i=0; i<count[1]; ++i) if (commands[1][i].op == op && !skip--) return i;
    abort();
}

static void group(void) {
    const U before = engine.cursor;
    memset(raw, (int)before, sizeof(raw));
    for (U i=0; i<=GROUP_WIDTH*HIDDEN; ++i) hidden[i] = -1;
    bs_prefill_group(&engine, raw, hidden);
    assert(engine.cursor == before+GROUP_WIDTH && engine.verifying && engine.last_target == GROUP128);
    for (U i=0; i<GROUP_WIDTH*HIDDEN; ++i) assert(hidden[i] == (float)(before*HIDDEN + i));
    assert(hidden[GROUP_WIDTH*HIDDEN] == -1);
}

int main(void) {
    prepare();
    Command *g = commands[1];
    assert(count[0] == count[1]);
    // No group list before the wide list, and no group without the list.
    MUST_FAIL(bs_record_group(&engine, HIGH, count[1], g));
    assert(bs_record_wide(&engine, WIDE, count[0], commands[0]) == LAYERS);
    MUST_FAIL(bs_prefill_group(&engine, raw, hidden));
    MUST_FAIL(bs_group_profile(&engine, 1));
    // Another width or program, and rows beyond the arena.
    MUST_FAIL(bs_record_group(&engine, WIDE, count[0], commands[0]));
    MUST_FAIL(bs_record_group(&engine, HIGH, count[1]-1, g));
    MUST_FAIL((g[0].y = 16, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(9, 3)].p[11] = 16, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(9, 3)].p[7] = TOP-GROUP_WIDTH*4096+1, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(8, 0)].p[9] = 16, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(GROUP, 0)].p[2] = 8*16, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(ROUTE_GU, 0)].z = 8*16, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(12, 0)].y = 16, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((g[find(7, 0)].op = 6, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL((engine.extra -= 1, bs_record_group(&engine, HIGH, count[1], g)));
    MUST_FAIL(bs_record_group(&engine, HIGH+1, count[1], g));

    const size_t before = allocated;
    assert(bs_record_group(&engine, HIGH, count[1], g) == LAYERS && recorded == LISTS_MADE);
    MUST_FAIL(bs_record_group(&engine, HIGH, count[1], g)); // One group list.
    const U list = LISTS_MADE-2, twin = LISTS_MADE-1, c = count[1];
    assert((uintptr_t)engine.lists[GROUP128] == list+1 && (uintptr_t)engine.lists[GROUP128_TRACE] == twin+1);
    assert(closed[list] && closed[twin] && engine.dispatches[GROUP128] == c && engine.group_hidden == HIGH);
    // Parameters with seven more launches per recurrence, the items of
    // 1,024 slots per layer, 48 rows of scores per position, 128 frames.
    assert(allocated-before == (c+1+30*8)*PARAMS*sizeof(U) + LAYERS*4*8*128*sizeof(U) +
           (size_t)48*128*2048*sizeof(float) + 128*FRAME);
    assert(GROUP_ATTENTION_SCRATCH == 48*GROUP_WIDTH*MAX_CONTEXT);
    // Two launches for every op12 and eight for every recurrence, each
    // behind its own barrier, and a last barrier.
    assert(launches[list] == c+ATTENTION_LAYERS+30*7 && barriers[list] == launches[list]+1 && !stamps[list]);
    assert(launches[twin] == launches[list] && stamps[twin] == c+1 && barriers[twin] == launches[list]+c+1);
    U at = 0, layer = 0, deltas = 0, per_shape[SHAPES] = {0};
    const Launch *wide = logs[0];
    for (U i=0, k=0; i<c; ++i, ++at, ++k) {
        const Command *cmd = g+i;
        const Launch *l = logs[list]+at, *old = wide+k;
        const Matrix m = engine.matrices[cmd->weight];
        const U *items = engine.group_items + 4*8*128*layer;
        const U first = at;
        assert(l->barriers == at+1 && l->args[0] == arena && l->p == engine.group_params + i*PARAMS);
        for (U j=0; j<PARAMS; ++j)
            if (j != 6 && j != 11 && j != 12 && j != 14 && j != 20) assert(l->p[j] == cmd->p[j]);
        // The kernel and the group size of the wide list, but for attention
        // and for the dense kernel of few rows, which a group does not need.
        const int dense = cmd->op == 16 && !cmd->p[7] && m.kind == 66;
        if (dense && m.rows <= 512) assert(!strcmp(old->name, "dense_w8") && old->x == m.rows && old->z == 2);
        else if (cmd->op != 12)
            assert(l->name == old->name && l->size == old->size && l->x == (cmd->op == GROUP ? 64 : old->x));
        if (cmd->op == 16 && !cmd->p[7] && m.kind == 66) {
            assert(!strcmp(l->name, "dense_r2w8") && l->x == (m.rows+1)/2 && l->y == 1 && l->z == 16);
        } else if (cmd->op == 16 && !cmd->p[7]) {
            assert(!strcmp(l->name, "router_wide") && l->y == 1 && l->z == 128 && l->p[4] == 128);
        } else if (cmd->op == 16) {
            assert(!strcmp(l->name, "wide_down") && l->z == WINDOW_Z && l->args[3] == items-4*8*128);
            assert(l->p[4] == 128 && l->p[20] == 2);
        } else if (cmd->op == GROUP) {
            assert(!strcmp(l->name, "expert_items") && l->args[2] == items && l->p[2] == 1024 && l->p[20] == 2);
            ++layer;
        } else if (cmd->op == ROUTE_GU) {
            assert(!strcmp(l->name, "wide_gu") && l->z == WINDOW_Z && l->args[6] == items-4*8*128);
            assert(l->p[4] == 128 && l->p[20] == 2);
        } else if (cmd->op == 9) {
            // Eight launches of 16 steps, each on the next 16 positions.
            for (U part=0; part<8; ++part, ++at) {
                const Launch *d = logs[list]+at;
                const U *p = d->p;
                assert(!strcmp(d->name, "delta16_wide") && d->x == 4096 && d->y == 1 && d->z == 1);
                assert(d->barriers == at+1 && p[11] == 16 && p[0] == cmd->p[0]+part*16*8192);
                assert(p[1] == cmd->p[1]+part*16*64 && p[2] == cmd->p[2]+part*16*64);
                assert(p[7] == cmd->p[7]+part*16*4096 && p[3] == 64 && p[6] == cmd->p[6]);
                if (part) assert(p == engine.group_params + (c+1+deltas*8+part)*PARAMS);
            }
            --at;
            ++deltas;
        } else if (cmd->op == 12) {
            const Launch *values = logs[list] + ++at;
            assert(!strcmp(l->name, "attention_scores_group") && l->size == 16);
            assert(l->x == (ROWS+15)/16 && l->y == 128 && l->z == 2);
            assert(!strcmp(values->name, "attention_values_group") && values->size == 16);
            assert(values->x == 16 && values->y == 128 && values->z == 1 && values->barriers == at+1);
            assert(values->p == l->p && l->args[2] == engine.group_attention && values->args[2] == l->args[2]);
            assert(engine.group_attention != engine.wide_attention);
            ++k;
        } else {
            assert(l->y == cmd->y && l->z == 1);
            if (cmd->op == EMBED) assert(l->args[2] == engine.group_frames);
        }
        // The twin: the same launches, and one timestamp before the command.
        for (U j=first; j<=at; ++j) {
            const Launch *t = logs[twin]+j;
            assert(t->name == logs[list][j].name && t->p == logs[list][j].p && t->stamps == i+1);
            assert(t->x == logs[list][j].x && t->y == logs[list][j].y && t->z == logs[list][j].z);
            assert(!memcmp(t->args, logs[list][j].args, sizeof(t->args)) && t->barriers == j+i+2);
        }
        per_shape[engine.wide_shape[i]] += at-first+1;
    }
    assert(at == launches[list] && layer == LAYERS && deltas == 30);
    assert(!memcmp(per_shape, engine.group_launches, sizeof(per_shape)) && per_shape[SHAPE_OP+9] == 240);

    // The item limit reaches the grouping launches of both lists through
    // their parameters, and nothing else.
    MUST_FAIL(bs_item_members(&engine, 5));
    for (U most=4; most<=8; most+=4) {
        bs_item_members(&engine, most);
        U found = 0;
        for (U i=0; i<c; ++i) {
            const U is_items = g[i].op == GROUP, want = is_items && most == 4 ? 4 : 0;
            found += is_items;
            assert(!is_items || (engine.group_params[i*PARAMS+3] == want && engine.wide_params[i*PARAMS+3] == want));
            assert(!is_items || engine.group_params[i*PARAMS+2] == 1024);
        }
        assert(found == LAYERS);
    }

    // Groups commit 128 rows, copy 128 frames and leave the wide list alone.
    engine.chosen = TRIPLE_BASE;
    MUST_FAIL(group()); // Nothing precedes position 0.
    engine.cursor = 1;
    group();
    group();
    assert(submitted == 2 && engine.cursor == 257);
    uint64_t ticks[SHAPES+1];
    U per_group[SHAPES];
    bs_group_profile(&engine, 1);
    group();
    bs_group_profile(&engine, 0);
    group();
    assert(bs_group_profile_read(&engine, ticks, per_group) == 1 && profiled == 1 && submitted == 4);
    assert(!memcmp(per_group, per_shape, sizeof(per_shape)));
    uint64_t expected[SHAPES] = {0}, sum = 0;
    for (U i=0; i<c; ++i) expected[engine.wide_shape[i]] += i+1;
    assert(!memcmp(ticks, expected, sizeof(expected)));
    for (U i=0; i<SHAPES; ++i) sum += ticks[i];
    assert(sum == (uint64_t)c*(c+1)/2);
    // The last group that fits, a nonfinite row, and frames of the engine.
    engine.cursor = ROWS-GROUP_WIDTH;
    group();
    engine.cursor = ROWS-GROUP_WIDTH+1;
    MUST_FAIL(group());
    engine.cursor = 1;
    fault = 1;
    MUST_FAIL(group());
    MUST_FAIL(bs_prefill_group(&engine, frames, hidden));
    printf("Group list: %u launches for %u commands, %u barriers, twin of %u timestamps\n",
           launches[list], c, barriers[list], stamps[twin]);
    return 0;
}

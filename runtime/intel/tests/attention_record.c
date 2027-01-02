// Record the narrow and the attention list of one synthetic B3 graph with
// driver stubs. Compile like down_record.c. The attention list must be the
// narrow list with attention_scores, a barrier and attention_values in the
// place of every op12, in the list and in its headless twin. Needs about
// 700 MB for the pools.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

enum { DOWN = 0, UP = 81, SHARED = 162, SSM = 282, QKV = 312, BLOCK, OTHER, SCORE, ROUTER,
       GATE_LO, GATE_HI, UP_LO, UP_HI, EXPERT_DOWN, MATRICES, X = 2, Y = 100000,
       ROWS = 1256, KEYS = ARENA, SPAN = ROWS*256, LOGS = 4 };
static Engine engine;
static U params[ALL_LISTS*MAX_OP*PARAMS], routes[ROUTE_WORDS];
static unsigned char raw[4*FRAME], zero[12288*1312];
static float arena[16];
static Command commands[MAX_OP];
static U count, keep, created, recorded;
static size_t scratch_bytes;

typedef struct {
    char name[32];
    U size;
    void *args[7];
} Kernel;
static Kernel kernels[KERNELS+1];

typedef struct {
    const char *name;
    U size, barriers, x, y, z, p[PARAMS];
    void *args[7];
} Launch;
// One log per command list, in the order of creation.
static Launch logs[LOGS][MAX_OP];
static U launches[LOGS], barriers[LOGS], closed[LOGS];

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
    assert(!ctx && !dev && desc->commandQueueGroupOrdinal == engine.ordinal && recorded < LOGS);
    *list = (ze_command_list_handle_t)(uintptr_t)++recorded;
    return ZE_RESULT_SUCCESS;
}

static U log_of(ze_command_list_handle_t list) {
    const uintptr_t id = (uintptr_t)list;
    assert(id && id <= recorded && !closed[id-1]);
    return (U)id-1;
}

ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t list, ze_event_handle_t event,
                                      U waits, ze_event_handle_t *wait) {
    assert(!event && !waits && !wait);
    ++barriers[log_of(list)];
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t list, uint64_t *dst,
                 ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    (void)list; (void)dst; (void)event; (void)waits; (void)wait;
    abort();
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t handle,
                  const ze_group_count_t *groups, ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    assert(!event && !waits && !wait);
    const U at = log_of(list);
    assert(launches[at] < MAX_OP);
    const Kernel *k = (const Kernel *)handle;
    Launch *l = logs[at] + launches[at]++;
    *l = (Launch){k->name, k->size, barriers[at], groups->groupCountX, groups->groupCountY,
                  groups->groupCountZ, {0}, {0}};
    memcpy(l->args, k->args, sizeof(l->args));
    // Parameter rows are list-local, so keep the words they point to.
    memcpy(l->p, k->args[1], sizeof(l->p));
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListClose(ze_command_list_handle_t list) {
    closed[log_of(list)] = 1;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, const ze_device_mem_alloc_desc_t *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    assert(!ctx && !dev && device && host && bytes && alignment >= 64);
    assert(!posix_memalign(ptr, alignment, bytes));
    scratch_bytes = bytes;
    return ZE_RESULT_SUCCESS;
}

static void matrix(U id, U kind, U width, U rows, U depth) {
    assert(id == engine.count && id < MATRICES);
    assert((size_t)rows*packed_row_bytes(kind, width) <= sizeof(zero) || depth > 1);
    engine.matrices[engine.count++] = (Matrix){zero, kind, width, rows, depth,
                                               packed_row_bytes(kind, width)};
}

static void project(U id, U out, U tag, U join) {
    const Matrix m = engine.matrices[id];
    commands[count++] = (Command){16, m.rows, 1, 1, id,
        {X, out, m.width, m.rows, 3, m.kind, [29]=join, [30]=tag}};
}

// The KV append and the attention of one layer, on FP16 caches that hold
// ROWS positions each. Every layer gets its own parameters.
static void attention(U layer) {
    commands[count++] = (Command){11, 18, 3, 1, 0,
        {3000, 4000, 5000, 6000, 7000, 8000, KEYS, KEYS+SPAN, 256, 16, 2, 64, 0, 0, 1}};
    commands[count++] = (Command){12, 16, 3, 1, 0,
        {8000, 3000, KEYS, KEYS+SPAN, 20000+layer, 256, 16, 2, 1}};
}

// Mixer down, the two fixed operations after it, and mixer up.
static void mixer(U index) {
    project(DOWN+index, Y, 0, 0);
    commands[count++] = (Command){1, 2, 3, 1, 0, {0}};
    commands[count++] = (Command){4, 2, 3, 1, 0, {0}};
    project(UP+index, Y, 0, 0);
}

static void prepare(void) {
    engine.params = params;
    engine.frames = raw;
    engine.routes = routes;
    engine.hidden = 2;
    engine.winners = 40000;
    engine.arena = arena;
    engine.props.maxMemAllocSize = SIZE_MAX;
    engine.context = ROWS;
    engine.extra = 2*SPAN;
    // All zero codes and scales are valid packed rows.
    for (U i=0; i<2*LAYERS+1; ++i) matrix(DOWN+i, 66, 8192, i == 2*LAYERS ? 256 : 260, 1);
    for (U i=0; i<2*LAYERS+1; ++i) matrix(UP+i, 66, 256, 8192, 1);
    for (U i=0; i<3*LAYERS; ++i) matrix(SHARED+i, 66, i%3 == 2 ? 512 : 2048, i%3 == 2 ? 2048 : 512, 1);
    for (U i=0; i<30; ++i) matrix(SSM+i, 66, 4096, 2048, 1);
    matrix(QKV, 66, 2048, 12288, 1);
    matrix(BLOCK, 66, 2048, 8192, 1);
    matrix(OTHER, 66, 512, 2048, 1);
    matrix(SCORE, 0, 2048, 1, 1);
    matrix(ROUTER, 1, 2048, 256, 1);
    matrix(GATE_LO, 67, 2048, 512, 128);
    matrix(GATE_HI, 64, 2048, 512, 128);
    matrix(UP_LO, 67, 2048, 512, 128);
    matrix(UP_HI, 64, 2048, 512, 128);
    matrix(EXPERT_DOWN, 64, 512, 2048, 256);

    commands[count++] = (Command){EMBED, 16, 3, 1, 0, {2}};
    for (U i=0; i<30; ++i)
        commands[count++] = (Command){9, 4096, 1, 1, 0,
            {2,32770,32802,64,33026,33058,33090,ARENA-3*4096,128,16,32,3}};
    for (U layer=0; layer<LAYERS; ++layer) {
        mixer(2*layer);
        if (layer % 4 == 3) attention(layer);
        if (layer < 30) {
            project(QKV, Y, 0, 0);
            project(SSM+layer, Y, 2, 0);
        }
        mixer(2*layer+1);
        project(SCORE, Y, 0, 0);
        project(ROUTER, Y, 0, 0);
        commands[count++] = (Command){5, 1, 3, 1, 0, {0,64,0,256,8}};
        commands[count++] = (Command){GROUP, 1, 1, 1, 0, {64,layer,24}};
        commands[count++] = (Command){ROUTE_GU, 512, 1, 24, GATE_LO,
            {2,9000,2048,512,3,67,0,8,64,0,0,128,256,0,0,128,0,GATE_HI,UP_LO,UP_HI}};
        commands[count++] = (Command){16, 2048, 1, 24, EXPERT_DOWN, {2,9000,512,2048,3,64,0,8,64,0,1}};
        // The shared up projection joins the level of the shared gate.
        project(SHARED+3*layer, Y, 1, 0);
        project(SHARED+3*layer+1, 2*Y, 1, 1);
        project(SHARED+3*layer+2, Y, 1, 0);
    }
    // The last injection. The output head after it can be skipped.
    commands[count++] = (Command){3, 64, 3, 1, 0, {2}};
    keep = count;
    mixer(2*LAYERS);
    for (U i=0; i<12; ++i) project(BLOCK, Y, 0, 0);
    for (U i=0; i<61; ++i) project(OTHER, Y, 0, 0);
    commands[count++] = (Command){WINNER, 1, 3, 1, 0, {40000}};
}

// Record `variant` with a headless twin in a child after changing the
// operation of one command. The worker exits on a malformed graph. Tell
// that exit from a crash.
static int rejected(U variant, U index, U op) {
    fflush(stdout);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        assert(freopen("/dev/null", "w", stderr));
        if (index < count) commands[index].op = op;
        bs_record_prefill(&engine, variant, keep, count, commands);
        _Exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status));
    assert(WEXITSTATUS(status) == EXIT_FAILURE || !WEXITSTATUS(status));
    return WEXITSTATUS(status) == EXIT_FAILURE;
}

// Compare a recorded list with the narrow one. `n` launches of the narrow
// list are covered. Returns the number of attention layers.
static U compare(U at, U narrow, U n) {
    U found = 0, j = 0;
    for (U i=0; i<launches[at]; ++i) {
        const Launch *l = logs[at]+i, *old = logs[narrow]+j++;
        assert(j <= n && l->args[0] == arena);
        if (strcmp(old->name, "op12")) {
            // Every other launch is the narrow list, unchanged and in order.
            assert(!strcmp(l->name, old->name) && l->size == old->size);
            assert(l->x == old->x && l->y == old->y && l->z == old->z);
            assert(l->barriers == old->barriers + found);
            assert(!memcmp(l->p, old->p, sizeof(l->p)));
            for (U a=2; a<7; ++a) assert(l->args[a] == old->args[a]);
            continue;
        }
        // One subgroup per 16 positions, position of the block and KV head,
        // a barrier, then eight subgroups per KV head and position.
        assert(i+1 < launches[at] && old->size == 128 && old->x == 16 && old->y == 3 && old->z == 1);
        const Launch *values = l+1;
        assert(!strcmp(l->name, "attention_scores") && !strcmp(values->name, "attention_values"));
        assert(l->size == 16 && l->x == (ROWS+15)/16 && l->y == 3 && l->z == 2);
        assert(values->size == 16 && values->x == 16 && values->y == 3 && values->z == 1);
        assert(l->barriers == old->barriers + found && values->barriers == l->barriers+1);
        // Both read the parameters of op12 and the scratch outside the arena.
        assert(l->args[1] == values->args[1] && l->args[2] == engine.attention);
        assert(values->args[2] == engine.attention);
        assert(!memcmp(l->p, old->p, sizeof(l->p)) && !memcmp(values->p, old->p, sizeof(l->p)));
        assert(l->p[4] == 20003+4*found && l->p[8] == 1);
        ++found;
        ++i;
    }
    assert(j == n);
    return found;
}

int main(void) {
    prepare();
    U first = 0;
    while (commands[first].op != 12) ++first;
    // A list without one of its attention layers is not an attention list.
    assert(rejected(TRIPLE_ATTENTION, first, 13) && !rejected(TRIPLE_NARROW_BLOCK, first, 13));
    assert(!rejected(TRIPLE_ATTENTION, count, 0));

    assert(bs_record_prefill(&engine, TRIPLE_NARROW_BLOCK, keep, count, commands) == LAYERS);
    assert(!engine.attention && recorded == 2 && closed[0] && closed[1]);
    assert(launches[0] == count && launches[1] == keep);
    assert(engine.headless_base == TRIPLE_NARROW_BLOCK && engine.dispatches[HEADLESS] == keep);
    assert(bs_record_prefill(&engine, TRIPLE_ATTENTION, keep, count, commands) == LAYERS);
    assert(engine.attention && (void *)engine.attention != (void *)arena);
    assert(scratch_bytes == 144*2048*sizeof(float) && ATTENTION_SCRATCH == 144*MAX_CONTEXT);
    assert(recorded == 4 && closed[2] && closed[3]);
    // Both twins stay, and the first one keeps its base.
    assert((uintptr_t)engine.lists[HEADLESS] == 2 && (uintptr_t)engine.lists[HEADLESS_ATTENTION] == 4);
    assert(engine.headless_base == TRIPLE_NARROW_BLOCK);
    assert(engine.dispatches[TRIPLE_ATTENTION] == count && engine.dispatches[HEADLESS_ATTENTION] == keep);
    // One twin per list.
    assert(rejected(TRIPLE_ATTENTION, count, 0) && rejected(TRIPLE_NARROW_BLOCK, count, 0));

    assert(launches[2] == count+ATTENTION_LAYERS && barriers[2] == barriers[0]+ATTENTION_LAYERS);
    assert(launches[3] == keep+ATTENTION_LAYERS && barriers[3] == barriers[1]+ATTENTION_LAYERS);
    assert(compare(2, 0, count) == ATTENTION_LAYERS && compare(3, 1, keep) == ATTENTION_LAYERS);
    // The twin is the start of its list.
    for (U i=0; i<launches[3]; ++i) {
        const Launch *l = logs[3]+i, *full = logs[2]+i;
        assert(!strcmp(l->name, full->name) && l->x == full->x && l->y == full->y && l->z == full->z);
        assert(l->args[1] == full->args[1] && l->args[2] == full->args[2]);
    }
    // TG64 needs five subgroups per position of the block and KV head.
    engine.context = 0;
    assert(attention_grid(&engine, 3).groupCountX == 5);
    engine.context = 2048;
    assert(attention_grid(&engine, 3).groupCountX == 128);
    printf("Attention list: %u launches, %u attention layers, %u barriers, twin of %u\n",
           launches[2], ATTENTION_LAYERS, barriers[2], launches[3]);
    return 0;
}

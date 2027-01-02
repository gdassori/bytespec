// Record the narrow and the prefetch list of one synthetic B3 graph with
// driver stubs. Compile like down_record.c. The prefetch list must be the
// narrow list plus one launch beside every mixer down, on the pooled
// matrix that the next mixer up reads. Needs about 700 MB for the pools.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

enum { DOWN = 0, UP = 81, SHARED = 162, SSM = 282, QKV = 312, BLOCK, OTHER, SCORE, ROUTER,
       GATE_LO, GATE_HI, UP_LO, UP_HI, EXPERT_DOWN, MATRICES, X = 2, Y = 100000 };
static Engine engine;
static U params[ALL_LISTS*MAX_OP*PARAMS], routes[ROUTE_WORDS];
static unsigned char raw[4*FRAME], zero[12288*1312];
static float arena[16];
static Command commands[MAX_OP];
static U count, recording, barriers, created;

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
static Launch logs[2][MAX_OP];
static U launches[2];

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
    barriers = 0;
    *list = (ze_command_list_handle_t)(uintptr_t)recording;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t list, ze_event_handle_t event,
                                      U waits, ze_event_handle_t *wait) {
    assert((uintptr_t)list == recording && !event && !waits && !wait);
    ++barriers;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t list, uint64_t *dst,
                 ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    (void)list; (void)dst; (void)event; (void)waits; (void)wait;
    abort();
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t handle,
                  const ze_group_count_t *groups, ze_event_handle_t event, U waits, ze_event_handle_t *wait) {
    assert((uintptr_t)list == recording && !event && !waits && !wait);
    const U arm = recording == TRIPLE_PREFETCH;
    assert(launches[arm] < MAX_OP);
    const Kernel *k = (const Kernel *)handle;
    Launch *l = logs[arm] + launches[arm]++;
    *l = (Launch){k->name, k->size, barriers, groups->groupCountX, groups->groupCountY,
                  groups->groupCountZ, {0}, {0}};
    memcpy(l->args, k->args, sizeof(l->args));
    // Parameter rows are list-local, so keep the words they point to.
    memcpy(l->p, k->args[1], sizeof(l->p));
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListClose(ze_command_list_handle_t list) {
    assert((uintptr_t)list == recording);
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, const ze_device_mem_alloc_desc_t *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    assert(!ctx && !dev && device && host && bytes && alignment >= 64);
    assert(!posix_memalign(ptr, alignment, bytes));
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
    mixer(2*LAYERS);
    for (U i=0; i<12; ++i) project(BLOCK, Y, 0, 0);
    for (U i=0; i<61; ++i) project(OTHER, Y, 0, 0);
    commands[count++] = (Command){WINNER, 1, 3, 1, 0, {40000}};
}

static void record(U variant) {
    recording = variant;
    assert(bs_record(&engine, variant, count, commands) == LAYERS);
}

// Record `variant` in a child after changing the operation of one command.
// The worker exits on a malformed graph. Tell that exit from a crash.
static int rejected(U variant, U index, U op) {
    fflush(stdout);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        assert(freopen("/dev/null", "w", stderr));
        commands[index].op = op;
        record(variant);
        _Exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status));
    assert(WEXITSTATUS(status) == EXIT_FAILURE || !WEXITSTATUS(status));
    return WEXITSTATUS(status) == EXIT_FAILURE;
}

int main(void) {
    prepare();
    const U first = 31; // The first mixer down follows EMBED and 30 recurrences.
    assert(commands[first].weight == DOWN && commands[first+3].weight == UP);
    // Another operation between a mixer down and its mixer up stops the
    // prefetch list. The narrow list does not depend on that order.
    assert(rejected(TRIPLE_PREFETCH, first+1, 4) && rejected(TRIPLE_PREFETCH, first+2, 1));
    assert(!rejected(TRIPLE_NARROW_BLOCK, first+1, 4) && !rejected(TRIPLE_NARROW_BLOCK, first+2, 1));
    assert(!rejected(TRIPLE_PREFETCH, first+1, 1));

    record(TRIPLE_NARROW_BLOCK);
    assert(!engine.prefetch_sink && launches[0] == count && barriers == count+1-LAYERS);
    const U narrow_barriers = barriers;
    record(TRIPLE_PREFETCH);
    assert(engine.prefetch_sink && (void *)engine.prefetch_sink != (void *)arena);
    assert(launches[1] == count+2*LAYERS+1 && barriers == narrow_barriers);
    assert(engine.dispatches[TRIPLE_PREFETCH] == count);

    U found = 0, blocks = 0;
    for (U i=0, j=0; i<launches[1]; ++i) {
        const Launch *l = logs[1]+i;
        if (strcmp(l->name, "prefetch_lines")) {
            // Every other launch is the narrow list, unchanged and in order.
            const Launch *n = logs[0]+j++;
            assert(j <= launches[0] && !strcmp(l->name, n->name) && l->size == n->size);
            assert(l->x == n->x && l->y == n->y && l->z == n->z && l->barriers == n->barriers);
            assert(!memcmp(l->p, n->p, sizeof(l->p)) && l->args[0] == arena);
            for (U a=2; a<7; ++a) assert(l->args[a] == n->args[a]);
            blocks += !strcmp(l->name, "dense3_block") || !strcmp(l->name, "router3_block");
            continue;
        }
        // It follows a mixer down in the same level, and the mixer up
        // three launches later reads the very same bytes.
        assert(i && i+3 < launches[1]);
        const Launch *down = l-1, *up = l+3;
        const Matrix m = engine.matrices[UP+found];
        assert(!strcmp(down->name, "dense3_block") && down->x == (found == 2*LAYERS ? 256u : 260u));
        assert(down->args[2] == engine.pooled[DOWN+found] && down->barriers == l->barriers);
        assert(l[1].barriers == l->barriers+1);
        assert(!strcmp(up->name, "tile3_planes_block") && up->args[2] == engine.pooled[UP+found]);
        assert(l->args[2] == up->args[2] && l->args[0] == engine.prefetch_sink);
        assert(l->args[1] == params + (TRIPLE_PREFETCH*MAX_OP + MAX_OP-1-found)*PARAMS);
        assert(l->p[0] == m.rows*m.stride && l->p[0] == 8192*164 && l->p[1] == 165);
        for (U a=2; a<PARAMS; ++a) assert(!l->p[a]);
        assert(l->size == 16 && l->x == 165 && l->y == 1 && l->z == 1);
        // The whole matrix lies inside the mixer pool.
        const unsigned char *at = l->args[2];
        assert(at >= engine.mix_pool && (at - engine.mix_pool) % 4096 == 0);
        ++found;
    }
    assert(found == 2*LAYERS+1 && blocks == 5*LAYERS+1);
    printf("Prefetch list: %u launches, %u prefetches, %u barriers as in the narrow list\n",
           launches[1], found, barriers);
    return 0;
}

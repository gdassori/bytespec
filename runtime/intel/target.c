// Private ABI for the pinned graphs of the supervised Python worker.
// Driver and model allocations stay live across both measurement arms.
// A native error exits this isolated worker.
#include "device.h"
#include "pack.h"
#include <math.h>
#include <unistd.h>

typedef uint32_t U;
enum { ARENA = 64u*1024*1024, FRAME = 3456, HIDDEN = 8192, VOCAB = 248320,
       MAX_MAT = 1024, MAX_OP = 4096, PARAMS = 32, ROUTE_GU = 89, KERNELS = ROUTE_GU,
       EMBED = 17, WINNER = 18, CONTROL = 19, MAT_BASE = 20 };
// Timestamped replays have their own lists. The throughput lists contain
// no instrumentation. Paired verification stays separate from greedy trials.
enum { SPLIT, PAIRED, FUSED, TRACE_SPLIT, TRACE_FUSED, LISTS };
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

typedef struct {
    void *data;
    U kind, width, rows, depth, stride;
} Matrix;

typedef struct {
    U op, x, y, z, weight, p[PARAMS];
} Command;

typedef struct {
    ze_device_properties_t props;
    ze_device_handle_t dev;
    ze_context_handle_t ctx;
    ze_module_handle_t module;
    ze_command_queue_handle_t queue;
    ze_command_list_handle_t lists[LISTS];
    ze_kernel_handle_t kernels[KERNELS+1];
    Matrix matrices[MAX_MAT];
    U count, ordinal, hidden, winners, cursor, chosen, dispatches[LISTS];
    uint64_t *timestamps;
    U *params;
    unsigned char *frames;
    float *arena;
    uint64_t resident;
} Engine;

static void *shared(Engine *e, size_t bytes) {
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    if (!bytes || bytes > e->props.maxMemAllocSize) fail("Unsupported allocation size");
    void *ptr = NULL;
    ZE(zeMemAllocShared(e->ctx, &dd, &hd, bytes, 64, e->dev, &ptr));
    return ptr;
}

Engine *bs_create(U hidden, U winners, uint64_t *info) {
    if (hidden < 2 || hidden > ARENA-2*HIDDEN || winners > ARENA-1024)
        fail("Invalid frame offsets");
    Engine *e = calloc(1, sizeof(*e));
    if (!e) fail("No engine memory");
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    ze_driver_handle_t driver;
    e->dev = find_gpu(&driver, &e->props);
    info[0] = e->props.vendorId;
    info[1] = e->props.deviceId;
    info[2] = e->props.timerResolution;
    info[3] = e->props.kernelTimestampValidBits;
    info[4] = e->props.timestampValidBits;
    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE(zeContextCreate(driver, &cd, &e->ctx));
    e->module = load_native(driver, e->ctx, e->dev,
                             _binary_target_bin_start, _binary_target_bin_end);
    e->ordinal = compute_ordinal(e->dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .ordinal = e->ordinal, .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ZE(zeCommandQueueCreate(e->ctx, e->dev, &qd, &e->queue));
    e->arena = shared(e, sizeof(float)*ARENA);
    e->frames = shared(e, 2*FRAME);
    e->params = shared(e, LISTS*MAX_OP*PARAMS*sizeof(U));
    e->timestamps = shared(e, (MAX_OP+1)*sizeof(uint64_t));
    e->hidden = hidden;
    e->winners = winners;
    return e;
}

// Read at most 8 MiB at a time. In particular, never materialize a second
// complete GGUF or expand the experts to an intermediate FP16/FP32 tensor.
static void read_exact(int fd, uint64_t offset, void *data, size_t bytes) {
    unsigned char *out = data;
    while (bytes) {
        ssize_t n = pread(fd, out, bytes, (off_t)offset);
        if (n <= 0) fail("Incomplete weight read");
        out += n;
        offset += (size_t)n;
        bytes -= (size_t)n;
    }
}

uint64_t bs_weight(Engine *e, int fd, uint64_t offset, uint64_t bytes,
                   U kind, U width, U rows, U depth) {
    if (e->count >= MAX_MAT || !width || width > 65536 || !rows || rows > VOCAB ||
        !depth || depth > 256 || offset > INT64_MAX-bytes || bytes > INT32_MAX)
        fail("Invalid tensor range");
    size_t original = original_row_bytes(kind, width);
    size_t stride = packed_row_bytes(kind, width);
    size_t count = (size_t)rows * depth;
    if (!original || !stride || bytes != count*original || count*stride > INT32_MAX)
        fail("Unsupported tensor layout");
    unsigned char *data = shared(e, count*stride);
    const size_t chunk = 8u*1024*1024 / original;
    unsigned char *src = malloc(chunk * original);
    if (!src || !chunk) fail("No packing memory");
    for (size_t first = 0; first < count; first += chunk) {
        size_t n = count-first < chunk ? count-first : chunk;
        read_exact(fd, offset+first*original, src, n*original);
        #pragma omp parallel for num_threads(4) schedule(static) if (n*original >= 262144)
        for (size_t i = 0; i < n; i += 64) {
            pack_rows(kind, width, n-i < 64 ? n-i : 64, src+i*original, data+(first+i)*stride);
        }
    }
    free(src);
    e->matrices[e->count++] = (Matrix){data,kind,width,rows,depth,(U)stride};
    e->resident += count*stride;
    return e->resident;
}

static ze_kernel_handle_t get_kernel(Engine *e, U op) {
    if (op > KERNELS || op == 16) fail("Unknown target operation");
    if (!e->kernels[op]) {
        char name[32];
        if (op == EMBED) strcpy(name, "embed");
        else if (op == WINNER) strcpy(name, "winner");
        else if (op == CONTROL) strcpy(name, "control67");
        else if (op == ROUTE_GU) strcpy(name, "route_gu");
        else if (op >= MAT_BASE) snprintf(name, sizeof(name), "mat%u", op-MAT_BASE);
        else snprintf(name, sizeof(name), "op%u", op);
        ze_kernel_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName=name};
        ZE(zeKernelCreate(e->module, &desc, &e->kernels[op]));
        U size = op == WINNER ? 1 : op >= CONTROL ? 16 : 128;
        ZE(zeKernelSetGroupSize(e->kernels[op], size, 1, 1));
        ZE(zeKernelSetArgumentValue(e->kernels[op], 0, sizeof(e->arena), &e->arena));
    }
    return e->kernels[op];
}

static ze_kernel_handle_t bind_kernel(Engine *e, U op, U *p, void *weight) {
    ze_kernel_handle_t kernel = get_kernel(e, op);
    ZE(zeKernelSetArgumentValue(kernel, 1, sizeof(p), &p));
    if (weight) ZE(zeKernelSetArgumentValue(kernel, 2, sizeof(weight), &weight));
    return kernel;
}

static ze_kernel_handle_t bind_gate_up(Engine *e, const Command *cmd, U *p) {
    if (!p[2] || p[2] % 512 || !p[3] || p[3] > 32768 || p[4] != 1 ||
        p[5] != 67 || p[7] != 8 || p[10] || p[12] != 256 ||
        !p[11] || p[11] >= 256 || p[15] != 256-p[11] ||
        cmd->x != p[3] || cmd->y != 1 || cmd->z != p[7])
        fail("Invalid fused gate/up geometry");
    const U ids[] = {cmd->weight, p[17], p[18], p[19]};
    ze_kernel_handle_t kernel = bind_kernel(e, ROUTE_GU, p, NULL);
    for (U j=0; j<4; j++) {
        if (ids[j] >= e->count) fail("Missing expert plane");
        Matrix m = e->matrices[ids[j]];
        U high = j & 1u;
        if (m.width != p[2] || m.rows != p[3] || m.kind != (high ? 64u : 67u) ||
            m.depth != p[high ? 15 : 11]) fail("Mismatched expert plane");
        p[high ? 14 : 6] = m.stride;
        ZE(zeKernelSetArgumentValue(kernel, 2+j, sizeof(m.data), &m.data));
    }
    return kernel;
}

U bs_record(Engine *e, U variant, U count, const Command *commands) {
    U batch = variant == PAIRED ? 2 : 1;
    U tracing = variant == TRACE_SPLIT || variant == TRACE_FUSED;
    U fused = 0;
    if (variant >= LISTS || count < 2 || count > MAX_OP ||
        commands[0].op != EMBED || commands[count-1].op != WINNER ||
        e->lists[variant]) fail("Invalid graph");
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    for (U i=0; i<count; i++) {
        const Command *cmd = commands+i;
        U *p = e->params + (variant*MAX_OP+i)*PARAMS;
        memcpy(p, cmd->p, PARAMS*sizeof(U));
        U op = cmd->op;
        void *data = NULL;
        ze_group_count_t groups = {cmd->x, cmd->y, cmd->z};
        ze_kernel_handle_t kernel = NULL;
        if (op == ROUTE_GU) {
            if (variant != FUSED && variant != TRACE_FUSED) fail("Unexpected fusion");
            kernel = bind_gate_up(e, cmd, p);
            fused++;
        } else if (op == 16) {
            if (cmd->weight >= e->count) fail("Missing matrix");
            Matrix m = e->matrices[cmd->weight];
            if (m.width != p[2] || m.rows != p[3] || p[4] != batch || m.kind != p[5] ||
                (p[7] != 0 && p[7] != 8) || cmd->z != (p[7] ? p[7]*batch : 1) ||
                (!p[7] && m.depth != 1)) fail("Invalid projection binding");
            op = MAT_BASE + m.kind;
            data = m.data;
            p[6] = m.stride;
            p[11] = m.depth;
            p[12] = 256;
            groups.groupCountX = m.rows < 32768 ? m.rows : 32768;
            groups.groupCountY = (m.rows + groups.groupCountX-1) / groups.groupCountX;
        } else if (op == EMBED) {
            data = e->frames;
        } else if (op > 15 && op != WINNER) fail("Invalid operation");
        if (!groups.groupCountX || groups.groupCountX > 65535 ||
            !groups.groupCountY || groups.groupCountY > 65535 ||
            !groups.groupCountZ || groups.groupCountZ > 16) fail("Invalid dispatch");
        if (!kernel) kernel = bind_kernel(e, op, p, data);
        ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        if (tracing) {
            ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+i, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        }
        ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    }
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    if (tracing) ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+count, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    e->lists[variant] = list;
    e->dispatches[variant] = count;
    return fused;
}

void bs_reset(Engine *e, const float *initial, size_t n, U variant) {
    if (n > ARENA || variant >= LISTS || !e->lists[variant] ||
        (variant == PAIRED && !e->lists[SPLIT])) fail("Invalid initial state");
    e->chosen = variant;
    memcpy(e->arena, initial, n*sizeof(float));
    memset(e->arena+n, 0, (ARENA-n)*sizeof(float));
    e->cursor = 0;
}

uint64_t bs_step(Engine *e, U batch, U draft, const unsigned char *raw, U *ids, float *hidden) {
    if (!batch || batch > 2 || e->cursor+batch > 65 ||
        (batch == 2 && e->chosen != PAIRED) || (!e->cursor && batch != 1) ||
        (batch == 1 ? draft != UINT32_MAX : draft >= VOCAB)) fail("Invalid decode cursor");
    memcpy(e->frames, raw, batch*FRAME);
    e->arena[0] = (float)e->cursor;
    e->arena[1] = (float)(e->cursor % 3);
    uint64_t start = now_ns();
    U selected = e->chosen == PAIRED && batch == 1 ? SPLIT : e->chosen;
    ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &e->lists[selected], NULL));
    uint64_t elapsed = now_ns() - start;
    for (U i=0; i<batch; i++) {
        const float *winner = e->arena + e->winners + i*512;
        if (!isfinite(winner[0]) || !(winner[1] >= 0 && winner[1] < VOCAB) ||
            (float)(U)winner[1] != winner[1]) fail("Nonfinite prediction or invalid token ID");
        ids[i] = (U)winner[1];
    }
    U committed = ids[0] == draft ? 2 : 1;
    const float *state = e->arena + e->hidden;
    for (U i=0; i<committed*HIDDEN; ++i)
        if (!isfinite(state[i])) fail("Nonfinite GPU hidden state");
    if (hidden) memcpy(hidden, state, committed*HIDDEN*sizeof(float));
    e->cursor += committed;
    return elapsed;
}

void bs_timestamps(Engine *e, uint64_t *timestamps, U count) {
    if (e->chosen < TRACE_SPLIT || !e->cursor || count != e->dispatches[e->chosen]+1)
        fail("Invalid trace read");
    memcpy(timestamps, e->timestamps, count*sizeof(uint64_t));
}

void bs_destroy(Engine *e) {
    for (U i=0; i<LISTS; i++) if (e->lists[i]) ZE(zeCommandListDestroy(e->lists[i]));
    ZE(zeCommandQueueDestroy(e->queue));
    for (U i=0; i<=KERNELS; i++) if (e->kernels[i]) ZE(zeKernelDestroy(e->kernels[i]));
    for (U i=0; i<e->count; i++) ZE(zeMemFree(e->ctx, e->matrices[i].data));
    ZE(zeMemFree(e->ctx, e->arena));
    ZE(zeMemFree(e->ctx, e->frames));
    ZE(zeMemFree(e->ctx, e->params));
    ZE(zeMemFree(e->ctx, e->timestamps));
    ZE(zeModuleDestroy(e->module));
    ZE(zeContextDestroy(e->ctx));
    free(e);
}

// One real low-tier tensor, eight consecutive expert planes and two fixed
// activation vectors. Evaluate raw and packed kernels on the same device
// before recording the reusable lists, without touching model state.
enum { PROBE_ROWS = 4096, PROBE_WIDTH = 2048, PROBE_OUT = 2*PROBE_ROWS, SAMPLES = 20 };
void bs_probe(Engine *e, U id, const void *raw, const float *x, float *outputs,
              uint64_t *ticks, uint64_t *wall) {
    if (id >= e->count || e->lists[0] || e->lists[1]) fail("Invalid probe state");
    const Matrix m = e->matrices[id];
    if (m.kind != 67 || m.width != PROBE_WIDTH || m.rows != 512 || m.depth < 8)
        fail("Expected an expert gate or up projection");
    U stride = (U)original_row_bytes(m.kind, m.width);
    unsigned char *original = shared(e, PROBE_ROWS*stride);
    memcpy(original, raw, PROBE_ROWS*stride);
    memcpy(e->arena, x, 2*PROBE_WIDTH*sizeof(float));
    U plan[] = {0, 2*PROBE_WIDTH, PROBE_WIDTH, PROBE_ROWS, 2, 67, stride,
                0, 0, 0, 0, 1, 256};
    memcpy(e->params, plan, sizeof(plan));
    plan[6] = m.stride;
    memcpy(e->params+PARAMS, plan, sizeof(plan));
    ze_kernel_handle_t kernels[] = {bind_kernel(e, CONTROL, e->params, original),
                                     bind_kernel(e, MAT_BASE+67, e->params+PARAMS, m.data)};
    ze_command_queue_desc_t qd = {.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .ordinal=e->ordinal, .mode=ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreateImmediate(e->ctx, e->dev, &qd, &list));
    ze_event_pool_desc_t pd = {.stype=ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, .count=1,
        .flags=ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP};
    ze_event_pool_handle_t pool;
    ZE(zeEventPoolCreate(e->ctx, &pd, 1, &e->dev, &pool));
    ze_event_desc_t ed = {.stype=ZE_STRUCTURE_TYPE_EVENT_DESC, .signal=ZE_EVENT_SCOPE_FLAG_HOST};
    ze_event_handle_t event;
    ZE(zeEventCreate(pool, &ed, &event));
    const U bits = e->props.kernelTimestampValidBits;
    if (!bits || bits > 64) fail("Invalid GPU clock");
    const uint64_t mask = UINT64_MAX >> (64-bits);
    ze_group_count_t groups = {PROBE_ROWS, 1, 1};
    const U order[] = {0,1,1,0};
    float *y = e->arena + 2*PROBE_WIDTH;
    const size_t bytes = PROBE_OUT*sizeof(float);
    for (int i=-16; i<SAMPLES; i++) {
        U arm = order[(i+16)%4];
        memset(y, 0xff, bytes);
        uint64_t start = now_ns();
        ZE(zeCommandListAppendLaunchKernel(list, kernels[arm], &groups, event, 0, NULL));
        uint64_t elapsed = now_ns()-start;
        ze_kernel_timestamp_result_t stamp;
        ZE(zeEventQueryKernelTimestamp(event, &stamp));
        ZE(zeEventHostReset(event));
        float *expected = outputs + arm*PROBE_OUT;
        if (i < -14) memcpy(expected, y, bytes);
        else if (memcmp(expected, y, bytes)) fail("Non-repeatable expert projection");
        if (i >= 0) {
            ticks[i] = (stamp.global.kernelEnd-stamp.global.kernelStart) & mask;
            wall[i] = elapsed;
        }
    }
    ZE(zeEventDestroy(event));
    ZE(zeEventPoolDestroy(pool));
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(e->kernels[CONTROL]));
    e->kernels[CONTROL] = NULL;
    ZE(zeMemFree(e->ctx, original));
}

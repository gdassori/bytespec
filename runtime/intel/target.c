// Private ABI for the pinned graphs of the supervised Python worker.
// Driver and model allocations stay live across both measurement arms.
// A native error exits this isolated worker.
#include "device.h"
#include "pack.h"
#include <math.h>
#include <unistd.h>

typedef uint32_t U;
enum { ARENA = 66u*1024*1024, FRAME = 3456, HIDDEN = 8192, VOCAB = 248320,
       MAX_MAT = 1024, MAX_OP = 4096, PARAMS = 32, ROUTE_GU = 89,
       DENSE66 = 90, WIDE66 = 91, QUAD_MAT = 92, GROUP = 93,
       GROUP_DOWN = 94, GROUP_GU = 95, KERNELS = GROUP_GU,
       LAYERS = 40, ROUTE_WORDS = 64*LAYERS,
       EMBED = 17, WINNER = 18, CONTROL = 19, MAT_BASE = 20 };
// Timestamped replays have their own lists. The throughput lists contain
// no instrumentation. Paired verification stays separate from greedy trials.
enum { BASELINE, PAIRED, TUNED, HALF_INPUT, KV16, RESTORE_SHARED, RESTORE_MIXER, RESTORE_BOTH,
       TRACE_BASELINE, TRACE_TUNED, TRACE_KV16, TRACE_SHARED, TRACE_MIXER, TRACE_BOTH,
       ORACLE4, TRACE_ORACLE4, REUSE_DOWN, REUSE_GU, REUSE_BOTH,
       TRACE_DOWN, TRACE_GU, TRACE_REUSE, LISTS };

static int is_quad(U variant) {
    return variant >= ORACLE4 && variant < LISTS;
}

static int is_trace(U variant) {
    return (variant >= TRACE_BASELINE && variant <= TRACE_BOTH) || variant == TRACE_ORACLE4 ||
           (variant >= TRACE_DOWN && variant <= TRACE_REUSE);
}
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
    U count, ordinal, hidden, winners, cursor, chosen, verifying, dispatches[LISTS];
    uint64_t *timestamps;
    U *params, *routes;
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
    if (hidden < 2 || hidden > ARENA-4*HIDDEN || winners > ARENA-4*512)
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
    e->frames = shared(e, 4*FRAME);
    e->params = shared(e, LISTS*MAX_OP*PARAMS*sizeof(U));
    e->routes = shared(e, ROUTE_WORDS*sizeof(U));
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
        else if (op == DENSE66) strcpy(name, "dense66");
        else if (op == WIDE66) strcpy(name, "wide66");
        else if (op == QUAD_MAT) strcpy(name, "quad");
        else if (op == GROUP) strcpy(name, "expert_groups");
        else if (op == GROUP_DOWN) strcpy(name, "reuse_down");
        else if (op == GROUP_GU) strcpy(name, "reuse_gu");
        else if (op >= MAT_BASE) snprintf(name, sizeof(name), "mat%u", op-MAT_BASE);
        else snprintf(name, sizeof(name), "op%u", op);
        ze_kernel_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName=name};
        ZE(zeKernelCreate(e->module, &desc, &e->kernels[op]));
        U size = op == WINNER ? 1 : op == GROUP ? 32 : op == WIDE66 || op < CONTROL ? 128 : 16;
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

static ze_kernel_handle_t bind_gate_up(Engine *e, const Command *cmd, U *p, U batch, U *members) {
    if (!p[2] || p[2] % 512 || !p[3] || p[3] > 32768 || p[4] != batch ||
        p[5] != 67 || p[7] != 8 || p[10] || p[12] != 256 ||
        !p[11] || p[11] >= 256 || p[15] != 256-p[11] ||
        cmd->x != p[3] || cmd->y != 1 || cmd->z != p[7]*batch)
        fail("Invalid fused gate/up geometry");
    const U ids[] = {cmd->weight, p[17], p[18], p[19]};
    ze_kernel_handle_t kernel = bind_kernel(e, members ? GROUP_GU : ROUTE_GU, p, NULL);
    for (U j=0; j<4; j++) {
        if (ids[j] >= e->count) fail("Missing expert plane");
        Matrix m = e->matrices[ids[j]];
        U high = j & 1u;
        if (m.width != p[2] || m.rows != p[3] || m.kind != (high ? 64u : 67u) ||
            m.depth != p[high ? 15 : 11]) fail("Mismatched expert plane");
        p[high ? 14 : 6] = m.stride;
        ZE(zeKernelSetArgumentValue(kernel, 2+j, sizeof(m.data), &m.data));
    }
    if (members) ZE(zeKernelSetArgumentValue(kernel, 6, sizeof(members), &members));
    return kernel;
}

U bs_record(Engine *e, U variant, U count, const Command *commands) {
    U batch = is_quad(variant) ? 4 : variant == PAIRED ? 2 : 1;
    U tracing = is_trace(variant);
    U compact = (variant >= KV16 && variant <= RESTORE_BOTH) || variant >= TRACE_KV16;
    const int reuse = variant >= REUSE_DOWN;
    const int gu = reuse && variant != REUSE_DOWN && variant != TRACE_DOWN;
    const int down = reuse && variant != REUSE_GU && variant != TRACE_GU;
    U fused = 0, grouped = 0, projected = 0, selection = 0;
    U *members = NULL;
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
        if (op == GROUP) {
            if (!reuse || !i || cmd[-1].op != 5 || cmd[-1].y != 4 || cmd[-1].p[3] != 256 ||
                cmd[-1].p[4] != 8 || cmd[-1].p[1] != p[0] || p[0] > ARENA-32 ||
                cmd->x != 1 || cmd->y != 1 || cmd->z != 1 || p[1] != grouped ||
                grouped >= LAYERS || grouped != projected || grouped != fused)
                fail("Invalid route grouping");
            U *record = e->routes + 64*grouped++;
            data = record;
            members = record + 32;
            selection = p[0];
        } else if (op == ROUTE_GU) {
            if (batch == 2) fail("Unexpected paired fusion");
            if (reuse && (grouped != fused+1 || p[8] != selection || p[2] != 2048 || p[3] != 512))
                fail("Missing gate/up route group");
            kernel = bind_gate_up(e, cmd, p, batch, gu ? members : NULL);
            fused++;
        } else if (op == 16 || op == DENSE66 || op == WIDE66) {
            if (cmd->weight >= e->count) fail("Missing matrix");
            Matrix m = e->matrices[cmd->weight];
            if (m.width != p[2] || m.rows != p[3] || p[4] != batch || m.kind != p[5] ||
                (p[7] != 0 && p[7] != 8) || cmd->z != (p[7] ? p[7]*batch : 1) ||
                (!p[7] && m.depth != 1)) fail("Invalid projection binding");
            if (batch == 4) {
                if (op != 16 || p[13] || cmd->x != m.rows || cmd->y != 1 ||
                    (p[7] ? (m.kind != 64 || p[10] != 1 || m.depth != 256)
                          : (m.kind != 0 && m.kind != 1 && m.kind != 66 && m.kind != 68)))
                    fail("Unsupported oracle projection");
                op = p[7] ? MAT_BASE + m.kind : QUAD_MAT;
                if (reuse && p[7]) {
                    if (grouped != projected+1 || grouped != fused || p[8] != selection ||
                        m.width != 512 || m.rows != 2048)
                        fail("Missing down route group");
                    if (down) op = GROUP_DOWN;
                    projected++;
                }
            } else if (op == 16) {
                op = MAT_BASE + m.kind;
            } else {
                if ((variant != TUNED && variant != TRACE_TUNED && variant != HALF_INPUT && !compact) ||
                    m.kind != 66 || p[7] || m.width % 256 || m.width > 8192 || p[13] > 1 ||
                    (op == WIDE66 && ((m.width != 8192 && m.width != 2048) || m.rows > 512)))
                    fail("Invalid dense specialization");
                if (p[13] && (variant != HALF_INPUT || !i || cmd[-1].op != 4 ||
                              !cmd[-1].p[7] || cmd[-1].p[1] != p[0] || cmd[-1].p[2] != m.width))
                    fail("Missing half input producer");
            }
            data = m.data;
            p[6] = m.stride;
            p[11] = m.depth;
            p[12] = 256;
            groups.groupCountX = m.rows < 32768 ? m.rows : 32768;
            groups.groupCountY = (m.rows + groups.groupCountX-1) / groups.groupCountX;
        } else if (op == 4 && p[7]) {
            if (variant != HALF_INPUT || p[7] != 1 || i+1 >= count ||
                (cmd[1].op != DENSE66 && cmd[1].op != WIDE66) || !cmd[1].p[13])
                fail("Invalid half scratch consumer");
        } else if (op == 11 || op == 12) {
            const U key = op == 11 ? 6 : 2;
            const U dim = op == 11 ? 8 : 5;
            const U stride = (65u * 512u) >> compact;
            if (p[op == 11 ? 14 : 8] != compact || p[dim] != 256 ||
                p[dim+1] != 16 || p[dim+2] != 2 || cmd->y != batch ||
                cmd->x != (op == 11 ? 18u : 16u) || cmd->z != 1 ||
                p[key] > ARENA - 2u*stride || p[key+1] != p[key]+stride)
                fail("Invalid KV storage layout");
        } else if (op == EMBED || op == WINNER) {
            if (cmd->y != batch || cmd->z != 1 || cmd->x != (op == EMBED ? 16u : 1u) ||
                p[0] != (op == EMBED ? e->hidden : e->winners)) fail("Invalid frame geometry");
            if (op == EMBED) data = e->frames;
        } else if (op > 15) fail("Invalid operation");
        if (!groups.groupCountX || groups.groupCountX > 65535 ||
            !groups.groupCountY || groups.groupCountY > 65535 ||
            !groups.groupCountZ || groups.groupCountZ > 8*batch) fail("Invalid dispatch");
        if (!kernel) kernel = bind_kernel(e, op, p, data);
        if (op == GROUP_DOWN)
            ZE(zeKernelSetArgumentValue(kernel, 3, sizeof(members), &members));
        ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        if (tracing) {
            ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+i, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        }
        ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    }
    if (reuse && projected != LAYERS) fail("Incomplete grouped expert schedule");
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    if (tracing) ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+count, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    e->lists[variant] = list;
    e->dispatches[variant] = count;
    return fused;
}

void bs_reset(Engine *e, const float *initial, size_t n, U variant) {
    if (!e || (n && !initial) || n > ARENA || variant >= LISTS || !e->lists[variant] ||
        (variant == PAIRED && !e->lists[BASELINE]) ||
        (is_quad(variant) && !e->lists[KV16])) fail("Invalid initial state");
    e->chosen = variant;
    if (n) memcpy(e->arena, initial, n*sizeof(float));
    memset(e->arena+n, 0, (ARENA-n)*sizeof(float));
    e->cursor = 0;
    e->verifying = 0;
}

static uint64_t predict(Engine *e, U batch, const unsigned char *raw, U *ids) {
    U selected = is_quad(e->chosen) && batch == 1 ? KV16 :
                 e->chosen == PAIRED && batch == 1 ? BASELINE : e->chosen;
    if (!raw || !ids || selected >= LISTS || !e->lists[selected]) fail("Invalid decode request");
    memcpy(e->frames, raw, batch*FRAME);
    e->arena[0] = (float)e->cursor;
    e->arena[1] = (float)(e->cursor % 4);
    uint64_t start = now_ns();
    ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &e->lists[selected], NULL));
    uint64_t elapsed = now_ns() - start;
    for (U i=0; i<batch; i++) {
        const float *winner = e->arena + e->winners + i*512;
        if (!isfinite(winner[0]) || !(winner[1] >= 0 && winner[1] < VOCAB) ||
            (float)(U)winner[1] != winner[1]) fail("Nonfinite prediction or invalid token ID");
        ids[i] = (U)winner[1];
    }
    return elapsed;
}

static void commit(Engine *e, U committed, float *hidden) {
    const float *state = e->arena + e->hidden;
    for (U i=0; i<committed*HIDDEN; ++i)
        if (!isfinite(state[i])) fail("Nonfinite GPU hidden state");
    if (hidden) memcpy(hidden, state, committed*HIDDEN*sizeof(float));
    e->cursor += committed;
}

uint64_t bs_step(Engine *e, U batch, U draft, const unsigned char *raw, U *ids, float *hidden) {
    // Perfect-draft replay accepts only complete quartets after the seed.
    if (!e || e->verifying || (batch != 1 && batch != 2 && batch != 4) || e->cursor > 65-batch ||
        (is_quad(e->chosen) ? batch != (e->cursor ? 4u : 1u) : batch == 4) ||
        (batch == 2 && e->chosen != PAIRED) || (!e->cursor && batch != 1) ||
        (batch == 2 ? draft >= VOCAB : draft != UINT32_MAX)) fail("Invalid decode cursor");
    uint64_t elapsed = predict(e, batch, raw, ids);
    commit(e, batch == 2 && ids[0] != draft ? 1 : batch, hidden);
    return elapsed;
}

// Seed once with bs_step(1). The first input is always known. Commit only
// the matching prefix of the three proposals, but report every prediction.
uint64_t bs_verify4(Engine *e, U batch, const U *drafts, const unsigned char *raw,
                    U *ids, float *hidden, U *accepted) {
    if (!e || !is_quad(e->chosen) || is_trace(e->chosen) || !e->cursor ||
        (!e->verifying && e->cursor != 1) || (batch != 1 && batch != 4) ||
        e->cursor > 65-batch || (batch == 1 ? drafts != NULL : drafts == NULL) ||
        !accepted) fail("Invalid verification request");
    U proposals[3];
    for (U i=0; i+1<batch; ++i) {
        if (drafts[i] >= VOCAB) fail("Invalid proposal ID");
        proposals[i] = drafts[i];
    }
    uint64_t elapsed = predict(e, batch, raw, ids);
    U committed = 1;
    while (committed < batch && ids[committed-1] == proposals[committed-1]) ++committed;
    commit(e, committed, hidden);
    e->verifying = 1;
    *accepted = committed;
    return elapsed;
}

// Read only completed, synchronous validation replays. The worker hashes
// the logical state spans while the engine is alive and before any reset.
const float *bs_state(Engine *e, U offset, U count) {
    if (!e || (e->chosen != TRACE_KV16 && !(is_quad(e->chosen) && (is_trace(e->chosen) || e->verifying))) ||
        e->cursor != 65 ||
        !count || count > ARENA || offset < 2 || offset > ARENA-count)
        fail("Invalid oracle state range");
    return e->arena + offset;
}

void bs_routes(Engine *e, U *records, U count) {
    if (e->chosen != TRACE_REUSE || e->cursor < 5 || count != ROUTE_WORDS)
        fail("Invalid route replay read");
    memcpy(records, e->routes, ROUTE_WORDS*sizeof(U));
}

void bs_timestamps(Engine *e, uint64_t *timestamps, U count) {
    if (!is_trace(e->chosen) || !e->cursor || (is_quad(e->chosen) && e->cursor == 1) ||
        count != e->dispatches[e->chosen]+1)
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
    ZE(zeMemFree(e->ctx, e->routes));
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
    for (U i=0; i<LISTS; ++i) if (e->lists[i]) fail("Late probe");
    if (id >= e->count) fail("Invalid probe state");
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

// Run after model measurements. Output scratch is shared with the decoder
// arena, which is no longer live. Read the same allocation class and GPU
// queue as inference. The ratio is useful bytes per second, not DRAM events.
void bs_stream(Engine *e, U id, uint64_t *ticks, uint64_t *wall, U *digest) {
    enum { GROUPS = 4096, LANES = 128, VECTORS = 32, N = GROUPS*LANES };
    if (id >= e->count || !e->lists[TRACE_TUNED]) fail("Invalid stream state");
    Matrix m = e->matrices[id];
    if (m.kind != 66 || m.depth != 1 || (size_t)m.rows*m.stride < N*VECTORS*16u)
        fail("Missing packed vocabulary for streaming read");
    const U bits = e->props.timestampValidBits;
    if (!bits || bits > 64) fail("Invalid streaming clock");
    const uint64_t mask = UINT64_MAX >> (64-bits);
    ze_kernel_desc_t kd = {.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName="stream_read"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(e->module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, LANES, 1, 1));
    U *out = (U *)e->arena;
    ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(m.data), &m.data));
    ZE(zeKernelSetArgumentValue(kernel, 1, sizeof(out), &out));
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    ze_group_count_t groups = {GROUPS,1,1};
    ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+1, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    memset(out, 0, N*sizeof(U));
    for (int i=-4; i<11; ++i) {
        uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &list, NULL));
        uint64_t elapsed = now_ns()-start;
        if (i>=0) {
            ticks[i] = (e->timestamps[1]-e->timestamps[0]) & mask;
            wall[i] = elapsed;
        }
    }
    // Read back and verify every word after timing, using byte-safe host reads.
    const unsigned char *src = m.data;
    for (U g=0; g<GROUPS; ++g) {
        U oracle[LANES] = {0};
        for (U j=0; j<VECTORS; ++j)
            for (U lane=0; lane<LANES; ++lane) {
                U v[4];
                memcpy(v, src + ((g*VECTORS+j)*LANES+lane)*16u, sizeof(v));
                oracle[lane] ^= v[0]^v[1]^v[2]^v[3];
            }
        if (memcmp(out + g*LANES, oracle, sizeof(oracle))) fail("Invalid stream checksum");
    }
    memcpy(digest, out, N*sizeof(U));
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(kernel));
}

// Run only after the last model step. Calibrate a list with the same number
// of launches and barriers, without a timestamp or a matrix in the loop.
void bs_launch_control(Engine *e, U count, uint64_t *wall) {
    if (!count || count > MAX_OP || count != e->dispatches[KV16] || !e->lists[TRACE_BOTH])
        fail("Invalid launch control");
    ze_kernel_desc_t kd = {.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName="dispatch_marker"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(e->module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, 1, 1, 1));
    U *counter = shared(e, sizeof(U));
    *counter = 0;
    ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(counter), &counter));
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    ze_group_count_t one = {1,1,1};
    for (U i=0; i<count; ++i) {
        ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        ZE(zeCommandListAppendLaunchKernel(list, kernel, &one, NULL, 0, NULL));
    }
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    for (U i=0; i<15; ++i) {
        uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &list, NULL));
        if (i>=4) wall[i-4] = now_ns()-start;
        if (*counter != (i+1)*count) fail("Lost launch dependency");
    }
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(kernel));
    ZE(zeMemFree(e->ctx, counter));
}

// Vary only the weight working set and projection kernel. Reuse the final
// layer's real weight pointer or traverse distinct same-shape matrices.
// Every output is written separately, so repeated rows remain observable.
// Model state and the recorded lists are no longer needed at this point.
U bs_workset(Engine *e, U count, const U *ids, U op, const U *order, uint64_t *wall) {
    if (!e->lists[TRACE_BOTH] || count < 2 || count > 40 || ids[0] >= e->count ||
        (op != DENSE66 && op != WIDE66)) fail("Invalid workset");
    Matrix m = e->matrices[ids[0]];
    if (m.kind != 66 || m.depth != 1 || !m.width || m.width % 256 || m.width > 8192 ||
        m.rows > 12288 || (op == WIDE66 && m.width != 2048 && m.width != 8192))
        fail("Invalid workset shape");
    const U length = count*m.rows;
    for (U i=0; i<count; ++i) {
        if (ids[i] >= e->count) fail("Invalid workset index");
        Matrix a = e->matrices[ids[i]];
        if (a.kind != 66 || a.depth != 1 || a.width != m.width || a.rows != m.rows ||
            a.stride != m.stride) fail("Mismatched workset geometry");
        for (U j=0; j<i; ++j) if (ids[i] == ids[j]) fail("Repeated workset index");
    }
    for (U i=0; i<m.width; ++i) e->arena[i] = ((int)(i*37u % 251u)-125) / 128.0f;
    float *out = e->arena + m.width;
    for (U i=0; i<4*length; ++i) out[i] = NAN;
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t lists[4];
    ze_group_count_t groups = {m.rows,1,1};
    for (U arm=0; arm<4; ++arm) {
        ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &lists[arm]));
        for (U i=0; i<count; ++i) {
            U *p = e->params + PARAMS*(arm*count+i);
            U plan[PARAMS] = {0, m.width+arm*length+i*m.rows, m.width, m.rows, 1, 66, m.stride};
            memcpy(p, plan, sizeof(plan));
            const U id = ids[(arm & 1) ? count-1 : i];
            ze_kernel_handle_t k = bind_kernel(e, arm < 2 ? op : MAT_BASE+66, p, e->matrices[id].data);
            ZE(zeCommandListAppendBarrier(lists[arm], NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(lists[arm], k, &groups, NULL, 0, NULL));
        }
        ZE(zeCommandListAppendBarrier(lists[arm], NULL, 0, NULL));
        ZE(zeCommandListClose(lists[arm]));
    }
    for (U i=0; i<20; ++i) {
        U arm = i<4 ? i : order[i-4];
        if (arm>=4) fail("Invalid workset schedule");
        uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &lists[arm], NULL));
        if (i>=4) wall[i-4] = now_ns()-start;
    }
    for (U i=0; i<4*length; ++i) if (!isfinite(out[i])) fail("Invalid workset result");
    for (U arm=0; arm<4; ++arm) {
        if (arm & 1) {
            const float *last = out + arm*length - m.rows;
            for (U i=0; i<count; ++i)
                if (memcmp(last, out + arm*length + i*m.rows, m.rows*sizeof(float)))
                    fail("Inconsistent repeated weights");
        }
        ZE(zeCommandListDestroy(lists[arm]));
    }
    return memcmp(out, out + 2*length, 2*length*sizeof(float)) == 0;
}

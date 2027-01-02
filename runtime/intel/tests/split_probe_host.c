// Run the split probe with a driver stub. The stub computes the kernels
// with the processor twins, so its times are not those of a GPU and its
// bits match by construction. WRONG_GPU=1 flips one stored bit, and
// NO_EVENTS=1 is a driver whose lists never signal the host.
// Built with SUSTAIN it runs the sustained mode, where BREAK_WORKER=1 is
// a worker that fails and STUB_TREE=1 a GPU with the tree order.
#define TEST_FAULTS
// FULL_SIZE keeps the sizes of the device run, to check its memory.
#ifndef FULL_SIZE
#define WINDOW_MS 3
// The sustained list needs rows that hold the input of the next product.
#ifdef SUSTAIN
#define DENSE_ROWS 2048
#else
#define DENSE_ROWS 256
#endif
#define DENSE_MATRICES 3
#define ARM_MS 150
#define SHORT_MS 60
#define SUSTAIN_LIMIT_S 60
#define WAIT_TIMEOUT_NS UINT64_C(20000000)
#define EXPERTS 16
#define HANDOVERS 40
#define ROUNDS 2
#define SPLIT_ROUNDS 2
#define EVENT_TIMEOUT_NS UINT64_C(2000000)
#define RUN_LIMIT_S 60
#endif
// Small build machines have fewer processors than the probe needs.
#define REUSE_PROCESSORS
#define main probe
#include "../split_probe.c"
#undef main

const unsigned char _binary_target_bin_start[1], _binary_target_bin_end[1];
enum { LAUNCH, SIGNAL, WAIT, STAMP, OPS = 64 };
typedef struct { const char *name; uint32_t size; void *args[6]; } Kernel;
typedef struct { int kind; Kernel kernel; ze_group_count_t grid; int *event; uint64_t *dst; } Op;
typedef struct { Op ops[OPS]; uint32_t count, closed; } List;
static Kernel kernels[3];
static int event_state[2 + 2*DENSE_MATRICES], queues[2], pools;
// The list that waits for the host, and the command it waits at.
static List *waiting;
static uint32_t waiting_at;
static uint64_t clock_ticks;
#define STUB(name, ...) ze_result_t name(__VA_ARGS__)
#define DONE return ZE_RESULT_SUCCESS

STUB(zeInit, ze_init_flags_t f) { (void)f; DONE; }
STUB(zeDriverGet, uint32_t *n, ze_driver_handle_t *d) { *n = 1; if (d) *d = (void *)kernels; DONE; }
STUB(zeDeviceGet, ze_driver_handle_t d, uint32_t *n, ze_device_handle_t *v) { (void)d; *n = 1; if (v) *v = (void *)kernels; DONE; }
STUB(zeDeviceGetProperties, ze_device_handle_t d, ze_device_properties_t *p) {
    (void)d;
    p->type = ZE_DEVICE_TYPE_GPU; p->vendorId = 0x8086; p->deviceId = 0x7d51;
    p->flags = ZE_DEVICE_PROPERTY_FLAG_INTEGRATED;
    p->timestampValidBits = 32;
    DONE;
}
STUB(zeDeviceGetCommandQueueGroupProperties, ze_device_handle_t d, uint32_t *n, ze_command_queue_group_properties_t *p) {
    (void)d;
    *n = 1;
    if (p) { p->numQueues = 1; p->flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE; }
    DONE;
}
STUB(zeContextCreate, ze_driver_handle_t d, const ze_context_desc_t *c, ze_context_handle_t *o) { (void)d; (void)c; *o = NULL; DONE; }
STUB(zeModuleCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_module_desc_t *m, ze_module_handle_t *o,
     ze_module_build_log_handle_t *l) { (void)c; (void)d; (void)m; *o = NULL; *l = NULL; DONE; }
STUB(zeModuleBuildLogGetString, ze_module_build_log_handle_t l, size_t *n, char *s) { (void)l; (void)n; (void)s; DONE; }
STUB(zeModuleBuildLogDestroy, ze_module_build_log_handle_t l) { (void)l; DONE; }
STUB(zeDriverGetLastErrorDescription, ze_driver_handle_t d, const char **s) { (void)d; (void)s; DONE; }
// The first queue is synchronous and the second is not.
STUB(zeCommandQueueCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_command_queue_desc_t *q,
     ze_command_queue_handle_t *o) {
    (void)c; (void)d;
    static int made;
    if (made > 1 || (q->mode == ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS) != !made) fail("Unexpected queue");
    *o = (void *)&queues[made++];
    DONE;
}
STUB(zeMemAllocShared, ze_context_handle_t c, const ze_device_mem_alloc_desc_t *a, const ze_host_mem_alloc_desc_t *h,
     size_t bytes, size_t align, ze_device_handle_t d, void **o) {
    (void)c; (void)a; (void)h; (void)d;
    *o = aligned_alloc(align, (bytes+align-1)/align*align);
    return *o ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
}
STUB(zeKernelCreate, ze_module_handle_t m, const ze_kernel_desc_t *k, ze_kernel_handle_t *o) {
    (void)m;
    static const char *const names[3] = {"dispatch_marker", "dense3_signed", "route_gu"};
    for (int i = 0; i < 3; ++i) if (!strcmp(k->pKernelName, names[i]) && !kernels[i].name) {
        kernels[i].name = names[i];
        *o = (ze_kernel_handle_t)&kernels[i];
        DONE;
    }
    fail("Unexpected kernel");
    DONE;
}
STUB(zeKernelSetGroupSize, ze_kernel_handle_t k, uint32_t x, uint32_t y, uint32_t z) {
    if (y != 1 || z != 1) fail("Unexpected group size");
    ((Kernel *)k)->size = x;
    DONE;
}
STUB(zeKernelSetArgumentValue, ze_kernel_handle_t k, uint32_t i, size_t n, const void *v) {
    if (i >= 6 || n != sizeof(void *)) fail("Unexpected argument");
    memcpy(&((Kernel *)k)->args[i], v, n);
    DONE;
}
STUB(zeCommandListCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_command_list_desc_t *l,
     ze_command_list_handle_t *o) {
    (void)c; (void)d; (void)l;
    *o = calloc(1, sizeof(List));
    return *o ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
}
static Op *append(ze_command_list_handle_t l, int kind) {
    List *list = (List *)l;
    if (list->closed || list->count == OPS) fail("Unexpected command");
    Op *op = &list->ops[list->count++];
    op->kind = kind;
    return op;
}
// A launch keeps the arguments that its kernel has when it is appended.
STUB(zeCommandListAppendLaunchKernel, ze_command_list_handle_t l, ze_kernel_handle_t k, const ze_group_count_t *g,
     ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    if (e || n || w) fail("Unexpected launch event");
    Op *op = append(l, LAUNCH);
    op->kernel = *(Kernel *)k;
    op->grid = *g;
    DONE;
}
STUB(zeCommandListAppendBarrier, ze_command_list_handle_t l, ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    (void)l; (void)e; (void)n; (void)w; DONE;
}
STUB(zeCommandListAppendWriteGlobalTimestamp, ze_command_list_handle_t l, uint64_t *dst, ze_event_handle_t e,
     uint32_t n, ze_event_handle_t *w) {
    if (e || n || w) fail("Unexpected timestamp event");
    append(l, STAMP)->dst = dst;
    DONE;
}
STUB(zeCommandListClose, ze_command_list_handle_t l) { ((List *)l)->closed = 1; DONE; }
STUB(zeEventPoolCreate, ze_context_handle_t c, const ze_event_pool_desc_t *d, uint32_t n, ze_device_handle_t *v,
     ze_event_pool_handle_t *o) {
    (void)c;
    if (d->flags != ZE_EVENT_POOL_FLAG_HOST_VISIBLE || (d->count != 2 && d->count != 2*DENSE_MATRICES) || n != 1 ||
        !*v || pools++) fail("Unexpected event pool");
    *o = (void *)event_state;
    DONE;
}
STUB(zeEventCreate, ze_event_pool_handle_t p, const ze_event_desc_t *d, ze_event_handle_t *o) {
    if ((void *)p != event_state || d->index >= sizeof(event_state)/sizeof(*event_state) || d->signal != ZE_EVENT_SCOPE_FLAG_HOST ||
        d->wait != ZE_EVENT_SCOPE_FLAG_HOST) fail("Unexpected event");
    *o = (void *)&event_state[d->index];
    DONE;
}
STUB(zeCommandListAppendSignalEvent, ze_command_list_handle_t l, ze_event_handle_t e) { append(l, SIGNAL)->event = (int *)e; DONE; }
STUB(zeCommandListAppendWaitOnEvents, ze_command_list_handle_t l, uint32_t n, ze_event_handle_t *e) {
    if (n != 1) fail("Unexpected wait");
    append(l, WAIT)->event = (int *)*e;
    DONE;
}

static void run_kernel(const Op *op) {
    const Kernel *k = &op->kernel;
    const ze_group_count_t g = op->grid;
    if (g.groupCountY != 1) fail("Unexpected grid");
    if (!k->name) fail("Unbound kernel");
    if (!strcmp(k->name, "dispatch_marker")) {
        if (k->size != 1 || g.groupCountX != 1 || g.groupCountZ != 1) fail("Unexpected marker");
        ++*(uint32_t *)k->args[0];
        return;
    }
    float *a = k->args[0];
    const uint32_t *p = k->args[1];
    if (k->size != 16) fail("Unexpected product");
    if (!strcmp(k->name, "dense3_signed")) {
        const uint32_t rows = g.groupCountX < p[3] ? g.groupCountX : p[3];
        // STUB_TREE=1 is a GPU that adds the lanes in tree order.
        if (g.groupCountZ != 1 || !bs_cpu_dense3(a, p, k->args[2], 0, rows, 1, getenv("STUB_TREE") ? BS_CPU_TREE : BS_CPU_SERIAL))
            fail("Unexpected dense3");
        if (getenv("WRONG_GPU") && rows > 5) {
            uint32_t bits;
            memcpy(&bits, a + p[1] + 5, 4);
            bits ^= 1;
            memcpy(a + p[1] + 5, &bits, 4);
        }
        return;
    }
    // route_gu on its ternary path, with the guards of the kernel.
    const unsigned char *gate = k->args[2], *up = k->args[4];
    if (a != arena || p[4] != 1 || p[5] != 67 || p[10] || !p[7] || g.groupCountZ > p[7] || p[2] % 512 || !k->args[3] || !k->args[5])
        fail("Unexpected route_gu");
    for (uint32_t slot = 0; slot < g.groupCountZ; ++slot) {
        const float id = a[p[8] + slot];
        if (!(id >= 0.0f && id < (float)p[12])) fail("Unexpected expert");
        const float low = a[p[9] + (uint32_t)id];
        if (!(low >= 0.0f && low < (float)p[11])) fail("Unexpected map");
        for (uint32_t row = 0; row < g.groupCountX && row < p[3]; ++row) {
            const size_t offset = ((size_t)low*p[3] + row)*p[6];
            float out[2];
            bs_cpu_gu_row(a + p[0], gate + offset, up + offset, p[2]/128, t3, BS_CPU_SERIAL, out);
            a[p[1] + slot*p[3] + row] = out[0];
            a[p[16] + slot*p[3] + row] = out[1];
        }
    }
}

// Run a list from command `at` until it ends or waits for the host.
static void run_list(List *list, uint32_t at, int may_wait) {
    if (!list->closed) fail("Open list");
    for (; at < list->count; ++at) {
        const Op *op = &list->ops[at];
        if (op->kind == LAUNCH) run_kernel(op);
        else if (op->kind == STAMP) *op->dst = (clock_ticks += 7) & 0xffffffffu;
        else if (op->kind == SIGNAL) *op->event = !getenv("NO_EVENTS");
        else if (!*op->event) {
            if (!may_wait || waiting) fail("A list waits forever");
            waiting = list;
            waiting_at = at;
            return;
        }
    }
}

STUB(zeCommandQueueExecuteCommandLists, ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *l, ze_fence_handle_t f) {
    if (n != 1 || f || waiting) fail("Unexpected submission");
    run_list((List *)*l, 0, (void *)q == &queues[1]);
    DONE;
}
STUB(zeCommandQueueSynchronize, ze_command_queue_handle_t q, uint64_t timeout) {
    (void)timeout;
    if ((void *)q != &queues[1]) fail("Unexpected synchronize");
    return waiting ? ZE_RESULT_NOT_READY : ZE_RESULT_SUCCESS;
}
STUB(zeEventHostReset, ze_event_handle_t e) { *(int *)e = 0; DONE; }
STUB(zeEventHostSynchronize, ze_event_handle_t e, uint64_t timeout) {
    (void)timeout;
    return *(int *)e ? ZE_RESULT_SUCCESS : ZE_RESULT_NOT_READY;
}
STUB(zeEventHostSignal, ze_event_handle_t e) {
    *(int *)e = 1;
    if (waiting && waiting->ops[waiting_at].event == (int *)e) {
        List *list = waiting;
        waiting = NULL;
        run_list(list, waiting_at + 1, 1);
    }
    DONE;
}

int main(int argc, char **argv) { return probe(argc, argv); }

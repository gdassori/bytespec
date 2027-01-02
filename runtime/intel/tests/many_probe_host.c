// Run the probe of many positions with a driver stub that executes the
// kernels of mat.cl and many_probe.cl on the processor, lane by lane, with
// their guards, item rules and barriers. Its times are not those of a
// GPU. WRONG_GPU=1 stores one wrong value per launch of a variant and
// WRONG_SERIAL=1 one per launch of the reference. FULL_SIZE keeps the
// rows of the device run.
#ifndef FULL_SIZE
#define ROWS 2
#define ROUNDS 1
#define WARM_MS 20
#define BUDGET_MS 60000
#define RUN_LIMIT_S 100
#endif
#define main probe
#include "../many_probe.c"
#undef main
#include <ucontext.h>

// A Z group visits up to 256 slots with 8 chains of gate and up.
#define BS_ACCUMULATORS 4096
#include "mat_host.c"
// A lane that meets a barrier hands over to the next lane of its
// workgroup and goes on in the next turn.
static void lane_yield(void);
#undef barrier
#define barrier(flags) lane_yield()
#define __local
typedef float float8 __attribute__((vector_size(32), aligned(4), may_alias));
#define vload8(i, p) (*(const float8 *)((p) + 8*(i)))
#define vstore8(v, i, p) (*(float8 *)((p) + 8*(i)) = (v))
#include "../many_probe.cl"
#undef kernel
#undef global
#undef local
#undef constant

const unsigned char _binary_many_bin_start[1], _binary_many_bin_end[1];
enum { SERIAL_KIND = KERNELS-1, LANES = 128, STACK = 1 << 18 };
typedef struct { void *args[7]; uint32_t size, kind; } Kernel;
// A list: its launches, and the timestamp before each and after the last.
typedef struct { Kernel k[LAUNCHES]; ze_group_count_t grid[LAUNCHES]; uint64_t *stamp[LAUNCHES+1];
                 uint32_t launches, stamped, barriers, closed; } List;
static Kernel kernels[KERNELS];
#define STUB(name, ...) ze_result_t name(__VA_ARGS__)
#define DONE return ZE_RESULT_SUCCESS

STUB(zeInit, ze_init_flags_t f) { (void)f; DONE; }
STUB(zeDriverGet, uint32_t *n, ze_driver_handle_t *d) { *n = 1; if (d) *d = (void *)kernels; DONE; }
STUB(zeDeviceGet, ze_driver_handle_t d, uint32_t *n, ze_device_handle_t *v) { (void)d; *n = 1; if (v) *v = (void *)kernels; DONE; }
STUB(zeDeviceGetProperties, ze_device_handle_t d, ze_device_properties_t *p) {
    (void)d;
    p->type = ZE_DEVICE_TYPE_GPU; p->vendorId = 0x8086; p->deviceId = 0x7d51;
    p->flags = ZE_DEVICE_PROPERTY_FLAG_INTEGRATED;
    // A clock of nanoseconds that wraps, as the 36 bits of the device do.
    p->timerResolution = 1000000000; p->timestampValidBits = 32;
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
STUB(zeCommandQueueCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_command_queue_desc_t *q,
     ze_command_queue_handle_t *o) {
    (void)c; (void)d;
    if (q->mode != ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS) fail("Unexpected queue");
    *o = NULL;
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
    for (uint32_t i = 0; i < KERNELS; ++i) {
        if (strcmp(k->pKernelName, names[i])) continue;
        kernels[i].kind = i;
        *o = (ze_kernel_handle_t)&kernels[i];
        DONE;
    }
    return ZE_RESULT_ERROR_UNKNOWN;
}
STUB(zeKernelSetGroupSize, ze_kernel_handle_t k, uint32_t x, uint32_t y, uint32_t z) {
    if (y != 1 || z != 1) fail("Unexpected group size");
    ((Kernel *)k)->size = x;
    DONE;
}
STUB(zeKernelSetArgumentValue, ze_kernel_handle_t k, uint32_t i, size_t n, const void *v) {
    Kernel *kernel = (Kernel *)k;
    if (i >= (kernel->kind == SERIAL_KIND ? 6u : 7u) || n != sizeof(void *)) fail("Unexpected argument");
    memcpy(&kernel->args[i], v, n);
    DONE;
}
STUB(zeCommandListCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_command_list_desc_t *l,
     ze_command_list_handle_t *o) {
    (void)c; (void)d; (void)l;
    *o = calloc(1, sizeof(List));
    return *o ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
}
// A launch keeps the arguments that the kernel has when it is appended,
// and follows its timestamp and a barrier.
STUB(zeCommandListAppendLaunchKernel, ze_command_list_handle_t l, ze_kernel_handle_t k, const ze_group_count_t *g,
     ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    List *list = (List *)l;
    if (e || n || w || list->closed || list->launches >= LAUNCHES || list->stamped != list->launches+1 ||
        list->barriers != 2*list->stamped) fail("Unexpected launch");
    list->k[list->launches] = *(Kernel *)k;
    list->grid[list->launches++] = *g;
    DONE;
}
STUB(zeCommandListAppendBarrier, ze_command_list_handle_t l, ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    (void)e; (void)n; (void)w;
    ++((List *)l)->barriers;
    DONE;
}
STUB(zeCommandListAppendWriteGlobalTimestamp, ze_command_list_handle_t l, uint64_t *dst, ze_event_handle_t e,
     uint32_t n, ze_event_handle_t *w) {
    List *list = (List *)l;
    // After the barrier that ends the launch before it.
    if (e || n || w || list->closed || list->stamped != list->launches || list->barriers != 2*list->stamped+1)
        fail("Unexpected timestamp");
    list->stamp[list->stamped++] = dst;
    DONE;
}
STUB(zeCommandListClose, ze_command_list_handle_t l) { ((List *)l)->closed = 1; DONE; }

static void call(const Kernel *k) {
    void *const *v = k->args;
    switch (k->kind) {
    case 0: many_control(v[0], v[1], v[2], v[3], v[4], v[5], v[6]); break;
    case 1: many_read8(v[0], v[1], v[2], v[3], v[4], v[5], v[6]); break;
    case 2: many_shared16(v[0], v[1], v[2], v[3], v[4], v[5], v[6]); break;
    case 3: many_shared32(v[0], v[1], v[2], v[3], v[4], v[5], v[6]); break;
    case 4: many_shared64(v[0], v[1], v[2], v[3], v[4], v[5], v[6]); break;
    case 5: many_shared128(v[0], v[1], v[2], v[3], v[4], v[5], v[6]); break;
    default: many_serial(v[0], v[1], v[2], v[3], v[4], v[5]);
    }
}

static ucontext_t home, turns[LANES];
static char stacks[LANES][STACK];
static int ended[LANES];
static const Kernel *current;
static void lane_yield(void) {
    if (swapcontext(&turns[active_lane], &home)) fail("swapcontext");
}
static void lane_body(void) {
    call(current);
    ended[active_lane] = 1;
}

// One workgroup. Its lanes run one after the other, each up to its next
// barrier or to its end: subgroup after subgroup, and within a subgroup
// lane zero last, because it stores the sums of the others. All lanes meet
// the same barriers, so a turn is what the group does between two of them.
static void workgroup(const Kernel *k) {
    // Static: the values survive the switches between the lanes.
    static uint32_t done, used, turn;
    if (k->size == 16 && k->kind != 2) {
        // No other subgroup: a barrier cannot come.
        for (active_lane = 16; active_lane--;) {
            result_index = 0;
            call(k);
            if (result_index > used) used = result_index;
        }
        memset(accumulators, 0, used*sizeof(*accumulators));
        used = 0;
        return;
    }
    current = k;
    for (uint32_t i = 0; i < k->size; ++i) {
        if (getcontext(&turns[i])) fail("getcontext");
        turns[i].uc_stack.ss_sp = stacks[i];
        turns[i].uc_stack.ss_size = STACK;
        turns[i].uc_link = &home;
        makecontext(&turns[i], lane_body, 0);
        ended[i] = 0;
    }
    for (done = used = turn = 0; !done; ++turn) {
        if (turn > 2*SLOTS) fail("Too many barriers");
        for (uint32_t s = 0; s < k->size/16; ++s) {
            memset(accumulators, 0, used*sizeof(*accumulators));
            used = 0;
            for (uint32_t i = 16; i--;) {
                active_lane = 16*s + i;
                result_index = 0;
                if (swapcontext(&home, &turns[active_lane])) fail("swapcontext");
                if (result_index > used) used = result_index;
            }
        }
        for (uint32_t i = 0; i < k->size; ++i) done += ended[i] != 0;
        if (done && done != k->size) fail("Lanes disagree on a barrier");
    }
    memset(accumulators, 0, used*sizeof(*accumulators));
}

static void execute(const Kernel *k, ze_group_count_t g) {
    const uint32_t *p = k->args[1];
    if (k->args[0] != arena) fail("Unexpected arena");
    // The grids and the group sizes that the kernels require.
    if (k->size != (k->kind >= 2 && k->kind < SERIAL_KIND ? 4u << k->kind : 16u) || g.groupCountX != ROWS ||
        g.groupCountY != 1 || g.groupCountZ != (k->kind == SERIAL_KIND ? 8*p[4] : 32u)) fail("Unexpected grid");
    grid[0] = g.groupCountX; grid[1] = g.groupCountY; grid[2] = g.groupCountZ;
    for (group[2] = 0; group[2] < grid[2]; ++group[2]) for (group[1] = 0; group[1] < grid[1]; ++group[1])
        for (group[0] = 0; group[0] < grid[0]; ++group[0]) workgroup(k);
    const char *fault = getenv(k->kind == SERIAL_KIND ? "WRONG_SERIAL" : "WRONG_GPU");
    for (uint32_t slot = 0; fault && slot < 8*p[4]; ++slot) {
        if (!(arena[p[8] + slot] >= 0.0f)) continue;
        arena[p[1] + slot*512] += 1.0f;
        break;
    }
}

STUB(zeCommandQueueExecuteCommandLists, ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *l, ze_fence_handle_t f) {
    const List *list = (const List *)*l;
    if (q || n != 1 || f || !list->closed || list->launches != LAUNCHES || list->stamped != LAUNCHES+1)
        fail("Unexpected submission");
    for (uint32_t i = 0; i < list->launches; ++i) {
        *list->stamp[i] = now_ns() & 0xffffffffu;
        execute(&list->k[i], list->grid[i]);
    }
    *list->stamp[LAUNCHES] = now_ns() & 0xffffffffu;
    DONE;
}

int main(void) { return probe(); }

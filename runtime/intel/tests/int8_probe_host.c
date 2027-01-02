// Run the 8-bit probe with a driver stub that executes the kernels of
// mat.cl, q8_probe.cl and q8_matrix.cl on the processor, lane by lane, with
// their guards and item rules. Its times are not those of a GPU. The
// integer dot product and the matrix built-in are emulated from their
// definitions, so only the device tests the instructions themselves.
// WRONG_GPU=1 stores one wrong value per product launch, WRONG_ROUND=1 one
// wrong byte per rounding, and NO_MATRIX=1 leaves the matrix kernel out of
// the module. FULL_SIZE keeps the rows of the device run.
#ifndef FULL_SIZE
#define ROWS 2
#define ROUNDS 2
#define WARM_MS 20
#define BUDGET_MS 60000 // both rounds
#define RUN_LIMIT_S 100
#endif
#define main probe
#include "../int8_probe.c"
#undef main

// A Z group visits up to 32 slots with 8 chains of gate and up.
#define BS_ACCUMULATORS 1024
#include "mat_host.c"
// 1 replays a subgroup once every lane has published what the others need.
static int replay;
static uint top_index, mm_calls;
static float tops[2];
static uint mm_inputs[32*16*4*2][8][8];
static float sub_group_reduce_max(float value) {
    float *top = &tops[top_index++ % 2];
    if (!replay && value > *top) *top = value;
    return *top;
}
#define intel_sub_group_block_write(ptr, value) ((ptr)[get_sub_group_local_id()] = (value))
#define intel_sub_group_block_write_uc(ptr, value) ((ptr)[get_sub_group_local_id()] = (value))
static int dot_acc_sat_4x8packed_ss_int(uint x, uint y, int acc) {
    for (uint i = 0; i < 4; ++i) acc += (int8_t)(x >> (8*i)) * (int8_t)(y >> (8*i));
    return acc;
}
static int dot_4x8packed_ss_int(uint x, uint y) { return dot_acc_sat_4x8packed_ss_int(x, y, 0); }
// The sample code of the extension: row t of the result of a lane adds,
// for each lane k, the dot product of the four bytes that lane k holds of
// row t with the four bytes k of the column of this lane.
static void bs_mm_step(const uint *x, const uint *w, int *acc, const uint n) {
    assert(mm_calls < sizeof(mm_inputs)/sizeof(*mm_inputs) && active_lane < 8);
    if (!replay) {
        memcpy(mm_inputs[mm_calls++][active_lane], x, n*sizeof(uint));
        return;
    }
    for (uint t = 0; t < n; ++t) for (uint k = 0; k < 8; ++k)
        acc[t] = dot_acc_sat_4x8packed_ss_int(mm_inputs[mm_calls][k][t], w[k], acc[t]);
    ++mm_calls;
}
#include "../q8_probe.cl"
#include "../q8_matrix.cl"
#undef kernel
#undef global
#undef local
#undef constant

const unsigned char _binary_q8_bin_start[1], _binary_q8_bin_end[1];
enum { CONTROL, DOT, MATRIX, ROUND, KINDS };
static const char *const kernel_names[KINDS] = {"wide_gu", "wide_gu_q8", "wide_gu_mm", "q8_round"};
typedef struct { void *args[9]; uint32_t size, kind; } Kernel;
// A list: its launches, and the timestamp before each and after the last.
typedef struct { Kernel k[LAUNCHES]; ze_group_count_t grid[LAUNCHES]; uint64_t *stamp[LAUNCHES+1];
                 uint32_t launches, stamped, barriers, closed; } List;
static Kernel kernels[KINDS];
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
    for (uint32_t i = 0; i < KINDS; ++i) {
        if (strcmp(k->pKernelName, kernel_names[i]) || (i == MATRIX && getenv("NO_MATRIX"))) continue;
        kernels[i].kind = i;
        *o = (ze_kernel_handle_t)&kernels[i];
        DONE;
    }
    return ZE_RESULT_ERROR_UNKNOWN; // the loader names the missing kernel
}
STUB(zeKernelSetGroupSize, ze_kernel_handle_t k, uint32_t x, uint32_t y, uint32_t z) {
    if (y != 1 || z != 1) fail("Unexpected group size");
    ((Kernel *)k)->size = x;
    DONE;
}
STUB(zeKernelSetArgumentValue, ze_kernel_handle_t k, uint32_t i, size_t n, const void *v) {
    Kernel *kernel = (Kernel *)k;
    if (i >= (kernel->kind == ROUND ? 4u : kernel->kind == CONTROL ? 7u : 9u) || n != sizeof(void *)) fail("Unexpected argument");
    memcpy(&kernel->args[i], v, n);
    DONE;
}
STUB(zeCommandListCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_command_list_desc_t *l,
     ze_command_list_handle_t *o) {
    (void)c; (void)d; (void)l;
    *o = calloc(1, sizeof(List));
    return *o ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
}
// A launch keeps the arguments that the kernel has when it is appended.
STUB(zeCommandListAppendLaunchKernel, ze_command_list_handle_t l, ze_kernel_handle_t k, const ze_group_count_t *g,
     ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    List *list = (List *)l;
    // A timed launch follows its timestamp and a barrier.
    if (e || n || w || list->closed || list->launches >= LAUNCHES ||
        (list->stamped && (list->stamped != list->launches+1 || list->barriers != 2*list->stamped)))
        fail("Unexpected launch");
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

// One subgroup. The lanes run one after the other: lane zero last where it
// stores the sums of the others, and twice where every lane needs a value
// of the whole subgroup.
static void subgroup(const Kernel *k) {
    void *const *v = k->args;
    if (k->kind == CONTROL || k->kind == DOT) {
        memset(accumulators, 0, sizeof(accumulators));
        for (active_lane = 16; active_lane--;) {
            result_index = 0;
            if (k->kind == CONTROL) wide_gu(v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
            else wide_gu_q8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
        }
        return;
    }
    tops[0] = tops[1] = 0.0f;
    for (replay = 0; replay < 2; ++replay)
        for (active_lane = 0; active_lane < k->size; ++active_lane) {
            top_index = mm_calls = 0;
            if (k->kind == ROUND) q8_round(v[0], v[1], v[2], v[3]);
            else wide_gu_mm(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
        }
    replay = 0;
}

static void execute(const Kernel *k, ze_group_count_t g) {
    const uint32_t *p = k->args[1];
    if (k->args[0] != arena) fail("Unexpected arena");
    // The grids and the group sizes that the kernels require.
    if (k->kind == ROUND ? k->size != 16 || g.groupCountX != 16 || g.groupCountY != p[4] || g.groupCountZ != 1
        : k->size != (k->kind == MATRIX ? 8u : 16u) || g.groupCountY != 1 || g.groupCountZ != 32 ||
          g.groupCountX != (k->kind == MATRIX ? (ROWS+7)/8 : ROWS)) fail("Unexpected grid");
    grid[0] = g.groupCountX; grid[1] = g.groupCountY; grid[2] = g.groupCountZ;
    for (group[2] = 0; group[2] < grid[2]; ++group[2]) for (group[1] = 0; group[1] < grid[1]; ++group[1])
        for (group[0] = 0; group[0] < grid[0]; ++group[0]) subgroup(k);
    if (k->kind == ROUND) {
        if (getenv("WRONG_ROUND")) *(unsigned char *)k->args[2] += 2;
        return;
    }
    for (uint32_t slot = 0; getenv("WRONG_GPU") && slot < 8*p[4]; ++slot) {
        if (!(arena[p[8] + slot] >= 0.0f)) continue;
        arena[p[1] + slot*512] += 1.0f;
        break;
    }
}

STUB(zeCommandQueueExecuteCommandLists, ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *l, ze_fence_handle_t f) {
    const List *list = (const List *)*l;
    if (q || n != 1 || f || !list->closed || !list->launches ||
        (list->stamped && (list->launches != LAUNCHES || list->stamped != LAUNCHES+1))) fail("Unexpected submission");
    for (uint32_t i = 0; i < list->launches; ++i) {
        if (list->stamped) *list->stamp[i] = now_ns() & 0xffffffffu;
        execute(&list->k[i], list->grid[i]);
    }
    if (list->stamped) *list->stamp[LAUNCHES] = now_ns() & 0xffffffffu;
    DONE;
}

int main(void) { return probe(); }

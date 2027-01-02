// Run the expert probe with a driver stub. The stub runs `wide_gu` on the
// processor with the guards and the item rules of the kernel, so its times
// are not those of a GPU. WRONG_GPU=1 stores one wrong value per launch.
// FULL_SIZE keeps the rows of the device run.
#ifndef FULL_SIZE
#define ROWS 2
#define ROUNDS 2
#define RUN_LIMIT_S 100
#endif
#define main probe
#include "../expert_probe.c"
#undef main

const unsigned char _binary_target_bin_start[1], _binary_target_bin_end[1];
typedef struct { void *args[7]; ze_group_count_t grid; uint32_t launches, closed; } List;
static void *bound[7];
#define STUB(name, ...) ze_result_t name(__VA_ARGS__)
#define DONE return ZE_RESULT_SUCCESS

STUB(zeInit, ze_init_flags_t f) { (void)f; DONE; }
STUB(zeDriverGet, uint32_t *n, ze_driver_handle_t *d) { *n = 1; if (d) *d = (void *)bound; DONE; }
STUB(zeDeviceGet, ze_driver_handle_t d, uint32_t *n, ze_device_handle_t *v) { (void)d; *n = 1; if (v) *v = (void *)bound; DONE; }
STUB(zeDeviceGetProperties, ze_device_handle_t d, ze_device_properties_t *p) {
    (void)d;
    p->type = ZE_DEVICE_TYPE_GPU; p->vendorId = 0x8086; p->deviceId = 0x7d51;
    p->flags = ZE_DEVICE_PROPERTY_FLAG_INTEGRATED;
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
    if (strcmp(k->pKernelName, "wide_gu")) fail("Unexpected kernel");
    *o = (ze_kernel_handle_t)bound;
    DONE;
}
STUB(zeKernelSetGroupSize, ze_kernel_handle_t k, uint32_t x, uint32_t y, uint32_t z) {
    (void)k;
    if (x != 16 || y != 1 || z != 1) fail("Unexpected group size");
    DONE;
}
STUB(zeKernelSetArgumentValue, ze_kernel_handle_t k, uint32_t i, size_t n, const void *v) {
    (void)k;
    if (i >= 7 || n != sizeof(void *)) fail("Unexpected argument");
    memcpy(&bound[i], v, n);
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
    if ((void *)k != bound || e || n || w || list->closed || list->launches++) fail("Unexpected launch");
    memcpy(list->args, bound, sizeof(bound));
    list->grid = *g;
    DONE;
}
STUB(zeCommandListAppendBarrier, ze_command_list_handle_t l, ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    (void)l; (void)e; (void)n; (void)w; DONE;
}
STUB(zeCommandListClose, ze_command_list_handle_t l) { ((List *)l)->closed = 1; DONE; }

static uint32_t member(const uint32_t *item, uint32_t t) { return (item[t/2] >> (16*(t%2))) & 0xffffu; }

// bs_item_count of mat.cl.
static uint32_t item_count(const uint32_t *item, uint32_t slot, uint32_t slots, const float *ids) {
    if ((item[0] & 0xffffu) != slot+1) return 0;
    uint32_t count = 1, previous = slot/8, ended = 0;
    for (uint32_t t = 1; t < 8; ++t) {
        const uint32_t m = member(item, t);
        if (!m) { ended = 1; continue; }
        if (ended || m > slots || (m-1)/8 <= previous || ids[m-1] != ids[slot]) return 0;
        previous = (m-1)/8;
        ++count;
    }
    return count;
}

STUB(zeCommandQueueExecuteCommandLists, ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *l, ze_fence_handle_t f) {
    const List *list = (const List *)*l;
    if (q || n != 1 || f || !list->closed || list->launches != 1) fail("Unexpected submission");
    float *a = list->args[0];
    const uint32_t *p = list->args[1], *items = list->args[6], batch = p[4];
    const ze_group_count_t g = list->grid;
    if (a != arena || g.groupCountY != 1 || g.groupCountX > 512 || !g.groupCountZ || !batch || batch > 256 ||
        p[20] != 2 || p[2] != 2048 || p[3] != 512 || p[5] != 67 || p[6] != 528 || p[7] != 8 || p[10] ||
        p[12] != 256 || p[14] != 800 || !p[11] || p[11] >= 256 || p[15] != 256-p[11]) fail("Unexpected wide_gu");
    // Every slot belongs to one Z group, whatever their number is.
    for (uint32_t slot = 0; slot < 8*batch; ++slot) {
        const uint32_t *item = items + 4*slot, live = item_count(item, slot, 8*batch, a + p[8]);
        const float id = a[p[8] + slot];
        if (!live || !(id >= 0.0f && id < 256.0f)) continue;
        const float low = a[p[9] + (uint32_t)id], high = a[p[13] + (uint32_t)id];
        const int pentary = low == -1.0f;
        if (pentary ? !(high >= 0.0f && high < (float)p[15]) : !(low >= 0.0f && low < (float)p[11])) continue;
        for (uint32_t row = 0; row < g.groupCountX; ++row) {
            const size_t offset = ((size_t)(pentary ? high : low)*512 + row)*(pentary ? 800 : 528);
            for (uint32_t t = 0; t < live; ++t) {
                const uint32_t target = member(item, t) - 1;
                float out[2];
                reference(a + p[0] + target/8*2048, (unsigned char *)list->args[2+pentary] + offset,
                          (unsigned char *)list->args[4+pentary] + offset, pentary, out);
                a[p[1] + target*512 + row] = out[0];
                a[p[16] + target*512 + row] = out[1];
            }
        }
        if (getenv("WRONG_GPU")) a[p[1] + slot*512] += 1.0f;
    }
    DONE;
}

int main(void) { return probe(); }

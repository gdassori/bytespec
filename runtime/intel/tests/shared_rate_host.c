// Run the shared rate probe with a driver stub. The stub reads the weights
// on the processor, so the rates are not those of a GPU.
#define WINDOW_MS 4
#define GPU_BYTES (1u << 20)
#define CPU_BYTES (2u << 20)
// Small build machines have fewer processors than the probe needs.
#define REUSE_PROCESSORS
#define main probe
#include "../shared_rate.c"
#undef main

const unsigned char _binary_target_bin_start[1], _binary_target_bin_end[1];
static void *args[2];
#define STUB(name, ...) ze_result_t name(__VA_ARGS__)
#define DONE return ZE_RESULT_SUCCESS

STUB(zeInit, ze_init_flags_t f) { (void)f; DONE; }
STUB(zeDriverGet, uint32_t *n, ze_driver_handle_t *d) { *n = 1; if (d) *d = (void *)&args; DONE; }
STUB(zeDeviceGet, ze_driver_handle_t d, uint32_t *n, ze_device_handle_t *v) { (void)d; *n = 1; if (v) *v = (void *)&args; DONE; }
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
     ze_command_queue_handle_t *o) { (void)c; (void)d; (void)q; *o = NULL; DONE; }
STUB(zeMemAllocShared, ze_context_handle_t c, const ze_device_mem_alloc_desc_t *a, const ze_host_mem_alloc_desc_t *h,
     size_t bytes, size_t align, ze_device_handle_t d, void **o) {
    (void)c; (void)a; (void)h; (void)d;
    *o = aligned_alloc(align, (bytes+align-1)/align*align);
    return *o ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
}
STUB(zeKernelCreate, ze_module_handle_t m, const ze_kernel_desc_t *k, ze_kernel_handle_t *o) {
    (void)m;
    if (strcmp(k->pKernelName, "stream_read")) fail("Unexpected kernel");
    *o = NULL;
    DONE;
}
STUB(zeKernelSetGroupSize, ze_kernel_handle_t k, uint32_t x, uint32_t y, uint32_t z) {
    (void)k;
    if (x != 128 || y != 1 || z != 1) fail("Unexpected group size");
    DONE;
}
STUB(zeKernelSetArgumentValue, ze_kernel_handle_t k, uint32_t i, size_t n, const void *v) { (void)k; memcpy(&args[i], v, n); DONE; }
STUB(zeCommandListCreate, ze_context_handle_t c, ze_device_handle_t d, const ze_command_list_desc_t *l,
     ze_command_list_handle_t *o) { (void)c; (void)d; (void)l; *o = NULL; DONE; }
STUB(zeCommandListAppendLaunchKernel, ze_command_list_handle_t l, ze_kernel_handle_t k, const ze_group_count_t *g,
     ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    (void)l; (void)k; (void)e; (void)n; (void)w;
    if (g->groupCountX != GROUPS || g->groupCountY != 1 || g->groupCountZ != 1) fail("Unexpected grid");
    DONE;
}
STUB(zeCommandListAppendBarrier, ze_command_list_handle_t l, ze_event_handle_t e, uint32_t n, ze_event_handle_t *w) {
    (void)l; (void)e; (void)n; (void)w; DONE;
}
STUB(zeCommandListClose, ze_command_list_handle_t l) { (void)l; DONE; }
STUB(zeCommandQueueExecuteCommandLists, ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *l, ze_fence_handle_t f) {
    (void)q; (void)n; (void)l; (void)f;
    const uint32_t *src = args[0];
    uint32_t *out = args[1];
    for (size_t g = 0; g < GROUPS; ++g) for (size_t lane = 0; lane < 128; ++lane) {
        const uint32_t *p = src + 4*(4096*g + lane);
        uint32_t x = 0;
        for (size_t j = 0; j < 32; ++j) x ^= p[512*j] ^ p[512*j+1] ^ p[512*j+2] ^ p[512*j+3];
        out[g*128+lane] = x ^ (getenv("WRONG_GPU") && g == 3 && lane == 5);
    }
    DONE;
}

int main(void) { return probe(); }

// Linux/Level Zero projection harness. No runtime compiler or fallback device.
#include "device.h"

enum { ROWS = 207360, WIDTH = 2048, BLOCKS = ROWS * (WIDTH / 128), CYCLES = 5 };
extern const unsigned char _binary_u27_bin_start[], _binary_u27_bin_end[];
static const char *const names[] = {"control", "visa"};

int main(int argc, char **argv) {
    if (argc != 3) fail("Expected packed input and output paths");
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    ze_driver_handle_t driver;
    ze_device_properties_t props;
    ze_device_handle_t dev = find_gpu(&driver, &props);
    const uint32_t bits = props.kernelTimestampValidBits;
    if (!bits || bits > 64 || !props.timerResolution) fail("Invalid GPU clock");
    const uint64_t mask = UINT64_MAX >> (64 - bits);

    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ze_context_handle_t ctx;
    ZE(zeContextCreate(driver, &cd, &ctx));
    ze_module_handle_t module = load_native(driver, ctx, dev, _binary_u27_bin_start,
                                             _binary_u27_bin_end);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .ordinal = compute_ordinal(dev), .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &list));
    ze_event_pool_desc_t pd = {.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, .count = 1,
        .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP};
    ze_event_pool_handle_t pool;
    ZE(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
    ze_event_desc_t ed = {.stype = ZE_STRUCTURE_TYPE_EVENT_DESC, .signal = ZE_EVENT_SCOPE_FLAG_HOST};
    ze_event_handle_t event;
    ZE(zeEventCreate(pool, &ed, &event));

    // Inputs are shared by both kernels. Output is poisoned before each launch.
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void *args[5];
    const size_t sizes[] = {BLOCKS * 64, BLOCKS * 16, BLOCKS * 4, ROWS * 4, WIDTH * 4};
    FILE *input = fopen(argv[1], "rb");
    if (!input) fail("Cannot open packed input");
    for (size_t i = 0; i < 5; i++) {
        ZE(zeMemAllocShared(ctx, &dd, &hd, sizes[i], 64, dev, &args[i]));
        if (i != 3 && fread(args[i], 1, sizes[i], input) != sizes[i]) fail("Truncated input");
    }
    if (fgetc(input) != EOF || ferror(input) || fclose(input)) fail("Invalid input");
    ze_kernel_handle_t kernels[2];
    for (unsigned arm = 0; arm < 2; arm++) {
        ze_kernel_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = names[arm]};
        ZE(zeKernelCreate(module, &desc, &kernels[arm]));
        ZE(zeKernelSetGroupSize(kernels[arm], 16, 1, 1));
        for (uint32_t i = 0; i < 5; i++)
            ZE(zeKernelSetArgumentValue(kernels[arm], i, sizeof(args[i]), &args[i]));
    }

    printf("{\"vendor\":%u,\"device\":%u,\"frequency_hz\":%" PRIu64 ",\"timestamp_bits\":%u,\"samples\":[",
           props.vendorId, props.deviceId, props.timerResolution, bits);
    ze_group_count_t groups = {.groupCountX = 256, .groupCountY = ROWS / 256, .groupCountZ = 1};
    _Static_assert(ROWS % 256 == 0, "Dispatch must cover exactly the low shard");
    const unsigned order[] = {0, 1, 1, 0};
    unsigned char *saved = malloc(2 * sizes[3]);
    if (!saved) fail("No output storage");
    for (int sample = -2; sample < 4 * CYCLES; sample++) {
        unsigned arm = sample < 0 ? (unsigned)(sample + 2) : order[sample % 4];
        memset(args[3], 0xff, sizes[3]);
        uint64_t start = now_ns();
        ZE(zeCommandListAppendLaunchKernel(list, kernels[arm], &groups, event, 0, NULL));
        uint64_t wall = now_ns() - start;
        ze_kernel_timestamp_result_t stamp;
        ZE(zeEventQueryKernelTimestamp(event, &stamp));
        ZE(zeEventHostReset(event));
        uint64_t ticks = (stamp.global.kernelEnd - stamp.global.kernelStart) & mask;
        unsigned char *snapshot = saved + arm * sizes[3];
        if (sample < 0) {
            memcpy(snapshot, args[3], sizes[3]);
        } else {
            if (memcmp(snapshot, args[3], sizes[3])) fail("Non-repeatable kernel output");
            printf("%s{\"arm\":\"%s\",\"ticks\":%" PRIu64 ",\"wall_ns\":%" PRIu64 "}",
                   sample ? "," : "", names[arm], ticks, wall);
        }
    }
    FILE *out = fopen(argv[2], "wbx");
    if (!out || fwrite(saved, sizes[3], 2, out) != 2 || fclose(out)) fail("Output write failed");
    free(saved);
    for (unsigned arm = 0; arm < 2; arm++) ZE(zeKernelDestroy(kernels[arm]));
    for (unsigned i = 0; i < 5; i++) ZE(zeMemFree(ctx, args[i]));
    ZE(zeEventDestroy(event));
    ZE(zeEventPoolDestroy(pool));
    ZE(zeCommandListDestroy(list));
    ZE(zeModuleDestroy(module));
    ZE(zeContextDestroy(ctx));
    puts("]}");
    return 0;
}

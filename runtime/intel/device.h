#ifndef BYTESPEC_INTEL_DEVICE_H
#define BYTESPEC_INTEL_DEVICE_H
#include <level_zero/ze_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

#define ZE(call) do { \
    ze_result_t status_ = (call); \
    if (status_ != ZE_RESULT_SUCCESS) { \
        fprintf(stderr, "%s failed: 0x%x\n", #call, (unsigned)status_); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("clock_gettime");
    return UINT64_C(1000000000) * t.tv_sec + t.tv_nsec;
}

static ze_device_handle_t find_gpu(ze_driver_handle_t *driver, ze_device_properties_t *props) {
    uint32_t count = 0;
    ze_driver_handle_t drivers[16];
    ZE(zeDriverGet(&count, NULL));
    if (!count || count > 16) fail("Unexpected driver count");
    ZE(zeDriverGet(&count, drivers));
    for (uint32_t d = 0; d < count; d++) {
        uint32_t n = 0;
        ze_device_handle_t devices[16];
        ZE(zeDeviceGet(drivers[d], &n, NULL));
        if (!n || n > 16) continue;
        ZE(zeDeviceGet(drivers[d], &n, devices));
        for (uint32_t i = 0; i < n; i++) {
            *props = (ze_device_properties_t){.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
            ZE(zeDeviceGetProperties(devices[i], props));
            if (props->type == ZE_DEVICE_TYPE_GPU && props->vendorId == 0x8086 &&
                props->deviceId == 0x7d51 && (props->flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)) {
                *driver = drivers[d];
                return devices[i];
            }
        }
    }
    fail("No integrated 8086:7d51 GPU");
    return NULL;
}

static uint32_t compute_ordinal(ze_device_handle_t dev) {
    uint32_t n = 0;
    ze_command_queue_group_properties_t groups[32] = {0};
    ZE(zeDeviceGetCommandQueueGroupProperties(dev, &n, NULL));
    if (!n || n > 32) fail("Unexpected queue count");
    for (uint32_t i = 0; i < n; i++) groups[i].stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE(zeDeviceGetCommandQueueGroupProperties(dev, &n, groups));
    for (uint32_t i = 0; i < n; i++)
        if (groups[i].numQueues && (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
            return i;
    fail("No compute queue");
    return 0;
}

static ze_module_handle_t load_native(ze_driver_handle_t driver, ze_context_handle_t ctx,
                                      ze_device_handle_t dev, const unsigned char *start,
                                      const unsigned char *end) {
    ze_module_handle_t module = NULL;
    ze_module_build_log_handle_t log = NULL;
    ze_module_desc_t desc = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC, .format = ZE_MODULE_FORMAT_NATIVE,
        .inputSize = (uintptr_t)end - (uintptr_t)start,
        .pInputModule = start,
    };
    ze_result_t status = zeModuleCreate(ctx, dev, &desc, &module, &log);
    if (status != ZE_RESULT_SUCCESS) {
        // Native binary compatibility errors may leave the build log empty.
        const char *reason = NULL;
        if (zeDriverGetLastErrorDescription(driver, &reason) == ZE_RESULT_SUCCESS && reason)
            fprintf(stderr, "zeModuleCreate: %.2048s\n", reason);
    }
    if (log) {
        if (status != ZE_RESULT_SUCCESS) {
            size_t size = 0;
            ZE(zeModuleBuildLogGetString(log, &size, NULL));
            if (size && size < 16384) {
                char message[16384] = {0};
                ZE(zeModuleBuildLogGetString(log, &size, message));
                fprintf(stderr, "%s\n", message);
            }
        }
        ZE(zeModuleBuildLogDestroy(log));
    }
    ZE(status);
    return module;
}

#endif

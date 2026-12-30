// T3_2 matrix-vector: fork CPU repack kernel vs a Vulkan compute shader, same data.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <vulkan/vulkan.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "fail line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    const int COLS = argc > 1 ? atoi(argv[1]) : 2048, ROWS = argc > 2 ? atoi(argv[2]) : 512;
    const int NMAT = argc > 3 ? atoi(argv[3]) : 960, THREADS = argc > 4 ? atoi(argv[4]) : 6;
    const size_t row_bytes = (size_t) COLS / 512 * 108, mat_bytes = row_bytes * ROWS;
    std::mt19937 rng(1); std::uniform_real_distribution<float> u(-1, 1);

    std::vector<uint8_t> weights(mat_bytes * NMAT);
    std::vector<float> src((size_t) COLS * ROWS), x(COLS), ref(ROWS);
    ggml_quantize_init(GGML_TYPE_T3_2);
    for (int m = 0; m < 8; m++) {           // 8 distinct matrices, copied: distinct addresses, cheap to build
        for (auto & v : src) v = u(rng);
        ggml_quantize_chunk(GGML_TYPE_T3_2, src.data(), weights.data() + m * mat_bytes, 0, ROWS, COLS, nullptr);
    }
    for (int m = 8; m < NMAT; m++) memcpy(&weights[m * mat_bytes], &weights[(m % 8) * mat_bytes], mat_bytes);
    for (auto & v : x) v = u(rng);
    {   // exact float reference for matrix 0
        std::vector<float> d(COLS);
        const auto * tr = ggml_get_type_traits(GGML_TYPE_T3_2);
        for (int r = 0; r < ROWS; r++) {
            tr->to_float(&weights[r * row_bytes], d.data(), COLS);
            double s = 0; for (int c = 0; c < COLS; c++) s += (double) d[c] * x[c];
            ref[r] = (float) s;
        }
    }
    auto relerr = [&](const float * y) { double e = 0, n = 0; for (int r = 0; r < ROWS; r++) { e += (y[r]-ref[r])*(y[r]-ref[r]); n += ref[r]*ref[r]; } return sqrt(e/n); };

    // ---- CPU: repack buffer type, as the model loader uses it
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, THREADS);
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t bt = ggml_backend_cpu_buffer_type();
    if (get_extra) for (auto * p = get_extra(dev); p && *p; p++) if (strstr(ggml_backend_buft_name(*p), "REPACK")) bt = *p;
    printf("cpu weight buffer: %s, %d threads\n", ggml_backend_buft_name(bt), THREADS);

    ggml_context * wctx = ggml_init({ggml_tensor_overhead() * (size_t) (NMAT + 1), nullptr, true});
    std::vector<ggml_tensor *> W(NMAT);
    for (auto & t : W) t = ggml_new_tensor_2d(wctx, GGML_TYPE_T3_2, COLS, ROWS);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, bt); CHECK(wbuf);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int m = 0; m < NMAT; m++) ggml_backend_tensor_set(W[m], &weights[m * mat_bytes], 0, mat_bytes);

    ggml_context * gctx = ggml_init({ggml_tensor_overhead() * (size_t) (2 * NMAT + 8) + ggml_graph_overhead_custom(2 * NMAT + 8, false), nullptr, true});
    ggml_tensor * X = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, COLS);
    ggml_cgraph * g = ggml_new_graph_custom(gctx, 2 * NMAT + 8, false);
    std::vector<ggml_tensor *> Y(NMAT);
    for (int m = 0; m < NMAT; m++) { Y[m] = ggml_mul_mat(gctx, W[m], X); ggml_build_forward_expand(g, Y[m]); }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    for (int m = 0; m < NMAT; m++) ggml_set_output(Y[m]);
    ggml_set_input(X);
    CHECK(ggml_gallocr_alloc_graph(ga, g));
    ggml_backend_tensor_set(X, x.data(), 0, COLS * 4);
    double tcpu = 1e9;
    for (int it = 0; it < 6; it++) { double t = now(); CHECK(ggml_backend_graph_compute(cpu, g) == GGML_STATUS_SUCCESS); if (it) tcpu = std::min(tcpu, now() - t); }
    std::vector<float> yc(ROWS); ggml_backend_tensor_get(Y[0], yc.data(), 0, ROWS * 4);

    // ---- Vulkan
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai;
    VkInstance inst; CHECK(vkCreateInstance(&ici, 0, &inst) == VK_SUCCESS);
    uint32_t n = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &n, pds); CHECK(n);
    VkPhysicalDevice pd = pds[0]; VkPhysicalDeviceProperties pp;
    for (uint32_t i = 0; i < n; i++) { vkGetPhysicalDeviceProperties(pds[i], &pp); if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { pd = pds[i]; break; } }
    vkGetPhysicalDeviceProperties(pd, &pp); printf("gpu: %s\n", pp.deviceName);
    uint32_t nq = 16; VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    uint32_t fam = 0; while (fam < nq && !(qf[fam].queueFlags & VK_QUEUE_COMPUTE_BIT)) fam++;
    float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = fam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.shaderIntegerDotProduct = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f13; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice d; CHECK(vkCreateDevice(pd, &dci, 0, &d) == VK_SUCCESS);
    VkQueue q; vkGetDeviceQueue(d, fam, 0, &q);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkBuffer buf[5]; void * map[5];
    float grid[256]; for (int k = 0; k < 256; k++) grid[k] = k ? (float) pow(2.0, (k - 328) / 32.0) : 0.0f;
    const size_t sz[5] = {weights.size(), (size_t) COLS, (size_t) COLS / 32 * 8, sizeof grid, (size_t) ROWS * 4 * NMAT};
    for (int i = 0; i < 5; i++) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = sz[i]; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        CHECK(vkCreateBuffer(d, &bi, 0, &buf[i]) == VK_SUCCESS);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(d, buf[i], &mr);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t t = 0; while (t < mp.memoryTypeCount && !((mr.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want)) t++;
        CHECK(t < mp.memoryTypeCount);
        VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mi.allocationSize = mr.size; mi.memoryTypeIndex = t;
        VkDeviceMemory mem; CHECK(vkAllocateMemory(d, &mi, 0, &mem) == VK_SUCCESS);
        vkBindBufferMemory(d, buf[i], mem, 0); CHECK(vkMapMemory(d, mem, 0, VK_WHOLE_SIZE, 0, &map[i]) == VK_SUCCESS);
    }
    memcpy(map[0], weights.data(), weights.size());
    memcpy(map[3], grid, sizeof grid);
    {   // int8 activations, one scale per 32
        int8_t * xq = (int8_t *) map[1]; float * xs = (float *) map[2];
        for (int c = 0; c < COLS / 32; c++) {
            float mx = 0; for (int j = 0; j < 32; j++) mx = std::max(mx, fabsf(x[32*c+j]));
            const float s = mx / 127; int sum = 0;
            for (int j = 0; j < 32; j++) { xq[32*c+j] = (int8_t) lrintf(x[32*c+j] / s); sum += xq[32*c+j]; }
            xs[2*c] = s; xs[2*c+1] = (float) sum;
        }
    }
    FILE * f = fopen("t32.spv", "rb"); CHECK(f); std::vector<uint32_t> code(1 << 16); size_t len = fread(code.data(), 1, code.size() * 4, f); fclose(f);
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sm.codeSize = len; sm.pCode = code.data();
    VkShaderModule mod; CHECK(vkCreateShaderModule(d, &sm, 0, &mod) == VK_SUCCESS);
    VkDescriptorSetLayoutBinding lb[5]{}; for (uint32_t i = 0; i < 5; i++) lb[i] = {i, i == 4 || i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; li.bindingCount = 5; li.pBindings = lb;
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(d, &li, 0, &dsl);
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pc;
    VkPipelineLayout pl; vkCreatePipelineLayout(d, &pli, 0, &pl);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.layout = pl;
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", 0};
    VkPipeline pipe; CHECK(vkCreateComputePipelines(d, 0, 1, &ci, 0, &pipe) == VK_SUCCESS);
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5}; VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; vkCreateDescriptorPool(d, &dpi, 0, &dp);
    VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
    VkDescriptorSet ds; vkAllocateDescriptorSets(d, &dsa, &ds);
    // output is bound per matrix through wofs; all matrices write the same ROWS slots' buffer
    for (uint32_t i = 0; i < 5; i++) { VkDescriptorBufferInfo bi{buf[i], 0, VK_WHOLE_SIZE}; VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = ds; w.dstBinding = i; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &bi; vkUpdateDescriptorSets(d, 1, &w, 0, 0); }
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = fam; VkCommandPool cp; vkCreateCommandPool(d, &cpi, 0, &cp);
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(d, &fi, 0, &fence);
    const int GROUP = getenv("GROUP") ? atoi(getenv("GROUP")) : 1;
    printf("gpu independent matrices per barrier: %d\n", GROUP);
    auto record = [&](int first, int count) {
        VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; a.commandPool = cp; a.commandBufferCount = 1; VkCommandBuffer cb; vkAllocateCommandBuffers(d, &a, &cb);
        VkCommandBufferBeginInfo bg{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bg);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        for (int m = first; m < first + count; m++) {
            uint32_t p[4] = {(uint32_t) COLS, (uint32_t) ROWS, (uint32_t) (m * mat_bytes / 4), (uint32_t) (m * ROWS)};
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, p);
            vkCmdDispatch(cb, (ROWS + 63) / 64, 1, 1);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT};
            if ((m - first) % GROUP == GROUP - 1) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
        }
        vkEndCommandBuffer(cb); return cb;
    };
    auto run = [&](VkCommandBuffer cb) { VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount = 1; s.pCommandBuffers = &cb; vkResetFences(d, 1, &fence); CHECK(vkQueueSubmit(q, 1, &s, fence) == VK_SUCCESS); CHECK(vkWaitForFences(d, 1, &fence, 1, 20000000000ull) == VK_SUCCESS); };
    run(record(0, 1));
    const double err_gpu = relerr((float *) map[4]);
    // at most 3 matrices per layer are independent in the model, so 24 per submit is one layer's experts
    std::vector<VkCommandBuffer> cbs; for (int m = 0; m < NMAT; m += 24) cbs.push_back(record(m, std::min(24, NMAT - m)));
    double tgpu = 1e9;
    for (int it = 0; it < 6; it++) { double t = now(); for (auto cb : cbs) run(cb); if (it) tgpu = std::min(tgpu, now() - t); }

    const double gw = (double) COLS * ROWS * NMAT / 1e9;
    printf("matrix %dx%d x %d = %.2f G weights (%.0f MB)\n", COLS, ROWS, NMAT, gw, weights.size() / 1e6);
    printf("relative error vs float: cpu %.4f  gpu %.4f\n", relerr(yc.data()), err_gpu);
    printf("cpu %.1f ms  %.1f Gw/s\ngpu %.1f ms  %.1f Gw/s\nspeedup %.2fx\n", tcpu*1e3, gw/tcpu, tgpu*1e3, gw/tgpu, tcpu/tgpu);
}

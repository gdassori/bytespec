// Measure how fast the GPU and the processor read memory together.
// Both share the same RAM. Running both at once can only help the runtime if
// their combined rate is clearly above the rate of the GPU alone.
// All data is synthetic. No model is needed.
#define _GNU_SOURCE
#include "device.h"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/mman.h>

#ifndef WINDOW_MS
#define WINDOW_MS 250
#define GPU_BYTES (256u << 20)
#define CPU_BYTES (128u << 20)
#endif
enum { MOST = 6, ROUNDS = 8, WARMUP = 1, CHUNK = 1 << 20, GROUP_BYTES = 65536, LANES = 128,
       GROUPS = GPU_BYTES/GROUP_BYTES, CASES = 9 };
_Static_assert(CPU_BYTES % CHUNK == 0 && GPU_BYTES % GROUP_BYTES == 0, "Invalid buffer sizes");
// The GPU alone, then the processor alone and both together.
static const struct { int gpu, threads; } cases[CASES] =
    {{1, 0}, {0, 1}, {0, 2}, {0, 4}, {0, 6}, {1, 1}, {1, 2}, {1, 4}, {1, 6}};
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

typedef struct {
    _Alignas(64) atomic_uint_fast64_t bytes;
    const unsigned char *data;
    uint64_t sums[CPU_BYTES/CHUNK];
    int cpu, wrong;
} Reader;
static Reader readers[MOST];
static atomic_int ready, stop;

static void fill(void *out, size_t bytes, uint64_t seed) {
    uint64_t *w = out;
    for (size_t i = 0; i < bytes/8; ++i) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        w[i] = seed;
    }
}

__attribute__((target("avx2")))
static uint64_t read_chunk(const unsigned char *data) {
    __m256i x[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                    _mm256_setzero_si256(), _mm256_setzero_si256()};
    for (size_t i = 0; i < CHUNK; i += 128)
        for (int j = 0; j < 4; ++j)
            x[j] = _mm256_xor_si256(x[j], _mm256_load_si256((const __m256i *)(data+i+32*j)));
    const __m256i all = _mm256_xor_si256(_mm256_xor_si256(x[0], x[1]), _mm256_xor_si256(x[2], x[3]));
    uint64_t w[4];
    _mm256_storeu_si256((__m256i *)w, all);
    return w[0] ^ w[1] ^ w[2] ^ w[3];
}

static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set)) fail("sched_setaffinity");
}

static void *reader(void *arg) {
    Reader *r = arg;
    pin(r->cpu);
    atomic_fetch_add(&ready, 1);
    for (size_t i = 0; !atomic_load_explicit(&stop, memory_order_relaxed); i = (i+1) % (CPU_BYTES/CHUNK)) {
        r->wrong |= read_chunk(r->data + i*CHUNK) != r->sums[i];
        atomic_fetch_add_explicit(&r->bytes, CHUNK, memory_order_relaxed);
    }
    return NULL;
}

static uint64_t read_bytes(int threads) {
    uint64_t sum = 0;
    for (int i = 0; i < threads; ++i) sum += atomic_load_explicit(&readers[i].bytes, memory_order_relaxed);
    return sum;
}

static long max_khz(int cpu) {
    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE *f = fopen(path, "r");
    long khz = 0;
    if (f) {
        if (fscanf(f, "%ld", &khz) != 1) khz = 0;
        fclose(f);
    }
    return khz;
}

// The fastest processors that this process may use, fastest first. The
// readers take the first ones and the submitting thread the one after them.
static void choose(int *cpus) {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set)) fail("sched_getaffinity");
    const cpu_set_t allowed = set;
    for (int n = 0; n <= MOST; ++n) {
#ifdef REUSE_PROCESSORS
        if (!CPU_COUNT(&set)) set = allowed;
#else
        if (CPU_COUNT(&allowed) <= MOST) fail("Too few processors");
#endif
        int best = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set) && (best < 0 || max_khz(c) > max_khz(best))) best = c;
        cpus[n] = best;
        CPU_CLR(best, &set);
    }
}

int main(void) {
    ze_driver_handle_t driver;
    ze_device_properties_t props;
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    ze_device_handle_t dev = find_gpu(&driver, &props);
    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ze_context_handle_t ctx;
    ZE(zeContextCreate(driver, &cd, &ctx));
    ze_module_handle_t module = load_native(driver, ctx, dev, _binary_target_bin_start, _binary_target_bin_end);
    const uint32_t ordinal = compute_ordinal(dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .ordinal = ordinal,
                                  .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_queue_handle_t queue;
    ZE(zeCommandQueueCreate(ctx, dev, &qd, &queue));
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void *weights, *sums;
    ZE(zeMemAllocShared(ctx, &dd, &hd, GPU_BYTES, 2u << 20, dev, &weights));
    ZE(zeMemAllocShared(ctx, &dd, &hd, GROUPS*LANES*sizeof(uint32_t), 64, dev, &sums));
    fill(weights, GPU_BYTES, 88172645463325252u);

    ze_kernel_desc_t kd = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "stream_read"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, LANES, 1, 1));
    ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(weights), &weights));
    ZE(zeKernelSetArgumentValue(kernel, 1, sizeof(sums), &sums));
    ze_command_list_desc_t ld = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, .commandQueueGroupOrdinal = ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(ctx, dev, &ld, &list));
    const ze_group_count_t groups = {GROUPS, 1, 1};
    ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListClose(list));

    int cpus[MOST+1];
    choose(cpus);
    for (int i = 0; i < MOST; ++i) {
        unsigned char *data = mmap(NULL, CPU_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data == MAP_FAILED) fail("No memory for the processor");
        madvise(data, CPU_BYTES, MADV_HUGEPAGE);
        fill(data, CPU_BYTES, 1234567u + (uint64_t)i);
        readers[i].data = data;
        readers[i].cpu = cpus[i];
        for (size_t c = 0; c < CPU_BYTES/CHUNK; ++c) readers[i].sums[c] = read_chunk(data + c*CHUNK);
    }
    pin(cpus[MOST]);

    static double rates[CASES][2][ROUNDS];
    for (int round = -WARMUP; round < ROUNDS; ++round) for (int j = 0; j < CASES; ++j) {
        // Rotate the cases and reverse every other round.
        const int turn = (round + WARMUP + j) % CASES, k = round & 1 ? CASES-1-turn : turn;
        const int threads = cases[k].threads;
        pthread_t ids[MOST];
        atomic_store(&ready, 0);
        atomic_store(&stop, 0);
        for (int i = 0; i < threads; ++i)
            if (pthread_create(&ids[i], NULL, reader, &readers[i])) fail("pthread_create");
        while (atomic_load(&ready) < threads) sched_yield();
        uint64_t moved = 0, now;
        const uint64_t before = read_bytes(threads), start = now_ns(), end = start + WINDOW_MS*UINT64_C(1000000);
        do {
            if (cases[k].gpu) {
                ZE(zeCommandQueueExecuteCommandLists(queue, 1, &list, NULL));
                moved += GPU_BYTES;
            } else {
                const struct timespec nap = {0, 200000};
                nanosleep(&nap, NULL);
            }
            now = now_ns();
        } while (now < end);
        const uint64_t read = read_bytes(threads)-before;
        atomic_store(&stop, 1);
        for (int i = 0; i < threads; ++i) {
            if (pthread_join(ids[i], NULL)) fail("pthread_join");
            if (readers[i].wrong) fail("The processor read a wrong value");
        }
        if (round >= 0) {
            rates[k][0][round] = (double)moved/(double)(now-start);
            rates[k][1][round] = (double)read/(double)(now-start);
        }
    }
    // Every output word must equal the same reduction on the processor.
    const uint32_t *w = weights, *out = sums;
    for (size_t g = 0; g < GROUPS; ++g) for (size_t l = 0; l < LANES; ++l) {
        uint32_t x = 0;
        for (size_t j = 0; j < 32; ++j) for (size_t c = 0; c < 4; ++c) x ^= w[4*(4096*g + l + 128*j) + c];
        if (x != out[g*LANES+l]) fail("The GPU read a wrong value");
    }

    printf("{\"kind\":\"bytespec-shared-rate\",\"version\":1,\"unit\":\"GB/s\",\"window_ms\":%d,\n\"processors\":[", WINDOW_MS);
    // The last one submits the GPU work. The others read, in this order.
    for (int i = 0; i <= MOST; ++i)
        printf("%s{\"id\":%d,\"max_khz\":%ld}", i ? "," : "", cpus[i], max_khz(cpus[i]));
    printf("],\n\"results\":[");
    for (int k = 0; k < CASES; ++k) {
        printf("%s\n{\"gpu\":%s,\"threads\":%d", k ? "," : "", cases[k].gpu ? "true" : "false", cases[k].threads);
        for (int side = 0; side < 2; ++side) {
            printf(",\"%s\":[", side ? "cpu_rate" : "gpu_rate");
            for (int r = 0; r < ROUNDS; ++r) printf("%s%.3f", r ? "," : "", rates[k][side][r]);
            printf("]");
        }
        printf("}");
    }
    puts("\n]}");
    return 0;
}

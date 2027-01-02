// GUI-165: measure whether one matrix product can be split between the GPU
// and the processor. Four questions, in this order: what a handover costs,
// how fast each side computes real kernel shapes on weights that do not
// fit in the caches, whether the GPU stores the bits of the processor
// twins of cpu_split.h, and how long one whole product takes at several
// row cuts against the GPU alone. All data is synthetic. No model is
// needed and no runtime list is used. Output: plain `name key=value` lines.
#define _GNU_SOURCE
#include "device.h"
#include "cpu_split.h"
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <unistd.h>

#ifndef WINDOW_MS
#define WINDOW_MS 200
#define DENSE_ROWS 12288
#define DENSE_MATRICES 8
#define EXPERTS 128
#define HANDOVERS 2000
#define ROUNDS 5
#define SPLIT_ROUNDS 6
#define EVENT_TIMEOUT_NS UINT64_C(2000000000)
#define RUN_LIMIT_S 120
#endif
// dense3_signed reads 2048 columns of three positions. route_gu reads the
// ternary gate and up rows of eight experts for one token.
enum { MOST = 6, WIDTH = 2048, BLOCKS = WIDTH/128, DENSE_STRIDE = BLOCKS*82, GU_ROWS = 512,
       GU_STRIDE = BLOCKS*33, ACTIVE = 8, SETS = EXPERTS/ACTIVE, BURST = 8, WARMUP = 1, CUTS = 4,
       DENSE = 0, GU, SHAPES, INPUTS = 4, RATE_CASES = 7, SPLIT_CASES = 2 + 3*CUTS, PARAMS = 32 };
// Arena floats: the input, the dense rows, the expert ids of every set and
// one more for the split, the expert map and the gate and up rows.
enum { X = 0, DENSE_OUT = 3*WIDTH, IDS = DENSE_OUT + 3*DENSE_ROWS, MAP = IDS + (SETS+1)*ACTIVE,
       GATE_OUT = MAP + EXPERTS, UP_OUT = GATE_OUT + ACTIVE*GU_ROWS, ARENA = UP_OUT + ACTIVE*GU_ROWS };
#define DENSE_BYTES ((size_t)DENSE_ROWS*DENSE_STRIDE)
#define GU_BYTES ((size_t)EXPERTS*GU_ROWS*GU_STRIDE)
_Static_assert(EXPERTS % ACTIVE == 0 && DENSE_ROWS % 64 == 0 && DENSE_MATRICES >= 1, "Invalid sizes");
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

static const char *const shape_name[SHAPES] = {"dense3_signed_2048", "gate_up_2048x512"};
static const char *const input_name[INPUTS] = {"random", "small", "large", "special"};
static const uint32_t shape_rows[SHAPES] = {DENSE_ROWS, GU_ROWS};
// Weight bytes that one row of a product reads, and the items to cycle.
static const uint32_t row_bytes[SHAPES] = {DENSE_STRIDE, 2*ACTIVE*GU_STRIDE};
static const uint32_t items[SHAPES] = {DENSE_MATRICES, SETS};
static const struct { int gpu, threads; } rate_cases[RATE_CASES] =
    {{1, 0}, {0, 2}, {0, 4}, {0, 6}, {1, 2}, {1, 4}, {1, 6}};

static float *arena, t3[256];
static uint32_t *params;
static unsigned char *dense_w, *gate_w, *up_w;
static int order = BS_CPU_SERIAL;

typedef struct {
    _Alignas(64) atomic_uint done;
    atomic_uint_fast64_t bytes;
    float *a;
    int cpu, shape, rate;
    uint32_t index, first, last;
} Worker;
static Worker workers[MOST];
static atomic_uint ready, stop, turn;
static uint32_t turn_item;

static uint64_t rng = 88172645463325252u;
static uint64_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}

static void fill(void *out, size_t bytes) {
    uint64_t *w = out;
    for (size_t i = 0; i < bytes/8; ++i) w[i] = next();
}

// Rows [first, last) of one product on the processor: matrix `item` of the
// dense weights, or the experts whose ids are the ACTIVE floats at `item`.
BS_CPU_TARGET static void cpu_rows(float *a, int shape, uint32_t item, uint32_t first, uint32_t last) {
    if (shape == DENSE) {
        if (!bs_cpu_dense3(a, params, dense_w + item*DENSE_BYTES, first, last, 1, order)) fail("Invalid dense rows");
        return;
    }
    for (uint32_t slot = 0; slot < ACTIVE; ++slot) {
        const size_t expert = (size_t)a[item + slot];
        for (uint32_t row = first; row < last; ++row) {
            const size_t offset = (expert*GU_ROWS + row)*GU_STRIDE;
            float out[2];
            bs_cpu_gu_row(a + X, gate_w + offset, up_w + offset, BLOCKS, t3, order, out);
            a[GATE_OUT + slot*GU_ROWS + row] = out[0];
            a[UP_OUT + slot*GU_ROWS + row] = out[1];
        }
    }
}

static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set)) fail("sched_setaffinity");
}

// A rate worker computes products in turn until it is stopped. A split
// worker spins until the submitting thread starts a product, computes its
// rows into the shared arena and reports the turn it finished.
static void *work(void *arg) {
    Worker *w = arg;
    pin(w->cpu);
    atomic_fetch_add(&ready, 1);
    const int shape = w->shape;
    if (w->rate) {
        const uint32_t chunk = shape == DENSE ? 64 : 8;
        for (uint32_t n = w->index; !atomic_load_explicit(&stop, memory_order_relaxed); ++n) {
            const uint32_t item = shape == DENSE ? n % DENSE_MATRICES : IDS + n % SETS * ACTIVE;
            for (uint32_t row = 0; row < shape_rows[shape] &&
                                   !atomic_load_explicit(&stop, memory_order_relaxed); row += chunk) {
                cpu_rows(w->a, shape, item, row, row + chunk);
                atomic_fetch_add_explicit(&w->bytes, (uint64_t)chunk*row_bytes[shape], memory_order_relaxed);
            }
        }
        return NULL;
    }
    for (unsigned seen = atomic_load(&w->done);;) {
        unsigned now;
        while ((now = atomic_load_explicit(&turn, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&stop, memory_order_relaxed)) return NULL;
            _mm_pause();
        }
        seen = now;
        if (w->first < w->last) cpu_rows(arena, shape, turn_item, w->first, w->last);
        atomic_store_explicit(&w->done, seen, memory_order_release);
    }
}

static void start(pthread_t *ids, int threads, int shape, int rate) {
    atomic_store(&ready, 0);
    atomic_store(&stop, 0);
    for (int i = 0; i < threads; ++i) {
        workers[i].shape = shape;
        workers[i].rate = rate;
        workers[i].index = (uint32_t)i;
        atomic_store(&workers[i].done, atomic_load(&turn));
        if (pthread_create(&ids[i], NULL, work, &workers[i])) fail("pthread_create");
    }
    while (atomic_load(&ready) < (unsigned)threads) sched_yield();
}

static void finish(pthread_t *ids, int threads) {
    atomic_store(&stop, 1);
    for (int i = 0; i < threads; ++i) if (pthread_join(ids[i], NULL)) fail("pthread_join");
}

static uint64_t worked(int threads) {
    uint64_t sum = 0;
    for (int i = 0; i < threads; ++i) sum += atomic_load_explicit(&workers[i].bytes, memory_order_relaxed);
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
// workers take the first ones and the submitting thread the one after them.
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

static int by_value(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// Sort the samples and print their spread. Returns the median.
static uint64_t spread(uint64_t *v, size_t n, const char *unit) {
    qsort(v, n, sizeof(*v), by_value);
    printf(" repeats=%zu min_%s=%" PRIu64 " p10_%s=%" PRIu64 " median_%s=%" PRIu64 " p90_%s=%" PRIu64
           " max_%s=%" PRIu64, n, unit, v[0], unit, v[n/10], unit, v[n/2], unit, v[n - 1 - n/10], unit, v[n-1]);
    return v[n/2];
}

static ze_context_handle_t ctx;
static ze_device_handle_t dev;
static uint32_t ordinal;

static void *shared(size_t bytes, size_t align) {
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void *out;
    ZE(zeMemAllocShared(ctx, &dd, &hd, bytes, align, dev, &out));
    return out;
}

static ze_command_list_handle_t new_list(void) {
    ze_command_list_desc_t ld = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, .commandQueueGroupOrdinal = ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(ctx, dev, &ld, &list));
    return list;
}

static void launch(ze_command_list_handle_t list, ze_kernel_handle_t kernel, uint32_t x, uint32_t z) {
    const ze_group_count_t groups = {x, 1, z};
    ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
}

static ze_kernel_handle_t dense_kernel, gu_kernel;

// The first `rows` rows of one product: dense matrix `item`, or the experts
// of parameter block `item`. Arguments are captured when a launch is appended.
static void product(ze_command_list_handle_t list, int shape, uint32_t item, uint32_t rows) {
    if (shape == DENSE) {
        const unsigned char *w = dense_w + item*DENSE_BYTES;
        ZE(zeKernelSetArgumentValue(dense_kernel, 2, sizeof(w), &w));
        launch(list, dense_kernel, rows, 1);
    } else {
        const uint32_t *p = params + item*PARAMS;
        ZE(zeKernelSetArgumentValue(gu_kernel, 1, sizeof(p), &p));
        launch(list, gu_kernel, rows, ACTIVE);
    }
}

static void input(int kind) {
    static const float special[] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, FLT_MIN, -FLT_MAX, 1.0f, 0x1p-149f};
    for (uint32_t i = 0; i < 3*WIDTH; ++i) {
        const uint64_t r = next();
        const float u = (float)(int32_t)(r >> 40) * 0x1p-21f; // [-4, 4)
        arena[X + i] = kind == 0 ? u : kind == 1 ? ldexpf(u, -140 - (int)(r % 10)) :
                       kind == 2 ? ldexpf(u, 108 + (int)(r % 16)) :
                       r % 3 ? u : special[r / 3 % (sizeof(special)/sizeof(*special))];
    }
}

int main(void) {
    alarm(RUN_LIMIT_S);
    ze_driver_handle_t driver;
    ze_device_properties_t props;
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    dev = find_gpu(&driver, &props);
    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE(zeContextCreate(driver, &cd, &ctx));
    ze_module_handle_t module = load_native(driver, ctx, dev, _binary_target_bin_start, _binary_target_bin_end);
    ordinal = compute_ordinal(dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .ordinal = ordinal,
                                  .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_queue_handle_t queue, later;
    ZE(zeCommandQueueCreate(ctx, dev, &qd, &queue));
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    ZE(zeCommandQueueCreate(ctx, dev, &qd, &later));

    arena = shared(ARENA*sizeof(float), 64);
    params = shared((SETS+2)*PARAMS*sizeof(uint32_t), 64);
    uint32_t *counter = shared(64, 64);
    uint64_t *stamps = shared(64, 64);
    dense_w = shared(DENSE_MATRICES*DENSE_BYTES, 2u << 20);
    gate_w = shared(GU_BYTES, 2u << 20);
    up_w = shared(GU_BYTES, 2u << 20);
    fill(dense_w, DENSE_MATRICES*DENSE_BYTES);
    fill(gate_w, GU_BYTES);
    fill(up_w, GU_BYTES);
    // Keep every binary16 scale finite and near one eighth to one half.
    for (size_t row = 0; row < (size_t)DENSE_MATRICES*DENSE_ROWS; ++row)
        for (uint32_t b = 0; b < BLOCKS; ++b) {
            unsigned char *high = dense_w + row*DENSE_STRIDE + 80*BLOCKS + 2*b + 1;
            *high = (unsigned char)((*high & 0x87) | 0x30);
        }
    static const uint32_t base[32] = { // bs_t3_base of mat.cl
        0x3a5744fdu, 0x3a5bfbb8u, 0x3a60ccdfu, 0x3a65b907u, 0x3a6ac0c7u, 0x3a6fe4bau, 0x3a75257du, 0x3a7a83b3u,
        0x3a800000u, 0x3a82cd87u, 0x3a85aac3u, 0x3a88980fu, 0x3a8b95c2u, 0x3a8ea43au, 0x3a91c3d3u, 0x3a94f4f0u,
        0x3a9837f0u, 0x3a9b8d3au, 0x3a9ef532u, 0x3aa27043u, 0x3aa5fed7u, 0x3aa9a15bu, 0x3aad583fu, 0x3ab123f6u,
        0x3ab504f3u, 0x3ab8fbafu, 0x3abd08a4u, 0x3ac12c4du, 0x3ac5672au, 0x3ac9b9beu, 0x3ace248cu, 0x3ad2a81eu};
    for (uint32_t code = 0; code < 256; ++code) {
        const uint32_t bits = code ? base[code & 31] + ((code >> 5) << 23) : 0;
        memcpy(&t3[code], &bits, 4);
    }
    memset(arena, 0, ARENA*sizeof(float));
    memset(params, 0, (SETS+2)*PARAMS*sizeof(uint32_t));
    // Block 0 is the dense product. Blocks 1 to SETS read the expert sets
    // in turn and the last block reads the ids that a split writes.
    const uint32_t dense_p[PARAMS] = {X, DENSE_OUT, WIDTH, DENSE_ROWS, 3, 66, DENSE_STRIDE};
    memcpy(params, dense_p, sizeof(dense_p));
    for (uint32_t s = 0; s <= SETS; ++s) {
        const uint32_t gu_p[PARAMS] = {[0] = X, GATE_OUT, WIDTH, GU_ROWS, 1, 67, GU_STRIDE, ACTIVE, IDS + s*ACTIVE,
                                       MAP, 0, EXPERTS, EXPERTS, [16] = UP_OUT};
        memcpy(params + (1+s)*PARAMS, gu_p, sizeof(gu_p));
        for (uint32_t i = 0; i < ACTIVE; ++i) arena[IDS + s*ACTIVE + i] = (float)(s % SETS * ACTIVE + i);
    }
    for (uint32_t i = 0; i < EXPERTS; ++i) arena[MAP + i] = (float)i;
    input(0);

    ze_kernel_desc_t kd = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "dispatch_marker"};
    ze_kernel_handle_t marker;
    ZE(zeKernelCreate(module, &kd, &marker));
    ZE(zeKernelSetGroupSize(marker, 1, 1, 1));
    ZE(zeKernelSetArgumentValue(marker, 0, sizeof(counter), &counter));
    kd.pKernelName = "dense3_signed";
    ZE(zeKernelCreate(module, &kd, &dense_kernel));
    ZE(zeKernelSetGroupSize(dense_kernel, 16, 1, 1));
    ZE(zeKernelSetArgumentValue(dense_kernel, 0, sizeof(arena), &arena));
    ZE(zeKernelSetArgumentValue(dense_kernel, 1, sizeof(params), &params));
    kd.pKernelName = "route_gu";
    ZE(zeKernelCreate(module, &kd, &gu_kernel));
    ZE(zeKernelSetGroupSize(gu_kernel, 16, 1, 1));
    ZE(zeKernelSetArgumentValue(gu_kernel, 0, sizeof(arena), &arena));
    // No expert takes the pentary path, so its weights are never read.
    for (uint32_t i = 2; i < 6; ++i)
        ZE(zeKernelSetArgumentValue(gu_kernel, i, sizeof(gate_w), i < 4 ? &gate_w : &up_w));

    int cpus[MOST+1];
    choose(cpus);
    for (int i = 0; i < MOST; ++i) {
        workers[i].cpu = cpus[i];
        if (posix_memalign((void **)&workers[i].a, 64, ARENA*sizeof(float))) fail("No memory for the processor");
        memcpy(workers[i].a, arena, ARENA*sizeof(float));
    }
    float *twin = malloc(ARENA*sizeof(float));
    if (!twin) fail("No memory for the twin");
    pin(cpus[MOST]);
    const uint64_t mask = props.timestampValidBits && props.timestampValidBits < 64 ?
        (UINT64_C(1) << props.timestampValidBits) - 1 : UINT64_MAX;
    printf("split_probe version=1 window_ms=%d dense_rows=%d dense_matrices=%d gu_rows=%d experts=%d "
           "timer_resolution=%" PRIu64 " timestamp_bits=%u submit_cpu=%d worker_cpus=", WINDOW_MS, DENSE_ROWS,
           DENSE_MATRICES, GU_ROWS, EXPERTS, (uint64_t)props.timerResolution, (unsigned)props.timestampValidBits,
           cpus[MOST]);
    for (int i = 0; i < MOST; ++i) printf("%s%d", i ? "," : "", cpus[i]);
    puts("");
    fflush(stdout);

    // 1. Handover between lists: two markers in one list against the same
    // markers in two lists, each submitted when the other has ended.
    ze_command_list_handle_t one = new_list(), half = new_list();
    launch(one, marker, 1, 1);
    launch(one, marker, 1, 1);
    ZE(zeCommandListClose(one));
    launch(half, marker, 1, 1);
    ZE(zeCommandListClose(half));
    enum { ONE, TWO, LATER, TRIP, TO_CPU, TO_GPU, GAP, TIMES };
    static const char *const time_name[TIMES] =
        {"one_list", "two_lists", "async_list", "event_list", "gpu_to_cpu", "cpu_to_gpu", "gpu_gap"};
    static uint64_t times[TIMES][HANDOVERS];
    uint64_t medians[TIMES] = {0};
    uint32_t expected = *counter = 0;
    for (int n = -HANDOVERS/20; n < HANDOVERS; ++n) {
        uint64_t begin = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &one, NULL));
        const uint64_t middle = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &half, NULL));
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &half, NULL));
        const uint64_t end = now_ns();
        expected += 4;
        if (n >= 0) { times[ONE][n] = middle - begin; times[TWO][n] = end - middle; }
    }
    if (*counter != expected) fail("A marker did not run");
    for (int k = ONE; k <= TWO; ++k) {
        printf("handover name=%s unit=ns", time_name[k]);
        medians[k] = spread(times[k], HANDOVERS, "ns");
        puts("");
    }
    const int64_t two_extra = (int64_t)medians[TWO] - (int64_t)medians[ONE];
    fflush(stdout);

    // 2. Rates. The GPU computes every item once per submission, and each
    // worker computes items in turn into an arena of its own.
    ze_command_list_handle_t all[SHAPES];
    for (int shape = 0; shape < SHAPES; ++shape) {
        all[shape] = new_list();
        for (uint32_t i = 0; i < items[shape]; ++i) product(all[shape], shape, shape == DENSE ? i : 1+i, shape_rows[shape]);
        ZE(zeCommandListClose(all[shape]));
    }
    for (int shape = 0; shape < SHAPES; ++shape) for (int round = -WARMUP; round < ROUNDS; ++round)
        for (int j = 0; j < RATE_CASES; ++j) {
            // Rotate the cases and reverse every other round.
            const int at = (round + WARMUP + j) % RATE_CASES, k = round & 1 ? RATE_CASES-1-at : at;
            const int threads = rate_cases[k].threads;
            pthread_t ids[MOST];
            start(ids, threads, shape, 1);
            uint64_t moved = 0, now;
            const uint64_t before = worked(threads), begin = now_ns(), end = begin + WINDOW_MS*UINT64_C(1000000);
            do {
                if (rate_cases[k].gpu) {
                    ZE(zeCommandQueueExecuteCommandLists(queue, 1, &all[shape], NULL));
                    moved += (uint64_t)items[shape]*shape_rows[shape]*row_bytes[shape];
                } else {
                    const struct timespec nap = {0, 200000};
                    nanosleep(&nap, NULL);
                }
                now = now_ns();
            } while (now < end);
            const uint64_t read = worked(threads) - before;
            finish(ids, threads);
            if (round >= 0)
                printf("rate shape=%s gpu=%d threads=%d round=%d gpu_gb_s=%.3f cpu_gb_s=%.3f\n", shape_name[shape],
                       rate_cases[k].gpu, threads, round, (double)moved/(double)(now-begin),
                       (double)read/(double)(now-begin));
        }
    fflush(stdout);

    // 3. Bits. One whole product on the GPU against both reduction orders
    // of the twin, word by word. A difference is a result. Both sides may
    // store a NaN with other bits: those words are counted apart and do not
    // decide, because no model value is a NaN.
    ze_command_list_handle_t whole[SHAPES];
    for (int shape = 0; shape < SHAPES; ++shape) {
        whole[shape] = new_list();
        product(whole[shape], shape, shape == DENSE ? 0 : 1, shape_rows[shape]);
        ZE(zeCommandListClose(whole[shape]));
    }
    uint64_t differ[2] = {0};
    for (int shape = 0; shape < SHAPES; ++shape) for (int kind = 0; kind < INPUTS; ++kind) {
        const uint32_t out = shape == DENSE ? DENSE_OUT : GATE_OUT;
        const uint32_t words = shape == DENSE ? 3*DENSE_ROWS : 2*ACTIVE*GU_ROWS;
        input(kind);
        memset(arena + out, 0xff, words*sizeof(float));
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &whole[shape], NULL));
        for (order = 0; order < 2; ++order) {
            memcpy(twin, arena, out*sizeof(float));
            cpu_rows(twin, shape, shape == DENSE ? 0 : IDS, 0, shape_rows[shape]);
            uint32_t n = 0, nans = 0, first = 0, mine = 0, theirs = 0;
            for (uint32_t i = 0; i < words; ++i) {
                uint32_t g, c;
                memcpy(&g, arena + out + i, 4);
                memcpy(&c, twin + out + i, 4);
                if (g == c) continue;
                if (isnan(arena[out + i]) && isnan(twin[out + i])) { ++nans; continue; }
                if (!n++) { first = i; theirs = g; mine = c; }
            }
            differ[order] += n;
            printf("bits shape=%s input=%s order=%s words=%u differ=%u first=%u gpu_word=0x%08x cpu_word=0x%08x nan_differ=%u\n",
                   shape_name[shape], input_name[kind], order ? "tree" : "serial", words, n, first, theirs, mine, nans);
        }
    }
    order = differ[BS_CPU_SERIAL] && !differ[BS_CPU_TREE] ? BS_CPU_TREE : BS_CPU_SERIAL;
    const int bits_ok = !differ[order];
    fflush(stdout);

    // 4. One whole product: the GPU takes the first rows and the workers
    // the rest, from the start of the submission until the last worker is
    // done. The workers spin between products. Every product reads weights
    // that the previous ones did not. `threads=0` is the GPU alone, and
    // `cpu_rows=0` with threads is the GPU alone beside spinning workers.
    static uint64_t walls[SPLIT_CASES][SPLIT_ROUNDS*BURST];
    uint64_t alone[SHAPES] = {0}, best[SHAPES] = {0};
    input(0);
    for (int shape = 0; shape < SHAPES; ++shape) {
        const uint32_t rows = shape_rows[shape], count = shape == DENSE ? DENSE_MATRICES : 1;
        static ze_command_list_handle_t lists[CUTS+1][DENSE_MATRICES];
        for (uint32_t c = 0; c <= CUTS; ++c) for (uint32_t i = 0; i < count; ++i) {
            lists[c][i] = new_list();
            product(lists[c][i], shape, shape == DENSE ? i : 1+SETS, c ? rows - (rows >> (6-c)) : rows);
            ZE(zeCommandListClose(lists[c][i]));
        }
        uint32_t wrong[SPLIT_CASES] = {0};
        for (int round = -WARMUP; round < SPLIT_ROUNDS; ++round) for (int j = 0; j < SPLIT_CASES; ++j) {
            const int at = (round + WARMUP + j) % SPLIT_CASES, k = round & 1 ? SPLIT_CASES-1-at : at;
            const int threads = k < 2 ? 4*k : 2*(1 + (k-2)/CUTS);
            const uint32_t c = k < 2 ? 0 : 1 + (uint32_t)(k-2) % CUTS, cut = c ? rows - (rows >> (6-c)) : rows;
            pthread_t ids[MOST];
            for (int i = 0; i < threads; ++i) {
                workers[i].first = cut + (rows-cut)*(uint32_t)i/(uint32_t)threads;
                workers[i].last = cut + (rows-cut)*(uint32_t)(i+1)/(uint32_t)threads;
            }
            start(ids, threads, shape, 0);
            for (uint32_t n = 0; n < BURST; ++n) {
                const uint32_t item = ((uint32_t)(round+WARMUP)*BURST + n + (uint32_t)k) % items[shape];
                if (shape == GU) memcpy(arena + IDS + SETS*ACTIVE, arena + IDS + item*ACTIVE, ACTIVE*sizeof(float));
                turn_item = shape == DENSE ? item : IDS + SETS*ACTIVE;
                const uint64_t begin = now_ns();
                const unsigned mine = atomic_fetch_add_explicit(&turn, 1, memory_order_release) + 1;
                ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[c][shape == DENSE ? item : 0], NULL));
                for (int i = 0; i < threads; ++i)
                    while (atomic_load_explicit(&workers[i].done, memory_order_acquire) != mine) _mm_pause();
                const uint64_t wall = now_ns() - begin;
                if (round >= 0) walls[k][round*BURST + (int)n] = wall;
                if (round == SPLIT_ROUNDS-1 && n == BURST-1) {
                    // The split product against the twin, over all rows.
                    const uint32_t out = shape == DENSE ? DENSE_OUT : GATE_OUT;
                    const uint32_t words = shape == DENSE ? 3*DENSE_ROWS : 2*ACTIVE*GU_ROWS;
                    memcpy(twin, arena, out*sizeof(float));
                    cpu_rows(twin, shape, turn_item, 0, rows);
                    for (uint32_t i = 0; i < words; ++i) wrong[k] += memcmp(arena + out + i, twin + out + i, 4) != 0;
                }
            }
            finish(ids, threads);
        }
        for (int k = 0; k < SPLIT_CASES; ++k) {
            const uint32_t c = k < 2 ? 0 : 1 + (uint32_t)(k-2) % CUTS;
            printf("split shape=%s threads=%d cpu_rows=%u rows=%u unit=ns", shape_name[shape],
                   k < 2 ? 4*k : 2*(1 + (k-2)/CUTS), c ? rows >> (6-c) : 0, rows);
            const uint64_t median = spread(walls[k], SPLIT_ROUNDS*BURST, "ns");
            printf(" wrong_words=%u\n", wrong[k]);
            if (!k) alone[shape] = median;
            else if (k >= 2 && (!best[shape] || median < best[shape])) best[shape] = median;
        }
    }
    fflush(stdout);

    // 1 again, last because a driver that cannot do it may never return.
    // Handover inside a list, on an asynchronous queue: between the two
    // markers the list signals an event, the host sees it and signals a
    // second event that the list waits for. Two timestamps bracket the
    // trip on the GPU. The same markers without the trip are the control.
    ze_event_pool_desc_t pd = {.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
                               .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE, .count = 2};
    ze_event_pool_handle_t pool;
    ZE(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
    ze_event_handle_t to_cpu, to_gpu;
    ze_event_desc_t ed = {.stype = ZE_STRUCTURE_TYPE_EVENT_DESC, .index = 0,
                          .signal = ZE_EVENT_SCOPE_FLAG_HOST, .wait = ZE_EVENT_SCOPE_FLAG_HOST};
    ZE(zeEventCreate(pool, &ed, &to_cpu));
    ed.index = 1;
    ZE(zeEventCreate(pool, &ed, &to_gpu));
    ze_command_list_handle_t trip = new_list();
    launch(trip, marker, 1, 1);
    ZE(zeCommandListAppendWriteGlobalTimestamp(trip, stamps, NULL, 0, NULL));
    ZE(zeCommandListAppendSignalEvent(trip, to_cpu));
    ZE(zeCommandListAppendWaitOnEvents(trip, 1, &to_gpu));
    ZE(zeCommandListAppendWriteGlobalTimestamp(trip, stamps+1, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(trip, NULL, 0, NULL));
    launch(trip, marker, 1, 1);
    ZE(zeCommandListClose(trip));
    uint32_t events = 1;
    for (int n = -HANDOVERS/20; n < HANDOVERS && events; ++n) {
        uint64_t begin = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(later, 1, &one, NULL));
        ZE(zeCommandQueueSynchronize(later, UINT64_MAX));
        const uint64_t plain = now_ns() - begin;
        ZE(zeEventHostReset(to_cpu));
        ZE(zeEventHostReset(to_gpu));
        begin = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(later, 1, &trip, NULL));
        // Poll, so that no sleep in the driver is part of the trip.
        ze_result_t status;
        while ((status = zeEventHostSynchronize(to_cpu, 0)) == ZE_RESULT_NOT_READY &&
               now_ns() - begin < EVENT_TIMEOUT_NS) _mm_pause();
        const uint64_t seen = now_ns();
        // A list that never signals still has to end: release its wait.
        events = status == ZE_RESULT_SUCCESS;
        ZE(zeEventHostSignal(to_gpu));
        ZE(zeCommandQueueSynchronize(later, UINT64_MAX));
        const uint64_t end = now_ns();
        expected += 4;
        if (n < 0) continue;
        times[LATER][n] = plain;
        times[TRIP][n] = end - begin;
        times[TO_CPU][n] = seen - begin;
        times[TO_GPU][n] = end - seen;
        times[GAP][n] = (stamps[1] - stamps[0]) & mask;
    }
    if (*counter != expected) fail("A marker did not run");
    for (int k = LATER; k < TIMES && events; ++k) {
        printf("handover name=%s unit=%s", time_name[k], k == GAP ? "ticks" : "ns");
        medians[k] = spread(times[k], HANDOVERS, k == GAP ? "ticks" : "ns");
        puts("");
    }
    const int64_t trip_extra = (int64_t)medians[TRIP] - (int64_t)medians[LATER];
    printf("handover_events ok=%u\n", events);
    // The limits fixed before any run. A negative extra cost is possible.
    // Alone and split are both one submission here. Inside a larger list a
    // split also pays one of the extra costs, so it wins only if its best
    // time plus that cost is below the time of the GPU alone.
    printf("limit two_list_extra_ns=%" PRId64 " event_trip_extra_ns=%" PRId64 " events=%u bits_match=%d order=%s",
           two_extra, events ? trip_extra : 0, events, bits_ok, order ? "tree" : "serial");
    for (int shape = 0; shape < SHAPES; ++shape)
        printf(" %s_alone_ns=%" PRIu64 " %s_best_split_ns=%" PRIu64, shape ? "gate_up" : "dense", alone[shape],
               shape ? "gate_up" : "dense", best[shape]);
    puts("");
    return 0;
}

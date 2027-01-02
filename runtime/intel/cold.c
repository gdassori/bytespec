// Compare weight allocation strategies with the production B3 kernels.
// All weights are synthetic. Every allocation arm holds the same bytes, and
// each kernel runs once over distinct matrices and once over a cached set.
// The last five kernels project the same 48 positions through the same
// matrices: dense3 in sixteen windows, then dense_w8, dense_w16 and the
// two-row dense_r2w8 and dense_r2w12 (GUI-248) in one launch per matrix.
// Their outputs must agree bit for bit.
#include "device.h"
#include <math.h>

typedef uint32_t U;
enum { MIXERS = 40, PASSES = 14, EXPERTS = 256, LOW = 182, HIGH = EXPERTS-LOW,
       SLOTS = 24, PICKS = 16, HOT = 4, PARAMS = 32, ALLOCS = 4, KERNELS = 9,
       CASES = 2*ALLOCS, ROUNDS = 32, WARMUP = 2, MIB2 = 2u*1024*1024,
       WIDE = 48, SQUARE = 2048, SQUARES = 8, LAUNCHES = SQUARES*WIDE/3,
       INPUT = WIDE*SQUARE, OUTPUT = 2*1024*1024 };
enum { UP, DOWN, EXPERT_GU, EXPERT_DOWN, WIDE_B3, WIDE_W8, WIDE_W16, WIDE_R2W8, WIDE_R2W12 };
static const char *const kernel_names[KERNELS] =
    {"tile3_planes_block", "dense3", "reuse_gu2", "reuse_down4", "dense3", "dense_w8", "dense_w16",
     "dense_r2w8", "dense_r2w12"};
static const char *const labels[KERNELS] = {"mixer_up", "mixer_down", "expert_gate_up", "expert_down",
                                            "wide_b3", "wide_w8", "wide_w16", "wide_r2w8", "wide_r2w12"};
_Static_assert(INPUT >= 3*8192 && WIDE % 48 == 0 && LAUNCHES >= MIXERS &&
               SQUARES*WIDE*SQUARE <= OUTPUT, "Invalid wide probe geometry");
static const char *const alloc_names[ALLOCS] =
    {"shared_separate", "shared_pool", "device_separate", "device_pool"};
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

// Mixer matrices first, then the five expert tensors and the square U27
// matrices of the wide kernels. Sizes follow pack.h.
enum { GATE_LO = 2*MIXERS, GATE_HI, UP_LO, UP_HI, DOWN_ALL, SQUARE0, TENSORS = SQUARE0+SQUARES };
static size_t tensor_bytes(U i) {
    if (i >= SQUARE0) return (size_t)SQUARE*(SQUARE/128)*82;
    if (i < MIXERS) return 8192u*2*82;
    if (i < 2*MIXERS) return 260u*64*82;
    if (i == GATE_LO || i == UP_LO) return (size_t)LOW*512*528;
    if (i == GATE_HI || i == UP_HI) return (size_t)HIGH*512*800;
    return (size_t)EXPERTS*2048*200;
}

static uint32_t state = 2463534242u;
static uint32_t next(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
static void halves(unsigned char *out, size_t count) {
    for (size_t i=0; i<count; ++i) {
        const uint16_t h = (uint16_t)(0x3000u | (next() & 1023u));
        memcpy(out+2*i, &h, 2);
    }
}

// Any code pattern decodes to a finite weight. Only scales are restricted.
static void fill(U id, unsigned char *out) {
    const size_t bytes = tensor_bytes(id);
    for (size_t i=0; i<bytes; i+=4) { const uint32_t r = next(); memcpy(out+i, &r, 4); }
    if (id < MIXERS) {
        halves(out + 80u*8192*2, 8192u*2);
    } else if (id < 2*MIXERS) {
        for (U r=0; r<260; ++r) halves(out + r*5248u + 80*64, 64);
    } else if (id >= SQUARE0) {
        const size_t stride = SQUARE/128*82;
        for (U r=0; r<SQUARE; ++r) halves(out + r*stride + SQUARE/128*80, SQUARE/128);
    } else {
        const int low = id == GATE_LO || id == UP_LO;
        const size_t stride = low ? 528 : id == DOWN_ALL ? 200 : 800;
        for (size_t r=0; r<bytes/stride; ++r) {
            if (low) for (U b=0; b<16; ++b) out[r*stride+512+b] = (unsigned char)(160 + (next() & 63u));
            else halves(out + r*stride + (id == DOWN_ALL ? 192 : 768), id == DOWN_ALL ? 4 : 16);
        }
    }
}

typedef struct {
    ze_context_handle_t ctx;
    ze_device_handle_t dev;
    ze_command_queue_handle_t queue;
    U ordinal;
} Gpu;

static void *allocate(const Gpu *g, size_t bytes, size_t align, int device) {
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void *out = NULL;
    if (device) ZE(zeMemAllocDevice(g->ctx, &dd, bytes, align, g->dev, &out));
    else ZE(zeMemAllocShared(g->ctx, &dd, &hd, bytes, align, g->dev, &out));
    return out;
}

static ze_command_list_handle_t new_list(const Gpu *g) {
    ze_command_list_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal = g->ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(g->ctx, g->dev, &desc, &list));
    return list;
}

static void bind(ze_kernel_handle_t k, U index, void *ptr) {
    ZE(zeKernelSetArgumentValue(k, index, sizeof(ptr), &ptr));
}

// Twelve experts are ternary and four are five-level, in both cases. The
// cached case draws the same work from four experts, which fit in the cache.
static U expert(U pass, U pick, int hot) {
    if (hot) return pick % HOT == HOT-1 ? LOW : pick % HOT;
    return pick % 4 == 3 ? LOW + 4*pass + pick/4 : 12*pass + (pick/4)*3 + pick%4;
}
_Static_assert(12*PASSES <= LOW && 4*PASSES <= HIGH, "Experts must stay distinct");

int main(void) {
    Gpu g = {0};
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    ze_driver_handle_t driver;
    ze_device_properties_t props;
    g.dev = find_gpu(&driver, &props);
    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE(zeContextCreate(driver, &cd, &g.ctx));
    ze_module_handle_t module = load_native(driver, g.ctx, g.dev,
                                             _binary_target_bin_start, _binary_target_bin_end);
    g.ordinal = compute_ordinal(g.dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .ordinal = g.ordinal, .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ZE(zeCommandQueueCreate(g.ctx, g.dev, &qd, &g.queue));

    // Place every tensor of a pool on a page boundary.
    size_t offsets[TENSORS], total = 0;
    for (U i=0; i<TENSORS; ++i) {
        offsets[i] = total;
        total += (tensor_bytes(i)+4095) & ~(size_t)4095;
    }
    unsigned char *source = allocate(&g, total, 64, 0);
    for (U i=0; i<TENSORS; ++i) fill(i, source+offsets[i]);
    static unsigned char *data[ALLOCS][TENSORS];
    ze_command_list_handle_t copy = new_list(&g);
    for (U a=0; a<ALLOCS; ++a) {
        unsigned char *pool = a & 1u ? allocate(&g, total, MIB2, a >= 2) : NULL;
        for (U i=0; i<TENSORS; ++i) {
            data[a][i] = pool ? pool+offsets[i] : allocate(&g, tensor_bytes(i), 64, a >= 2);
            // Shared arms are written by the CPU, as the runtime does today.
            if (a < 2) memcpy(data[a][i], source+offsets[i], tensor_bytes(i));
            else ZE(zeCommandListAppendMemoryCopy(copy, data[a][i], source+offsets[i],
                                                  tensor_bytes(i), NULL, 0, NULL));
        }
    }
    ZE(zeCommandListClose(copy));
    ZE(zeCommandQueueExecuteCommandLists(g.queue, 1, &copy, NULL));
    ZE(zeCommandListDestroy(copy));
    ZE(zeMemFree(g.ctx, source));

    // Arena: inputs, outputs, expert maps, then the selected experts.
    const U maps = INPUT+OUTPUT, picks = maps+3*EXPERTS;
    const size_t floats = picks + 2u*PASSES*SLOTS;
    float *arena = allocate(&g, floats*sizeof(float), 64, 0);
    for (U i=0; i<INPUT; ++i) arena[i] = ((int)(i*37u % 251u)-125) / 128.0f;
    for (U i=0; i<EXPERTS; ++i) {
        arena[maps+i] = i < LOW ? (float)i : -1.0f;
        arena[maps+EXPERTS+i] = i < LOW ? -1.0f : (float)(i-LOW);
        arena[maps+2*EXPERTS+i] = (float)i;
    }
    // Eight groups serve two tokens and eight serve one: 24 slots in total.
    U *members = allocate(&g, SLOTS*sizeof(U), 64, 0);
    memset(members, 0, SLOTS*sizeof(U));
    for (U i=0; i<8; ++i) {
        members[i] = (i+1) | ((i+9) << 8);
        members[8+i] = i+17;
    }
    for (U hot=0; hot<2; ++hot) for (U pass=0; pass<PASSES; ++pass) for (U i=0; i<8; ++i) {
        float *id = arena + picks + (hot*PASSES+pass)*SLOTS;
        id[i] = id[8+i] = (float)expert(pass, i, (int)hot);
        id[16+i] = (float)expert(pass, 8+i, (int)hot);
    }

    ze_kernel_handle_t kernels[KERNELS];
    for (U k=0; k<KERNELS; ++k) {
        ze_kernel_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = kernel_names[k]};
        ZE(zeKernelCreate(module, &desc, &kernels[k]));
        ZE(zeKernelSetGroupSize(kernels[k], k == UP ? 32 : 16, 1, 1));
        bind(kernels[k], 0, arena);
    }
    U *params = allocate(&g, sizeof(U)*PARAMS*KERNELS*CASES*LAUNCHES, 64, 0);
    memset(params, 0, sizeof(U)*PARAMS*KERNELS*CASES*LAUNCHES);
    const U outputs[KERNELS] = {3*8192, 3*260, 2*SLOTS*512, SLOTS*2048,
                                3*SQUARE, WIDE*SQUARE, WIDE*SQUARE, WIDE*SQUARE, WIDE*SQUARE};
    const U counts[KERNELS] = {MIXERS, MIXERS, PASSES, PASSES, LAUNCHES, SQUARES, SQUARES, SQUARES, SQUARES};
    const ze_group_count_t grids[KERNELS] = {{2048,1,1}, {260,1,1}, {256,1,12}, {512,1,12},
                                             {SQUARE,1,1}, {SQUARE,1,WIDE/8}, {SQUARE,1,WIDE/16},
                                             {SQUARE/2,1,WIDE/8}, {SQUARE/2,1,WIDE/12}};
    ze_command_list_handle_t lists[KERNELS][CASES];
    for (U k=0; k<KERNELS; ++k) for (U c=0; c<CASES; ++c) {
        const U a = c/2, hot = c & 1u;
        unsigned char **w = data[a];
        if (counts[k]*outputs[k] > OUTPUT) fail("Output area too small");
        lists[k][c] = new_list(&g);
        for (U i=0; i<counts[k]; ++i) {
            U *p = params + PARAMS*((k*CASES+c)*LAUNCHES+i);
            const U out = INPUT + i*outputs[k];
            bind(kernels[k], 1, p);
            p[1] = out;
            p[4] = 3;
            if (k >= WIDE_B3) {
                // Window i%16 of matrix i/16 for dense3, all positions otherwise.
                const U windows = k == WIDE_B3 ? WIDE/3 : 1;
                p[0] = k == WIDE_B3 ? (i % windows)*3*SQUARE : 0;
                p[2] = p[3] = SQUARE;
                p[4] = k == WIDE_B3 ? 3 : WIDE;
                p[5] = 66;
                p[6] = SQUARE/128*82;
                p[11] = 1;
                p[12] = 256;
                bind(kernels[k], 2, w[SQUARE0 + (hot ? 0 : i/windows)]);
            } else if (k == UP || k == DOWN) {
                p[2] = k == UP ? 256 : 8192;
                p[3] = k == UP ? 8192 : 260;
                p[5] = 66;
                p[6] = p[2]/128*82;
                p[11] = 1;
                p[12] = 256;
                bind(kernels[k], 2, w[k*MIXERS + (hot ? 0 : i)]);
            } else {
                p[7] = 8;
                p[8] = picks + (hot*PASSES+i)*SLOTS;
                p[12] = EXPERTS;
                p[20] = 1;
                if (k == EXPERT_GU) {
                    p[2] = 2048; p[3] = 512; p[5] = 67; p[6] = 528;
                    p[9] = maps; p[11] = LOW; p[13] = maps+EXPERTS;
                    p[14] = 800; p[15] = HIGH; p[16] = out + SLOTS*512;
                    for (U j=0; j<4; ++j) bind(kernels[k], 2+j, w[GATE_LO+j]);
                    bind(kernels[k], 6, members);
                } else {
                    p[2] = 512; p[3] = 2048; p[5] = 64; p[6] = 200;
                    p[9] = maps+2*EXPERTS; p[10] = 1; p[11] = EXPERTS;
                    bind(kernels[k], 2, w[DOWN_ALL]);
                    bind(kernels[k], 3, members);
                }
            }
            ZE(zeCommandListAppendBarrier(lists[k][c], NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(lists[k][c], kernels[k], &grids[k], NULL, 0, NULL));
        }
        ZE(zeCommandListAppendBarrier(lists[k][c], NULL, 0, NULL));
        ZE(zeCommandListClose(lists[k][c]));
    }

    // Rotate and mirror the eight cases so that each one visits every position.
    static uint64_t wall[KERNELS][CASES][ROUNDS];
    float *expected[KERNELS][2] = {{NULL}};
    for (U round=0; round<ROUNDS+WARMUP; ++round) for (U k=0; k<KERNELS; ++k) for (U j=0; j<CASES; ++j) {
        const U turn = (round/2 + j) % CASES, c = round & 1u ? CASES-1-turn : turn;
        const size_t count = (size_t)counts[k]*outputs[k];
        float *out = arena+INPUT;
        for (size_t i=0; i<count; ++i) out[i] = NAN;
        const uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(g.queue, 1, &lists[k][c], NULL));
        const uint64_t elapsed = now_ns()-start;
        if (round >= WARMUP) wall[k][c][round-WARMUP] = elapsed;
        // The five wide kernels share one reference.
        float **want = &expected[k > WIDE_B3 ? WIDE_B3 : k][c & 1u];
        if (!*want) {
            for (size_t i=0; i<count; ++i) if (!isfinite(out[i])) fail("Missing or invalid kernel output");
            *want = malloc(count*sizeof(float));
            if (!*want) fail("No reference memory");
            memcpy(*want, out, count*sizeof(float));
        } else if (memcmp(*want, out, count*sizeof(float))) fail("Output differs between allocations or kernels");
    }

    printf("{\"kind\":\"bytespec-memory-probe\",\"version\":2,\"unit\":\"ns_per_list\",\"bytes_per_arm\":%zu,\"results\":[", total);
    for (U k=0; k<KERNELS; ++k) for (U c=0; c<CASES; ++c) {
        printf("%s\n{\"kernel\":\"%s\",\"allocation\":\"%s\",\"weights\":\"%s\",\"dispatches\":%u,"
               "\"positions\":%u,\"wall_ns\":[", k || c ? "," : "", labels[k], alloc_names[c/2],
               c & 1u ? "cached" : "distinct", counts[k], k >= WIDE_B3 ? (U)WIDE : 3u);
        for (U r=0; r<ROUNDS; ++r) printf("%s%" PRIu64, r ? "," : "", wall[k][c][r]);
        printf("]}");
    }
    puts("\n]}");
    // Process exit releases the context and every allocation.
    return 0;
}

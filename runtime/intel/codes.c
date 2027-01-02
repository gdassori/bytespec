// Compare the B3 expert kernels with their signed-layout candidates.
// All weights are synthetic but hold only valid digits, so both layouts
// describe the same matrices. Each candidate launch must reproduce the
// output of its control bit for bit.
#include "device.h"
#include "pack.h"
#include <math.h>

typedef uint32_t U;
enum { PASSES = 14, EXPERTS = 256, LOW = 182, HIGH = EXPERTS-LOW, SLOTS = 24,
       HOT = 4, PARAMS = 32, SETS = 4, LAYOUTS = 2, ROUNDS = 32, WARMUP = 2,
       INPUT = 3*8192, OUTPUT = 2*1024*1024 };
enum { GATE_LO, GATE_HI, UP_LO, UP_HI, DOWN_ALL, TENSORS };
static const char *const kernel_names[2][LAYOUTS] =
    {{"reuse_gu2", "reuse_gu2_signed"}, {"reuse_down4", "reuse_down4_signed"}};
static const char *const labels[2] = {"expert_gate_up", "expert_down"};
static const char *const layouts[LAYOUTS] = {"control", "signed"};
static const char *const sets[SETS] = {"distinct", "cached", "cached_ternary", "cached_five_level"};
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

static U tensor_kind(U i) { return i == GATE_LO || i == UP_LO ? 67 : 64; }
static U tensor_width(U i) { return i == DOWN_ALL ? 512 : 2048; }
static size_t tensor_rows(U i) {
    return i == DOWN_ALL ? (size_t)EXPERTS*2048 : (size_t)(tensor_kind(i) == 67 ? LOW : HIGH)*512;
}

static uint32_t state = 2463534242u;
static uint32_t next(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}

// Random digit planes in the layout written by pack_rows. Turn each invalid
// digit into a valid one: ternary 3 becomes 1, five-level 5..7 become 4.
static void fill(U id, unsigned char *out) {
    const int pentary = tensor_kind(id) == 64;
    const size_t stride = packed_row_bytes(tensor_kind(id), tensor_width(id));
    const size_t blocks = tensor_width(id)/128, bytes = pentary ? 48 : 32;
    for (size_t r=0; r<tensor_rows(id); ++r, out += stride) {
        for (size_t i=0; i<stride; i+=4) { const uint32_t v = next(); memcpy(out+i, &v, 4); }
        for (size_t i=0; i<16*blocks; ++i) {
            unsigned char *lane = out + bytes*(i/16) + i%16;
            unsigned low = lane[0] | ((unsigned)lane[16] << 8);
            if (pentary) for (U j=0; j<8; ++j) { if ((lane[32] >> j) & 1u) low &= ~(3u << (2*j)); }
            else low ^= (low & (low >> 1) & 0x5555u) << 1;
            lane[0] = (unsigned char)low;
            lane[16] = (unsigned char)(low >> 8);
        }
        for (size_t b=0; b<blocks; ++b) {
            const uint16_t h = (uint16_t)(0x3000u | (next() & 1023u));
            if (pentary) memcpy(out + bytes*blocks + 2*b, &h, 2);
            else out[bytes*blocks + b] = (unsigned char)(160 + (h & 63u));
        }
    }
}

typedef struct {
    ze_context_handle_t ctx;
    ze_device_handle_t dev;
    ze_command_queue_handle_t queue;
    U ordinal;
} Gpu;

static void *allocate(const Gpu *g, size_t bytes) {
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void *out = NULL;
    ZE(zeMemAllocShared(g->ctx, &dd, &hd, bytes, 64, g->dev, &out));
    return out;
}

static void bind(ze_kernel_handle_t k, U index, void *ptr) {
    ZE(zeKernelSetArgumentValue(k, index, sizeof(ptr), &ptr));
}

// The first two sets follow the memory probe: twelve ternary and four
// five-level experts, either all distinct or drawn from four cached ones.
// The last two sets hold four cached experts of a single quantizer.
static U expert(U pass, U pick, U set) {
    if (set == 0) return pick % 4 == 3 ? LOW + 4*pass + pick/4 : 12*pass + (pick/4)*3 + pick%4;
    if (set == 1) return pick % HOT == HOT-1 ? LOW : pick % HOT;
    return (set == 2 ? 0 : LOW) + pick % HOT;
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

    // Separate shared allocations, as the runtime holds the experts today.
    static unsigned char *data[LAYOUTS][TENSORS];
    size_t total = 0;
    for (U i=0; i<TENSORS; ++i) {
        const size_t stride = packed_row_bytes(tensor_kind(i), tensor_width(i));
        const size_t bytes = tensor_rows(i)*stride;
        total += bytes;
        for (U l=0; l<LAYOUTS; ++l) data[l][i] = allocate(&g, bytes);
        fill(i, data[0][i]);
        if (!bs_signed_code_rows(tensor_kind(i), tensor_width(i), tensor_rows(i), data[0][i], data[1][i]))
            fail("Synthetic weights hold an invalid digit");
    }

    // Arena: inputs, outputs, expert maps, then the selected experts.
    const U maps = INPUT+OUTPUT, picks = maps+3*EXPERTS;
    float *arena = allocate(&g, (picks + (size_t)SETS*PASSES*SLOTS)*sizeof(float));
    for (U i=0; i<INPUT; ++i) arena[i] = ((int)(i*37u % 251u)-125) / 128.0f;
    for (U i=0; i<EXPERTS; ++i) {
        arena[maps+i] = i < LOW ? (float)i : -1.0f;
        arena[maps+EXPERTS+i] = i < LOW ? -1.0f : (float)(i-LOW);
        arena[maps+2*EXPERTS+i] = (float)i;
    }
    // Eight groups serve two tokens and eight serve one: 24 slots in total.
    U *members = allocate(&g, SLOTS*sizeof(U));
    memset(members, 0, SLOTS*sizeof(U));
    for (U i=0; i<8; ++i) {
        members[i] = (i+1) | ((i+9) << 8);
        members[8+i] = i+17;
    }
    for (U set=0; set<SETS; ++set) for (U pass=0; pass<PASSES; ++pass) for (U i=0; i<8; ++i) {
        float *id = arena + picks + (set*PASSES+pass)*SLOTS;
        id[i] = id[8+i] = (float)expert(pass, i, set);
        id[16+i] = (float)expert(pass, 8+i, set);
    }

    U *params = allocate(&g, sizeof(U)*PARAMS*2*SETS*PASSES);
    memset(params, 0, sizeof(U)*PARAMS*2*SETS*PASSES);
    const U outputs[2] = {2*SLOTS*512, SLOTS*2048};
    const ze_group_count_t grids[2] = {{256,1,12}, {512,1,12}};
    ze_command_list_handle_t lists[2][SETS][LAYOUTS];
    for (U k=0; k<2; ++k) for (U l=0; l<LAYOUTS; ++l) {
        ze_kernel_handle_t kernel;
        ze_kernel_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = kernel_names[k][l]};
        ZE(zeKernelCreate(module, &desc, &kernel));
        ZE(zeKernelSetGroupSize(kernel, 16, 1, 1));
        bind(kernel, 0, arena);
        if (PASSES*outputs[k] > OUTPUT) fail("Output area too small");
        for (U set=0; set<SETS; ++set) {
            ze_command_list_desc_t ld = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                         .commandQueueGroupOrdinal = g.ordinal};
            ZE(zeCommandListCreate(g.ctx, g.dev, &ld, &lists[k][set][l]));
            for (U i=0; i<PASSES; ++i) {
                // Both layouts share one descriptor and one output area.
                U *p = params + PARAMS*((k*SETS+set)*PASSES+i);
                const U out = INPUT + i*outputs[k];
                bind(kernel, 1, p);
                p[1] = out; p[4] = 3; p[7] = 8; p[12] = EXPERTS; p[20] = 1;
                p[8] = picks + (set*PASSES+i)*SLOTS;
                if (!k) {
                    p[2] = 2048; p[3] = 512; p[5] = 67; p[6] = 528;
                    p[9] = maps; p[11] = LOW; p[13] = maps+EXPERTS;
                    p[14] = 800; p[15] = HIGH; p[16] = out + SLOTS*512;
                    for (U j=0; j<4; ++j) bind(kernel, 2+j, data[l][GATE_LO+j]);
                    bind(kernel, 6, members);
                } else {
                    p[2] = 512; p[3] = 2048; p[5] = 64; p[6] = 200;
                    p[9] = maps+2*EXPERTS; p[10] = 1; p[11] = EXPERTS;
                    bind(kernel, 2, data[l][DOWN_ALL]);
                    bind(kernel, 3, members);
                }
                ZE(zeCommandListAppendBarrier(lists[k][set][l], NULL, 0, NULL));
                ZE(zeCommandListAppendLaunchKernel(lists[k][set][l], kernel, &grids[k], NULL, 0, NULL));
            }
            ZE(zeCommandListAppendBarrier(lists[k][set][l], NULL, 0, NULL));
            ZE(zeCommandListClose(lists[k][set][l]));
        }
    }

    // Alternate which layout runs first, and rotate the sets each round.
    static uint64_t wall[2][SETS][LAYOUTS][ROUNDS];
    U first_layout[2][SETS][LAYOUTS] = {{{0}}};
    float *expected[2][SETS] = {{NULL}};
    for (U round=0; round<ROUNDS+WARMUP; ++round) for (U k=0; k<2; ++k)
        for (U j=0; j<SETS; ++j) for (U turn=0; turn<LAYOUTS; ++turn) {
            const U set = (round + j) % SETS;
            // Use round independently of the rotated set: otherwise each set
            // always has the same first layout when SETS is even.
            const U l = (round + set + turn) & 1u;
            if (round >= WARMUP && turn == 0) ++first_layout[k][set][l];
            const size_t count = (size_t)PASSES*outputs[k];
            float *out = arena+INPUT;
            for (size_t i=0; i<count; ++i) out[i] = NAN;
            const uint64_t start = now_ns();
            ZE(zeCommandQueueExecuteCommandLists(g.queue, 1, &lists[k][set][l], NULL));
            const uint64_t elapsed = now_ns()-start;
            if (round >= WARMUP) wall[k][set][l][round-WARMUP] = elapsed;
            float **want = &expected[k][set];
            if (!*want) {
                for (size_t i=0; i<count; ++i) if (!isfinite(out[i])) fail("Missing or invalid kernel output");
                *want = malloc(count*sizeof(float));
                if (!*want) fail("No reference memory");
                memcpy(*want, out, count*sizeof(float));
            } else if (memcmp(*want, out, count*sizeof(float))) fail("Output differs between layouts");
        }

    for (U k=0; k<2; ++k) for (U set=0; set<SETS; ++set)
        for (U l=0; l<LAYOUTS; ++l)
            if (first_layout[k][set][l] != ROUNDS / LAYOUTS)
                fail("Unbalanced measurement order");

    printf("{\"kind\":\"bytespec-code-probe\",\"version\":1,\"unit\":\"ns_per_list\",\"bytes_per_layout\":%zu,\"results\":[", total);
    for (U k=0; k<2; ++k) for (U set=0; set<SETS; ++set) for (U l=0; l<LAYOUTS; ++l) {
        uint32_t sum = 2166136261u;
        const unsigned char *bytes = (const unsigned char *)expected[k][set];
        for (size_t i=0; i<(size_t)PASSES*outputs[k]*sizeof(float); ++i) sum = (sum ^ bytes[i]) * 16777619u;
        printf("%s\n{\"kernel\":\"%s\",\"layout\":\"%s\",\"weights\":\"%s\",\"dispatches\":%u,\"fnv1a\":\"%08x\",\"wall_ns\":[",
               k || set || l ? "," : "", labels[k], layouts[l], sets[set], (U)PASSES, sum);
        for (U r=0; r<ROUNDS; ++r) printf("%s%" PRIu64, r ? "," : "", wall[k][set][l][r]);
        printf("]}");
    }
    puts("\n]}");
    // Process exit releases the context and every allocation.
    return 0;
}

// Private ABI for the pinned graphs of the supervised Python worker.
// Driver and model allocations stay live across both measurement arms.
// A native error exits this isolated worker.
#include "device.h"
#include "pack.h"
#include <math.h>
#include <stdio.h>
#include <unistd.h>
#include <time.h>

typedef uint32_t U;
#ifdef BS_VERIFY8
enum { ROLLBACK = 8, WINDOW = 8, ARENA = 132u*1024*1024 };
#else
enum { ROLLBACK = 4, WINDOW = 16, ARENA = 66u*1024*1024 };
#endif
enum { FRAME = 3456, HIDDEN = 8192, VOCAB = 248320,
       MAX_MAT = 1024, MAX_OP = 4096, PARAMS = 32, ROUTE_GU = 89,
       DENSE66 = 90, WIDE66 = 91, QUAD_MAT = 92, GROUP = 93,
       GROUP_DOWN = 94, GROUP_GU = 95, MTP_PAIR = 96,
       TRIPLE_MAT = 97, DELTA16 = 98, DENSE3 = 99, ROUTER3 = 100, TILE3 = 101,
       DENSE3_SIGNED = 102, TILE3_PLANES = 103, TILE4 = 104, GROUP_DOWN2 = 105,
       GROUP_GU2 = 106, TILE3_BLOCK = 107, TILE3_QKV = 108, TILE3_MIXER = 109,
       GROUP_DOWN4 = 110, GROUP_GU2_BLOCK = 111, MAT8_QUAD = 112,
       DELTA16_B3 = 113, TILE3_PLANES_BLOCK = 114, GROUP_GU_WG32 = 115, QKV4_ADJACENT = 116, QKV4_STRIPED = 117,
       QKV2_S3072 = 118, QKV2_S6144 = 119, MIX_S2048 = 120, MIX_S4096 = 121, GROUP_GU_S256 = 122,
       DENSE3_BLOCK = 123, ROUTER3_BLOCK = 124, DENSE3_SPLIT = 125, PREFETCH_LINES = 126, MTP_KV_PRIME_KERNEL = 127,
       ATTENTION_SCORES = 128, ATTENTION_VALUES = 129, DENSE_W8 = 130, DENSE_W16 = 131,
       EXPERT_ITEMS = 132, WIDE_GU = 133, WIDE_DOWN = 134, DELTA16_WIDE = 135, ROUTER_WIDE = 136,
       ATTENTION_SCORES_WIDE = 137, ATTENTION_VALUES_WIDE = 138, MTP_STAGE = 139, DENSE_R2W8 = 140,
       ATTENTION_SCORES_GROUP = 141, ATTENTION_VALUES_GROUP = 142, KERNELS = ATTENTION_VALUES_GROUP,
       SIGNED_LIMIT = 1536u*1024*1024,
       LAYERS = 40, ROUTE_WORDS = 64*LAYERS,
       SLOTS = 65, MAX_CONTEXT = 2048, ROW_FLOATS = HIDDEN + 2*512*LAYERS,
       ATTENTION_LAYERS = 10, ATTENTION_SCRATCH = 144*MAX_CONTEXT,
       WIDE_ATTENTION_SCRATCH = 768*MAX_CONTEXT,
       // A prompt group in layer-major order (GUI-248): its positions, its
       // attention scratch, and the most arena floats it may add.
       GROUP_WIDTH = 128, GROUP_ATTENTION_SCRATCH = 6144*MAX_CONTEXT, GROUP_EXTRA = 16*1024*1024,
       EMBED = 17, WINNER = 18, CONTROL = 19, MAT_BASE = 20,
       // A wide prompt window: positions, Z groups of its experts and the
       // four item words of each of its slots.
       WINDOW_Z = 32, ITEM_WORDS = 4*8*WINDOW };
// Timestamped replays have their own lists. The throughput lists contain
// no instrumentation. Paired verification stays separate from greedy trials.
enum { BASELINE, PAIRED, TUNED, HALF_INPUT, KV16, RESTORE_SHARED, RESTORE_MIXER, RESTORE_BOTH,
       TRACE_BASELINE, TRACE_TUNED, TRACE_KV16, TRACE_SHARED, TRACE_MIXER, TRACE_BOTH,
       ORACLE4, TRACE_ORACLE4, REUSE_DOWN, REUSE_GU, REUSE_BOTH,
       TRACE_DOWN, TRACE_GU, TRACE_REUSE, REUSE_TRIPLE, REUSE_PAIR,
       TRIPLE_BASE, TRIPLE_DOWN2, TRIPLE_SIGNED, TRIPLE_BOTH,
       TRACE_BASE3, TRACE_DOWN2, TRACE_SIGNED, TRACE_TRIPLE_BOTH, QUAD_DELTA, QUAD_BOTH,
       TRACE_QUAD_BOTH, TRACE_QUAD_DELTA,
       TRIPLE_GU2, TRIPLE_BLOCK, TRIPLE_EXPERTS2, TRIPLE_FUSED3,
       TRACE_GU2, TRACE_BLOCK, TRACE_EXPERTS2, TRACE_FUSED3,
       TRIPLE_SIBLINGS, TRACE_SIBLINGS, TRIPLE_FIXED, TRACE_FIXED,
       TRIPLE_DOWN4, TRACE_DOWN4, TRIPLE_SELECTIVE, TRACE_SELECTIVE,
       TRIPLE_SELECTIVE4, TRACE_SELECTIVE4, TRIPLE_QKV_PLANES, TRACE_QKV_PLANES,
       TRIPLE_QKV_TILE, TRACE_QKV_TILE, TRIPLE_GU2_BLOCK, TRACE_GU2_BLOCK,
       TRIPLE_QKV_DELTA, TRACE_QKV_DELTA,
       TRIPLE_QKV_READS, TRACE_QKV_READS, TRIPLE_MIXER_READS, TRACE_MIXER_READS,
       TRIPLE_DELTA_MIXER, TRACE_DELTA_MIXER, TRIPLE_GU_WG32,
       TRIPLE_DM_QKV_FIXED, TRIPLE_DM_QKV_BLOCK, TRIPLE_QKV4_ADJACENT, TRIPLE_QKV4_STRIPED,
       TRIPLE_QKV2_S3072, TRIPLE_QKV2_S6144, TRIPLE_MIX_S2048, TRIPLE_MIX_S4096,
       TRIPLE_QGU_BLOCK, TRIPLE_QGU_S256, TRIPLE_JOIN_SHARED, TRIPLE_JOIN_ALL,
       TRIPLE_POOL_UP, TRIPLE_POOL_BOTH, TRIPLE_POOL_SHARED, TRIPLE_POOL_SSM,
       TRIPLE_OVERLAP, TRIPLE_OVERLAP_ONCE, TRIPLE_POOL_ROUTER, TRIPLE_NARROW_BLOCK, TRIPLE_NARROW_ROUTER,
       TRIPLE_NARROW_SPLIT, TRIPLE_PREFETCH, TRIPLE_ATTENTION, LISTS,
       MTP_FULL = LISTS, MTP_PRIME, MTP_QUAD_FULL, MTP_QUAD_PRIME, MTP_POOL_FULL, MTP_POOL_PRIME,
       MTP_POOL_KV_PRIME, HEADLESS, HEADLESS_ATTENTION, WIDE16, MTP_PRIME_ROWS, WIDE16_TRACE, BLOCK_TRACE, MTP_ROWS_TRACE,
       GROUP128, GROUP128_TRACE, MTP_FULL_TRACE, MTP_PRIME_TRACE, MTP_KV_PRIME_TRACE,
       MTP_ATTENTION_TRACE, MTP_POOL_ATTENTION, ALL_LISTS };
// Operation classes of the wide profile (GUI-248), and the queue time after them.
enum { WIDE_DENSE, WIDE_ROUTER, WIDE_EXPERTS, WIDE_ATTENTION, WIDE_STATE, WIDE_SMALL, WIDE_CLASSES };
// Finer classes of the same profile: the dense projections by shape, the
// router, the three expert launches, and every other command by its
// operation number.
enum { SHAPE_QKV, SHAPE_MIXER_DOWN, SHAPE_MIXER_UP, SHAPE_SSM, SHAPE_SHARED, SHAPE_ATTENTION, SHAPE_REST,
       SHAPE_ROUTER, SHAPE_ITEMS, SHAPE_GU, SHAPE_DOWN, SHAPE_OP, SHAPES = SHAPE_OP+MAT_BASE };
// Level classes of the block profile (GUI-165), in rising precedence: a
// level of joined launches takes the highest class among them. The router
// level holds the shared gate and up, the expert gate/up level the shared down.
enum { BLOCK_SMALL, BLOCK_STATE, BLOCK_DENSE, BLOCK_ROUTER, BLOCK_MIXER, BLOCK_QKV, BLOCK_ATTENTION,
       BLOCK_EXPERT_DOWN, BLOCK_EXPERT_GU, BLOCK_HEAD, BLOCK_CLASSES };
enum { MTP_PREFIX = 12, MTP_COMMANDS = 41, MTP_ROW = 1280, MTP_ROWS = 40960,
       MTP_HC_BYTES = HIDDEN*sizeof(float), MTP_FRAME_BYTES = MTP_ROW+3*MTP_HC_BYTES };
_Static_assert(MTP_FRAME_BYTES >= WINDOW*FRAME && MTP_ROW % 64 == 0 && sizeof(float) == 4,
               "Invalid shared frame layout");

static int is_quad_trace(U variant) {
    return variant == TRACE_QUAD_BOTH || variant == TRACE_QUAD_DELTA;
}

static int is_quad_both(U variant) {
    return variant == QUAD_BOTH || variant == TRACE_QUAD_BOTH;
}

static int is_quad(U variant) {
    return (variant >= ORACLE4 && variant <= TRACE_REUSE) ||
           variant == QUAD_DELTA || variant == QUAD_BOTH || is_quad_trace(variant);
}

static int is_triple_trace(U variant) {
    return (variant >= TRACE_BASE3 && variant <= TRACE_TRIPLE_BOTH) ||
           (variant >= TRACE_GU2 && variant <= TRACE_FUSED3) ||
           variant == TRACE_SIBLINGS || variant == TRACE_FIXED || variant == TRACE_DOWN4 ||
           variant == TRACE_SELECTIVE || variant == TRACE_SELECTIVE4 ||
           variant == TRACE_QKV_PLANES || variant == TRACE_QKV_TILE ||
           variant == TRACE_GU2_BLOCK || variant == TRACE_QKV_DELTA ||
           variant == TRACE_QKV_READS || variant == TRACE_MIXER_READS ||
           variant == TRACE_DELTA_MIXER;
}

static int is_triple(U variant) {
    return (variant >= TRIPLE_BASE && variant <= TRACE_TRIPLE_BOTH) ||
           (variant >= TRIPLE_GU2 && variant <= TRIPLE_ATTENTION);
}

static int is_down4(U variant) {
    return variant == TRIPLE_DOWN4 || variant == TRACE_DOWN4 ||
           (variant >= TRIPLE_SELECTIVE4 && variant <= TRIPLE_ATTENTION);
}

static int is_fixed(U variant) {
    return variant >= TRIPLE_FIXED && variant <= TRACE_DOWN4;
}

static int is_selective(U variant) {
    return variant >= TRIPLE_SELECTIVE && variant <= TRIPLE_ATTENTION;
}

static int uses_fixed_delta(U variant) {
    return variant == TRIPLE_QKV_DELTA || variant == TRACE_QKV_DELTA ||
           variant == TRIPLE_DELTA_MIXER || variant == TRACE_DELTA_MIXER ||
           variant == TRIPLE_GU_WG32 || (variant >= TRIPLE_DM_QKV_FIXED && variant <= TRIPLE_ATTENTION);
}

static int is_block_gate_up(U variant) {
    return variant == TRIPLE_GU2_BLOCK || variant == TRACE_GU2_BLOCK || variant == TRIPLE_QGU_BLOCK;
}

static U triple_mode(U variant) {
    // All selective lists share the fused3 defaults and paired gate/up.
    if (is_selective(variant)) return TRIPLE_FUSED3;
    if (variant == TRIPLE_SIBLINGS || variant == TRACE_SIBLINGS || is_fixed(variant))
        return TRIPLE_SIGNED;
    if (!is_triple_trace(variant)) return variant;
    return variant >= TRACE_GU2 ? TRIPLE_GU2 + (variant - TRACE_GU2) :
                                  TRIPLE_BASE + (variant - TRACE_BASE3);
}

static int is_verification_trace(U variant) {
    return is_triple_trace(variant) || is_quad_trace(variant);
}

// Grouped KV16 pairs are distinct from the original FP32 PAIRED control.
static U verification_width(U variant) {
    if (is_quad(variant)) return 4;
    if (variant == REUSE_TRIPLE || is_triple(variant)) return 3;
    if (variant == REUSE_PAIR) return 2;
    return 0;
}

static int is_trace(U variant) {
    return (variant >= TRACE_BASELINE && variant <= TRACE_BOTH) || variant == TRACE_ORACLE4 ||
           (variant >= TRACE_DOWN && variant <= TRACE_REUSE) || is_verification_trace(variant);
}
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

typedef struct {
    void *data;
    U kind, width, rows, depth, stride;
} Matrix;

typedef struct {
    U op, x, y, z, weight, p[PARAMS];
} Command;

typedef struct {
    ze_device_properties_t props;
    ze_device_handle_t dev;
    ze_context_handle_t ctx;
    ze_module_handle_t module;
    ze_command_queue_handle_t queue, verifier_queue;
    U wait_mode;
    ze_command_list_handle_t lists[ALL_LISTS];
    ze_kernel_handle_t kernels[KERNELS+1];
    Matrix matrices[MAX_MAT];
    void *signed_weights[MAX_MAT];
    unsigned char *mix_pool, *extra_pool, *router_pool;
    U *prefetch_sink;
    float *attention, *wide_attention, *group_attention;
    void *pooled[MAX_MAT];
    U count, ordinal, hidden, winners, cursor, chosen, last_target, verifying, dispatches[ALL_LISTS];
    U mtp_perm, mtp_scores, mtp_updates, mtp_last_update, mtp_quad, mtp_attention;
    U context, extra, headless_base, wide_hidden;
    U *wide_params, *items;
    // The list of a prompt group (GUI-248), with its own parameters, items
    // and frames, and its profile: on or off, then the ticks of each shape
    // class and the queue time summed over `group_count` groups.
    U item_commands[LAYERS];
    U *group_params, *group_items, group_hidden, group_profile, group_count, group_launches[SHAPES];
    unsigned char *group_frames;
    uint64_t group_ticks[SHAPES+1];
    // The profile of the wide list: on or off, the class of each command,
    // and the ticks, launches and queue time summed over `wide_windows`.
    U wide_profile, wide_windows, wide_launches[WIDE_CLASSES];
    unsigned char wide_class[MAX_OP], wide_shape[MAX_OP];
    uint64_t wide_ticks[WIDE_CLASSES+1], shape_ticks[SHAPES];
    U shape_launches[SHAPES];
    // The profile of the rows list: on or off, the command after each
    // timestamp of its twin (MTP_PREFIX for the stage), and the ticks of
    // each command and the queue time summed over `rows_windows`.
    U rows_profile, rows_windows, rows_stamps;
    unsigned char rows_slot[WINDOW*(MTP_PREFIX+1)];
    uint64_t rows_ticks[MTP_PREFIX+2];
    // The profile of the draft steps of a decode (GUI-165), for the full
    // step and then the prime: on or off, whether the twins use the pool,
    // the command after each timestamp of a twin, the steps seen, and the
    // ticks of each command followed by the queue time of those steps.
    // The third twin is the query-free prime, which counts as a prime, and
    // the fourth the full step with the attention kernels.
    U step_profile, step_first, step_pooled, step_stamps[4], step_count[2];
    unsigned char step_slot[4][MTP_COMMANDS];
    uint64_t step_ticks[2][MTP_COMMANDS+1];
    // The profile of the decode list: 1 runs the twin with timestamps, 2
    // only adds the queue time of the plain list. Then the class and the
    // launches of each level, and the sums over `block_count[mode-1]` blocks.
    U block_mode, block_now, block_levels, block_count[2];
    unsigned char block_class[MAX_OP], block_launches[MAX_OP];
    unsigned char block_split[MAX_OP];
    uint64_t score_ticks, value_ticks;
    uint64_t block_ticks[BLOCK_CLASSES], block_queue[2];
    Command mtp_prefix[MTP_PREFIX], mtp_program[MTP_COMMANDS];
    unsigned char *mtp_pool;
    size_t mtp_pool_bytes;
    // Inputs of MTP_PRIME_ROWS: WINDOW token rows, states and stage parameters.
    unsigned char *prime_rows;
    float *prime_states;
    U *prime_params, prime_pooled;
    uint64_t *timestamps;
    U *params, *routes;
    unsigned char *frames;
    float *arena;
    uint64_t resident, signed_bytes;
} Engine;

static void *shared_aligned(Engine *e, size_t bytes, size_t alignment) {
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    if (!bytes || bytes > e->props.maxMemAllocSize) fail("Unsupported allocation size");
    void *ptr = NULL;
    ZE(zeMemAllocShared(e->ctx, &dd, &hd, bytes, alignment, e->dev, &ptr));
    return ptr;
}

static void *shared(Engine *e, size_t bytes) {
    return shared_aligned(e, bytes, 64);
}

// Zero selects the 65 slots of TG64. A long context keeps its position
// rows in extra floats above ARENA, so every other bound stays unchanged.
static U context_rows(const Engine *e) {
    return e->context ? e->context : SLOTS;
}

static size_t arena_floats(const Engine *e) {
    return (size_t)ARENA + e->extra;
}

Engine *bs_create(U hidden, U winners, uint64_t *info) {
    if (hidden < 2 || hidden > ARENA-4*HIDDEN || winners > ARENA-4*512)
        fail("Invalid frame offsets");
    Engine *e = calloc(1, sizeof(*e));
    if (!e) fail("No engine memory");
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    ze_driver_handle_t driver;
    e->dev = find_gpu(&driver, &e->props);
    info[0] = e->props.vendorId;
    info[1] = e->props.deviceId;
    info[2] = e->props.timerResolution;
    info[3] = e->props.kernelTimestampValidBits;
    info[4] = e->props.timestampValidBits;
    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE(zeContextCreate(driver, &cd, &e->ctx));
    e->module = load_native(driver, e->ctx, e->dev,
                             _binary_target_bin_start, _binary_target_bin_end);
    e->ordinal = compute_ordinal(e->dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .ordinal = e->ordinal, .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ZE(zeCommandQueueCreate(e->ctx, e->dev, &qd, &e->queue));
    e->arena = shared(e, sizeof(float)*ARENA);
    e->frames = shared(e, MTP_FRAME_BYTES);
    // The headless list binds the parameters of its base list.
    e->params = shared(e, HEADLESS*MAX_OP*PARAMS*sizeof(U));
    e->routes = shared(e, ROUTE_WORDS*sizeof(U));
    e->timestamps = shared(e, (MAX_OP+ATTENTION_LAYERS+1)*sizeof(uint64_t));
    e->hidden = hidden;
    e->winners = winners;
    return e;
}

// Call once, before recording any list. Attention op12 scores at most
// MAX_CONTEXT positions, which must match BS_CONTEXT in ops.cl.
void bs_context(Engine *e, U rows, U extra) {
    if (!e || !e->arena || e->context || e->extra || rows < SLOTS || rows > MAX_CONTEXT ||
        extra > rows*ROW_FLOATS+GROUP_EXTRA) fail("Invalid context capacity");
    for (U i=0; i<ALL_LISTS; ++i) if (e->lists[i]) fail("Context set after recording");
    if (extra) {
        ZE(zeMemFree(e->ctx, e->arena));
        e->arena = shared(e, sizeof(float)*((size_t)ARENA + extra));
    }
    e->context = rows;
    e->extra = extra;
}

// Read at most 8 MiB at a time. In particular, never materialize a second
// complete GGUF or expand the experts to an intermediate FP16/FP32 tensor.
static void read_exact(int fd, uint64_t offset, void *data, size_t bytes) {
    unsigned char *out = data;
    while (bytes) {
        ssize_t n = pread(fd, out, bytes, (off_t)offset);
        if (n <= 0) fail("Incomplete weight read");
        out += n;
        offset += (size_t)n;
        bytes -= (size_t)n;
    }
}

uint64_t bs_weight(Engine *e, int fd, uint64_t offset, uint64_t bytes,
                   U kind, U width, U rows, U depth) {
    if (e->count >= MAX_MAT || !width || width > 65536 || !rows || rows > VOCAB ||
        !depth || depth > 256 || offset > INT64_MAX-bytes || bytes > INT32_MAX)
        fail("Invalid tensor range");
    size_t original = original_row_bytes(kind, width);
    size_t stride = packed_row_bytes(kind, width);
    size_t count = (size_t)rows * depth;
    if (!original || !stride || bytes != count*original || count*stride > INT32_MAX)
        fail("Unsupported tensor layout");
    unsigned char *data = shared(e, count*stride);
    const size_t chunk = 8u*1024*1024 / original;
    unsigned char *src = malloc(chunk * original);
    if (!src || !chunk) fail("No packing memory");
    for (size_t first = 0; first < count; first += chunk) {
        size_t n = count-first < chunk ? count-first : chunk;
        read_exact(fd, offset+first*original, src, n*original);
        #pragma omp parallel for num_threads(4) schedule(static) if (n*original >= 262144)
        for (size_t i = 0; i < n; i += 64) {
            pack_rows(kind, width, n-i < 64 ? n-i : 64, src+i*original, data+(first+i)*stride);
        }
    }
    free(src);
    e->matrices[e->count++] = (Matrix){data,kind,width,rows,depth,(U)stride};
    e->resident += count*stride;
    return e->resident;
}

static int planar_tile3(U op) {
    return op == MIX_S2048 || op == MIX_S4096 || op == QKV2_S3072 || op == QKV2_S6144 ||
           op == QKV4_ADJACENT || op == QKV4_STRIPED || op == TILE3_PLANES || op == TILE3_PLANES_BLOCK || op == TILE3_QKV || op == TILE3_MIXER;
}

static int tiled_triple(U op) {
    return op == TILE3 || op == TILE3_BLOCK || planar_tile3(op);
}

static ze_kernel_handle_t get_kernel(Engine *e, U op) {
    if (op > KERNELS || op == 16) fail("Unknown target operation");
    if (!e->kernels[op]) {
        char name[32];
        if (op == EMBED) strcpy(name, "embed");
        else if (op == WINNER) strcpy(name, "winner");
        else if (op == CONTROL) strcpy(name, "control67");
        else if (op == ROUTE_GU) strcpy(name, "route_gu");
        else if (op == DENSE66) strcpy(name, "dense66");
        else if (op == WIDE66) strcpy(name, "wide66");
        else if (op == QUAD_MAT) strcpy(name, "quad");
        else if (op == TRIPLE_MAT) strcpy(name, "triple");
        else if (op == DELTA16) strcpy(name, "delta16");
        else if (op == DELTA16_B3) strcpy(name, "delta16_b3");
        else if (op == DENSE3) strcpy(name, "dense3");
        else if (op == ROUTER3) strcpy(name, "router3");
        else if (op == TILE3) strcpy(name, "tile3");
        else if (op == DENSE3_SIGNED) strcpy(name, "dense3_signed");
        else if (op == TILE3_PLANES) strcpy(name, "tile3_planes");
        else if (op == TILE3_PLANES_BLOCK) strcpy(name, "tile3_planes_block");
        else if (op == MIX_S2048) strcpy(name, "mixer_s2048");
        else if (op == MIX_S4096) strcpy(name, "mixer_s4096");
        else if (op == QKV2_S3072) strcpy(name, "qkv2_s3072");
        else if (op == QKV2_S6144) strcpy(name, "qkv2_s6144");
        else if (op == QKV4_ADJACENT) strcpy(name, "qkv4_adjacent");
        else if (op == QKV4_STRIPED) strcpy(name, "qkv4_striped");
        else if (op == TILE3_QKV) strcpy(name, "tile3_qkv");
        else if (op == TILE3_MIXER) strcpy(name, "tile3_mixer");
        else if (op == TILE4) strcpy(name, "tile4");
        else if (op == GROUP) strcpy(name, "expert_groups");
        else if (op == GROUP_DOWN) strcpy(name, "reuse_down");
        else if (op == GROUP_DOWN2) strcpy(name, "reuse_down2");
        else if (op == GROUP_DOWN4) strcpy(name, "reuse_down4");
        else if (op == GROUP_GU) strcpy(name, "reuse_gu");
        else if (op == GROUP_GU2) strcpy(name, "reuse_gu2");
        else if (op == GROUP_GU_S256) strcpy(name, "reuse_gu2_s256");
        else if (op == GROUP_GU_WG32) strcpy(name, "reuse_gu2_wg32");
        else if (op == GROUP_GU2_BLOCK) strcpy(name, "reuse_gu2_block");
        else if (op == TILE3_BLOCK) strcpy(name, "tile3_block");
        else if (op == MTP_PAIR) strcpy(name, "mtp_pair");
        else if (op == MAT8_QUAD) strcpy(name, "mat8_quad");
        else if (op == DENSE3_BLOCK) strcpy(name, "dense3_block");
        else if (op == ROUTER3_BLOCK) strcpy(name, "router3_block");
        else if (op == DENSE3_SPLIT) strcpy(name, "dense3_split");
        else if (op == PREFETCH_LINES) strcpy(name, "prefetch_lines");
        else if (op == MTP_KV_PRIME_KERNEL) strcpy(name, "mtp_kv_prime");
        else if (op == MTP_STAGE) strcpy(name, "mtp_stage");
        else if (op == ATTENTION_SCORES) strcpy(name, "attention_scores");
        else if (op == ATTENTION_VALUES) strcpy(name, "attention_values");
        else if (op == DENSE_W8) strcpy(name, "dense_w8");
        else if (op == DENSE_W16) strcpy(name, "dense_w16");
        else if (op == DENSE_R2W8) strcpy(name, "dense_r2w8");
        else if (op == EXPERT_ITEMS) strcpy(name, "expert_items");
        else if (op == WIDE_GU) strcpy(name, "wide_gu");
        else if (op == WIDE_DOWN) strcpy(name, "wide_down");
        else if (op == DELTA16_WIDE) strcpy(name, "delta16_wide");
        else if (op == ROUTER_WIDE) strcpy(name, "router_wide");
        else if (op == ATTENTION_SCORES_WIDE) strcpy(name, "attention_scores_wide");
        else if (op == ATTENTION_VALUES_WIDE) strcpy(name, "attention_values_wide");
        else if (op == ATTENTION_SCORES_GROUP) strcpy(name, "attention_scores_group");
        else if (op == ATTENTION_VALUES_GROUP) strcpy(name, "attention_values_group");
        else if (op >= MAT_BASE) snprintf(name, sizeof(name), "mat%u", op-MAT_BASE);
        else snprintf(name, sizeof(name), "op%u", op);
        ze_kernel_desc_t desc = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName=name};
        ZE(zeKernelCreate(e->module, &desc, &e->kernels[op]));
        U size = op == WINNER ? 1 : (op == GROUP || op == GROUP_GU_WG32 || tiled_triple(op) || op == TILE4) ? 32 :
                 op == WIDE66 || op == MTP_PAIR || op == MTP_KV_PRIME_KERNEL || op == MTP_STAGE || op < CONTROL ? 128 : 16;
        ZE(zeKernelSetGroupSize(e->kernels[op], size, 1, 1));
        ZE(zeKernelSetArgumentValue(e->kernels[op], 0, sizeof(e->arena), &e->arena));
    }
    return e->kernels[op];
}

static ze_kernel_handle_t bind_kernel(Engine *e, U op, U *p, void *weight) {
    ze_kernel_handle_t kernel = get_kernel(e, op);
    ZE(zeKernelSetArgumentValue(kernel, 1, sizeof(p), &p));
    if (weight) ZE(zeKernelSetArgumentValue(kernel, 2, sizeof(weight), &weight));
    return kernel;
}

static ze_kernel_handle_t bind_gate_up(Engine *e, const Command *cmd, U *p, U batch, U *members, int paired, int block_input, int wg32, int striped) {
    if (!p[2] || p[2] % 512 || !p[3] || p[3] > 32768 || p[4] != batch ||
        p[5] != 67 || p[7] != 8 || p[10] || p[12] != 256 ||
        !p[11] || p[11] >= 256 || p[15] != 256-p[11] ||
        cmd->x != p[3] || cmd->y != 1 || cmd->z != p[7]*batch)
        fail("Invalid fused gate/up geometry");
    const U ids[] = {cmd->weight, p[17], p[18], p[19]};
    if (block_input && (!paired || !members)) fail("Invalid block gate/up binding");
    if (wg32 && (!paired || block_input || !members)) fail("Invalid gate/up WG32 mode");
    if (striped && (!paired || block_input || !members || wg32)) fail("Invalid striped gate/up mode");
    // The recorder of a wide window sets tag 2: `members` are its items.
    const U op = p[20] == 2 ? WIDE_GU : striped ? GROUP_GU_S256 : wg32 ? GROUP_GU_WG32 : paired ? (block_input ? GROUP_GU2_BLOCK : GROUP_GU2) :
                         members ? GROUP_GU : ROUTE_GU;
    ze_kernel_handle_t kernel = bind_kernel(e, op, p, NULL);
    for (U j=0; j<4; j++) {
        if (ids[j] >= e->count) fail("Missing expert plane");
        Matrix m = e->matrices[ids[j]];
        U high = j & 1u;
        if (m.width != p[2] || m.rows != p[3] || m.kind != (high ? 64u : 67u) ||
            m.depth != p[high ? 15 : 11]) fail("Mismatched expert plane");
        p[high ? 14 : 6] = m.stride;
        ZE(zeKernelSetArgumentValue(kernel, 2+j, sizeof(m.data), &m.data));
    }
    if (members) ZE(zeKernelSetArgumentValue(kernel, 6, sizeof(members), &members));
    return kernel;
}

// MTP is a separate engine. Only its ingress projects two pairs of HC
// lanes. All later operations consume exactly one position in its own KV.
static int span_in(size_t limit, U start, U length) {
    return start >= 2 && length <= limit && start <= limit-length;
}

static int span(U start, U length) {
    return span_in(ARENA, start, length);
}

static void check_mtp(const Engine *e, const Command *c, U count) {
    // Either stop after the KV append or continue through the shortlist.
    // Matrix rows, input width and encoding follow each projection opcode.
    static const U plan[][4] = {
        {MTP_PAIR,4}, {16,2048,4096,8}, {16,2048,4096,8},
        {0,4}, {16,260,8192,8}, {1,2}, {16,8192,256,8}, {2,16},
        {16,8192,2048,8}, {16,512,2048,8}, {16,512,2048,8}, {11,18},
        {12,16}, {16,2048,4096,8}, {3,64},
        {0,4}, {16,260,8192,8}, {1,2}, {16,8192,256,8}, {2,16},
        {16,256,2048,0}, {5,1}, {16,512,2048,8}, {16,512,2048,8}, {6,4},
        {16,2048,512,8}, {16,512,2048,8}, {16,512,2048,8}, {6,4},
        {16,2048,512,8}, {16,1,2048,0}, {7,16}, {3,64},
        {0,4}, {16,256,8192,8}, {1,2}, {16,8192,256,8}, {2,16},
        {16,MTP_ROWS,2048,68}, {15,256}, {WINNER,1}
    };
    _Static_assert(sizeof(plan)/sizeof(plan[0]) == MTP_COMMANDS, "Incomplete MTP graph");
    for (U i=0; i<count; ++i) {
        const U *p = c[i].p;
        const U slots = i == 22 || i == 23 || i == 25 ? 8 : 1;
        if (c[i].op != plan[i][0] || c[i].x != plan[i][1] ||
            c[i].y != (i == 24 ? 8u : 1u) || c[i].z != slots)
            fail("Invalid MTP schedule");
        if (c[i].op == 16) {
            U lanes = i <= 2 ? 2 : 1;
            if (c[i].weight >= e->count || p[2] != plan[i][2] || p[3] != c[i].x ||
                p[4] != lanes || p[5] != plan[i][3] || p[7] != (slots == 8 ? 8u : 0u) ||
                p[10] != (i == 25) || e->matrices[c[i].weight].depth != (slots == 8 ? 256u : 1u) ||
                (slots == 8 && (p[8] != c[21].p[1] || !span(p[9], 256))) ||
                !span(p[0], p[2]*lanes*(p[10] ? 8u : 1u)) || !span(p[1], p[3]*lanes*slots))
                fail("Invalid MTP projection");
            continue;
        }
        int ok = 0;
        switch (c[i].op) {
        case MTP_PAIR:
            ok = p[0] == e->hidden && span(p[1], 4*4096) &&
                 span(p[2], 2048) && span(p[3], HIDDEN) && p[4] && p[4] < 0x7f800000 &&
                 c[1].weight == c[2].weight && c[1].p[0] == p[1] && c[2].p[0] == p[1]+8192 &&
                 c[1].p[1] == p[0] && c[2].p[1] == p[0]+4096;
            break;
        case 0:
            ok = p[0] == e->hidden && span(p[1], HIDDEN) && span(p[2], HIDDEN) &&
                 p[3] == 2048 && p[4] == 4 && p[5] == c[0].p[4];
            break;
        case 1:
            ok = span(p[0], 256) && span(p[1], 256) && p[2] == 256 &&
                 p[3] == c[i-1].x && p[4] == 4;
            break;
        case 2:
            ok = span(p[0], HIDDEN) && span(p[1], HIDDEN) && span(p[2], 2048) &&
                 p[3] == 2048 && p[4] == 4;
            break;
        case 3:
            ok = p[0] == e->hidden && span(p[1], 2048) && span(p[2], 260) &&
                 p[3] == 2048 && p[4] == 4 && p[5] == 256;
            break;
        case 5:
            ok = span(p[0], 256) && span(p[1], 8) && span(p[2], 8) &&
                 p[3] == 256 && p[4] == 8;
            break;
        case 6:
            ok = span(p[0], c[i].y*512) && span(p[1], c[i].y*512) &&
                 span(p[2], c[i].y*512) && p[3] == 512 && p[4] == 512;
            break;
        case 7:
            ok = span(p[0], 8*2048) && p[1] == c[21].p[2] && span(p[2], 2048) &&
                 span(p[3], 1) && span(p[4], 2048) && p[5] == 2048 && p[6] == 8;
            break;
        case 11:
            ok = span(p[0], 8192) && span(p[1], 512) && span(p[2], 512) &&
                 span(p[3], 256) && span(p[4], 256) && span(p[5], 4096) &&
                 span(p[6], 2*context_rows(e)*512) && p[11] == 64 && p[13] == c[0].p[4];
            break;
        case 12:
            ok = p[0] == c[11].p[5] && p[1] == c[11].p[0] &&
                 p[2] == c[11].p[6] && p[3] == c[11].p[7] && span(p[4], 4096);
            break;
        case 15:
            ok = p[0] == c[i-1].p[1] && !p[1] && span(p[2], VOCAB) &&
                 p[3] == e->winners && p[4] == VOCAB && p[5] == MTP_ROWS && p[6] == 1;
            break;
        case WINNER:
            ok = p[0] == e->winners;
            break;
        }
        if (!ok) fail("Invalid MTP operands");
    }
}

// Only the new grouped quad and specialized triples use SIMD16 recurrence.
// Derive the expected width from the list, independently of the command.
static U delta16_width(U variant) {
    if (variant == QUAD_DELTA || variant == QUAD_BOTH || is_quad_trace(variant) ||
        is_triple(variant))
        return verification_width(variant);
    return 0;
}

// Each workgroup owns a 128-element state row and four rollback slots.
// Alpha and beta are either separate or interleaved at a 64-float stride.
// The rows of a prompt group may lie above the base arena, below `limit`.
static void check_delta16(const Command *cmd, U width, size_t limit) {
    const U *p = cmd->p;
    if ((width != 3 && width != 4 && width != WINDOW && width != GROUP_WIDTH) || cmd->op != 9 ||
        cmd->x != 4096 || cmd->y != 1 || cmd->z != 1 ||
        p[8] != 128 || p[9] != 16 || p[10] != 32 || p[11] != width ||
        (p[3] != 32 && p[3] != 64) || !span_in(limit, p[0], width*8192) ||
        !span_in(limit, p[1], (width-1)*p[3]+32) || !span_in(limit, p[2], (width-1)*p[3]+32) ||
        !span(p[4], 32) || !span(p[5], 32) || !span(p[6], ROLLBACK*4096*128) ||
        !span_in(limit, p[7], width*4096)) fail("Invalid SIMD16 delta geometry");
}

static int mixer_up(U width, U rows) {
    return width == 256 && rows == 8192;
}

static int ssm_qkv(U width, U rows) {
    return width == 2048 && rows == 12288;
}

// Both cache preparation and kernel binding must select the same layout.
static U selective_tile(U variant, U width, U rows) {
    const int mixer_reads = variant == TRIPLE_MIXER_READS || variant == TRACE_MIXER_READS ||
                            variant == TRIPLE_DELTA_MIXER || variant == TRACE_DELTA_MIXER ||
           variant == TRIPLE_GU_WG32 || (variant >= TRIPLE_DM_QKV_FIXED && variant <= TRIPLE_ATTENTION);
    if (mixer_up(width, rows)) {
        if (variant == TRIPLE_MIX_S2048) return MIX_S2048;
        if (variant == TRIPLE_MIX_S4096) return MIX_S4096;
        return mixer_reads ? TILE3_PLANES_BLOCK : TILE3_PLANES;
    }
    if (ssm_qkv(width, rows)) {
        if (variant == TRIPLE_QKV2_S3072 || variant == TRIPLE_MIX_S2048 || variant == TRIPLE_MIX_S4096 ||
            variant == TRIPLE_QGU_BLOCK || variant == TRIPLE_QGU_S256 ||
            (variant >= TRIPLE_JOIN_SHARED && variant <= TRIPLE_ATTENTION)) return QKV2_S3072;
        if (variant == TRIPLE_QKV2_S6144) return QKV2_S6144;
        if (variant == TRIPLE_QKV4_ADJACENT) return QKV4_ADJACENT;
        if (variant == TRIPLE_QKV4_STRIPED) return QKV4_STRIPED;
        if (variant == TRIPLE_DM_QKV_FIXED) return TILE3_QKV;
        if (variant == TRIPLE_DM_QKV_BLOCK || variant == TRIPLE_QKV_READS || variant == TRACE_QKV_READS) return TILE3_PLANES_BLOCK;
        if (mixer_reads || variant == TRIPLE_QKV_PLANES || variant == TRACE_QKV_PLANES ||
            uses_fixed_delta(variant) || is_block_gate_up(variant)) return TILE3_PLANES;
        if (variant == TRIPLE_QKV_TILE || variant == TRACE_QKV_TILE) return TILE3;
    }
    return TILE3_BLOCK;
}

// A specialized matrix still consumes three contiguous FP32 vectors.
// The U81 high vocabulary tier always uses the original triple kernel.
static U triple_projection(U variant, Matrix m, const U *p) {
    const U mode = triple_mode(variant);
    U op = TRIPLE_MAT;
    if (m.kind == 66) {
        if (m.width != 256 && m.width != 512 && m.width != 2048 &&
            m.width != 4096 && m.width != 8192) fail("Invalid dense3 input width");
        const int large = (m.width == 256 || m.width == 2048) && m.rows >= 8192;
        if (is_fixed(variant) && ssm_qkv(m.width, m.rows)) op = TILE3_QKV;
        else if (is_fixed(variant) && mixer_up(m.width, m.rows)) op = TILE3_MIXER;
        else if (is_selective(variant) && large) op = selective_tile(variant, m.width, m.rows);
        else if (mode == TRIPLE_SIGNED) op = large ? TILE3_PLANES : DENSE3_SIGNED;
        else if (large && (mode == TRIPLE_BLOCK || mode == TRIPLE_FUSED3)) op = TILE3_BLOCK;
        else op = large && is_triple(mode) && mode != TRIPLE_BASE ? TILE3 : DENSE3;
    } else if (m.kind == 0 || m.kind == 1) {
        if (m.width != 2048 || m.rows != (m.kind ? 256u : 1u)) fail("Invalid router3 shape");
        op = ROUTER3;
    }
    if (op != TRIPLE_MAT &&
        (p[10] || !m.rows || m.rows > VOCAB || !span(p[0], 3*m.width) || !span(p[1], 3*m.rows) ||
         (p[0] < p[1]+3*m.rows && p[1] < p[0]+3*m.width) ||
         m.stride != packed_row_bytes(m.kind, m.width))) fail("Invalid triple buffers");
    return op;
}

// A tiled quad keeps every non-selected projection on the existing kernel.
// Validate the full four-position input/output spans before choosing tile4.
static int tile4_projection(Matrix m, const U *p) {
    if (m.kind != 66 || (m.width != 256 && m.width != 2048) || m.rows < 8192)
        return 0;
    if (m.rows > VOCAB || m.depth != 1 || p[2] != m.width || p[3] != m.rows ||
        p[4] != 4 || p[5] != 66 || p[7] || p[10] || p[13] ||
        !span(p[0], 4*m.width) || !span(p[1], 4*m.rows) ||
        (p[0] < p[1]+4*m.rows && p[1] < p[0]+4*m.width) ||
        m.stride != packed_row_bytes(m.kind, m.width)) fail("Invalid tile4 buffers");
    return 1;
}

// The paired control must retain its original weights. Build one copy
// per referenced U27 matrix, shared by the timed and timestamped lists.
static void cache_signed(Engine *e, const Command *cmd) {
    const U id = cmd->weight;
    const U *p = cmd->p;
    if (id >= e->count || id >= MAX_MAT) fail("Missing signed U27 matrix");
    const Matrix m = e->matrices[id];
    if (cmd->op != 16 || !m.data || m.kind != 66 || m.depth != 1 ||
        cmd->x != m.rows || cmd->y != 1 || cmd->z != 1 ||
        p[2] != m.width || p[3] != m.rows || p[4] != 3 || p[5] != 66 || p[7] || p[13])
        fail("Invalid signed U27 geometry");
    const int planar = triple_projection(TRIPLE_SIGNED, m, p) == TILE3_PLANES;
    if (e->signed_weights[id]) return;
    if (!m.stride || m.rows > SIGNED_LIMIT/m.stride) fail("Oversized signed U27 tensor");
    const size_t bytes = (size_t)m.rows*m.stride;
    if (e->signed_bytes > SIGNED_LIMIT-bytes) fail("Signed U27 storage budget exceeded");
    const unsigned char *src = m.data;
    unsigned char *dst = shared(e, bytes);
    int valid = 1;
    #pragma omp parallel for num_threads(4) schedule(static) if (bytes >= 262144) reduction(&:valid)
    for (size_t i = 0; i < m.rows; i += 64) {
        const size_t n = m.rows-i < 64 ? m.rows-i : 64;
        if (planar) valid &= bs_signed_u27_planes(src, dst, m.width, m.rows, i, n);
        else valid &= bs_signed_u27_rows(src+i*m.stride, dst+i*m.stride, m.width, n);
    }
    if (!valid) fail("Invalid packed U27 digit");
    e->signed_weights[id] = dst;
    e->signed_bytes += bytes;
}

uint64_t bs_signed_bytes(Engine *e) {
    if (!e || e->signed_bytes > SIGNED_LIMIT) fail("Invalid signed U27 byte count");
    return e->signed_bytes;
}

// A tiled group owns four consecutive rows. Keep the vocabulary grid
// below the per-axis limit without rounding it up to two full 32K strips.
static ze_group_count_t tile_grid(U rows) {
    if (rows < 8192 || rows > VOCAB) fail("Invalid tile3 grid");
    const U groups = (rows+3)/4;
    const U y = groups > 32768 ? 2 : 1;
    return (ze_group_count_t){(groups+y-1)/y, y, 1};
}

// Compact B3/B4 maps two possible descriptors onto each Z group.
// Keep the rest of the launch geometry and the packed row strides intact.
static void fold_experts(ze_group_count_t *groups, U rows, U batch) {
    if ((batch != 3 && batch != 4) || (rows != 512 && rows != 2048) ||
        groups->groupCountX != rows || groups->groupCountY != 1 || groups->groupCountZ != 8*batch)
        fail("Invalid compact expert grid");
    groups->groupCountZ = 4*batch;
}

// Each subgroup writes two or four adjacent rows of the same P5 expert.
static void multirow_down_grid(ze_group_count_t *groups, U batch, Matrix m, U op) {
    if ((op != GROUP_DOWN2 && op != GROUP_DOWN4) ||
        batch != 3 || m.kind != 64 || m.width != 512 || m.rows != 2048 ||
        m.depth != 256 || m.stride != 200 || groups->groupCountX != 2048 ||
        groups->groupCountY != 1 || groups->groupCountZ != 12)
        fail("Invalid multirow down grid");
    groups->groupCountX /= op == GROUP_DOWN4 ? 4 : 2;
}

// The logical graph remains the validated two-pair schedule. Fuse only the
// two adjacent, independent ingress projections, after checking the whole
// four-lane input/output ranges and the exact shared matrix descriptor.
static void check_mtp_quad(const Engine *e, const Command *commands) {
    const Command *a = commands+1, *b = commands+2;
    if (a->weight >= e->count || a->weight != b->weight)
        fail("Invalid quad ingress weights");
    const Matrix m = e->matrices[a->weight];
    if (m.kind != 8 || m.width != 4096 || m.rows != 2048 || m.depth != 1 ||
        m.stride != 4352 || a->p[6] != m.stride || b->p[6] != m.stride ||
        !span(a->p[0], 4*4096) || !span(a->p[1], 4*2048) ||
        b->p[0] != a->p[0]+2*4096 || b->p[1] != a->p[1]+2*2048 ||
        !(a->p[0]+4*4096 <= a->p[1] || a->p[1]+4*2048 <= a->p[0]))
        fail("Invalid quad ingress layout");
    for (U j=7; j<PARAMS; ++j)
        if (a->p[j] || b->p[j]) fail("Unexpected quad ingress parameter");
}

// Only suppress an internal barrier of a Rust-validated B3 group.
// Descending, contiguous output spans also exclude overlap with earlier
// siblings in a three-way projection. Inputs stay read-only throughout.
static int join_projection(U variant, const Command *commands, U i) {
    if (!i || (variant < TRIPLE_JOIN_SHARED || variant > TRIPLE_POOL_SSM)) return 0;
    const Command *a = commands+i-1, *b = commands+i;
    const U tag = b->p[31];
    if (tag != 1 && !(tag == 2 && variant >= TRIPLE_JOIN_ALL)) return 0;
    if (a->op != 16 || b->op != 16 || a->p[0] != b->p[0]) return 0;
    if (tag == 1 && (a->p[3] != 512 || b->p[3] != 512)) return 0;
    for (const Command *c = a; c <= b; ++c) {
        const U *p = c->p;
        if (p[2] != 2048 || !p[3] || p[3] > 12288 || p[4] != 3 || p[5] != 66 ||
            p[7] || p[10] || p[13] || !span(p[0], 6144) || !span(p[1], 3*p[3]) ||
            p[0]+6144 > p[1]) return 0;
    }
    return b->p[1]+3*b->p[3] == a->p[1];
}

// The original allocations remain live for the serial and control lists.
// Only verification lists bind offsets in this immutable comparison copy.
static int mixer_down(Matrix m) {
    return m.width == 8192 && (m.rows == 260 || m.rows == 256);
}

// The narrow list is the overlap list with block loads in the mixer down,
// shared gate/up and binary16 router kernels. Grids and weights stay.
// `shared` is the recorder tag of the shared expert projections.
static int uses_narrow(U variant) {
    return variant == TRIPLE_NARROW_BLOCK || variant == TRIPLE_NARROW_ROUTER ||
           variant == TRIPLE_NARROW_SPLIT || variant == TRIPLE_PREFETCH ||
           variant == TRIPLE_ATTENTION;
}

// The attention list is the narrow list with two launches in the place of
// every op12: attention_scores on one subgroup per 16 context positions,
// position of the block and KV head, then attention_values on the grid of
// op12. Both take the parameters of op12 and a scratch outside the arena.
// The list has its own headless twin, so both can prefill in one session.
static U headless_list(U variant) {
    return variant == TRIPLE_ATTENTION ? HEADLESS_ATTENTION : HEADLESS;
}

static ze_group_count_t attention_grid(const Engine *e, U batch) {
    return (ze_group_count_t){(context_rows(e)+15)/16, batch, 2};
}

static int uses_router_pool(U variant) {
    return variant == TRIPLE_POOL_ROUTER || variant == TRIPLE_NARROW_ROUTER;
}

// The split list is the narrow list with one subgroup per position of
// each mixer down row. Only that projection launches alone.
static U narrow_block(U variant, U op, Matrix m, int shared) {
    if (!uses_narrow(variant)) return op;
    if (op == ROUTER3 && m.kind == 1) return ROUTER3_BLOCK;
    if (op == DENSE3 && mixer_down(m))
        return variant == TRIPLE_NARROW_SPLIT ? DENSE3_SPLIT : DENSE3_BLOCK;
    if (op == DENSE3 && shared && m.width == 2048 && m.rows == 512) return DENSE3_BLOCK;
    return op;
}

// The prefetch list is the narrow list with one more launch beside every
// mixer down. That launch loads one byte of each 64-byte line of the mixer
// up matrix that follows, while mixer down leaves memory bandwidth unused.
// It writes only to its own sink, so it depends on no other command.
enum { PREFETCH_LINE = 64, PREFETCH_LOADS = 8, PREFETCH_GROUPS = 2048,
       PREFETCH_BYTES = 16u*1024*1024 };

// One SIMD16 subgroup per group, PREFETCH_LOADS loads per lane. The load
// after the last line start is the last byte of the matrix.
static U prefetch_groups(size_t bytes) {
    if (!bytes || bytes > PREFETCH_BYTES) fail("Invalid prefetch size");
    const U loads = (U)((bytes-1)/PREFETCH_LINE) + 2, group = 16*PREFETCH_LOADS;
    return (loads + group-1) / group;
}

// The mixer up projection to prefetch beside command `i`, or NULL. Between
// a mixer down and its mixer up the graph has only the input transform.
static const Command *prefetch_target(const Engine *e, U variant, U count,
                                      const Command *commands, U i) {
    const Command *c = commands+i;
    if (variant != TRIPLE_PREFETCH || c->op != 16 || c->weight >= e->count ||
        e->matrices[c->weight].kind != 66 || !mixer_down(e->matrices[c->weight])) return NULL;
    if (count < 4 || i >= count-3 || c[1].op != 1 || c[2].op != 4 || c[3].op != 16 ||
        c[3].weight >= e->count) fail("Missing prefetch target");
    const Matrix m = e->matrices[c[3].weight];
    if (m.kind != 66 || !mixer_up(m.width, m.rows) || m.depth != 1 ||
        m.stride != packed_row_bytes(66, m.width) || !e->pooled[c[3].weight])
        fail("Invalid prefetch target");
    return c+3;
}

// Parameters of prefetch `index`: the size of the matrix and the launch
// grid. They use the rows above the program, which no command owns.
static U *prefetch_params(Engine *e, U variant, U count, U index, const Command *target) {
    if (index >= MAX_OP || count > MAX_OP-1-index) fail("No room for prefetch parameters");
    const Matrix m = e->matrices[target->weight];
    U *q = e->params + (variant*MAX_OP + MAX_OP-1-index)*PARAMS;
    memset(q, 0, PARAMS*sizeof(U));
    q[0] = m.rows*m.stride;
    q[1] = prefetch_groups((size_t)m.rows*m.stride);
    if (q[1] > PREFETCH_GROUPS) fail("Invalid prefetch size");
    return q;
}

static void prepare_mix_pool(Engine *e, U n, const Command *commands) {
    if (e->mix_pool) return;
    size_t total = 0, offsets[MAX_MAT] = {0};
    U ids[2*(2*LAYERS+1)], used = 0, ups = 0, downs = 0;
    for (U i=0; i<n; ++i) {
        if (commands[i].op != 16) continue;
        const U id = commands[i].weight;
        if (id >= e->count || id >= MAX_MAT) fail("Invalid mixer pool index");
        const Matrix m = e->matrices[id];
        const int up = mixer_up(m.width, m.rows);
        if (m.kind != 66 || (!up && !mixer_down(m))) continue;
        if (m.depth != 1 || m.stride != packed_row_bytes(66, m.width) ||
            !(up ? e->signed_weights[id] : m.data) || offsets[id] ||
            used >= 2*(2*LAYERS+1)) fail("Invalid mixer pool layout");
        ids[used++] = id;
        offsets[id] = total+1;
        total += ((size_t)m.rows*m.stride+4095) & ~(size_t)4095;
        if (up) ++ups;
        else ++downs;
    }
    if (ups != 2*LAYERS+1 || downs != ups) fail("Incomplete mixer pool");
    e->mix_pool = shared_aligned(e, total, 2u*1024*1024);
    for (U i=0; i<used; ++i) {
        const U id = ids[i];
        const Matrix m = e->matrices[id];
        const void *src = mixer_up(m.width, m.rows) ? e->signed_weights[id] : m.data;
        e->pooled[id] = e->mix_pool + (offsets[id]-1);
        memcpy(e->pooled[id], src, (size_t)m.rows*m.stride);
    }
    fprintf(stderr, "mixer_pool_bytes=%zu up=%u down=%u\n", total, ups, downs);
}

static int extra_shape(U tag, Matrix m) {
    if (m.kind != 66 || m.depth != 1) return 0;
    if (tag == 1) return (m.width == 2048 && m.rows == 512) ||
                         (m.width == 512 && m.rows == 2048);
    return tag == 2 && m.width == 4096 && m.rows == 2048;
}

// Keep the original mixer addresses identical across the three arms.
// The overlap graph contains one FP16 expert router per layer. The
// scalar FP32 shared gates also use ROUTER3 and keep their own bindings.
static void prepare_router_pool(Engine *e, U n, const Command *commands) {
    const size_t bytes = 2048u * 256u * sizeof(uint16_t);
    U ids[LAYERS], used = 0;
    unsigned char seen[MAX_MAT] = {0};
    for (U i=0; i<n; ++i) {
        if (commands[i].op != 16) continue;
        const U id = commands[i].weight;
        if (id >= e->count || id >= MAX_MAT) fail("Invalid router index");
        const Matrix m = e->matrices[id];
        if (m.kind != 1) continue;
        if (used >= LAYERS || seen[id] || !m.data ||
            e->pooled[id] != (e->router_pool ? e->router_pool + bytes*used : NULL) ||
            m.width != 2048 || m.rows != 256 || m.depth != 1 ||
            m.stride != 2048u * sizeof(uint16_t)) fail("Invalid router pool layout");
        seen[id] = 1;
        ids[used++] = id;
    }
    if (used != LAYERS) fail("Invalid router pool graph");
    // Both variants use the same immutable matrices in the same order.
    if (e->router_pool) return;
    e->router_pool = shared_aligned(e, bytes * used, 2u*1024*1024);
    for (U i=0; i<used; ++i) {
        const U id = ids[i];
        e->pooled[id] = e->router_pool + bytes*i;
        memcpy(e->pooled[id], e->matrices[id].data, bytes);
    }
    fprintf(stderr, "router_pool_bytes=%zu routers=%u\n", bytes*used, used);
}

static void prepare_extra_pool(Engine *e, U n, const Command *commands) {
    if (e->extra_pool) return;
    size_t total = 0, offsets[MAX_MAT] = {0};
    U counts[3] = {0};
    for (U i=0; i<n; ++i) {
        const Command *c = commands+i;
        if (c->op != 16 || !c->p[30]) continue;
        const U tag = c->p[30], id = c->weight;
        if (id >= MAX_MAT || id >= e->count || offsets[id] || e->pooled[id])
            fail("Invalid extra pool index");
        const Matrix m = e->matrices[id];
        if (!extra_shape(tag, m) || !m.data || m.stride != packed_row_bytes(66, m.width))
            fail("Invalid extra pool shape");
        offsets[id] = total+1;
        total += ((size_t)m.rows*m.stride+4095) & ~(size_t)4095;
        ++counts[tag];
    }
    if (counts[1] != 3*LAYERS || counts[2] != 30) fail("Incomplete extra pool");
    e->extra_pool = shared_aligned(e, total, 2u*1024*1024);
    for (U id=0; id<MAX_MAT; ++id) if (offsets[id]) {
        const Matrix m = e->matrices[id];
        e->pooled[id] = e->extra_pool + (offsets[id]-1);
        memcpy(e->pooled[id], m.data, (size_t)m.rows*m.stride);
    }
    fprintf(stderr, "extra_pool_bytes=%zu shared=%u ssm=%u\n", total, counts[1], counts[2]);
}

typedef struct { U start, length; } Span;
typedef struct { Span reads[6], writes[3]; } Access;

// Arena spans of the B3 commands that may overlap. Zero lengths are unused.
// Routing tables live outside the arena, so they get addresses above it.
static int command_access(const Command *c, Access *a) {
    const U *p = c->p;
    *a = (Access){0};
    if (c->op == 4) {
        const U n = p[2]*c->y;
        *a = (Access){.reads={{p[0], n}, {p[4], p[4] ? p[2] : 0}}, .writes={{p[1], n}}};
    } else if (c->op == 5) {
        *a = (Access){.reads={{p[0], 3*p[3]}}, .writes={{p[1], 3*p[4]}, {p[2], 3*p[4]}}};
    } else if (c->op == 6) {
        *a = (Access){.reads={{p[0], c->y*p[4]}, {p[1], c->y*p[4]}}, .writes={{p[2], c->y*p[3]}}};
    } else if (c->op == GROUP) {
        *a = (Access){.reads={{p[0], p[2]}}, .writes={{ARENA+64*p[1], 64}}};
    } else if (c->op == ROUTE_GU) {
        *a = (Access){.reads={{p[0], 3*p[2]}, {p[8], 24}, {p[9], 256}, {p[13], 256},
                              {ARENA, ROUTE_WORDS}},
                      .writes={{p[1], 24*p[3]}, {p[16], 24*p[3]}}};
    } else if (c->op == 16 && p[4] == 3 && !p[7]) {
        *a = (Access){.reads={{p[0], 3*p[2]}}, .writes={{p[1], 3*p[3]}}};
    } else return 0;
    return 1;
}

static int spans_meet(Span a, Span b) {
    return a.length && b.length && a.start < b.start+b.length && b.start < a.start+a.length;
}

static int accesses_conflict(const Access *a, const Access *b) {
    for (U i=0; i<3; ++i) {
        for (U j=0; j<3; ++j) if (spans_meet(a->writes[i], b->writes[j])) return 1;
        for (U j=0; j<6; ++j)
            if (spans_meet(a->writes[i], b->reads[j]) || spans_meet(b->writes[i], a->reads[j])) return 1;
    }
    return 0;
}

// A command may skip its barrier only if it is independent of everything
// launched since the last one. An unsafe request is a schedule error.
enum { LEVEL = 8 };
static int join_level(U variant, const Command *commands, U i, U *first) {
    const Command *c = commands+i;
    if (variant < TRIPLE_OVERLAP || variant > TRIPLE_ATTENTION || !i ||
        (!c->p[29] && !c->p[31])) {
        *first = i;
        return 0;
    }
    Access mine, other;
    if (i-*first >= LEVEL || !command_access(c, &mine)) fail("Unsupported overlapped command");
    for (U j=*first; j<i; ++j)
        if (!command_access(commands+j, &other) || accesses_conflict(&mine, &other))
            fail("Dependent commands cannot overlap");
    return 1;
}

// Keys and values hold one row per context position. FP16 packs both
// into the span of the FP32 keys.
static void check_kv(const Engine *e, const Command *cmd, U batch, U compact) {
    const U *p = cmd->p, op = cmd->op;
    const U key = op == 11 ? 6 : 2;
    const U dim = op == 11 ? 8 : 5;
    const U stride = (context_rows(e) * 512u) >> compact;
    if (p[op == 11 ? 14 : 8] != compact || p[dim] != 256 ||
        p[dim+1] != 16 || p[dim+2] != 2 || cmd->y != batch ||
        cmd->x != (op == 11 ? 18u : 16u) || cmd->z != 1 ||
        p[key] > arena_floats(e) - 2u*stride || p[key+1] != p[key]+stride)
        fail("Invalid KV storage layout");
}

// Query scratch must not alias anything consumed or persisted by the prime.
static int mtp_prime_layout(const Engine *e, const Command *c) {
    const U *q = c[8].p, *k = c[9].p, *v = c[10].p, *rope = c[11].p;
    const U cache = context_rows(e)*512;
    if (q[1] != rope[0] || k[1] != rope[1] || v[1] != rope[2] ||
        q[0] != k[0] || q[0] != v[0] || rope[14]) return 0;
    const U scratch[][2] = {{q[1], 8192}, {rope[5], 4096}};
    const U live[][2] = {{k[0], 2048}, {k[1], 512}, {v[1], 512},
        {rope[4], 256}, {rope[6], cache}, {rope[7], cache},
        {e->hidden, HIDDEN}, {e->winners, 2}};
    for (U i=0; i<sizeof(scratch)/sizeof(scratch[0]); ++i) {
        if (!span(scratch[i][0], scratch[i][1])) return 0;
        for (U j=0; j<sizeof(live)/sizeof(live[0]); ++j) {
            if (!span(live[j][0], live[j][1])) return 0;
            if (scratch[i][0] < live[j][0]+live[j][1] &&
                live[j][0] < scratch[i][0]+scratch[i][1]) return 0;
        }
    }
    return 1;
}

// A nonzero `keep` also records the first `keep` commands as the headless
// list. Every command still passes all binding and count checks.
// A barrier, a timestamp and a barrier in the twin of the rows list, before
// the launch of command `slot`.
static void stamp(Engine *e, ze_command_list_handle_t list, U slot) {
    if (e->rows_stamps >= sizeof(e->rows_slot)) fail("Too many row timestamps");
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+e->rows_stamps, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    e->rows_slot[e->rows_stamps++] = (unsigned char)slot;
}

static U record_list(Engine *e, U variant, U keep, U count, const Command *commands) {
    const int mtp = variant >= LISTS;
    // One list primes WINDOW rows: the commands of the quad or pooled prime
    // once per row, each time after the stage of that row. A primed row
    // never uses its query, so the rows are query-free like the KV prime
    // wherever the query scratch aliases nothing that lives on.
    const U rounds = variant == MTP_PRIME_ROWS ? WINDOW : 1;
    const int kv_prime = variant == MTP_POOL_KV_PRIME || variant == MTP_KV_PRIME_TRACE ||
        (rounds > 1 && count == MTP_PREFIX && mtp_prime_layout(e, commands));
    // The twins of the draft steps repeat the quad or pooled full step and
    // prime, with a timestamp before every launch (GUI-165).
    const int step_trace = variant >= MTP_FULL_TRACE && variant <= MTP_ATTENTION_TRACE;
    const U traced = step_trace ? variant-MTP_FULL_TRACE : 0;
    // The pooled full step with attention_scores and attention_values in
    // place of op12 (GUI-165). It shares the parameters of the pooled step.
    const int draft_attention = variant == MTP_POOL_ATTENTION || variant == MTP_ATTENTION_TRACE;
    const U slot = rounds > 1 ? (e->prime_pooled ? MTP_POOL_PRIME : MTP_QUAD_PRIME) :
        draft_attention ? MTP_POOL_FULL : traced == 2 ? MTP_POOL_KV_PRIME : step_trace ? (e->step_pooled ? MTP_POOL_FULL : MTP_QUAD_FULL)+traced : variant;
    const int quad_ingress = (variant >= MTP_QUAD_FULL && variant <= MTP_POOL_KV_PRIME) || rounds > 1 || step_trace ||
        draft_attention;
    if (kv_prime && (count != MTP_PREFIX || keep || !mtp_prime_layout(e, commands)))
        fail("Invalid query-free MTP prime");
    const U width = verification_width(variant);
    const U batch = width ? width : variant == PAIRED ? 2 : 1;
    U tracing = is_trace(variant);
    U compact = !mtp && ((variant >= KV16 && variant <= RESTORE_BOTH) || variant >= TRACE_KV16);
    const int reuse = !mtp && variant >= REUSE_DOWN;
    const int gu = reuse && variant != REUSE_DOWN && variant != TRACE_DOWN;
    const int down = reuse && variant != REUSE_GU && variant != TRACE_GU;
    // Traces use the same projection and recurrence bindings as timed lists.
    const U mode = triple_mode(variant);
    const int specialized = is_triple(mode);
    const U delta_width = delta16_width(variant);
    const int quad_tiled = is_quad_both(variant);
    const int paired = mode == TRIPLE_SIGNED || mode == TRIPLE_EXPERTS2 || mode == TRIPLE_FUSED3;
    const U down_op = is_down4(variant) ? GROUP_DOWN4 :
                      (mode == TRIPLE_DOWN2 || paired) ? GROUP_DOWN2 : GROUP_DOWN;
    const int gu2 = mode == TRIPLE_GU2 || paired;
    const int folded = (specialized && mode != TRIPLE_BASE) || quad_tiled;
    const U expected_tiles = folded ? 123u : 0u;
    U delta_count = 0, dense_count = 0, tile_count = 0, routers[2] = {0};
    U joined = 0, level = 0, narrowed = 0, split = 0, prefetched = 0, attention = 0;
    U qkv_count = 0, mixer_count = 0, block_count = 0;
    U fused = 0, grouped = 0, projected = 0, selection = 0;
    U *members = NULL;
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list, headless = NULL;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    if (keep) ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &headless));
    // The decode list has a twin with one timestamp per level (GUI-165).
    ze_command_list_handle_t twin = NULL;
    U head = count;
    U midpoints = 0;
    if (variant == TRIPLE_ATTENTION) {
        ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &twin));
        // Only the output head follows the last injection.
        while (head && commands[head-1].op != 3) --head;
        e->block_levels = 0;
    }
    // The rows list has a twin with a timestamp before every launch.
    ze_command_list_handle_t stamped = NULL;
    if (rounds > 1) {
        ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &stamped));
        e->rows_stamps = 0;
    }
    for (U round=0; round<rounds; ++round) for (U i=0; i<count; i++) {
        if (rounds > 1 && !i) {
            const ze_group_count_t all = {HIDDEN/128, 1, 1};
            ze_kernel_handle_t stage = bind_kernel(e, MTP_STAGE, e->prime_params + round*PARAMS, e->prime_states);
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(list, stage, &all, NULL, 0, NULL));
            stamp(e, stamped, MTP_PREFIX);
            ZE(zeCommandListAppendLaunchKernel(stamped, stage, &all, NULL, 0, NULL));
        }
        if (quad_ingress && i == 2) continue;
        const Command *cmd = commands+i;
        // The rows list shares the parameters of the prime it repeats.
        U *p = e->params + (slot*MAX_OP+i)*PARAMS;
        memcpy(p, cmd->p, PARAMS*sizeof(U));
        U op = cmd->op;
        if (op == 16 && width == 3) p[30] = p[31] = 0; // Never expose recorder hints to kernels.
        if (width == 3) p[29] = 0;
        void *data = NULL;
        ze_group_count_t groups = {cmd->x, cmd->y, cmd->z};
        ze_kernel_handle_t kernel = NULL;
        if (mtp && op == MTP_PAIR) {
            data = rounds > 1 ? e->prime_rows + round*MTP_ROW : e->frames;
        } else if (delta_width && op == 9) {
            check_delta16(cmd, delta_width, ARENA);
            op = uses_fixed_delta(variant) ? DELTA16_B3 : DELTA16;
            delta_count++;
        } else if (op == GROUP) {
            if (!reuse || !i || cmd[-1].op != 5 || cmd[-1].y != batch || cmd[-1].p[3] != 256 ||
                cmd[-1].p[4] != 8 || cmd[-1].p[1] != p[0] || p[2] != 8*batch || p[0] > ARENA-p[2] ||
                cmd->x != 1 || cmd->y != 1 || cmd->z != 1 || p[1] != grouped ||
                grouped >= LAYERS || grouped != projected || grouped != fused)
                fail("Invalid route grouping");
            if (p[20]) fail("Unexpected grouping mode");
            p[20] = folded;
            U *record = e->routes + 64*grouped++;
            data = record;
            members = record + 32;
            selection = p[0];
        } else if (op == ROUTE_GU) {
            if (variant == PAIRED) fail("Unexpected paired fusion");
            if (reuse && (grouped != fused+1 || p[8] != selection || p[2] != 2048 || p[3] != 512))
                fail("Missing gate/up route group");
            if (p[20]) fail("Unexpected gate/up mode");
            p[20] = folded;
            if (folded) fold_experts(&groups, 512, batch);
            kernel = bind_gate_up(e, cmd, p, batch, gu ? members : NULL, gu2,
                                  is_block_gate_up(variant), variant == TRIPLE_GU_WG32, variant == TRIPLE_QGU_S256);
            if (gu2) {
                if (!gu || !members || batch != 3 || p[6] != 528 || p[14] != 800 ||
                    groups.groupCountX != 512 || groups.groupCountY != 1 || groups.groupCountZ != 12)
                    fail("Invalid paired gate/up grid");
                groups.groupCountX /= variant == TRIPLE_GU_WG32 ? 4 : 2;
            }
            fused++;
        } else if (op == 16 || op == DENSE66 || op == WIDE66) {
            if (cmd->weight >= e->count) fail("Missing matrix");
            Matrix m = e->matrices[cmd->weight];
            U positions = mtp && i <= 2 ? 2 : batch;
            if (m.width != p[2] || m.rows != p[3] || p[4] != positions || m.kind != p[5] ||
                (p[7] != 0 && p[7] != 8) || cmd->z != (p[7] ? p[7]*batch : 1) ||
                (!p[7] && m.depth != 1)) fail("Invalid projection binding");
            if (width) {
                if (op != 16 || p[13] || cmd->x != m.rows || cmd->y != 1 ||
                    (p[7] ? (m.kind != 64 || p[10] != 1 || m.depth != 256)
                          : (m.kind != 0 && m.kind != 1 && m.kind != 66 && m.kind != 68)))
                    fail("Unsupported oracle projection");
                op = p[7] || batch == 2 ? MAT_BASE + m.kind :
                     batch == 3 ? TRIPLE_MAT : QUAD_MAT;
                if (op == TRIPLE_MAT && specialized) {
                    op = triple_projection(variant, m, p);
                    if (m.kind == 66) dense_count++;
                    if (tiled_triple(op)) tile_count++;
                    if (op == TILE3_QKV || (is_selective(variant) && tiled_triple(op) &&
                                            ssm_qkv(m.width, m.rows))) qkv_count++;
                    else if (op == TILE3_MIXER || (planar_tile3(op) && is_selective(variant)))
                        mixer_count++;
                    else if (op == TILE3_BLOCK) block_count++;
                    if (op == ROUTER3) routers[m.kind]++;
                }
                if (op == QUAD_MAT && quad_tiled && tile4_projection(m, p)) {
                    op = TILE4;
                    tile_count++;
                }
                if (reuse && p[7]) {
                    if (grouped != projected+1 || grouped != fused || p[8] != selection ||
                        m.width != 512 || m.rows != 2048)
                        fail("Missing down route group");
                    if (p[20]) fail("Unexpected down mode");
                    p[20] = folded;
                    if (folded) fold_experts(&groups, 2048, batch);
                    if (down) op = down_op;
                    projected++;
                }
            } else if (op == 16) {
                op = MAT_BASE + m.kind;
                if (quad_ingress && i == 1) {
                    op = MAT8_QUAD;
                    p[4] = 4;
                }
            } else {
                if ((variant != TUNED && variant != TRACE_TUNED && variant != HALF_INPUT && !compact) ||
                    m.kind != 66 || p[7] || m.width % 256 || m.width > 8192 || p[13] > 1 ||
                    (op == WIDE66 && ((m.width != 8192 && m.width != 2048) || m.rows > 512)))
                    fail("Invalid dense specialization");
                if (p[13] && (variant != HALF_INPUT || !i || cmd[-1].op != 4 ||
                              !cmd[-1].p[7] || cmd[-1].p[1] != p[0] || cmd[-1].p[2] != m.width))
                    fail("Missing half input producer");
            }
            data = op == DENSE3_SIGNED || planar_tile3(op) ? e->signed_weights[cmd->weight] : m.data;
            if ((variant >= TRIPLE_POOL_UP && variant <= TRIPLE_ATTENTION) && m.kind == 66 &&
                (mixer_up(m.width, m.rows) || (variant >= TRIPLE_POOL_BOTH && mixer_down(m))))
                data = e->pooled[cmd->weight];
            if ((variant >= TRIPLE_POOL_SHARED && variant <= TRIPLE_ATTENTION) &&
                (cmd->p[30] == 1 || (variant >= TRIPLE_POOL_SSM && cmd->p[30] == 2))) {
                if (!extra_shape(cmd->p[30], m) || op != DENSE3) fail("Unexpected pool binding");
                data = e->pooled[cmd->weight];
            }
            if (uses_router_pool(variant) && op == ROUTER3 && m.kind == 1)
                data = e->pooled[cmd->weight];
            if (variant == MTP_POOL_FULL || variant == MTP_POOL_PRIME || variant == MTP_POOL_KV_PRIME ||
                variant == MTP_POOL_ATTENTION || (rounds > 1 && e->prime_pooled) || (step_trace && e->step_pooled))
                data = e->pooled[cmd->weight];
            if (!data) fail("Missing projection data");
            const U narrow_op = narrow_block(variant, op, m, cmd->p[30] == 1);
            narrowed += narrow_op != op;
            split += narrow_op == DENSE3_SPLIT;
            op = narrow_op;
            p[6] = m.stride;
            p[11] = m.depth;
            p[12] = 256;
            groups.groupCountX = m.rows < 32768 ? m.rows : 32768;
            groups.groupCountY = (m.rows + groups.groupCountX-1) / groups.groupCountX;
            if (op == QKV4_ADJACENT || op == QKV4_STRIPED)
                groups = (ze_group_count_t){12288/8, 1, 1};
            else if (tiled_triple(op) || op == TILE4) groups = tile_grid(m.rows);
            if (op == GROUP_DOWN2 || op == GROUP_DOWN4) multirow_down_grid(&groups, batch, m, op);
            if (op == DENSE3_SPLIT) groups.groupCountZ = 3;
        } else if (op == 4 && p[7]) {
            if (variant != HALF_INPUT || p[7] != 1 || i+1 >= count ||
                (cmd[1].op != DENSE66 && cmd[1].op != WIDE66) || !cmd[1].p[13])
                fail("Invalid half scratch consumer");
        } else if (op == 11 || op == 12) {
            check_kv(e, cmd, batch, compact);
            if ((variant == TRIPLE_ATTENTION || draft_attention) && op == 12) {
                op = ATTENTION_VALUES;
                data = e->attention;
                ++attention;
            }
            if (kv_prime && i == MTP_PREFIX-1) {
                op = MTP_KV_PRIME_KERNEL;
                groups.groupCountX = p[10];
            }
        } else if (op == EMBED || op == WINNER) {
            if (cmd->y != batch || cmd->z != 1 || cmd->x != (op == EMBED ? 16u : 1u) ||
                p[0] != (op == EMBED ? e->hidden : e->winners)) fail("Invalid frame geometry");
            if (op == EMBED) data = e->frames;
        } else if (op > 15 || (op == 15 && p[6] != (U)mtp)) fail("Invalid operation");
        if (!groups.groupCountX || groups.groupCountX > 65535 ||
            !groups.groupCountY || groups.groupCountY > 65535 ||
            !groups.groupCountZ || groups.groupCountZ > 8*batch) fail("Invalid dispatch");
        // All original matrix binding checks still run for the omitted Q.
        if (kv_prime && i == 8) continue;
        if (!kernel) kernel = bind_kernel(e, op, p, data);
        if (op == GROUP_DOWN || op == GROUP_DOWN2 || op == GROUP_DOWN4)
            ZE(zeKernelSetArgumentValue(kernel, 3, sizeof(members), &members));
        const int independent = join_level(variant, commands, i, &level);
        const int join = !tracing && (independent || join_projection(variant, commands, i));
        if (join) ++joined;
        else ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        if (stamped) stamp(e, stamped, i);
        if (step_trace) {
            ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+e->step_stamps[traced], NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
            e->step_slot[traced][e->step_stamps[traced]++] = (unsigned char)i;
        }
        if (twin) {
            if (!join) {
                ZE(zeCommandListAppendBarrier(twin, NULL, 0, NULL));
                ZE(zeCommandListAppendWriteGlobalTimestamp(twin, e->timestamps+e->block_levels+midpoints, NULL, 0, NULL));
                ZE(zeCommandListAppendBarrier(twin, NULL, 0, NULL));
                e->block_split[e->block_levels] = 0;
                e->block_class[e->block_levels] = BLOCK_SMALL;
                e->block_launches[e->block_levels++] = 0;
            }
            const U width = cmd->p[2], rows = cmd->p[3];
            const U class = i >= head ? BLOCK_HEAD :
                cmd->op == ROUTE_GU ? BLOCK_EXPERT_GU : cmd->op == 11 || cmd->op == 12 ? BLOCK_ATTENTION :
                cmd->op == 8 || cmd->op == 9 || cmd->op == 13 || cmd->op == 14 ? BLOCK_STATE :
                cmd->op != 16 ? BLOCK_SMALL : cmd->p[7] ? BLOCK_EXPERT_DOWN :
                cmd->p[5] != 66 ? BLOCK_ROUTER : ssm_qkv(width, rows) ? BLOCK_QKV :
                mixer_up(width, rows) || (width == 8192 && rows <= 260) ? BLOCK_MIXER : BLOCK_DENSE;
            unsigned char *level = e->block_class + e->block_levels-1;
            if (class > *level) *level = (unsigned char)class;
            e->block_launches[e->block_levels-1] += 1 + (op == ATTENTION_VALUES);
        }
        if (tracing) {
            ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+i, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        }
        // The scores are complete before any value subgroup reads them.
        ze_kernel_handle_t scores = NULL;
        ze_group_count_t grid = attention_grid(e, batch);
        if (op == ATTENTION_VALUES) {
            if (join) fail("Attention cannot overlap");
            scores = bind_kernel(e, ATTENTION_SCORES, p, e->attention);
            ZE(zeCommandListAppendLaunchKernel(list, scores, &grid, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
            if (twin) {
                ZE(zeCommandListAppendLaunchKernel(twin, scores, &grid, NULL, 0, NULL));
                ZE(zeCommandListAppendBarrier(twin, NULL, 0, NULL));
                // Split the traced interval only. Keep the original level and launch counts.
                if (midpoints >= ATTENTION_LAYERS) fail("Too many attention midpoints");
                e->block_split[e->block_levels-1] = 1;
                ZE(zeCommandListAppendWriteGlobalTimestamp(twin, e->timestamps+e->block_levels+midpoints, NULL, 0, NULL));
                ++midpoints;
                ZE(zeCommandListAppendBarrier(twin, NULL, 0, NULL));
            }
        }
        ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
        if (twin) ZE(zeCommandListAppendLaunchKernel(twin, kernel, &groups, NULL, 0, NULL));
        if (stamped) ZE(zeCommandListAppendLaunchKernel(stamped, kernel, &groups, NULL, 0, NULL));
        if (i < keep) {
            if (!join) ZE(zeCommandListAppendBarrier(headless, NULL, 0, NULL));
            if (scores) {
                ZE(zeCommandListAppendLaunchKernel(headless, scores, &grid, NULL, 0, NULL));
                ZE(zeCommandListAppendBarrier(headless, NULL, 0, NULL));
            }
            ZE(zeCommandListAppendLaunchKernel(headless, kernel, &groups, NULL, 0, NULL));
        }
        const Command *target = prefetch_target(e, variant, count, commands, i);
        if (target) {
            // No barrier: the prefetch runs in the level of mixer down.
            U *q = prefetch_params(e, variant, count, prefetched++, target);
            kernel = bind_kernel(e, PREFETCH_LINES, q, e->pooled[target->weight]);
            ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(e->prefetch_sink), &e->prefetch_sink));
            groups = (ze_group_count_t){q[1], 1, 1};
            ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
        }
    }
    if (variant >= TRIPLE_JOIN_SHARED && variant <= TRIPLE_ATTENTION) {
        if (!joined) fail("Empty sibling experiment");
        fprintf(stderr, "variant=%u joined_barriers=%u\n", variant, joined);
    }
    // Each layer has a router, two mixers and a shared gate and up.
    // The output head adds one mixer.
    if (narrowed != (uses_narrow(variant) ? 5u*LAYERS+1 : 0u) ||
        split != (variant == TRIPLE_NARROW_SPLIT ? 2u*LAYERS+1 : 0u))
        fail("Incomplete narrow schedule");
    // Every mixer down has its mixer up as the next projection.
    if (prefetched != (variant == TRIPLE_PREFETCH ? 2u*LAYERS+1 : 0u))
        fail("Incomplete prefetch schedule");
    if (attention != (variant == TRIPLE_ATTENTION ? (U)ATTENTION_LAYERS : (U)draft_attention))
        fail("Incomplete attention schedule");
    if (reuse && projected != LAYERS) fail("Incomplete grouped expert schedule");
    if (delta_width && delta_count != 30) fail("Incomplete SIMD16 recurrence schedule");
    if (specialized && (dense_count != 415 || tile_count != expected_tiles ||
                        routers[0] != LAYERS || routers[1] != LAYERS))
        fail("Incomplete triple specialization");
    // Each decoder layer has two mixers, and the output head has one.
    if (is_fixed(variant) && (qkv_count != 30 || mixer_count != 2*LAYERS+1))
        fail("Incomplete fixed projection schedule");
    if (is_selective(variant) && (mixer_count != 2*LAYERS+1 || qkv_count != 30 ||
                                  block_count+mixer_count+qkv_count != expected_tiles))
        fail("Incomplete selective projection schedule");
    if (quad_tiled && tile_count != expected_tiles) fail("Incomplete tile4 specialization");
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    if (tracing) ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+count, NULL, 0, NULL));
    if (step_trace)
        ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+e->step_stamps[traced], NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    e->lists[variant] = list;
    if (twin) {
        ZE(zeCommandListAppendBarrier(twin, NULL, 0, NULL));
        ZE(zeCommandListAppendWriteGlobalTimestamp(twin, e->timestamps+e->block_levels+midpoints, NULL, 0, NULL));
        ZE(zeCommandListClose(twin));
        e->lists[BLOCK_TRACE] = twin;
    }
    if (stamped) {
        ZE(zeCommandListAppendBarrier(stamped, NULL, 0, NULL));
        ZE(zeCommandListAppendWriteGlobalTimestamp(stamped, e->timestamps+e->rows_stamps, NULL, 0, NULL));
        ZE(zeCommandListClose(stamped));
        e->lists[MTP_ROWS_TRACE] = stamped;
    }
    e->dispatches[variant] = rounds*(count - (U)quad_ingress - (U)kv_prime + (rounds > 1)) + (U)draft_attention;
    if (keep) {
        ZE(zeCommandListAppendBarrier(headless, NULL, 0, NULL));
        ZE(zeCommandListClose(headless));
        e->lists[headless_list(variant)] = headless;
        e->dispatches[headless_list(variant)] = keep;
        if (headless_list(variant) == HEADLESS) e->headless_base = variant;
        fprintf(stderr, "headless_base=%u commands=%u skipped=%u\n", variant, keep, count-keep);
    }
    return fused;
}

// The same weight ID can be used by a full signed list and by a selective
// list. Pack only the projections that this list reads in signed form.
static void cache_projections(Engine *e, U variant, U count, const Command *commands) {
    const int selective = is_selective(variant);
    if (!selective && triple_mode(variant) != TRIPLE_SIGNED) return;
    for (U i=0; i<count; ++i) {
        const Command *cmd = commands+i;
        if (cmd->op == 16 && cmd->p[5] == 66 &&
            (!selective || planar_tile3(selective_tile(variant, cmd->p[2], cmd->p[3]))))
            cache_signed(e, cmd);
    }
}

static U record_target(Engine *e, U variant, U keep, U count, const Command *commands) {
    if (!e || !commands || variant >= LISTS ||
        count < 2 || count > MAX_OP || commands[0].op != EMBED || commands[count-1].op != WINNER ||
        e->lists[variant] || e->lists[MTP_FULL] || e->lists[MTP_PRIME]) fail("Invalid graph");
    cache_projections(e, variant, count, commands);
    if (variant >= TRIPLE_POOL_UP && variant <= TRIPLE_ATTENTION)
        prepare_mix_pool(e, count, commands);
    if (variant >= TRIPLE_POOL_SHARED && variant <= TRIPLE_ATTENTION)
        prepare_extra_pool(e, count, commands);
    if (uses_router_pool(variant)) prepare_router_pool(e, count, commands);
    if (variant == TRIPLE_PREFETCH && !e->prefetch_sink)
        e->prefetch_sink = shared(e, PREFETCH_GROUPS*16*sizeof(U));
    if (variant == TRIPLE_ATTENTION && !e->attention)
        e->attention = shared(e, ATTENTION_SCRATCH*sizeof(float));
    return record_list(e, variant, keep, count, commands);
}

U bs_record(Engine *e, U variant, U count, const Command *commands) {
    return record_target(e, variant, 0, count, commands);
}

// As bs_record, with a headless twin for prompt windows whose predictions
// are not needed. Only the output head may follow the last injection (op3):
// it reads the hidden state and writes scratch and winners. Long contexts only.
U bs_record_prefill(Engine *e, U variant, U keep, U count, const Command *commands) {
    if (!e || !commands || !is_triple(variant) || is_trace(variant) || context_rows(e) == SLOTS ||
        e->lists[headless_list(variant)] || count > MAX_OP || keep < 2 || keep >= count ||
        commands[keep-1].op != 3 || commands[keep-1].p[0] != e->hidden) fail("Invalid headless graph");
    for (U i=keep; i<count; ++i) {
        const U op = commands[i].op;
        if (op != 0 && op != 1 && op != 2 && op != 4 && op != 15 && op != 16 && op != WINNER)
            fail("Only the output head can be skipped");
    }
    return record_target(e, variant, keep, count, commands);
}

// A dense U27_1 projection of a wide window: FP32 inputs and outputs of
// `width` positions each, apart from each other, in the original layout.
static void check_wide_dense(const Command *cmd, Matrix m, U width, size_t limit) {
    const U *p = cmd->p;
    if (m.depth != 1 || cmd->z != 1 || (m.rows > 32768 && !(WINDOW == 8 && m.rows == VOCAB-MTP_ROWS && m.width == 2048)) || m.stride != packed_row_bytes(66, m.width) ||
        (m.width != 256 && m.width != 512 && m.width != 2048 && m.width != 4096 && m.width != 8192) ||
        !span_in(limit, p[0], width*m.width) || !span_in(limit, p[1], width*m.rows) ||
        (p[0] < p[1]+width*m.rows && p[1] < p[0]+width*m.width)) fail("Invalid wide projection");
}

// The dense kernel of a prompt list (GUI-248). A hardware thread runs one
// SIMD16 subgroup, and the GPU has 1,024 of them. dense_r2w8 gives one
// subgroup two rows for eight positions, so a window of 16 has as many
// subgroups as rows. Matrices of at most 512 rows then leave threads idle,
// and a window gives them dense_w8, one row per subgroup: 92.4 against
// 95.3 tok/s in run 53290460363. A group of 128 positions has 16 groups of
// positions, which fill the threads for every shape, and keeps dense_r2w8.
static U wide_dense(U rows, U width, ze_group_count_t *groups) {
    const U op = width == WINDOW && rows <= 512 ? DENSE_W8 : DENSE_R2W8;
    groups->groupCountX = op == DENSE_R2W8 ? (rows+1)/2 : rows;
    groups->groupCountZ = width/8;
    return op;
}

// Opt-in headless list for prompt windows of WINDOW positions, all of them
// known and committed. `commands` are the decoder layers of a program
// lowered for WINDOW positions, up to the last injection, with `hidden` for
// its WINDOW hidden rows. The list shares every state with the B3 lists and
// reads the original weights, or a pooled copy in the same layout. Every
// launch has its own barrier. As in the attention list, two launches stand
// in the place of every op12, here on a scratch for WINDOW positions.
// Long contexts only. A twin list for the profile holds the same launches
// with a global timestamp before every command, between two barriers.
//
// With `width` GROUP_WIDTH the same program, lowered for a group of 128
// positions, becomes the list of the layer-major prompt path (GUI-248):
// the same kernels on larger grids but for the dense choice, the attention kernels
// for 128 positions, and each recurrence in eight launches of 16 steps.
// Its rows and scratch may lie above the base arena. It follows the wide
// list, whose classes it shares command by command.
static U record_wide(Engine *e, U width, U hidden, U count, const Command *commands) {
    const int group = width != WINDOW;
    const size_t limit = group ? arena_floats(e) : ARENA;
    const U words = 4*8*width, delta_parts = width/16;
    if (!e || !commands || context_rows(e) == SLOTS || e->lists[group ? GROUP128 : WIDE16] ||
        (group && (WINDOW != 16 || !e->lists[WIDE16] || count != e->dispatches[WIDE16])) || e->lists[MTP_FULL] ||
        e->lists[MTP_PRIME] || count < 2 || count > MAX_OP || commands[0].op != EMBED ||
        commands[count-1].op != (WINDOW == 8 ? WINNER : 3) ||
        commands[count-1].p[0] != (WINDOW == 8 ? e->winners : hidden) ||
        !span_in(limit, hidden, width*HIDDEN)) fail("Invalid wide graph");
    // After the commands: the second quad launch, or the later parts of
    // the 30 recurrences of a group.
    U *const params = shared(e, (count+1+(group ? 30*delta_parts : 0))*PARAMS*sizeof(U));
    U *const all_items = shared(e, LAYERS*words*sizeof(U));
    memset(all_items, 0, LAYERS*words*sizeof(U));
    float *const scratch = shared(e, (group ? GROUP_ATTENTION_SCRATCH : WIDE_ATTENTION_SCRATCH)*sizeof(float));
    if (group) {
        e->group_frames = shared(e, width*FRAME);
        e->group_params = params;
        e->group_items = all_items;
        e->group_attention = scratch;
    } else {
        e->wide_params = params;
        e->items = all_items;
        e->wide_attention = scratch;
    }
    U attention = 0, deltas = 0, fused = 0, grouped = 0, projected = 0, selection = 0, tail = 0;
    U *items = NULL;
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list, trace;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &trace));
    for (U i=0; i<count; i++) {
        const Command *cmd = commands+i;
        U *p = params + i*PARAMS;
        memcpy(p, cmd->p, PARAMS*sizeof(U));
        p[29] = p[30] = p[31] = 0; // Never expose recorder hints to kernels.
        U op = cmd->op;
        void *data = NULL;
        ze_group_count_t groups = {cmd->x, cmd->y, cmd->z};
        ze_kernel_handle_t kernel = NULL;
        if (op == EMBED) {
            if (i || cmd->x != 16 || cmd->y != width || cmd->z != 1 || p[0] != hidden ||
                !span_in(limit, p[1], width*2048)) fail("Invalid wide frame geometry");
            data = group ? e->group_frames : e->frames;
        } else if (op == 9) {
            check_delta16(cmd, width, limit);
            op = DELTA16_WIDE;
            p[11] = 16; // The first of `delta_parts` launches.
            deltas++;
        } else if (op == GROUP) {
            if (cmd[-1].op != 5 || cmd[-1].y != width || cmd[-1].p[3] != 256 || cmd[-1].p[4] != 8 ||
                cmd[-1].p[1] != p[0] || p[2] != 8*width || !span_in(limit, p[0], p[2]) || cmd->x != 1 ||
                cmd->y != 1 || cmd->z != 1 || p[1] != grouped || grouped >= LAYERS ||
                grouped != projected || grouped != fused || p[20] || p[3]) fail("Invalid wide route grouping");
            p[20] = 2;
            e->item_commands[grouped] = i;
            items = all_items + words*grouped++;
            data = items;
            selection = p[0];
            op = EXPERT_ITEMS;
            groups.groupCountX = 8*width/16;
        } else if (op == ROUTE_GU) {
            if (grouped != fused+1 || p[8] != selection || p[2] != 2048 || p[3] != 512 || p[20])
                fail("Missing wide gate/up items");
            p[20] = 2;
            kernel = bind_gate_up(e, cmd, p, width, items, 0, 0, 0, 0);
            if (p[6] != 528 || p[14] != 800) fail("Invalid wide gate/up planes");
            groups.groupCountZ = WINDOW_Z;
            fused++;
        } else if (op == 16) {
            if (cmd->weight >= e->count) fail("Missing matrix");
            const Matrix m = e->matrices[cmd->weight];
            if (m.width != p[2] || m.rows != p[3] || p[4] != width || m.kind != p[5] || p[13] ||
                cmd->x != m.rows || cmd->y != 1) fail("Invalid wide projection binding");
            data = m.data;
            if (p[7]) {
                if (p[7] != 8 || cmd->z != 8*width || m.kind != 64 || p[10] != 1 || m.depth != 256 ||
                    m.width != 512 || m.rows != 2048 || m.stride != 200 || grouped != projected+1 ||
                    grouped != fused || p[8] != selection || p[20]) fail("Missing wide down items");
                p[20] = 2;
                op = WIDE_DOWN;
                groups.groupCountZ = WINDOW_Z;
                projected++;
            } else if (m.kind == 66) {
                check_wide_dense(cmd, m, width, limit);
                if (WINDOW == 8) {
                    // The build that times eight-position verification.
                    op = DENSE_W8;
                    groups.groupCountZ = 1;
                    if (m.rows > 32768) {
                        groups.groupCountX = 32768;
                        groups.groupCountY = (m.rows+32767)/32768;
                    }
                } else {
                    // With two rows per subgroup every activation read
                    // feeds both: half the row groups, rounded up.
                    op = wide_dense(m.rows, width, &groups);
                }
                // The pooled mixer up is in the signed layout of the B3 lists.
                if (e->pooled[cmd->weight] && !mixer_up(m.width, m.rows)) data = e->pooled[cmd->weight];
            } else if ((m.kind == 0 || m.kind == 1) && m.width == 2048 && m.depth == 1 &&
                       cmd->z == 1 && m.rows == (m.kind ? 256u : 1u) && !p[10] &&
                       span_in(limit, p[0], width*2048) && span_in(limit, p[1], width*m.rows)) {
                op = ROUTER_WIDE;
                groups.groupCountZ = width;
            } else if (WINDOW == 8 && m.kind == 68 && m.width == 2048 && m.rows == MTP_ROWS &&
                       m.depth == 1 && cmd->z == 1 && !p[10] && i+4 == count &&
                       span(p[0], 8*2048) && span(p[1], 8*MTP_ROWS)) {
                // The high tier has a different packing. Use two exact quad
                // launches, both inside the measured command list.
                op = QUAD_MAT;
                p[4] = 4;
            } else fail("Unsupported wide projection");
            p[6] = m.stride;
            p[11] = m.depth;
            p[12] = 256;
        } else if (op == 11 || op == 12) {
            check_kv(e, cmd, width, 1);
            if (op == 12) {
                op = group ? ATTENTION_VALUES_GROUP : ATTENTION_VALUES_WIDE;
                data = scratch;
                ++attention;
            }
        } else if (op == 8) {
            if (cmd->y != 1 || cmd->z != 1 || p[9] != width) fail("Invalid wide history");
        } else if (WINDOW == 8 && op == 15) {
            if (i+2 != count || cmd->x != 256 || cmd->y != 8 || cmd->z != 1 ||
                !span(p[0], 8*MTP_ROWS) || !span(p[1], 8*(VOCAB-MTP_ROWS)) ||
                !span(p[2], VOCAB) || !span(p[3], 8*512) || p[3] != e->winners ||
                p[4] != VOCAB || p[5] != MTP_ROWS || p[6]) fail("Invalid wide logits");
        } else if (WINDOW == 8 && op == WINNER) {
            if (i+1 != count || cmd->x != 1 || cmd->y != 8 || cmd->z != 1 ||
                cmd[-1].op != 15 || p[0] != e->winners) fail("Invalid wide winners");
        } else if (op > 14 || cmd->z != 1 ||
                   (cmd->y != width && !((op == 4 || op == 6) && cmd->y == 8*width))) {
            fail("Invalid wide operation");
        }
        if (!groups.groupCountX || groups.groupCountX > 65535 || !groups.groupCountY ||
            groups.groupCountY > 65535 || !groups.groupCountZ || groups.groupCountZ > 8*width)
            fail("Invalid wide dispatch");
        if (!kernel) kernel = bind_kernel(e, op, p, data);
        if (op == WIDE_DOWN) ZE(zeKernelSetArgumentValue(kernel, 3, sizeof(items), &items));
        const U values = op == ATTENTION_VALUES_WIDE || op == ATTENTION_VALUES_GROUP;
        const U class = op == DENSE_R2W8 || op == DENSE_W8 || op == QUAD_MAT ? WIDE_DENSE : op == ROUTER_WIDE ? WIDE_ROUTER :
            op == EXPERT_ITEMS || op == ROUTE_GU || op == WIDE_DOWN ? WIDE_EXPERTS :
            op == 11 || values ? WIDE_ATTENTION :
            op == 8 || op == DELTA16_WIDE || op == 13 || op == 14 ? WIDE_STATE : WIDE_SMALL;
        // The shared expert follows the routed down projection of its layer
        // and ends with the reduction (op7).
        if (op == WIDE_DOWN) tail = 1;
        else if (cmd->op == 7) tail = 0;
        U shape = SHAPE_OP + (cmd->op < MAT_BASE ? cmd->op : 0);
        if (op == EXPERT_ITEMS) shape = SHAPE_ITEMS;
        else if (cmd->op == ROUTE_GU) shape = SHAPE_GU;
        else if (op == WIDE_DOWN) shape = SHAPE_DOWN;
        else if (op == ROUTER_WIDE) shape = SHAPE_ROUTER;
        else if (class == WIDE_DENSE) {
            const Matrix m = e->matrices[cmd->weight];
            shape = ssm_qkv(m.width, m.rows) ? SHAPE_QKV : mixer_down(m) ? SHAPE_MIXER_DOWN :
                mixer_up(m.width, m.rows) ? SHAPE_MIXER_UP :
                m.width == 4096 && m.rows == 2048 ? SHAPE_SSM : tail && extra_shape(1, m) ? SHAPE_SHARED :
                m.width == 2048 && (m.rows == 8192 || m.rows == 512) ? SHAPE_ATTENTION : SHAPE_REST;
        }
        if (group) {
            // The same commands as in the wide list, so the same classes.
            if (e->wide_class[i] != class || e->wide_shape[i] != shape) fail("Group and window programs differ");
            e->group_launches[shape] += op == DELTA16_WIDE ? delta_parts : 1u + values;
        } else {
            e->wide_class[i] = (unsigned char)class;
            e->wide_shape[i] = (unsigned char)shape;
            e->shape_launches[shape] += 1 + values + (op == QUAD_MAT);
            e->wide_launches[class] += 1 + values;
        }
        ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        ZE(zeCommandListAppendBarrier(trace, NULL, 0, NULL));
        ZE(zeCommandListAppendWriteGlobalTimestamp(trace, e->timestamps+i, NULL, 0, NULL));
        ZE(zeCommandListAppendBarrier(trace, NULL, 0, NULL));
        if (values) {
            // The scores are complete before any value subgroup reads them.
            const ze_group_count_t grid = attention_grid(e, width);
            ze_kernel_handle_t scores = bind_kernel(e, op-1, p, scratch);
            ZE(zeCommandListAppendLaunchKernel(list, scores, &grid, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(trace, scores, &grid, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(trace, NULL, 0, NULL));
        }
        ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
        ZE(zeCommandListAppendLaunchKernel(trace, kernel, &groups, NULL, 0, NULL));
        // A recurrence keeps its state in the slot it started from
        // after every 16 steps, so the next 16 positions continue it.
        for (U part=1; op == DELTA16_WIDE && part<delta_parts; ++part) {
            U *next = params + (count+1+(deltas-1)*delta_parts+part)*PARAMS;
            memcpy(next, p, PARAMS*sizeof(U));
            next[0] += part*16*8192;
            next[1] += part*16*p[3];
            next[2] += part*16*p[3];
            next[7] += part*16*4096;
            kernel = bind_kernel(e, op, next, NULL);
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(trace, NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(trace, kernel, &groups, NULL, 0, NULL));
        }
        if (op == QUAD_MAT) {
            U *other = params + count*PARAMS;
            memcpy(other, p, PARAMS*sizeof(U));
            other[0] += 4*2048;
            other[1] += 4*MTP_ROWS;
            kernel = bind_kernel(e, op, other, data);
            ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(trace, kernel, &groups, NULL, 0, NULL));
            ++e->wide_launches[class];
        }
    }
    if (grouped != LAYERS || fused != LAYERS || projected != LAYERS || deltas != 30 ||
        attention != ATTENTION_LAYERS)
        fail("Incomplete wide schedule");
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    ZE(zeCommandListAppendBarrier(trace, NULL, 0, NULL));
    ZE(zeCommandListAppendWriteGlobalTimestamp(trace, e->timestamps+count, NULL, 0, NULL));
    ZE(zeCommandListClose(trace));
    e->lists[group ? GROUP128_TRACE : WIDE16_TRACE] = trace;
    e->lists[group ? GROUP128 : WIDE16] = list;
    e->dispatches[group ? GROUP128 : WIDE16] = count;
    if (group) e->group_hidden = hidden;
    else e->wide_hidden = hidden;
    return fused;
}

U bs_record_wide(Engine *e, U hidden, U count, const Command *commands) {
    return record_wide(e, WINDOW, hidden, count, commands);
}

// The list of the layer-major prompt path (GUI-248), after bs_record_wide:
// the program of the wide list lowered for GROUP_WIDTH positions.
U bs_record_group(Engine *e, U hidden, U count, const Command *commands) {
    return record_wide(e, GROUP_WIDTH, hidden, count, commands);
}

static U mtp_record(Engine *e, U prime, U count, const Command *commands, int both) {
    if (!e || !commands || prime > 1 || count != (prime ? MTP_PREFIX : MTP_COMMANDS) ||
        e->lists[MTP_FULL+prime]) fail("Invalid MTP recording");
    for (U i=0; i<LISTS; ++i) if (e->lists[i]) fail("Target and draft engines must differ");
    check_mtp(e, commands, count);
    if (both) check_mtp_quad(e, commands);
    if (e->lists[MTP_FULL] || e->lists[MTP_PRIME]) {
        if (memcmp(e->mtp_prefix, commands, sizeof(e->mtp_prefix))) fail("Mismatched MTP prefix");
    } else {
        memcpy(e->mtp_prefix, commands, sizeof(e->mtp_prefix));
    }
    if (!prime) {
        memcpy(e->mtp_program, commands, sizeof(e->mtp_program));
        e->mtp_perm = commands[count-2].p[2];
        e->mtp_scores = commands[count-2].p[0];
    }
    record_list(e, MTP_FULL+prime, 0, count, commands);
    if (both) {
        record_list(e, MTP_QUAD_FULL+prime, 0, count, commands);
        return e->dispatches[MTP_QUAD_FULL+prime];
    }
    return count;
}

U bs_mtp_record(Engine *e, U prime, U count, const Command *commands) {
    return mtp_record(e, prime, count, commands, 0);
}

// Record the control and candidate from the very same immutable input.
// The additional list shares the engine, matrix allocations and arena.
U bs_mtp_record_both(Engine *e, U prime, U count, const Command *commands) {
    return mtp_record(e, prime, count, commands, 1);
}

static void reset_state(Engine *e, const float *initial, size_t n, U variant) {
    e->chosen = variant;
    e->last_target = ALL_LISTS;
    if (n) memcpy(e->arena, initial, n*sizeof(float));
    memset(e->arena+n, 0, (arena_floats(e)-n)*sizeof(float));
    e->cursor = 0;
    e->verifying = 0;
    e->mtp_updates = e->mtp_last_update = 0;
}

void bs_reset(Engine *e, const float *initial, size_t n, U variant) {
    if (!e || (n && !initial) || n > ARENA || variant >= LISTS || !e->lists[variant] ||
        (variant == PAIRED && !e->lists[BASELINE]) ||
        (verification_width(variant) && !e->lists[KV16])) fail("Invalid initial state");
    reset_state(e, initial, n, variant);
}

// Keep the original lists and allocations live for interleaved trials.
size_t bs_mtp_prepare_pool(Engine *e) {
    if (!e || !e->lists[MTP_QUAD_FULL] || !e->lists[MTP_QUAD_PRIME] || e->count != 20)
        fail("Incomplete MTP pool graph");
    if (e->mtp_pool) return e->mtp_pool_bytes;
    size_t offsets[20], total = 0;
    for (U i=0; i<20; ++i) {
        const Matrix m = e->matrices[i];
        // bs_weight bounds each packed matrix to INT32_MAX bytes.
        const size_t bytes = (size_t)m.rows*m.depth*m.stride;
        if (!m.data || !bytes || bytes > INT32_MAX || m.stride != packed_row_bytes(m.kind, m.width))
            fail("Invalid MTP pool layout");
        const size_t span = (bytes + 4095) & ~(size_t)4095;
        if (total > SIZE_MAX - span) fail("MTP pool overflow");
        offsets[i] = total;
        total += span;
    }
    e->mtp_pool = shared_aligned(e, total, 2u*1024*1024);
    e->mtp_pool_bytes = total;
    for (U i=0; i<20; ++i) {
        const Matrix m = e->matrices[i];
        e->pooled[i] = e->mtp_pool + offsets[i];
        memcpy(e->pooled[i], m.data, (size_t)m.rows*m.depth*m.stride);
    }
    record_list(e, MTP_POOL_FULL, 0, MTP_COMMANDS, e->mtp_program);
    record_list(e, MTP_POOL_PRIME, 0, MTP_PREFIX, e->mtp_program);
    for (U i=0; i<2; ++i)
        if (e->dispatches[MTP_POOL_FULL+i] != e->dispatches[MTP_QUAD_FULL+i])
            fail("MTP pool dispatch mismatch");
    return total;
}

// Record the extra list only for an explicitly selected experiment.
U bs_mtp_prepare_kv_prime(Engine *e) {
    if (!e || !e->mtp_pool || !e->lists[MTP_POOL_FULL] || !e->lists[MTP_POOL_PRIME])
        fail("Missing pooled MTP control");
    // As for the batched rows: nothing to record where the query scratch
    // aliases something that lives on.
    if (!mtp_prime_layout(e, e->mtp_program)) return 0;
    if (!e->lists[MTP_POOL_KV_PRIME]) {
        check_mtp(e, e->mtp_program, MTP_PREFIX);
        check_mtp_quad(e, e->mtp_program);
        record_list(e, MTP_POOL_KV_PRIME, 0, MTP_PREFIX, e->mtp_program);
    }
    if (e->dispatches[MTP_POOL_KV_PRIME]+1 != e->dispatches[MTP_POOL_PRIME])
        fail("Unexpected query-free MTP dispatch count");
    return e->dispatches[MTP_POOL_KV_PRIME];
}

// Opt-in (GUI-165): record the pooled full step with the attention kernels
// of the long-context list, which give the bits of op12, on a scratch of
// this engine. The step gains the launch of the scores.
U bs_mtp_prepare_attention(Engine *e) {
    if (!e || !e->mtp_pool || !e->lists[MTP_POOL_FULL] || !e->lists[MTP_POOL_PRIME])
        fail("Missing pooled MTP control");
    if (!e->lists[MTP_POOL_ATTENTION]) {
        if (!e->attention) e->attention = shared(e, ATTENTION_SCRATCH*sizeof(float));
        check_mtp(e, e->mtp_program, MTP_COMMANDS);
        check_mtp_quad(e, e->mtp_program);
        record_list(e, MTP_POOL_ATTENTION, 0, MTP_COMMANDS, e->mtp_program);
    }
    if (e->dispatches[MTP_POOL_ATTENTION] != e->dispatches[MTP_POOL_FULL]+1)
        fail("Unexpected MTP attention dispatch count");
    return e->dispatches[MTP_POOL_ATTENTION];
}

// Select that list for the full steps of the pooled draft, or the pooled
// step again. Every reset turns it off.
void bs_mtp_attention(Engine *e, U on) {
    if (!e || on > 1 || (on && (e->chosen != MTP_FULL || e->mtp_quad < 2 || !e->lists[MTP_POOL_ATTENTION])))
        fail("Invalid MTP attention mode");
    e->mtp_attention = on;
}

// Opt-in (GUI-248): record one list that primes WINDOW consecutive draft
// rows. It repeats the launches of the quad ingress prime, with the pooled
// weights if the pool exists, so every row gets the bits of bs_mtp_step.
// Where the query-free prime is valid the rows omit the query projection:
// only a full step reads its scratch, after writing it.
U bs_mtp_record_rows(Engine *e) {
    if (!e || !e->lists[MTP_QUAD_PRIME] || e->lists[MTP_PRIME_ROWS] ||
        (e->mtp_pool && !e->lists[MTP_POOL_PRIME])) fail("Invalid MTP rows recording");
    e->prime_pooled = e->mtp_pool != NULL;
    e->prime_rows = shared(e, WINDOW*MTP_ROW);
    e->prime_states = shared(e, WINDOW*MTP_HC_BYTES);
    e->prime_params = shared(e, WINDOW*PARAMS*sizeof(U));
    memset(e->prime_params, 0, WINDOW*PARAMS*sizeof(U));
    for (U j=0; j<WINDOW; ++j) {
        e->prime_params[j*PARAMS] = e->hidden;
        e->prime_params[j*PARAMS+1] = j;
    }
    check_mtp(e, e->mtp_program, MTP_PREFIX);
    check_mtp_quad(e, e->mtp_program);
    record_list(e, MTP_PRIME_ROWS, 0, MTP_PREFIX, e->mtp_program);
    return e->dispatches[MTP_PRIME_ROWS];
}

// Opt-in (GUI-165): record twins of the full draft step and of the prime
// that a decode uses, the pooled lists if the pool exists and else the
// quad lists, with a global timestamp before every launch. A later call
// adds the twin of the query-free prime and that of the step with the
// attention kernels, once the list of each exists.
U bs_mtp_record_steps(Engine *e) {
    const int kv = e && e->lists[MTP_POOL_KV_PRIME] && !e->lists[MTP_KV_PRIME_TRACE];
    const int attention = e && e->lists[MTP_POOL_ATTENTION] && !e->lists[MTP_ATTENTION_TRACE];
    if (!e || !e->lists[MTP_QUAD_FULL] || !e->lists[MTP_QUAD_PRIME] ||
        (e->mtp_pool && (!e->lists[MTP_POOL_FULL] || !e->lists[MTP_POOL_PRIME])) ||
        (e->lists[MTP_FULL_TRACE] && ((!kv && !attention) || e->step_pooled != (e->mtp_pool != NULL))))
        fail("Invalid MTP step recording");
    e->step_pooled = e->mtp_pool != NULL;
    check_mtp(e, e->mtp_program, MTP_COMMANDS);
    check_mtp_quad(e, e->mtp_program);
    if (!e->lists[MTP_FULL_TRACE]) {
        record_list(e, MTP_FULL_TRACE, 0, MTP_COMMANDS, e->mtp_program);
        record_list(e, MTP_PRIME_TRACE, 0, MTP_PREFIX, e->mtp_program);
    }
    if (kv) record_list(e, MTP_KV_PRIME_TRACE, 0, MTP_PREFIX, e->mtp_program);
    if (attention) record_list(e, MTP_ATTENTION_TRACE, 0, MTP_COMMANDS, e->mtp_program);
    return e->step_stamps[0] + e->step_stamps[1] + e->step_stamps[2] + e->step_stamps[3];
}

void bs_mtp_reset_mode(Engine *e, const float *initial, size_t n, U quad) {
    if (!e || !initial || quad > 3 ||
        (quad == 3 && !e->lists[MTP_POOL_KV_PRIME]) ||
        (quad >= 2 && (!e->lists[MTP_POOL_FULL] || !e->lists[MTP_POOL_PRIME])) || !e->lists[MTP_FULL] || !e->lists[MTP_PRIME] ||
        (quad && (!e->lists[MTP_QUAD_FULL] || !e->lists[MTP_QUAD_PRIME])) ||
        n < e->mtp_perm+VOCAB || n > ARENA) fail("Invalid MTP initial state");
    reset_state(e, initial, n, MTP_FULL);
    e->mtp_quad = quad;
    e->mtp_attention = 0;
}

void bs_mtp_reset(Engine *e, const float *initial, size_t n) {
    bs_mtp_reset_mode(e, initial, n, 0);
}

// Only the matched native candidates support direct target input staging.
static U direct_frame_bytes(U variant) {
    if (is_triple(variant)) return 3*FRAME;
    if (variant == QUAD_BOTH || is_quad_trace(variant)) return 4*FRAME;
    return 0;
}

// Borrow the synchronous queue's existing shared upload buffer. The caller
// fills it between submissions and must reacquire it after changing lists.
unsigned char *bs_frames(Engine *e, U bytes) {
    if (!e || !e->frames) fail("Missing shared input buffer");
    if (e->chosen == MTP_FULL) {
        if (bytes != MTP_ROW || !e->lists[MTP_FULL] || !e->lists[MTP_PRIME] ||
            (e->mtp_quad && (!e->lists[MTP_QUAD_FULL] || !e->lists[MTP_QUAD_PRIME])))
            fail("Invalid MTP input buffer");
    } else if (!direct_frame_bytes(e->chosen) || bytes != direct_frame_bytes(e->chosen) ||
               !e->lists[e->chosen] || !e->lists[KV16]) {
        fail("Invalid target input buffer");
    }
    return e->frames;
}

// Only the B3 verifier opts into this queue. Calls always return after
// completion so that shared frame and recurrent state lifetimes are unchanged.
void bs_wait_mode(Engine *e, U mode) {
    if (!e || mode > 2) fail("Invalid verification wait mode");
    if (mode && !e->verifier_queue) {
        ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            .ordinal = e->ordinal, .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS};
        ZE(zeCommandQueueCreate(e->ctx, e->dev, &qd, &e->verifier_queue));
    }
    e->wait_mode = mode;
}

static uint64_t submit(Engine *e, U selected) {
    uint64_t start = now_ns();
    if (e->wait_mode && selected == TRIPLE_DELTA_MIXER) {
        ZE(zeCommandQueueExecuteCommandLists(e->verifier_queue, 1, &e->lists[selected], NULL));
        // Interruptions fall through to the same mandatory completion wait.
        if (e->wait_mode == 2) {
            const struct timespec pause = {.tv_nsec = 45000000};
            (void)nanosleep(&pause, NULL);
        }
        ZE(zeCommandQueueSynchronize(e->verifier_queue, UINT64_MAX));
    } else {
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &e->lists[selected], NULL));
    }
    return now_ns() - start;
}

static U winner_id(const float *winner) {
    if (!isfinite(winner[0]) || !(winner[1] >= 0 && winner[1] < VOCAB) ||
        (float)(U)winner[1] != winner[1]) fail("Nonfinite prediction or invalid token ID");
    return (U)winner[1];
}

// A verified B3 prefix can leave two slots at the end of the context.
// Reuse the grouped FP16-KV pair without changing the chosen B3 list.
static int final_pair(const Engine *e, U batch) {
    return (e->chosen == TRIPLE_BOTH || e->chosen == TRIPLE_SIBLINGS ||
            e->chosen == TRIPLE_FIXED || e->chosen == TRIPLE_DOWN4) &&
           e->verifying && batch == 2 && e->cursor == context_rows(e)-2;
}

static uint64_t consume(Engine *e, U selected, U batch, const unsigned char *raw) {
    if (!raw || !e->lists[selected]) fail("Invalid decode request");
    if (raw == e->frames) (void)bs_frames(e, direct_frame_bytes(e->chosen));
    else memcpy(e->frames, raw, batch*FRAME);
    e->arena[0] = (float)e->cursor;
    e->arena[1] = (float)(e->cursor % ROLLBACK);
    const U mode = e->block_now;
    e->block_now = 0;
    uint64_t elapsed = submit(e, mode == 1 ? BLOCK_TRACE : selected);
    if (mode) {
        // A profiled decode block: the twin computes the same values.
        const uint64_t mask = UINT64_MAX >> (64-e->props.timestampValidBits);
        if (mode == 1) for (U i=0, at=0; i<e->block_levels; ++i) {
            uint64_t ticks = (e->timestamps[at+1]-e->timestamps[at]) & mask;
            ++at;
            if (e->block_split[i]) {
                const uint64_t values = (e->timestamps[at+1]-e->timestamps[at]) & mask;
                ++at;
                e->score_ticks += ticks;
                e->value_ticks += values;
                ticks += values;
            }
            e->block_ticks[e->block_class[i]] += ticks;
        }
        e->block_queue[mode-1] += elapsed;
        ++e->block_count[mode-1];
    }
    e->last_target = selected;
    return elapsed;
}

static uint64_t predict(Engine *e, U batch, const unsigned char *raw, U *ids) {
    U selected = verification_width(e->chosen) && batch == 1 ? KV16 :
                 e->chosen == PAIRED && batch == 1 ? BASELINE :
                 final_pair(e, batch) ? REUSE_PAIR : e->chosen;
    if (!ids || selected >= LISTS) fail("Invalid decode request");
    uint64_t elapsed = consume(e, selected, batch, raw);
    for (U i=0; i<batch; i++) ids[i] = winner_id(e->arena + e->winners + i*512);
    return elapsed;
}

static void commit_from(Engine *e, U offset, U committed, float *hidden) {
    const float *state = e->arena + offset;
    for (U i=0; i<committed*HIDDEN; ++i)
        if (!isfinite(state[i])) fail("Nonfinite GPU hidden state");
    if (hidden) memcpy(hidden, state, committed*HIDDEN*sizeof(float));
    e->cursor += committed;
}

static void commit(Engine *e, U committed, float *hidden) {
    commit_from(e, e->hidden, committed, hidden);
}

// Position is the number of already valid token/HC pairs. A rollback
// overwrites the current row. Attention never sees rows beyond it.
static uint64_t mtp_step(Engine *e, U position, U prime, const unsigned char *token_row,
                         const float *hc, U *id, float *out, float update) {
    if (!e || !e->arena || !e->frames || e->chosen != MTP_FULL || prime > 1 ||
        position > e->cursor || position >= context_rows(e)-1 || !token_row || !hc ||
        (prime ? id != NULL || out != NULL : !id || !out))
        fail("Invalid MTP step");
    const U selected = e->mtp_quad == 3 && prime ? MTP_POOL_KV_PRIME :
        e->mtp_attention && !prime ? MTP_POOL_ATTENTION :
        (e->mtp_quad >= 2 ? MTP_POOL_FULL : e->mtp_quad ? MTP_QUAD_FULL : MTP_FULL)+prime;
    if (!e->lists[selected]) fail("Missing MTP command list");
    for (U i=0; i<HIDDEN; ++i) if (!isfinite(hc[i])) fail("Invalid MTP input residual");
    if (token_row != e->frames) memcpy(e->frames, token_row, MTP_ROW);
    memcpy(e->arena+e->hidden, hc, HIDDEN*sizeof(float));
    e->arena[0] = (float)position;
    e->arena[1] = update;
    e->cursor = position;
    // The profile runs the twin of the same list and adds up its ticks.
    // The query-free prime has its own twin, without command 8, and so
    // has the step with the attention kernels, both inside command 12.
    const U twin = selected == MTP_POOL_KV_PRIME ? 2 : selected == MTP_POOL_ATTENTION ? 3 : prime;
    const int profiled = e->step_profile && position >= e->step_first && e->lists[MTP_FULL_TRACE+twin] &&
        (e->mtp_quad == 1+e->step_pooled || (e->mtp_quad == 3 && e->step_pooled));
    uint64_t elapsed = submit(e, profiled ? MTP_FULL_TRACE+twin : selected);
    if (profiled) {
        const uint64_t mask = UINT64_MAX >> (64-e->props.timestampValidBits);
        for (U i=0; i<e->step_stamps[twin]; ++i)
            e->step_ticks[prime][e->step_slot[twin][i]] += (e->timestamps[i+1]-e->timestamps[i]) & mask;
        e->step_ticks[prime][MTP_COMMANDS] += elapsed;
        ++e->step_count[prime];
    }
    // Keep logical full/prime identity for rank and correction guards.
    e->last_target = MTP_FULL+prime;
    if (prime) {
        ++e->cursor;
    } else {
        *id = winner_id(e->arena+e->winners);
        float row = e->arena[e->mtp_perm+*id];
        if (!(row >= 0 && row < MTP_ROWS) || (float)(U)row != row)
            fail("Invalid MTP shortlist prediction");
        commit(e, 1, out);
    }
    return elapsed;
}

// Prime the rows `position` to `position+WINDOW-1` with one submission:
// the launches, in the same order, of WINDOW calls of bs_mtp_step with
// prime set, but for the queries that no prime uses. `rows` holds WINDOW token rows and `hc` WINDOW verified states.
uint64_t bs_mtp_prime_rows(Engine *e, U position, const unsigned char *rows, const float *hc) {
    if (!e || !e->arena || !e->frames || e->chosen != MTP_FULL || !e->lists[MTP_PRIME_ROWS] ||
        !e->mtp_quad || (e->mtp_quad >= 2) != e->prime_pooled ||
        position > e->cursor || context_rows(e) < WINDOW+1 || position > context_rows(e)-1-WINDOW ||
        !rows || !hc || rows == e->frames) fail("Invalid MTP rows step");
    for (U i=0; i<WINDOW*HIDDEN; ++i) if (!isfinite(hc[i])) fail("Invalid MTP input residual");
    memcpy(e->prime_rows, rows, WINDOW*MTP_ROW);
    memcpy(e->prime_states, hc, WINDOW*MTP_HC_BYTES);
    for (U j=0; j<WINDOW; ++j) e->prime_params[j*PARAMS+2] = position+j;
    e->cursor = position;
    uint64_t elapsed = submit(e, e->rows_profile ? MTP_ROWS_TRACE : MTP_PRIME_ROWS);
    if (e->rows_profile) {
        const uint64_t mask = UINT64_MAX >> (64-e->props.timestampValidBits);
        for (U i=0; i<e->rows_stamps; ++i)
            e->rows_ticks[e->rows_slot[i]] += (e->timestamps[i+1]-e->timestamps[i]) & mask;
        e->rows_ticks[MTP_PREFIX+1] += elapsed;
        ++e->rows_windows;
    }
    // As after the last bs_mtp_step: its token row, position and cursor.
    memcpy(e->frames, rows + (WINDOW-1)*MTP_ROW, MTP_ROW);
    e->last_target = MTP_PRIME;
    e->cursor = position+WINDOW;
    return elapsed;
}

uint64_t bs_mtp_step(Engine *e, U position, U prime, const unsigned char *token_row,
                     const float *hc, U *id, float *out) {
    return mtp_step(e, position, prime, token_row, hc, id, out, 0.0f);
}

// Only the second proposal can consume a correction. Its input must be
// the preceding ordinary full step's output, even after a cursor rollback.
uint64_t bs_mtp_corrected(Engine *e, U position, const unsigned char *token_row,
                          const float *hc, U *id, float *out,
                          const float *verified, const float *predicted) {
    if (!e || !e->arena || !e->frames || !token_row || !hc || !id || !out ||
        !verified || !predicted || e->chosen != MTP_FULL || e->last_target != MTP_FULL ||
        position < 2 || position >= context_rows(e)-1 || position != e->cursor || position <= e->mtp_last_update ||
        e->arena[0] != (float)(position-1) || e->arena[1] != 0.0f ||
        memcmp(hc, e->arena+e->hidden, MTP_HC_BYTES))
        fail("Invalid MTP correction step");
    for (U i=0; i<HIDDEN; ++i)
        if (!isfinite(verified[i]) || !isfinite(predicted[i])) fail("Invalid MTP correction anchor");
    // Stage the preceding block's two unmodified anchors. The GPU owns
    // the third vector and overwrites it on the first update after reset.
    memcpy(e->frames+MTP_ROW, verified, MTP_HC_BYTES);
    memcpy(e->frames+MTP_ROW+MTP_HC_BYTES, predicted, MTP_HC_BYTES);
    uint64_t elapsed = mtp_step(e, position, 0, token_row, hc, id, out, 1.0f/(e->mtp_updates+1));
    ++e->mtp_updates;
    e->mtp_last_update = position;
    return elapsed;
}

static U mtp_physical_row(float value) {
    if (!(value >= 0 && value < VOCAB) || (float)(U)value != value)
        fail("Invalid MTP vocabulary row");
    return (U)value;
}

// Untimed replay only. Inspect the completed full step before the next
// submission reuses its scratch. Zero means the target was never scored.
U bs_mtp_rank(Engine *e, U position, U proposal, U target) {
    if (!e || !e->arena || e->chosen != MTP_FULL || e->last_target != MTP_FULL ||
        !e->lists[MTP_FULL] || position >= context_rows(e)-1 || e->cursor != position+1 ||
        e->arena[0] != (float)position || proposal >= VOCAB || target >= VOCAB ||
        !span(e->mtp_perm, VOCAB) || !span(e->mtp_scores, MTP_ROWS) || !span(e->winners, 2))
        fail("Invalid MTP rank request");
    const float *perm = e->arena+e->mtp_perm, *scores = e->arena+e->mtp_scores;
    const float *winner = e->arena+e->winners;
    const U row = mtp_physical_row(perm[target]);
    const float threshold = row < MTP_ROWS ? scores[row] : -INFINITY;
    U seen[(VOCAB+31)/32] = {0};
    U rank = 1, best = VOCAB;
    float high = -INFINITY;
    // Logical ID order gives the same tie break as op15 and winner.
    // Validate the entire permutation even on a shortlist miss.
    for (U i=0; i<VOCAB; ++i) {
        U physical = mtp_physical_row(perm[i]);
        U bit = 1u << (physical%32);
        if (seen[physical/32] & bit) fail("Duplicate MTP vocabulary row");
        seen[physical/32] |= bit;
        if (physical >= MTP_ROWS) continue;
        float score = scores[physical];
        if (!isfinite(score)) fail("Nonfinite MTP score");
        if (score > high) {
            high = score;
            best = i;
        }
        if (score > threshold || (score == threshold && i < target)) ++rank;
    }
    if (best != proposal || winner_id(winner) != best || winner[0] != high)
        fail("MTP rank disagrees with proposal");
    return row < MTP_ROWS ? rank : 0;
}

uint64_t bs_step(Engine *e, U batch, U draft, const unsigned char *raw, U *ids, float *hidden) {
    // Legacy oracle replays accept complete quartets. Causal traces must
    // advance through bs_verify4 after seeding, including rejected prefixes.
    if (!e || e->verifying || (batch != 1 && batch != 2 && batch != 4) || e->cursor > context_rows(e)-batch ||
        (e->cursor && verification_width(e->chosen) &&
         (!is_quad(e->chosen) || is_quad_trace(e->chosen))) ||
        (is_quad(e->chosen) ? batch != (e->cursor ? 4u : 1u) : batch == 4) ||
        (batch == 2 && e->chosen != PAIRED) || (!e->cursor && batch != 1) ||
        (batch == 2 ? draft >= VOCAB : draft != UINT32_MAX)) fail("Invalid decode cursor");
    uint64_t elapsed = predict(e, batch, raw, ids);
    commit(e, batch == 2 && ids[0] != draft ? 1 : batch, hidden);
    return elapsed;
}

// Seed once with bs_step(1). The first input is always known. Commit only
// the matching prefix of up to three proposals, but report every prediction.
uint64_t bs_verify4(Engine *e, U batch, const U *drafts, const unsigned char *raw,
                    U *ids, float *hidden, U *accepted) {
    const U width = e ? verification_width(e->chosen) : 0;
    if (!width || (is_trace(e->chosen) && !is_verification_trace(e->chosen)) || !e->cursor ||
        (!e->verifying && e->cursor != 1) ||
        (batch != 1 && batch != width && !final_pair(e, batch)) ||
        e->cursor > context_rows(e)-batch || (batch == 1 ? drafts != NULL : drafts == NULL) ||
        !accepted) fail("Invalid verification request");
    U proposals[3];
    for (U i=0; i+1<batch; ++i) {
        if (drafts[i] >= VOCAB) fail("Invalid proposal ID");
        proposals[i] = drafts[i];
    }
    // Only full decode blocks of the attention list are profiled.
    e->block_now = batch == 3 && e->chosen == TRIPLE_ATTENTION ? e->block_mode : 0;
    uint64_t elapsed = predict(e, batch, raw, ids);
    U committed = 1;
    while (committed < batch && ids[committed-1] == proposals[committed-1]) ++committed;
    commit(e, committed, hidden);
    e->verifying = 1;
    *accepted = committed;
    return elapsed;
}

#ifdef BS_VERIFY8
// Seven proposals follow one committed input. All eight winners are
// materialized before the cursor advances to the first mismatch.
uint64_t bs_verify8(Engine *e, const U *drafts, const unsigned char *raw, U *ids, U *accepted) {
    if (!e || e->chosen != TRIPLE_ATTENTION || !e->verifying || !e->cursor ||
        e->cursor > context_rows(e)-8 || !drafts || !ids || !accepted || !raw || raw == e->frames)
        fail("Invalid eight-position verification");
    for (U i=0; i<7; ++i) if (drafts[i] >= VOCAB) fail("Invalid proposal ID");
    uint64_t elapsed = consume(e, WIDE16, 8, raw);
    for (U i=0; i<8; ++i) ids[i] = winner_id(e->arena + e->winners + i*512);
    U keep = 1;
    while (keep < 8 && ids[keep-1] == drafts[keep-1]) ++keep;
    commit_from(e, e->wide_hidden, keep, NULL);
    *accepted = keep;
    return elapsed;
}
#endif

// Prompt inputs are all known, so commit the whole window without comparing
// predictions. Seed with bs_step(1) as for verification. Only the last
// prediction of a prompt is a generated token. NULL ids ask for the headless
// list: a full window without predictions, whose winner slots stay stale.
uint64_t bs_prefill(Engine *e, U batch, const unsigned char *raw, U *ids, float *hidden) {
    const U width = e ? verification_width(e->chosen) : 0;
    if (width != 3 || is_trace(e->chosen) || !e->cursor || (!e->verifying && e->cursor != 1) ||
        (batch != 1 && batch != width) || e->cursor > context_rows(e)-batch)
        fail("Invalid prefill request");
    const U headless = headless_list(e->chosen);
    if (!ids && (batch != width || !e->lists[headless] ||
                 (headless == HEADLESS && e->headless_base != e->chosen)))
        fail("Missing headless list");
    uint64_t elapsed = ids ? predict(e, batch, raw, ids) : consume(e, headless, batch, raw);
    commit(e, batch, hidden);
    e->verifying = 1;
    return elapsed;
}

// One headless window of WINDOW known prompt positions on the wide list,
// between the windows of the chosen B3 list. `raw` holds WINDOW frames of
// the caller, `hidden` receives the WINDOW committed rows.
static uint64_t prefill_wide(Engine *e, U width, const unsigned char *raw, float *hidden) {
    const int group = width != WINDOW;
    if (!e || verification_width(e->chosen) != 3 || is_trace(e->chosen) || !e->lists[group ? GROUP128 : WIDE16] ||
        !e->cursor || (!e->verifying && e->cursor != 1) || e->cursor > context_rows(e)-width ||
        !raw || raw == e->frames) fail("Invalid wide prefill request");
    memcpy(group ? e->group_frames : e->frames, raw, width*FRAME);
    e->arena[0] = (float)e->cursor;
    e->arena[1] = (float)(e->cursor % ROLLBACK);
    if (group) {
        const uint64_t elapsed = submit(e, e->group_profile ? GROUP128_TRACE : GROUP128);
        if (e->group_profile) {
            const uint64_t mask = UINT64_MAX >> (64-e->props.timestampValidBits);
            for (U i=0; i<e->dispatches[GROUP128]; ++i)
                e->group_ticks[e->wide_shape[i]] += (e->timestamps[i+1]-e->timestamps[i]) & mask;
            e->group_ticks[SHAPES] += elapsed;
            ++e->group_count;
        }
        e->last_target = GROUP128;
        commit_from(e, e->group_hidden, width, hidden);
        e->verifying = 1;
        return elapsed;
    }
    uint64_t elapsed = submit(e, e->wide_profile ? WIDE16_TRACE : WIDE16);
    if (e->wide_profile) {
        // The interval after a timestamp belongs to the command it precedes.
        const uint64_t mask = UINT64_MAX >> (64-e->props.timestampValidBits);
        for (U i=0; i<e->dispatches[WIDE16]; ++i) {
            const uint64_t ticks = (e->timestamps[i+1]-e->timestamps[i]) & mask;
            e->wide_ticks[e->wide_class[i]] += ticks;
            e->shape_ticks[e->wide_shape[i]] += ticks;
        }
        e->wide_ticks[WIDE_CLASSES] += elapsed;
        ++e->wide_windows;
    }
    e->last_target = WIDE16;
    commit_from(e, e->wide_hidden, WINDOW, hidden);
    e->verifying = 1;
    return elapsed;
}

uint64_t bs_prefill_wide(Engine *e, const unsigned char *raw, float *hidden) {
    return prefill_wide(e, WINDOW, raw, hidden);
}

// One headless group of GROUP_WIDTH known prompt positions in layer-major
// order (GUI-248), with the contract of bs_prefill_wide: every layer runs
// once for the whole group, so a layer reads each routed expert once for
// every eight positions that select it.
uint64_t bs_prefill_group(Engine *e, const unsigned char *raw, float *hidden) {
    return prefill_wide(e, GROUP_WIDTH, raw, hidden);
}

// Opt-in profile of the group list, never for a timed run: as
// bs_wide_profile, by the shape classes of the wide list.
void bs_group_profile(Engine *e, U on) {
    const U bits = e ? e->props.timestampValidBits : 0;
    if (!e || on > 1 || !e->lists[GROUP128_TRACE] || !bits || bits > 64) fail("Invalid group profile");
    e->group_profile = on;
    if (!on) return;
    e->group_count = 0;
    memset(e->group_ticks, 0, sizeof(e->group_ticks));
}

// The profiled groups so far. `ticks` receives the timestamp ticks of each
// shape class, then the queue time of those groups in nanoseconds, and
// `launches` the launches of each class in one group.
U bs_group_profile_read(Engine *e, uint64_t *ticks, U *launches) {
    if (!e || !ticks || !launches || !e->lists[GROUP128_TRACE]) fail("Invalid group profile read");
    memcpy(ticks, e->group_ticks, sizeof(e->group_ticks));
    memcpy(launches, e->group_launches, sizeof(e->group_launches));
    return e->group_count;
}

// Opt-in (GUI-248): the most members of an expert item in the wide list
// and in the group list, 8 as recorded or 4. The grouping launches read it
// from their parameters, so no list changes, and every chain keeps its
// arithmetic: an expert with more positions only has more items.
void bs_item_members(Engine *e, U most) {
    if (!e || (most != 4 && most != 8) || !e->lists[WIDE16]) fail("Invalid item limit");
    for (U layer=0; layer<LAYERS; ++layer) {
        e->wide_params[e->item_commands[layer]*PARAMS+3] = most == 4 ? 4 : 0;
        if (e->lists[GROUP128]) e->group_params[e->item_commands[layer]*PARAMS+3] = most == 4 ? 4 : 0;
    }
}

// Opt-in profile (GUI-248), never for a timed run: while it is on, every
// wide window runs its twin list with timestamps and adds to the sums.
// Turning it on clears them. The windows compute and commit the same rows.
void bs_wide_profile(Engine *e, U on) {
    const U bits = e ? e->props.timestampValidBits : 0;
    if (!e || on > 1 || !e->lists[WIDE16_TRACE] || !bits || bits > 64) fail("Invalid wide profile");
    e->wide_profile = on;
    if (!on) return;
    e->wide_windows = 0;
    memset(e->wide_ticks, 0, sizeof(e->wide_ticks));
    memset(e->shape_ticks, 0, sizeof(e->shape_ticks));
}

// The profiled windows so far. `ticks` receives the timestamp ticks of each
// class, then the queue time of those windows in nanoseconds, and
// `launches` the launches of each class in one window.
U bs_wide_profile_read(Engine *e, uint64_t *ticks, U *launches) {
    if (!e || !ticks || !launches || !e->lists[WIDE16_TRACE]) fail("Invalid wide profile read");
    memcpy(ticks, e->wide_ticks, sizeof(e->wide_ticks));
    memcpy(launches, e->wide_launches, sizeof(e->wide_launches));
    return e->wide_windows;
}

// The same windows by shape class: the ticks of each class, and its
// launches in one window. Returns the number of classes.
U bs_wide_shapes_read(Engine *e, uint64_t *ticks, U *launches) {
    if (!e || !ticks || !launches || !e->lists[WIDE16_TRACE]) fail("Invalid wide shapes read");
    memcpy(ticks, e->shape_ticks, sizeof(e->shape_ticks));
    memcpy(launches, e->shape_launches, sizeof(e->shape_launches));
    return SHAPES;
}

// Opt-in profile of the rows list (GUI-248), never for a timed run: while
// it is on, bs_mtp_prime_rows runs the twin with a timestamp before every
// launch. Turning it on clears the sums. The rows get the same bits.
void bs_rows_profile(Engine *e, U on) {
    const U bits = e ? e->props.timestampValidBits : 0;
    if (!e || on > 1 || !e->lists[MTP_ROWS_TRACE] || !bits || bits > 64) fail("Invalid rows profile");
    e->rows_profile = on;
    if (!on) return;
    e->rows_windows = 0;
    memset(e->rows_ticks, 0, sizeof(e->rows_ticks));
}

// The profiled windows so far. `ticks` receives the timestamp ticks of each
// of the MTP_PREFIX commands over all rows, those of the stage launches,
// and then the queue time of the windows in nanoseconds.
U bs_rows_profile_read(Engine *e, uint64_t *ticks) {
    if (!e || !ticks || !e->lists[MTP_ROWS_TRACE]) fail("Invalid rows profile read");
    memcpy(ticks, e->rows_ticks, sizeof(e->rows_ticks));
    return e->rows_windows;
}

// Opt-in profile of the draft steps (GUI-165), never for a timed run: while
// it is on, every full step and prime of the recorded kind at position
// `first` or later runs its twin, so the rows of a prompt stay out of it.
// Turning it on clears the sums. The steps compute the same values.
void bs_mtp_step_profile(Engine *e, U on, U first) {
    const U bits = e ? e->props.timestampValidBits : 0;
    if (!e || on > 1 || !e->lists[MTP_FULL_TRACE] || !e->lists[MTP_PRIME_TRACE] || !bits || bits > 64)
        fail("Invalid MTP step profile");
    e->step_profile = on;
    if (!on) return;
    e->step_first = first;
    memset(e->step_count, 0, sizeof(e->step_count));
    memset(e->step_ticks, 0, sizeof(e->step_ticks));
}

// The profiled steps so far, full steps and then primes. `ticks` receives
// for each kind the timestamp ticks of each of the MTP_COMMANDS commands
// and then the queue time of its steps in nanoseconds.
void bs_mtp_step_profile_read(Engine *e, U *steps, uint64_t *ticks) {
    if (!e || !steps || !ticks || !e->lists[MTP_FULL_TRACE]) fail("Invalid MTP step profile read");
    memcpy(steps, e->step_count, sizeof(e->step_count));
    memcpy(ticks, e->step_ticks, sizeof(e->step_ticks));
}

// Opt-in profile of the decode list (GUI-165), never for a timed run. With
// `mode` 1 every verified block of three on the attention list runs the
// twin with a timestamp per level, with 2 it runs the plain list and only
// its queue time is added. Either one clears the sums; 0 turns it off.
void bs_block_profile(Engine *e, U mode) {
    const U bits = e ? e->props.timestampValidBits : 0;
    if (!e || mode > 2 || !e->lists[BLOCK_TRACE] || !bits || bits > 64) fail("Invalid block profile");
    e->block_mode = mode;
    if (!mode) return;
    memset(e->block_count, 0, sizeof(e->block_count));
    memset(e->block_queue, 0, sizeof(e->block_queue));
    e->score_ticks = e->value_ticks = 0;
    memset(e->block_ticks, 0, sizeof(e->block_ticks));
}

// `blocks` and `queue` receive the traced and then the plain blocks and
// their queue time in nanoseconds, `ticks` the timestamp ticks of each
// level class over the traced blocks, `levels` and `launches` the levels
// and launches of each class in one block. Returns the levels of a block.
U bs_block_profile_read(Engine *e, U *blocks, uint64_t *queue, uint64_t *ticks, U *levels, U *launches) {
    if (!e || !blocks || !queue || !ticks || !levels || !launches || !e->lists[BLOCK_TRACE])
        fail("Invalid block profile read");
    memcpy(blocks, e->block_count, sizeof(e->block_count));
    memcpy(queue, e->block_queue, sizeof(e->block_queue));
    if (e->block_count[0]) {
        const uint64_t total = e->block_ticks[BLOCK_ATTENTION];
        if (e->score_ticks + e->value_ticks > total) fail("Invalid attention profile");
        fprintf(stderr, "verified_attention blocks=%u op11_ticks=%llu scores_ticks=%llu values_ticks=%llu\n",
                e->block_count[0], (unsigned long long)(total - e->score_ticks - e->value_ticks),
                (unsigned long long)e->score_ticks, (unsigned long long)e->value_ticks);
    }
    memcpy(ticks, e->block_ticks, sizeof(e->block_ticks));
    memset(levels, 0, BLOCK_CLASSES*sizeof(U));
    memset(launches, 0, BLOCK_CLASSES*sizeof(U));
    for (U i=0; i<e->block_levels; ++i) {
        ++levels[e->block_class[i]];
        launches[e->block_class[i]] += e->block_launches[i];
    }
    return e->block_levels;
}

// The fixed cost of the launches and barriers of a decode block (GUI-165).
// Two lists launch a kernel of one thread as often as the block launches
// any kernel: one with the barriers of the block at the same places, one
// with a single barrier at its end. They alternate, and `wall` receives
// `samples` queue times of the first and then of the second, in
// nanoseconds. Every launch counts in a word of its own. Returns the
// launches and stores the barriers of the first list.
U bs_launch_cost(Engine *e, U samples, uint64_t *wall, U *barriers) {
    if (!e || !samples || samples > 64 || !wall || !barriers || !e->lists[BLOCK_TRACE])
        fail("Invalid launch cost");
    U launches = 0;
    for (U i=0; i<e->block_levels; ++i) launches += e->block_launches[i];
    ze_kernel_desc_t kd = {.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName="dispatch_marker"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(e->module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, 1, 1, 1));
    U *counter = shared(e, launches*sizeof(U));
    memset(counter, 0, launches*sizeof(U));
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t lists[2];
    const ze_group_count_t one = {1,1,1};
    *barriers = 1;
    for (U joined=0; joined<2; ++joined) {
        ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &lists[joined]));
        U *word = counter;
        for (U i=0; i<e->block_levels; ++i) for (U j=0; j<e->block_launches[i]; ++j, ++word) {
            // The attention values wait for their scores inside a level.
            const int inner = j && e->block_class[i] == BLOCK_ATTENTION;
            if (!joined && (!j || inner)) {
                ZE(zeCommandListAppendBarrier(lists[joined], NULL, 0, NULL));
                ++*barriers;
            }
            ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(word), &word));
            ZE(zeCommandListAppendLaunchKernel(lists[joined], kernel, &one, NULL, 0, NULL));
        }
        ZE(zeCommandListAppendBarrier(lists[joined], NULL, 0, NULL));
        ZE(zeCommandListClose(lists[joined]));
    }
    for (U i=0; i<2*(samples+2); ++i) {
        const uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &lists[i & 1u], NULL));
        if (i >= 4) wall[(i & 1u)*samples + i/2-2] = now_ns()-start;
    }
    for (U i=0; i<launches; ++i) if (counter[i] != 2*(samples+2)) fail("Lost launch");
    for (U joined=0; joined<2; ++joined) ZE(zeCommandListDestroy(lists[joined]));
    ZE(zeKernelDestroy(kernel));
    ZE(zeMemFree(e->ctx, counter));
    return launches;
}

// Read only completed, synchronous validation replays. The worker hashes
// the logical state spans while the engine is alive and before any reset.
// Untimed comparison of only the committed draft prefix. Discarded
// speculative rows must not participate in this comparison.
const float *bs_mtp_cache(Engine *e, U plane, U rows) {
    if (!e || !e->arena || e->chosen != MTP_FULL || !e->lists[MTP_FULL] ||
        plane > 1 || !rows || rows > e->cursor || rows >= context_rows(e))
        return NULL;
    const Command *rope = &e->mtp_program[MTP_PREFIX-1];
    const U count = rows*512;
    if (rope->op != 11 || rope->p[14] || !span(rope->p[6+plane], count))
        return NULL;
    return e->arena + rope->p[6+plane];
}

const float *bs_state(Engine *e, U offset, U count) {
    if (!e || (e->chosen != TRACE_KV16 &&
               !(verification_width(e->chosen) && (is_trace(e->chosen) || e->verifying))) ||
        e->cursor != context_rows(e) ||
        !count || count > ARENA || offset < 2 || offset > ARENA-count)
        fail("Invalid oracle state range");
    return e->arena + offset;
}

void bs_routes(Engine *e, U *records, U count) {
    // Even a one-token commit leaves all 24 or 32 candidate slots available.
    // A later serial tail invalidates that snapshot.
    if (!e || !records || !e->routes || count != ROUTE_WORDS || e->last_target != e->chosen ||
        !((e->chosen == TRACE_REUSE && e->cursor >= 5) ||
          (is_verification_trace(e->chosen) && e->verifying && e->cursor > 1)))
        fail("Invalid route replay read");
    memcpy(records, e->routes, ROUTE_WORDS*sizeof(U));
}

void bs_timestamps(Engine *e, uint64_t *timestamps, U count) {
    // Seed and single-token fallback submit KV16 without timestamps.
    if (!e || !timestamps || !is_trace(e->chosen) || !e->cursor || e->last_target != e->chosen ||
        count != e->dispatches[e->chosen]+1)
        fail("Invalid trace read");
    memcpy(timestamps, e->timestamps, count*sizeof(uint64_t));
}

void bs_destroy(Engine *e) {
    for (U i=0; i<ALL_LISTS; i++) if (e->lists[i]) ZE(zeCommandListDestroy(e->lists[i]));
    if (e->verifier_queue) ZE(zeCommandQueueDestroy(e->verifier_queue));
    ZE(zeCommandQueueDestroy(e->queue));
    for (U i=0; i<=KERNELS; i++) if (e->kernels[i]) ZE(zeKernelDestroy(e->kernels[i]));
    for (U i=0; i<e->count; i++) {
        if (e->signed_weights[i]) ZE(zeMemFree(e->ctx, e->signed_weights[i]));
        ZE(zeMemFree(e->ctx, e->matrices[i].data));
    }
    if (e->router_pool) ZE(zeMemFree(e->ctx, e->router_pool));
    if (e->mtp_pool) ZE(zeMemFree(e->ctx, e->mtp_pool));
    if (e->extra_pool) ZE(zeMemFree(e->ctx, e->extra_pool));
    if (e->mix_pool) ZE(zeMemFree(e->ctx, e->mix_pool));
    if (e->prefetch_sink) ZE(zeMemFree(e->ctx, e->prefetch_sink));
    if (e->attention) ZE(zeMemFree(e->ctx, e->attention));
    if (e->wide_attention) ZE(zeMemFree(e->ctx, e->wide_attention));
    if (e->wide_params) ZE(zeMemFree(e->ctx, e->wide_params));
    if (e->items) ZE(zeMemFree(e->ctx, e->items));
    if (e->group_attention) ZE(zeMemFree(e->ctx, e->group_attention));
    if (e->group_params) ZE(zeMemFree(e->ctx, e->group_params));
    if (e->group_items) ZE(zeMemFree(e->ctx, e->group_items));
    if (e->group_frames) ZE(zeMemFree(e->ctx, e->group_frames));
    if (e->prime_rows) ZE(zeMemFree(e->ctx, e->prime_rows));
    if (e->prime_states) ZE(zeMemFree(e->ctx, e->prime_states));
    if (e->prime_params) ZE(zeMemFree(e->ctx, e->prime_params));
    ZE(zeMemFree(e->ctx, e->arena));
    ZE(zeMemFree(e->ctx, e->frames));
    ZE(zeMemFree(e->ctx, e->params));
    ZE(zeMemFree(e->ctx, e->routes));
    ZE(zeMemFree(e->ctx, e->timestamps));
    ZE(zeModuleDestroy(e->module));
    ZE(zeContextDestroy(e->ctx));
    free(e);
}

// One real low-tier tensor, eight consecutive expert planes and two fixed
// activation vectors. Evaluate raw and packed kernels on the same device
// before recording the reusable lists, without touching model state.
enum { PROBE_ROWS = 4096, PROBE_WIDTH = 2048, PROBE_OUT = 2*PROBE_ROWS, SAMPLES = 20 };
void bs_probe(Engine *e, U id, const void *raw, const float *x, float *outputs,
              uint64_t *ticks, uint64_t *wall) {
    for (U i=0; i<ALL_LISTS; ++i) if (e->lists[i]) fail("Late probe");
    if (id >= e->count) fail("Invalid probe state");
    const Matrix m = e->matrices[id];
    if (m.kind != 67 || m.width != PROBE_WIDTH || m.rows != 512 || m.depth < 8)
        fail("Expected an expert gate or up projection");
    U stride = (U)original_row_bytes(m.kind, m.width);
    unsigned char *original = shared(e, PROBE_ROWS*stride);
    memcpy(original, raw, PROBE_ROWS*stride);
    memcpy(e->arena, x, 2*PROBE_WIDTH*sizeof(float));
    U plan[] = {0, 2*PROBE_WIDTH, PROBE_WIDTH, PROBE_ROWS, 2, 67, stride,
                0, 0, 0, 0, 1, 256};
    memcpy(e->params, plan, sizeof(plan));
    plan[6] = m.stride;
    memcpy(e->params+PARAMS, plan, sizeof(plan));
    ze_kernel_handle_t kernels[] = {bind_kernel(e, CONTROL, e->params, original),
                                     bind_kernel(e, MAT_BASE+67, e->params+PARAMS, m.data)};
    ze_command_queue_desc_t qd = {.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .ordinal=e->ordinal, .mode=ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreateImmediate(e->ctx, e->dev, &qd, &list));
    ze_event_pool_desc_t pd = {.stype=ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, .count=1,
        .flags=ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP};
    ze_event_pool_handle_t pool;
    ZE(zeEventPoolCreate(e->ctx, &pd, 1, &e->dev, &pool));
    ze_event_desc_t ed = {.stype=ZE_STRUCTURE_TYPE_EVENT_DESC, .signal=ZE_EVENT_SCOPE_FLAG_HOST};
    ze_event_handle_t event;
    ZE(zeEventCreate(pool, &ed, &event));
    const U bits = e->props.kernelTimestampValidBits;
    if (!bits || bits > 64) fail("Invalid GPU clock");
    const uint64_t mask = UINT64_MAX >> (64-bits);
    ze_group_count_t groups = {PROBE_ROWS, 1, 1};
    const U order[] = {0,1,1,0};
    float *y = e->arena + 2*PROBE_WIDTH;
    const size_t bytes = PROBE_OUT*sizeof(float);
    for (int i=-16; i<SAMPLES; i++) {
        U arm = order[(i+16)%4];
        memset(y, 0xff, bytes);
        uint64_t start = now_ns();
        ZE(zeCommandListAppendLaunchKernel(list, kernels[arm], &groups, event, 0, NULL));
        uint64_t elapsed = now_ns()-start;
        ze_kernel_timestamp_result_t stamp;
        ZE(zeEventQueryKernelTimestamp(event, &stamp));
        ZE(zeEventHostReset(event));
        float *expected = outputs + arm*PROBE_OUT;
        if (i < -14) memcpy(expected, y, bytes);
        else if (memcmp(expected, y, bytes)) fail("Non-repeatable expert projection");
        if (i >= 0) {
            ticks[i] = (stamp.global.kernelEnd-stamp.global.kernelStart) & mask;
            wall[i] = elapsed;
        }
    }
    ZE(zeEventDestroy(event));
    ZE(zeEventPoolDestroy(pool));
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(e->kernels[CONTROL]));
    e->kernels[CONTROL] = NULL;
    ZE(zeMemFree(e->ctx, original));
}

// Run after model measurements. Output scratch is shared with the decoder
// arena, which is no longer live. Read the same allocation class and GPU
// queue as inference. The ratio is useful bytes per second, not DRAM events.
void bs_stream(Engine *e, U id, uint64_t *ticks, uint64_t *wall, U *digest) {
    enum { GROUPS = 4096, LANES = 128, VECTORS = 32, N = GROUPS*LANES };
    if (id >= e->count || !e->lists[TRACE_TUNED]) fail("Invalid stream state");
    Matrix m = e->matrices[id];
    if (m.kind != 66 || m.depth != 1 || (size_t)m.rows*m.stride < N*VECTORS*16u)
        fail("Missing packed vocabulary for streaming read");
    const U bits = e->props.timestampValidBits;
    if (!bits || bits > 64) fail("Invalid streaming clock");
    const uint64_t mask = UINT64_MAX >> (64-bits);
    ze_kernel_desc_t kd = {.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName="stream_read"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(e->module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, LANES, 1, 1));
    U *out = (U *)e->arena;
    ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(m.data), &m.data));
    ZE(zeKernelSetArgumentValue(kernel, 1, sizeof(out), &out));
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    ze_group_count_t groups = {GROUPS,1,1};
    ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListAppendWriteGlobalTimestamp(list, e->timestamps+1, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    memset(out, 0, N*sizeof(U));
    for (int i=-4; i<11; ++i) {
        uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &list, NULL));
        uint64_t elapsed = now_ns()-start;
        if (i>=0) {
            ticks[i] = (e->timestamps[1]-e->timestamps[0]) & mask;
            wall[i] = elapsed;
        }
    }
    // Read back and verify every word after timing, using byte-safe host reads.
    const unsigned char *src = m.data;
    for (U g=0; g<GROUPS; ++g) {
        U oracle[LANES] = {0};
        for (U j=0; j<VECTORS; ++j)
            for (U lane=0; lane<LANES; ++lane) {
                U v[4];
                memcpy(v, src + ((g*VECTORS+j)*LANES+lane)*16u, sizeof(v));
                oracle[lane] ^= v[0]^v[1]^v[2]^v[3];
            }
        if (memcmp(out + g*LANES, oracle, sizeof(oracle))) fail("Invalid stream checksum");
    }
    memcpy(digest, out, N*sizeof(U));
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(kernel));
}

// Run only after the last model step. Calibrate a list with the same number
// of launches and barriers, without a timestamp or a matrix in the loop.
void bs_launch_control(Engine *e, U count, uint64_t *wall) {
    if (!count || count > MAX_OP || count != e->dispatches[KV16] || !e->lists[TRACE_BOTH])
        fail("Invalid launch control");
    ze_kernel_desc_t kd = {.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName="dispatch_marker"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(e->module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, 1, 1, 1));
    U *counter = shared(e, sizeof(U));
    *counter = 0;
    ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(counter), &counter));
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &list));
    ze_group_count_t one = {1,1,1};
    for (U i=0; i<count; ++i) {
        ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
        ZE(zeCommandListAppendLaunchKernel(list, kernel, &one, NULL, 0, NULL));
    }
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListClose(list));
    for (U i=0; i<15; ++i) {
        uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &list, NULL));
        if (i>=4) wall[i-4] = now_ns()-start;
        if (*counter != (i+1)*count) fail("Lost launch dependency");
    }
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(kernel));
    ZE(zeMemFree(e->ctx, counter));
}

// Vary only the weight working set and projection kernel. Reuse the final
// layer's real weight pointer or traverse distinct same-shape matrices.
// Every output is written separately, so repeated rows remain observable.
// Model state and the recorded lists are no longer needed at this point.
U bs_workset(Engine *e, U count, const U *ids, U op, const U *order, uint64_t *wall) {
    if (!e->lists[TRACE_BOTH] || count < 2 || count > 40 || ids[0] >= e->count ||
        (op != DENSE66 && op != WIDE66)) fail("Invalid workset");
    Matrix m = e->matrices[ids[0]];
    if (m.kind != 66 || m.depth != 1 || !m.width || m.width % 256 || m.width > 8192 ||
        m.rows > 12288 || (op == WIDE66 && m.width != 2048 && m.width != 8192))
        fail("Invalid workset shape");
    const U length = count*m.rows;
    for (U i=0; i<count; ++i) {
        if (ids[i] >= e->count) fail("Invalid workset index");
        Matrix a = e->matrices[ids[i]];
        if (a.kind != 66 || a.depth != 1 || a.width != m.width || a.rows != m.rows ||
            a.stride != m.stride) fail("Mismatched workset geometry");
        for (U j=0; j<i; ++j) if (ids[i] == ids[j]) fail("Repeated workset index");
    }
    for (U i=0; i<m.width; ++i) e->arena[i] = ((int)(i*37u % 251u)-125) / 128.0f;
    float *out = e->arena + m.width;
    for (U i=0; i<4*length; ++i) out[i] = NAN;
    ze_command_list_desc_t desc = {.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal=e->ordinal};
    ze_command_list_handle_t lists[4];
    ze_group_count_t groups = {m.rows,1,1};
    for (U arm=0; arm<4; ++arm) {
        ZE(zeCommandListCreate(e->ctx, e->dev, &desc, &lists[arm]));
        for (U i=0; i<count; ++i) {
            U *p = e->params + PARAMS*(arm*count+i);
            U plan[PARAMS] = {0, m.width+arm*length+i*m.rows, m.width, m.rows, 1, 66, m.stride};
            memcpy(p, plan, sizeof(plan));
            const U id = ids[(arm & 1) ? count-1 : i];
            ze_kernel_handle_t k = bind_kernel(e, arm < 2 ? op : MAT_BASE+66, p, e->matrices[id].data);
            ZE(zeCommandListAppendBarrier(lists[arm], NULL, 0, NULL));
            ZE(zeCommandListAppendLaunchKernel(lists[arm], k, &groups, NULL, 0, NULL));
        }
        ZE(zeCommandListAppendBarrier(lists[arm], NULL, 0, NULL));
        ZE(zeCommandListClose(lists[arm]));
    }
    for (U i=0; i<20; ++i) {
        U arm = i<4 ? i : order[i-4];
        if (arm>=4) fail("Invalid workset schedule");
        uint64_t start = now_ns();
        ZE(zeCommandQueueExecuteCommandLists(e->queue, 1, &lists[arm], NULL));
        if (i>=4) wall[i-4] = now_ns()-start;
    }
    for (U i=0; i<4*length; ++i) if (!isfinite(out[i])) fail("Invalid workset result");
    for (U arm=0; arm<4; ++arm) {
        if (arm & 1) {
            const float *last = out + arm*length - m.rows;
            for (U i=0; i<count; ++i)
                if (memcmp(last, out + arm*length + i*m.rows, m.rows*sizeof(float)))
                    fail("Inconsistent repeated weights");
        }
        ZE(zeCommandListDestroy(lists[arm]));
    }
    return memcmp(out, out + 2*length, 2*length*sizeof(float)) == 0;
}

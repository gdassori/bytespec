// GUI-247: time one launch of `wide_gu`, the gate/up kernel of the wide
// prompt lists, while one cause of its cost changes at a time: the number
// of items, the positions that an item serves, whether its weights are
// distinct or cached, unfilled item slots, the grid of 16 or of 128
// positions, and where the leading slots lie. All data is synthetic. No
// model is needed and no runtime list is used. Output: plain
// `name key=value` lines.
#include "device.h"
#include <math.h>
#include <unistd.h>

#ifndef ROWS
#define ROWS 512
#define ROUNDS 10
#define RUN_LIMIT_S 120
#endif
// The grid of the wide lists: 512 rows by WINDOW_Z groups, each of which
// visits every thirty-second slot. Half of the experts are ternary.
enum { GRID_Z = 32, LOW = 128, HIGH = 256-LOW, MOST = 128, BLOCKS = 16, WIDTH = 2048, PARAMS = 32,
       LOW_STRIDE = 528, HIGH_STRIDE = 800, SLOTS = 8*MOST, WARMUP = 1,
       PACKED = 2*2*2*8, CASES = PACKED + 2, SAMPLES = 3 };
// Arena floats: the positions, four expert maps, then per case its ids,
// and one gate and one up area for the case that runs.
enum { X = 0, MAPS = MOST*WIDTH, IDS = MAPS + 4*256, GATE = IDS + CASES*SLOTS, UP = GATE + SLOTS*512,
       ARENA = UP + SLOTS*512 };
_Static_assert(ROWS >= 1 && ROWS <= 512 && ROUNDS >= 1, "Invalid sizes");
extern const unsigned char _binary_target_bin_start[], _binary_target_bin_end[];

typedef struct {
    uint32_t levels, cached, positions, members, items, live, computed, list;
    const char *placement;
} Case;
static Case cases[CASES];
static float *arena, t3[256];
static uint32_t *params, *item_words;
static unsigned char *weights[4]; // gate_lo, gate_hi, up_lo, up_hi

static uint64_t rng = 88172645463325252u;
static uint64_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}

// Random digit planes with valid digits only and scales near the real ones.
static void fill(unsigned char *out, int pentary, size_t rows) {
    const size_t bytes = pentary ? 48 : 32, stride = pentary ? HIGH_STRIDE : LOW_STRIDE;
    for (size_t r = 0; r < rows; ++r, out += stride) {
        for (size_t i = 0; i < stride; i += 8) { const uint64_t v = next(); memcpy(out + i, &v, 8); }
        for (size_t i = 0; i < 16*BLOCKS; ++i) {
            unsigned char *lane = out + bytes*(i/16) + i%16;
            unsigned low = lane[0] | ((unsigned)lane[16] << 8);
            if (pentary) { for (unsigned j = 0; j < 8; ++j) if ((lane[32] >> j) & 1u) low &= ~(3u << (2*j)); }
            else low ^= (low & (low >> 1) & 0x5555u) << 1;
            lane[0] = (unsigned char)low;
            lane[16] = (unsigned char)(low >> 8);
        }
        for (size_t b = 0; b < BLOCKS; ++b) {
            const uint16_t h = (uint16_t)(0x3000u | (next() & 1023u));
            if (pentary) memcpy(out + bytes*BLOCKS + 2*b, &h, 2);
            else out[bytes*BLOCKS + b] = (unsigned char)(160 + (h & 63u));
        }
    }
}

// One row of one expert for one position, in the order of bs_wide_row with
// the lanes added from 15 down to 0. The GPU may add them in another order.
static void reference(const float *x, const unsigned char *gate, const unsigned char *up, int pentary, float *out) {
    const size_t bytes = pentary ? 48 : 32;
    out[0] = out[1] = 0.0f;
    for (unsigned lane = 16; lane--;) {
        float sums[2] = {0.0f, 0.0f};
        for (unsigned b = 0; b < BLOCKS; ++b) for (unsigned side = 0; side < 2; ++side) {
            const unsigned char *q = (side ? up : gate) + bytes*b + lane, *s = (side ? up : gate) + bytes*BLOCKS;
            const unsigned code = q[0] | ((unsigned)q[16] << 8) | (pentary ? (unsigned)q[32] << 16 : 0);
            uint16_t h = 0;
            if (pentary) memcpy(&h, s + 2*b, 2);
            const float scale = pentary ? ldexpf((float)(1024 + (h & 1023)), -13) : t3[s[b]];
            float part = 0.0f;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned value = (code >> (2*j)) & 3u;
                if (pentary) value |= ((code >> (16+j)) & 1u) << 2;
                const float w = (float)((int)value - (pentary ? 2 : 1)), v = x[128*b + lane + 16*j];
                part = j ? fmaf(w, v, part) : w*v;
            }
            sums[side] = fmaf(part, scale, sums[side]);
        }
        out[0] += sums[0];
        out[1] += sums[1];
    }
}

// The items of `expert_items` for the ids of one case.
static void group_items(const float *ids, uint32_t slots, uint32_t *items) {
    memset(items, 0, 4*slots*sizeof(uint32_t));
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const float id = ids[slot];
        uint32_t earlier = 0, count = 0;
        if (!(id >= 0.0f)) continue;
        for (uint32_t i = 0; i < slot; ++i) earlier += ids[i] == id;
        if (earlier % 8) continue;
        for (uint32_t i = slot; i < slots && count < 8; ++i) {
            if (ids[i] != id) continue;
            items[4*slot + count/2] |= (i+1) << (16*(count%2));
            ++count;
        }
    }
}

static int by_value(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static ze_context_handle_t ctx;
static ze_device_handle_t dev;

static void *shared(size_t bytes, size_t align) {
    ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void *out;
    ZE(zeMemAllocShared(ctx, &dd, &hd, bytes, align, dev, &out));
    return out;
}

// Member t of item k of a case: its position and its slot of that position.
static uint32_t member_slot(const Case *c, uint32_t k, uint32_t t) {
    if (c->list < PACKED) return 8*(k/8*c->members + t) + k%8;
    // Thirty-two items of four. Either every leader has Z index 0, or the
    // leaders take the 32 indices once. The members follow all leaders.
    if (!t) return c->list == PACKED ? 32*k : 8*k + k/4%8;
    return 8*(32 + 3*k + t-1) + (c->list == PACKED ? 1 : k/4%8);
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
    const uint32_t ordinal = compute_ordinal(dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .ordinal = ordinal,
                                  .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_queue_handle_t queue;
    ZE(zeCommandQueueCreate(ctx, dev, &qd, &queue));

    arena = shared(ARENA*sizeof(float), 64);
    params = shared(CASES*PARAMS*sizeof(uint32_t), 64);
    item_words = shared(CASES*4*SLOTS*sizeof(uint32_t), 64);
    for (int i = 0; i < 4; ++i) {
        const int pentary = i & 1;
        weights[i] = shared((size_t)(pentary ? HIGH*HIGH_STRIDE : LOW*LOW_STRIDE)*512, 2u << 20);
        fill(weights[i], pentary, (size_t)(pentary ? HIGH : LOW)*512);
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
    for (uint32_t i = 0; i < MOST*WIDTH; ++i) arena[X + i] = (float)(int32_t)(next() >> 40) * 0x1p-23f; // [-1, 1)
    // Experts below LOW are ternary. Maps 0 and 1 give every expert its
    // own rows, maps 2 and 3 give all of them the rows of the first one.
    for (uint32_t id = 0; id < 256; ++id) {
        arena[MAPS + id] = id < LOW ? (float)id : -1.0f;
        arena[MAPS + 256 + id] = id < LOW ? -1.0f : (float)(id - LOW);
        arena[MAPS + 512 + id] = id < LOW ? 0.0f : -1.0f;
        arena[MAPS + 768 + id] = id < LOW ? -1.0f : 0.0f;
    }

    // Packed cases: item k takes slot k%8 of `members` consecutive
    // positions, and at most MOST items exist. So 16 positions hold 128
    // chains in fewer items as the members grow, and 128 positions hold
    // 128 items with more chains.
    uint32_t n = 0;
    for (uint32_t levels = 3; levels <= 5; levels += 2) for (uint32_t cached = 0; cached < 2; ++cached)
        for (uint32_t positions = 16; positions <= MOST; positions *= 8) for (uint32_t m = 1; m <= 8; ++m, ++n) {
            const uint32_t fit = 8*(positions/m);
            cases[n] = (Case){levels, cached, positions, m, fit < MOST ? fit : MOST, 0, 0, n, "packed"};
        }
    cases[n] = (Case){3, 0, MOST, 4, 32, 0, 0, n, "one_z"};
    cases[n+1] = (Case){3, 0, MOST, 4, 32, 0, 0, n+1, "spread_z"};

    ze_kernel_desc_t kd = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "wide_gu"};
    ze_kernel_handle_t kernel;
    ZE(zeKernelCreate(module, &kd, &kernel));
    ZE(zeKernelSetGroupSize(kernel, 16, 1, 1));
    ZE(zeKernelSetArgumentValue(kernel, 0, sizeof(arena), &arena));
    for (uint32_t i = 0; i < 4; ++i) ZE(zeKernelSetArgumentValue(kernel, 2+i, sizeof(weights[i]), &weights[i]));
    static ze_command_list_handle_t lists[CASES];
    for (uint32_t k = 0; k < CASES; ++k) {
        Case *c = &cases[k];
        const uint32_t slots = 8*c->positions, maps = MAPS + 512*c->cached;
        float *ids = arena + IDS + k*SLOTS;
        for (uint32_t i = 0; i < SLOTS; ++i) ids[i] = -1.0f;
        for (uint32_t i = 0; i < c->items; ++i) for (uint32_t t = 0; t < c->members; ++t) {
            const uint32_t slot = member_slot(c, i, t);
            if (slot >= slots || ids[slot] != -1.0f) fail("Invalid case");
            ids[slot] = (float)((c->levels == 5 ? LOW : 0) + i);
        }
        uint32_t *items = item_words + k*4*SLOTS, *p = params + k*PARAMS;
        group_items(ids, slots, items);
        c->live = c->items*c->members;
        c->computed = c->items*(c->members <= 2 ? c->members : c->members <= 4 ? 4 : 8);
        const uint32_t block[PARAMS] = {[0] = X, GATE, WIDTH, 512, c->positions, 67, LOW_STRIDE, 8,
            IDS + k*SLOTS, maps, 0, LOW, 256, maps + 256, HIGH_STRIDE, HIGH, UP, [20] = 2};
        memcpy(p, block, sizeof(block));
        ZE(zeKernelSetArgumentValue(kernel, 1, sizeof(p), &p));
        ZE(zeKernelSetArgumentValue(kernel, 6, sizeof(items), &items));
        ze_command_list_desc_t ld = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, .commandQueueGroupOrdinal = ordinal};
        ZE(zeCommandListCreate(ctx, dev, &ld, &lists[k]));
        const ze_group_count_t groups = {ROWS, 1, GRID_Z};
        ZE(zeCommandListAppendLaunchKernel(lists[k], kernel, &groups, NULL, 0, NULL));
        ZE(zeCommandListAppendBarrier(lists[k], NULL, 0, NULL));
        ZE(zeCommandListClose(lists[k]));
    }
    printf("expert_probe version=1 rows=%d grid_z=%d subgroups=%d rounds=%d cases=%d low=%d high=%d\n",
           ROWS, GRID_Z, ROWS*GRID_Z, ROUNDS, CASES, LOW, HIGH);
    fflush(stdout);

    // Rounds of timed launches. Before each one an untimed launch runs. For distinct
    // weights it reads the 128 experts of the other format, which evicts
    // the weights of the case. For cached weights it is the case itself.
    static uint64_t walls[CASES][ROUNDS];
    uint32_t wrong[CASES] = {0};
    for (int round = -WARMUP; round <= ROUNDS; ++round) for (uint32_t j = 0; j < CASES; ++j) {
        // Rotate the cases and reverse every other round.
        const uint32_t at = ((uint32_t)(round + WARMUP) + j) % CASES, k = round & 1 ? CASES-1-at : at;
        const Case *c = &cases[k];
        const uint32_t other = c->levels == 3 ? PACKED/2 : 0, slots = 8*c->positions;
        if (round < ROUNDS) {
            ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[c->cached ? k : other], NULL));
            const uint64_t begin = now_ns();
            ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[k], NULL));
            const uint64_t wall = now_ns() - begin;
            if (round >= 0) walls[k][round] = wall;
            continue;
        }
        // One more launch, timed by nothing: every row of a live slot is a
        // number and no other word is written. Three rows are compared
        // with the reference.
        memset(arena + GATE, 0xff, 2*SLOTS*512*sizeof(float));
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[k], NULL));
        const float *ids = arena + IDS + k*SLOTS;
        for (uint32_t slot = 0; slot < SLOTS; ++slot) for (uint32_t row = 0; row < 512; ++row) {
            const int live = slot < slots && ids[slot] >= 0.0f && row < ROWS;
            for (uint32_t side = 0; side < 2; ++side)
                wrong[k] += (isnan(arena[(side ? UP : GATE) + slot*512 + row]) != 0) == live;
        }
        for (uint32_t slot = 0; slot < slots; ++slot) for (uint32_t s = 0; s < SAMPLES && ids[slot] >= 0.0f; ++s) {
            const uint32_t row = s*(ROWS-1)/(SAMPLES-1), pentary = c->levels == 5;
            const size_t expert = c->cached ? 0 : (size_t)ids[slot] - (pentary ? LOW : 0);
            const size_t offset = (expert*512 + row)*(pentary ? HIGH_STRIDE : LOW_STRIDE);
            float want[2];
            reference(arena + X + slot/8*WIDTH, weights[pentary] + offset, weights[2+pentary] + offset, (int)pentary, want);
            wrong[k] += !(fabsf(arena[GATE + slot*512 + row] - want[0]) <= 1e-2f);
            wrong[k] += !(fabsf(arena[UP + slot*512 + row] - want[1]) <= 1e-2f);
        }
    }

    // Per launch over all rows: the slots that the groups visit, the items,
    // the chains that store a row and those that are computed, the weight
    // bytes read, the activation bytes read and the multiply-adds.
    for (uint32_t k = 0; k < CASES; ++k) {
        const Case *c = &cases[k];
        const uint64_t stride = c->levels == 5 ? HIGH_STRIDE : LOW_STRIDE;
        uint64_t *v = walls[k];
        qsort(v, ROUNDS, sizeof(*v), by_value);
        printf("gu levels=%u weights=%s positions=%u members=%u placement=%s slots=%u items=%u live=%u computed=%u "
               "padded=%u idle_slots=%u weight_bytes=%" PRIu64 " activation_bytes=%" PRIu64 " mads=%" PRIu64
               " repeats=%d min_ns=%" PRIu64 " p10_ns=%" PRIu64 " median_ns=%" PRIu64 " p90_ns=%" PRIu64
               " max_ns=%" PRIu64 " wrong=%u\n", c->levels, c->cached ? "cached" : "distinct", c->positions,
               c->members, c->placement, 8*c->positions, c->items, c->live, c->computed, c->computed - c->live,
               8*c->positions - c->live, 2*stride*ROWS*c->items, (uint64_t)c->computed*ROWS*WIDTH*4,
               (uint64_t)c->computed*ROWS*WIDTH*2, ROUNDS, v[0], v[ROUNDS/10], v[ROUNDS/2],
               v[ROUNDS-1-ROUNDS/10], v[ROUNDS-1], wrong[k]);
    }
    return 0;
}

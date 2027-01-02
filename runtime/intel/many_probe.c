// GUI-248: does the gate/up product cost less per chain when one expert
// serves 4, 8, 16 or 32 positions of a window of 128, 512 or 1,024? A
// probe only: all data is synthetic, no model is needed and no runtime
// list is used. Each case has 128 experts of one format with distinct
// weights, or as many as its window holds, and every expert serves
// `members` positions spread over the window. Variants of one case, in the
// same rounds, with the kernels of many_probe.cl:
//   four    `many_control`, the rows of `wide_gu`, with items of four.
//   eight   the same with items of eight. With 4 members it has the items
//           of `four` and shows the noise of the run.
//   read8   `many_read8`: items of four, weights decoded once per block,
//           one read per chain and block.
//   shared  `many_sharedN`: one item per expert, its row decoded once into
//           shared local memory and used by members/4 subgroups.
// Every chain keeps its multiply, MAD, scale and reduction order. Each
// output of each variant is compared bit for bit with `many_serial`, one
// chain per subgroup, which is itself compared here with the processor.
//
// The times are taken under continuous load, as in the sustained probe: a
// launch from an idle queue misleads on this GPU. Every variant of every
// case has one list of LAUNCHES launches with a device timestamp around
// each. Where a case has fewer than 128 experts its launches take other
// experts in turn. The lists run back to back, first unrecorded for
// WARM_MS and then in rounds, in an order that keeps the variants of a
// case apart. A round starts only if it should end within BUDGET_MS.
// Compare the times only within one run. The grouping of the slots is
// timed for no variant. Output: plain `name key=value` lines.
#include "device.h"
#include <math.h>
#include <unistd.h>

#ifndef ROWS
#define ROWS 512
#define ROUNDS 12
#define WARM_MS 1000
#define BUDGET_MS 60000
#define RUN_LIMIT_S 170
#endif
enum { GRID_Z = 32, LOW = 128, HIGH = 256-LOW, EXPERTS = 128, MOST = 1024, BLOCKS = 16, WIDTH = 2048, PARAMS = 32,
       LOW_STRIDE = 528, HIGH_STRIDE = 800, SLOTS = 8*MOST, AREA = SLOTS*512, LAUNCHES = 2, STRIDE = 29,
       CASES = 2*3*4, VARIANTS = 4, SERIAL = VARIANTS, TIMED = CASES*VARIANTS, KERNELS = 7 };
// Arena floats: the positions, two expert maps, then per case the ids of
// each of its launches, and a gate and an up area per launch of a list.
enum { X = 0, MAPS = MOST*WIDTH, IDS = MAPS + 2*256, OUT = IDS + CASES*LAUNCHES*SLOTS,
       ARENA = OUT + 2*LAUNCHES*AREA };
_Static_assert(ROWS >= 1 && ROWS <= 512 && ROUNDS >= 1 && TIMED % STRIDE && LOW == EXPERTS && HIGH == EXPERTS,
               "Invalid sizes");
extern const unsigned char _binary_many_bin_start[], _binary_many_bin_end[];

typedef struct { uint32_t levels, positions, members, experts, live, sets; } Case;
static const char *const variants[VARIANTS] = {"four", "eight", "read8", "shared"};
static const char *const names[KERNELS] = {"many_control", "many_read8", "many_shared16", "many_shared32",
                                           "many_shared64", "many_shared128", "many_serial"};
static Case cases[CASES];
static float *arena, t3[256];
static uint64_t *stamps;
static uint32_t *params, *item_words, *list_words;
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

// The items of `expert_items` with at most `most` members for the ids of
// one case.
static void group_items(const float *ids, uint32_t slots, uint32_t most, uint32_t *items) {
    static uint32_t seen[256];
    memset(items, 0, 4*slots*sizeof(uint32_t));
    memset(seen, 0, sizeof(seen));
    for (uint32_t slot = 0; slot < slots; ++slot) {
        uint32_t count = 0;
        if (!(ids[slot] >= 0.0f) || seen[(uint32_t)ids[slot]]++ % most) continue;
        for (uint32_t i = slot; i < slots && count < most; ++i) {
            if (ids[i] != ids[slot]) continue;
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

// Launch `i` of a list, or with LAUNCHES the end of it: a timestamp between
// two barriers before the launch and after the last one.
static void launch(ze_command_list_handle_t list, uint32_t i, ze_kernel_handle_t kernel, ze_group_count_t groups) {
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    ZE(zeCommandListAppendWriteGlobalTimestamp(list, stamps + i, NULL, 0, NULL));
    ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
    if (i < LAUNCHES) ZE(zeCommandListAppendLaunchKernel(list, kernel, &groups, NULL, 0, NULL));
    else ZE(zeCommandListClose(list));
}

// Member t of expert e of a case: slot e%8 of a position of its own.
static uint32_t member_slot(const Case *c, uint32_t e, uint32_t t) {
    return 8*((e/8*c->members + t) * (c->positions / (c->experts/8*c->members))) + e%8;
}

int main(void) {
    alarm(RUN_LIMIT_S);
    ze_driver_handle_t driver;
    ze_device_properties_t props;
    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    dev = find_gpu(&driver, &props);
    ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE(zeContextCreate(driver, &cd, &ctx));
    ze_module_handle_t module = load_native(driver, ctx, dev, _binary_many_bin_start, _binary_many_bin_end);
    const uint32_t ordinal = compute_ordinal(dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .ordinal = ordinal,
                                  .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_queue_handle_t queue;
    ZE(zeCommandQueueCreate(ctx, dev, &qd, &queue));

    arena = shared((size_t)ARENA*sizeof(float), 64);
    params = shared(CASES*(VARIANTS+1)*LAUNCHES*PARAMS*sizeof(uint32_t), 64);
    item_words = shared((size_t)CASES*2*4*SLOTS*sizeof(uint32_t), 64);
    list_words = shared(CASES*EXPERTS*16*sizeof(uint32_t), 64);
    stamps = shared((LAUNCHES+1)*sizeof(uint64_t), 64);
    float *want = malloc((size_t)2*LAUNCHES*AREA*sizeof(float));
    if (!want) fail("Out of memory");
    const uint32_t bits = props.timestampValidBits;
    if (!bits || bits > 64 || !props.timerResolution) fail("Invalid GPU clock");
    const uint64_t mask = UINT64_MAX >> (64-bits);
    for (int i = 0; i < 4; ++i) {
        const int pentary = i & 1;
        weights[i] = shared((size_t)(pentary ? HIGH_STRIDE : LOW_STRIDE)*EXPERTS*512, 2u << 20);
        fill(weights[i], pentary, (size_t)EXPERTS*512);
    }
    static const uint32_t base[32] = { // bs_t3_base of mat.cl
        0x3a5744fdu, 0x3a5bfbb8u, 0x3a60ccdfu, 0x3a65b907u, 0x3a6ac0c7u, 0x3a6fe4bau, 0x3a75257du, 0x3a7a83b3u,
        0x3a800000u, 0x3a82cd87u, 0x3a85aac3u, 0x3a88980fu, 0x3a8b95c2u, 0x3a8ea43au, 0x3a91c3d3u, 0x3a94f4f0u,
        0x3a9837f0u, 0x3a9b8d3au, 0x3a9ef532u, 0x3aa27043u, 0x3aa5fed7u, 0x3aa9a15bu, 0x3aad583fu, 0x3ab123f6u,
        0x3ab504f3u, 0x3ab8fbafu, 0x3abd08a4u, 0x3ac12c4du, 0x3ac5672au, 0x3ac9b9beu, 0x3ace248cu, 0x3ad2a81eu};
    for (uint32_t code = 0; code < 256; ++code) {
        const uint32_t word = code ? base[code & 31] + ((code >> 5) << 23) : 0;
        memcpy(&t3[code], &word, 4);
    }
    for (uint32_t i = 0; i < MOST*WIDTH; ++i) arena[X + i] = (float)(int32_t)(next() >> 40) * 0x1p-23f - 1.0f; // [-1, 1)
    // Experts below LOW are ternary, and every expert has its own rows.
    for (uint32_t id = 0; id < 256; ++id) {
        arena[MAPS + id] = id < LOW ? (float)id : -1.0f;
        arena[MAPS + 256 + id] = id < LOW ? -1.0f : (float)(id - LOW);
    }

    uint32_t n = 0;
    for (uint32_t levels = 3; levels <= 5; levels += 2) for (uint32_t positions = 128; positions <= MOST; positions *= 2) {
        if (positions == 256) continue;
        for (uint32_t members = 4; members <= 32; members *= 2, ++n) {
            const uint32_t fit = 8*positions/members, experts = fit < EXPERTS ? fit : EXPERTS;
            cases[n] = (Case){levels, positions, members, experts, experts*members,
                              EXPERTS/experts < LAUNCHES ? EXPERTS/experts : LAUNCHES};
        }
    }

    ze_kernel_handle_t kernels[KERNELS];
    for (uint32_t i = 0; i < KERNELS; ++i) {
        ze_kernel_desc_t kd = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = names[i]};
        ZE(zeKernelCreate(module, &kd, &kernels[i]));
        // Kernels 2 to 5 take workgroups of 1, 2, 4 and 8 subgroups.
        ZE(zeKernelSetGroupSize(kernels[i], i >= 2 && i < 6 ? 4u << i : 16, 1, 1));
        ZE(zeKernelSetArgumentValue(kernels[i], 0, sizeof(arena), &arena));
        for (uint32_t j = 0; j < 4; ++j) ZE(zeKernelSetArgumentValue(kernels[i], 2+j, sizeof(weights[j]), &weights[j]));
    }

    // Launch i of a case takes the experts of set i, which moves every
    // expert `experts` ids on, so the sets of a case share no expert. The
    // grouping does not depend on the set. List SERIAL of a case is its
    // reference.
    static ze_command_list_handle_t lists[CASES][VARIANTS+1];
    for (uint32_t k = 0; k < CASES; ++k) {
        const Case *c = &cases[k];
        const uint32_t slots = 8*c->positions;
        uint32_t *items = item_words + (size_t)k*2*4*SLOTS, *list = list_words + k*EXPERTS*16;
        memset(list, 0, EXPERTS*16*sizeof(uint32_t));
        for (uint32_t i = 0; i < LAUNCHES; ++i) {
            float *ids = arena + IDS + (k*LAUNCHES + i)*SLOTS;
            for (uint32_t slot = 0; slot < SLOTS; ++slot) ids[slot] = -1.0f;
            for (uint32_t e = 0; e < c->experts; ++e) for (uint32_t t = 0; t < c->members; ++t) {
                const uint32_t slot = member_slot(c, e, t);
                if (slot >= slots || ids[slot] != -1.0f) fail("Invalid case");
                ids[slot] = (float)((c->levels == 5 ? LOW : 0) + i % c->sets * c->experts + e);
                if (!i) list[16*e + t/2] |= (slot+1) << (16*(t%2));
            }
        }
        group_items(arena + IDS + k*LAUNCHES*SLOTS, slots, 4, items);
        group_items(arena + IDS + k*LAUNCHES*SLOTS, slots, 8, items + 4*SLOTS);
        for (uint32_t v = 0; v <= VARIANTS; ++v) {
            // The shared kernel of this number of members, else by variant.
            const uint32_t kind = v == SERIAL ? 6 : v == 3 ? (c->members == 4 ? 2 : c->members == 8 ? 3 :
                                  c->members == 16 ? 4 : 5) : v == 2;
            const uint32_t *words = v == 3 ? list : v == 1 ? items + 4*SLOTS : items;
            ZE(zeCommandListCreate(ctx, dev, &(ze_command_list_desc_t){.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   .commandQueueGroupOrdinal = ordinal}, &lists[k][v]));
            for (uint32_t i = 0; i <= LAUNCHES; ++i) {
                uint32_t *p = params + ((k*(VARIANTS+1) + v)*LAUNCHES + i % LAUNCHES)*PARAMS;
                const uint32_t block[PARAMS] = {[0] = X, OUT + 2*(i % LAUNCHES)*AREA, WIDTH, 512, c->positions, 67,
                    LOW_STRIDE, 8, IDS + (k*LAUNCHES + i % LAUNCHES)*SLOTS, MAPS, 0, LOW, 256, MAPS + 256, HIGH_STRIDE,
                    HIGH, OUT + (2*(i % LAUNCHES) + 1)*AREA, [20] = 2, [21] = v == 3 ? c->experts : 0};
                if (i < LAUNCHES) memcpy(p, block, sizeof(block));
                ZE(zeKernelSetArgumentValue(kernels[kind], 1, sizeof(p), &p));
                if (v != SERIAL) ZE(zeKernelSetArgumentValue(kernels[kind], 6, sizeof(words), &words));
                launch(lists[k][v], i, kernels[kind], (ze_group_count_t){ROWS, 1, v == SERIAL ? slots : GRID_Z});
            }
        }
    }
    printf("many_probe version=1 rows=%d grid_z=%d launches=%d cases=%d variants=%d experts=%d warm_ms=%d "
           "budget_ms=%d timer_resolution=%" PRIu64 " timestamp_bits=%u\n", ROWS, GRID_Z, LAUNCHES, CASES, VARIANTS,
           EXPERTS, WARM_MS, BUDGET_MS, (uint64_t)props.timerResolution, bits);
    fflush(stdout);

    // The lists of every variant of every case, back to back: unrecorded
    // until WARM_MS have passed, then in rounds, each from another start
    // and every other one reversed, while the budget lasts. The ticks of a
    // launch are those between its timestamps.
    static uint64_t ticks[TIMED][ROUNDS*LAUNCHES];
    const uint64_t begin = now_ns();
    uint64_t started = begin, last = 0;
    uint32_t rounds = 0;
    for (int round = -1; round < ROUNDS; ++round) {
        if (round > 0 && started - begin + last > (uint64_t)BUDGET_MS*1000000u) break;
        for (uint32_t j = 0; j < TIMED; ++j) {
            // The warm-up ends when its time has passed.
            if (round < 0 && now_ns() - begin >= (uint64_t)WARM_MS*1000000u) break;
            const uint32_t at = ((uint32_t)(round + 1)*7 + j) % TIMED, e = (round & 1 ? TIMED-1-at : at)*STRIDE % TIMED;
            ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[e / VARIANTS][e % VARIANTS], NULL));
            for (uint32_t i = 0; round >= 0 && i < LAUNCHES; ++i)
                ticks[e][round*LAUNCHES + i] = (stamps[i+1] - stamps[i]) & mask;
        }
        const uint64_t now = now_ns();
        if (round < 0 && now - begin < (uint64_t)WARM_MS*1000000u) --round;
        else if (round >= 0) rounds = (uint32_t)round + 1;
        last = now - started;
        started = now;
    }
    const uint32_t samples = rounds*LAUNCHES;

    // Every list once more, timed by nothing, into areas of NaN words.
    // The reference of a case first: every row of a live slot is a number,
    // no other word is written, and one row per live slot is near the
    // product of the processor. Then every word of every variant, written
    // or not, must have the bits of the reference.
    static uint32_t wrong[CASES][VARIANTS+1];
    for (uint32_t k = 0; k < CASES; ++k) for (uint32_t v = VARIANTS+1; v--;) {
        const Case *c = &cases[k];
        const uint32_t slots = 8*c->positions, pentary = c->levels == 5;
        memset(arena + OUT, 0xff, (size_t)2*LAUNCHES*AREA*sizeof(float));
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[k][v], NULL));
        if (v != SERIAL) {
            if (!memcmp(arena + OUT, want, (size_t)2*LAUNCHES*AREA*sizeof(float))) continue;
            for (size_t i = 0; i < (size_t)2*LAUNCHES*AREA; ++i) wrong[k][v] += memcmp(arena + OUT + i, want + i, 4) != 0;
            continue;
        }
        memcpy(want, arena + OUT, (size_t)2*LAUNCHES*AREA*sizeof(float));
        for (uint32_t i = 0; i < LAUNCHES; ++i) {
            const float *ids = arena + IDS + (k*LAUNCHES + i)*SLOTS, *out = want + (size_t)2*i*AREA;
            for (uint32_t slot = 0; slot < SLOTS; ++slot) {
                const int live = slot < slots && ids[slot] >= 0.0f;
                for (uint32_t row = 0; row < 512; ++row) for (uint32_t side = 0; side < 2; ++side)
                    wrong[k][v] += (isnan(out[(size_t)side*AREA + slot*512 + row]) != 0) == (live && row < ROWS);
                if (!live) continue;
                const uint32_t row = slot*61 % ROWS;
                const size_t expert = (size_t)ids[slot] - (pentary ? LOW : 0);
                const size_t offset = (expert*512 + row)*(pentary ? HIGH_STRIDE : LOW_STRIDE);
                float host[2];
                reference(arena + X + slot/8*WIDTH, weights[pentary] + offset, weights[2+pentary] + offset,
                          (int)pentary, host);
                for (uint32_t side = 0; side < 2; ++side)
                    wrong[k][v] += !(fabsf(out[(size_t)side*AREA + slot*512 + row] - host[side]) <= 1e-2f);
            }
        }
    }

    // `chain_milliticks` is the median launch over its live chains, each
    // with its 512 rows of gate and of up.
    static uint64_t medians[CASES][VARIANTS];
    for (uint32_t k = 0; k < CASES; ++k) {
        const Case *c = &cases[k];
        printf("serial levels=%u positions=%u members=%u experts=%u live=%u expert_sets=%u wrong=%u\n", c->levels,
               c->positions, c->members, c->experts, c->live, c->sets, wrong[k][SERIAL]);
        for (uint32_t v = 0; v < VARIANTS; ++v) {
            uint64_t *w = ticks[k*VARIANTS + v];
            qsort(w, samples, sizeof(*w), by_value);
            medians[k][v] = w[samples/2];
            printf("gu variant=%s levels=%u positions=%u members=%u experts=%u items=%u live=%u group=%u "
                   "expert_sets=%u samples=%u min_ticks=%" PRIu64 " p10_ticks=%" PRIu64 " median_ticks=%" PRIu64
                   " p90_ticks=%" PRIu64 " max_ticks=%" PRIu64 " chain_milliticks=%" PRIu64 " wrong=%u\n",
                   variants[v], c->levels, c->positions, c->members, c->experts,
                   v == 3 ? c->experts : v == 1 ? c->experts*((c->members+7)/8) : c->live/4, c->live,
                   v == 3 ? 4*c->members : 16, c->sets, samples, w[0], w[samples/10], w[samples/2],
                   w[samples-1-samples/10], w[samples-1], w[samples/2]*1000/c->live, wrong[k][v]);
        }
    }

    // The limit fixed before the run: at 1,024 positions with 32 members a
    // variant takes at most 0.7 of the time of the items of four, for both
    // formats, and no word of the case is wrong.
    for (uint32_t k = 0; k < CASES; ++k) {
        const Case *c = &cases[k];
        if (c->members != 32 || c->positions != MOST) continue;
        const uint32_t best = medians[k][3] < medians[k][2] ? 3 : 2;
        uint32_t clean = 1;
        for (uint32_t v = 0; v <= VARIANTS; ++v) clean &= !wrong[k][v];
        const double ratio = (double)medians[k][best] / (double)medians[k][0];
        printf("limit levels=%u positions=%u members=%u four_ticks=%" PRIu64 " eight_ticks=%" PRIu64
               " read8_ticks=%" PRIu64 " shared_ticks=%" PRIu64 " best=%s ratio=%.3f needed=0.700 clean=%u pass=%u\n",
               c->levels, c->positions, c->members, medians[k][0], medians[k][1], medians[k][2], medians[k][3],
               variants[best], ratio, clean, clean && ratio <= 0.7);
    }
    free(want);
    return 0;
}

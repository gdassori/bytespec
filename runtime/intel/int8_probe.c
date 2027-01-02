// GUI-252: the gate/up product of the wide prompt lists with inputs
// rounded to 8 bits, next to `wide_gu` as it is. A probe only: the
// rounded product changes the output, and no runtime list uses it. The
// data, the grid and the packed cases are those of expert_probe.c, with
// distinct weights and inputs in [-1, 1). Variants of one case, in the
// same rounds:
//   control  `wide_gu`, exact.
//   dot      `wide_gu_q8`: four inputs of a lane in one word, multiplied
//            by the integer dot product, with one scale per 64 or per 128
//            inputs.
//   matrix   `wide_gu_mm`: cl_intel_subgroup_matrix_multiply_accumulate,
//            if the module holds that kernel.
// The rounding is a launch of its own (`q8_round`), timed alone: one
// rounding of a position serves its eight experts, gate and up.
//
// The times are taken under continuous load, because a launch from an
// idle queue misleads on this GPU. Every variant of every case has one
// list of LAUNCHES launches with a device timestamp around each. Where a
// case has fewer than 128 items, the launches of its list take other
// experts in turn, so that no launch finds its weights in a cache. The
// lists of all variants run back to back, first unrecorded for WARM_MS and
// then in rounds, in an order that keeps the variants of a case apart. A
// round starts only if it should end within BUDGET_MS.
// Compare the times only within one run. The error
// against the float product is computed here on the processor, also for
// one scale per 32 inputs, which no kernel uses. Synthetic inputs say
// nothing about the effect on the tokens of the model. Output: plain
// `name key=value` lines.
#include "device.h"
#include <math.h>
#include <unistd.h>

#ifndef ROWS
#define ROWS 512
#define ROUNDS 12
#define WARM_MS 1000
#define BUDGET_MS 35000
#define RUN_LIMIT_S 150
#endif
enum { GRID_Z = 32, LOW = 128, HIGH = 256-LOW, MOST = 128, BLOCKS = 16, WIDTH = 2048, PARAMS = 32,
       LOW_STRIDE = 528, HIGH_STRIDE = 800, SLOTS = 8*MOST, SAMPLES = 3, LAUNCHES = 2, SETS = 8, STRIDE = 29,
       CASES = 2*2*3, VARIANTS = 5, ROUNDINGS = 2*2*3, ERROR_ROWS = 8, ERROR_EXPERTS = 16, ERROR_POSITIONS = 16 };
// Arena floats: the positions, two expert maps, then per case the ids of
// each of its sets of experts, and one gate and one up area for the
// launch that runs.
enum { X = 0, MAPS = MOST*WIDTH, IDS = MAPS + 2*256, GATE = IDS + CASES*SETS*SLOTS, UP = GATE + SLOTS*512,
       ARENA = UP + SLOTS*512 };
_Static_assert(ROWS >= 1 && ROWS <= 512 && ROUNDS >= 1 && (CASES*VARIANTS + ROUNDINGS) % STRIDE, "Invalid sizes");
extern const unsigned char _binary_q8_bin_start[], _binary_q8_bin_end[];

typedef struct { uint32_t levels, positions, members, items, live, computed, used, sets; } Case;
// A variant: its kernel, the inputs per scale and the layout of its inputs.
static const struct { const char *name; uint32_t group, bytes; } variants[VARIANTS] = {
    {"control", 0, 0}, {"dot", 64, 0}, {"dot", 128, 0}, {"matrix", 64, 1}, {"matrix", 128, 1}};
static const uint32_t member_counts[3] = {1, 4, 8}, used_counts[3] = {16, 64, 128};
static Case cases[CASES];
static float *arena, t3[256], *scales[4];
static uint64_t *stamps;
static uint32_t *params, *round_params, *item_words;
static unsigned char *weights[4], *rounded[4]; // gate_lo, gate_hi, up_lo, up_hi; layout and group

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

static int weight(const unsigned char *codes, unsigned b, unsigned lane, unsigned j, int pentary) {
    const unsigned char *q = codes + (pentary ? 48 : 32)*b + lane;
    const unsigned code = q[0] | ((unsigned)q[16] << 8) | (pentary ? (unsigned)q[32] << 16 : 0);
    unsigned value = (code >> (2*j)) & 3u;
    if (pentary) value |= ((code >> (16+j)) & 1u) << 2;
    return (int)value - (pentary ? 2 : 1);
}

static float block_scale(const unsigned char *codes, unsigned b, int pentary) {
    const unsigned char *s = codes + (pentary ? 48 : 32)*BLOCKS;
    uint16_t h = 0;
    if (pentary) memcpy(&h, s + 2*b, 2);
    return pentary ? ldexpf((float)(1024 + (h & 1023)), -13) : t3[s[b]];
}

// One row of one expert for one position, in the order of bs_wide_row with
// the lanes added from 15 down to 0. The GPU may add them in another order.
static void reference(const float *x, const unsigned char *gate, const unsigned char *up, int pentary, float *out) {
    out[0] = out[1] = 0.0f;
    for (unsigned lane = 16; lane--;) {
        float sums[2] = {0.0f, 0.0f};
        for (unsigned b = 0; b < BLOCKS; ++b) for (unsigned side = 0; side < 2; ++side) {
            const unsigned char *codes = side ? up : gate;
            float part = 0.0f;
            for (unsigned j = 0; j < 8; ++j) {
                const float w = (float)weight(codes, b, lane, j, pentary), v = x[128*b + lane + 16*j];
                part = j ? fmaf(w, v, part) : w*v;
            }
            sums[side] = fmaf(part, block_scale(codes, b, pentary), sums[side]);
        }
        out[0] += sums[0];
        out[1] += sums[1];
    }
}

// The rounding of `q8_round` with one scale per `group` consecutive
// inputs: a byte per column and the scale of each 32 columns.
static void round_host(const float *x, unsigned group, signed char *q, float *s) {
    for (unsigned first = 0; first < WIDTH; first += group) {
        float top = 0.0f;
        for (unsigned i = 0; i < group; ++i) top = fmaxf(top, fabsf(x[first + i]));
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        for (unsigned i = 0; i < group; ++i) q[first + i] = (signed char)(int)rintf(x[first + i] * inv);
        for (unsigned i = 0; i < group; i += 32) s[(first + i)/32] = top / 127.0f;
    }
}

// The same row with rounded inputs. The integers are exact, so only the
// order of the float sums differs from a kernel.
static void rounded_product(const signed char *q, const float *s, const unsigned char *gate,
                            const unsigned char *up, int pentary, float *out) {
    for (unsigned side = 0; side < 2; ++side) {
        const unsigned char *codes = side ? up : gate;
        double sum = 0.0;
        for (unsigned b = 0; b < BLOCKS; ++b) {
            double part = 0.0;
            for (unsigned lane = 0; lane < 16; ++lane) for (unsigned j = 0; j < 8; ++j) {
                const unsigned column = 128*b + lane + 16*j;
                part += (double)(weight(codes, b, lane, j, pentary) * q[column]) * s[column/32];
            }
            sum += part * block_scale(codes, b, pentary);
        }
        out[side] = (float)sum;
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

static ze_command_list_handle_t new_list(uint32_t ordinal) {
    ze_command_list_desc_t ld = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, .commandQueueGroupOrdinal = ordinal};
    ze_command_list_handle_t list;
    ZE(zeCommandListCreate(ctx, dev, &ld, &list));
    return list;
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

// The rounded bytes of one position by column and its scales per 32
// columns, from the buffers that `q8_round` filled.
static void unpack(uint32_t buffer, uint32_t pos, signed char *q, float *s) {
    for (unsigned column = 0; column < WIDTH; ++column) {
        const unsigned b = column/128, h = column%128/64, lane = column%16, j = column%64/16;
        q[column] = (signed char)(buffer < 2 ? rounded[buffer][4*(pos*512 + (2*b + h)*16 + lane) + j]
                                             : rounded[buffer][pos*WIDTH + column]);
        s[column/32] = scales[buffer][pos*32 + 2*b + h];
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
    ze_module_handle_t module = load_native(driver, ctx, dev, _binary_q8_bin_start, _binary_q8_bin_end);
    const uint32_t ordinal = compute_ordinal(dev);
    ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .ordinal = ordinal,
                                  .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
    ze_command_queue_handle_t queue;
    ZE(zeCommandQueueCreate(ctx, dev, &qd, &queue));

    arena = shared(ARENA*sizeof(float), 64);
    params = shared(CASES*VARIANTS*SETS*PARAMS*sizeof(uint32_t), 64);
    round_params = shared(ROUNDINGS*PARAMS*sizeof(uint32_t), 64);
    item_words = shared(CASES*SETS*4*SLOTS*sizeof(uint32_t), 64);
    stamps = shared((LAUNCHES+1)*sizeof(uint64_t), 64);
    const uint32_t bits = props.timestampValidBits;
    if (!bits || bits > 64 || !props.timerResolution) fail("Invalid GPU clock");
    const uint64_t mask = UINT64_MAX >> (64-bits);
    for (int i = 0; i < 4; ++i) {
        const int pentary = i & 1;
        weights[i] = shared((size_t)(pentary ? HIGH*HIGH_STRIDE : LOW*LOW_STRIDE)*512, 2u << 20);
        fill(weights[i], pentary, (size_t)(pentary ? HIGH : LOW)*512);
        // Buffers 0 and 1 hold a word per lane for 64 and 128 inputs per
        // scale, buffers 2 and 3 a byte per column.
        rounded[i] = shared(MOST*WIDTH, 64);
        scales[i] = shared(MOST*32*sizeof(float), 64);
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
    for (uint32_t i = 0; i < MOST*WIDTH; ++i) arena[X + i] = (float)(int32_t)(next() >> 40) * 0x1p-23f - 1.0f; // [-1, 1)
    // Experts below LOW are ternary, and every expert has its own rows.
    for (uint32_t id = 0; id < 256; ++id) {
        arena[MAPS + id] = id < LOW ? (float)id : -1.0f;
        arena[MAPS + 256 + id] = id < LOW ? -1.0f : (float)(id - LOW);
    }

    // The packed cases of expert_probe.c: item k takes slot k%8 of
    // `members` consecutive positions, and at most MOST items exist.
    uint32_t n = 0;
    for (uint32_t levels = 3; levels <= 5; levels += 2) for (uint32_t positions = 16; positions <= MOST; positions *= 8)
        for (uint32_t m = 0; m < 3; ++m, ++n) {
            const uint32_t members = member_counts[m], fit = 8*(positions/members), items = fit < MOST ? fit : MOST;
            cases[n] = (Case){levels, positions, members, items, items*members,
                              items*(members <= 2 ? members : members <= 4 ? 4 : 8), items*members/8, MOST/items};
        }

    ze_kernel_handle_t kernels[3] = {NULL, NULL, NULL}, rounder;
    static const char *const names[3] = {"wide_gu", "wide_gu_q8", "wide_gu_mm"};
    ze_kernel_desc_t kd = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "q8_round"};
    ZE(zeKernelCreate(module, &kd, &rounder));
    ZE(zeKernelSetGroupSize(rounder, 16, 1, 1));
    ZE(zeKernelSetArgumentValue(rounder, 0, sizeof(arena), &arena));
    for (uint32_t i = 0; i < 3; ++i) {
        kd.pKernelName = names[i];
        // The module holds the matrix kernel only where it compiled.
        if (zeKernelCreate(module, &kd, &kernels[i]) != ZE_RESULT_SUCCESS) {
            if (i < 2) fail("Missing kernel");
            kernels[i] = NULL;
            continue;
        }
        ZE(zeKernelSetGroupSize(kernels[i], i == 2 ? 8 : 16, 1, 1));
        ZE(zeKernelSetArgumentValue(kernels[i], 0, sizeof(arena), &arena));
        for (uint32_t j = 0; j < 4; ++j) ZE(zeKernelSetArgumentValue(kernels[i], 2+j, sizeof(weights[j]), &weights[j]));
    }
    const uint32_t matrix = kernels[2] != NULL, made = matrix ? VARIANTS : 3;

    // A rounding list per layout, inputs per scale and number of positions,
    // and one that rounds every position, timed by nothing.
    static ze_command_list_handle_t lists[CASES][VARIANTS], rounders[ROUNDINGS], fill_all[4];
    for (uint32_t r = 0; r < ROUNDINGS + 4; ++r) {
        const uint32_t buffer = r < ROUNDINGS ? r/3 : r - ROUNDINGS, positions = r < ROUNDINGS ? used_counts[r%3] : MOST;
        uint32_t *p = round_params + (r < ROUNDINGS ? r : buffer*3 + 2)*PARAMS;
        const uint32_t block[PARAMS] = {[0] = X, [2] = WIDTH, [4] = positions, [21] = buffer & 1 ? 128 : 64, [23] = buffer/2};
        const ze_group_count_t groups = {BLOCKS, positions, 1};
        memcpy(p, block, sizeof(block));
        ZE(zeKernelSetArgumentValue(rounder, 1, sizeof(p), &p));
        ZE(zeKernelSetArgumentValue(rounder, 2, sizeof(rounded[buffer]), &rounded[buffer]));
        ZE(zeKernelSetArgumentValue(rounder, 3, sizeof(scales[buffer]), &scales[buffer]));
        const ze_command_list_handle_t list = new_list(ordinal);
        if (r < ROUNDINGS) {
            for (uint32_t i = 0; i <= LAUNCHES; ++i) launch(list, i, rounder, groups);
            rounders[r] = list;
        } else {
            ZE(zeCommandListAppendLaunchKernel(list, rounder, &groups, NULL, 0, NULL));
            ZE(zeCommandListAppendBarrier(list, NULL, 0, NULL));
            ZE(zeCommandListClose(list));
            fill_all[buffer] = list;
        }
    }
    // Set r of a case moves every item r*items experts on, so the sets of
    // a case share no expert.
    for (uint32_t k = 0; k < CASES; ++k) {
        Case *c = &cases[k];
        const uint32_t slots = 8*c->positions;
        for (uint32_t r = 0; r < c->sets; ++r) {
            float *ids = arena + IDS + (k*SETS + r)*SLOTS;
            for (uint32_t i = 0; i < SLOTS; ++i) ids[i] = -1.0f;
            for (uint32_t i = 0; i < c->items; ++i) for (uint32_t t = 0; t < c->members; ++t) {
                const uint32_t slot = 8*(i/8*c->members + t) + i%8;
                if (slot >= slots || ids[slot] != -1.0f) fail("Invalid case");
                ids[slot] = (float)((c->levels == 5 ? LOW : 0) + r*c->items + i);
            }
            group_items(ids, slots, item_words + (k*SETS + r)*4*SLOTS);
        }
        for (uint32_t v = 0; v < made; ++v) {
            const uint32_t kind = !v ? 0 : variants[v].bytes ? 2 : 1, buffer = 2*variants[v].bytes + (variants[v].group == 128);
            lists[k][v] = new_list(ordinal);
            for (uint32_t i = 0; i <= LAUNCHES; ++i) {
                const uint32_t r = i % c->sets;
                uint32_t *p = params + ((k*VARIANTS + v)*SETS + r)*PARAMS, *items = item_words + (k*SETS + r)*4*SLOTS;
                const uint32_t block[PARAMS] = {[0] = X, GATE, WIDTH, 512, c->positions, 67, LOW_STRIDE, 8,
                    IDS + (k*SETS + r)*SLOTS, MAPS, 0, LOW, 256, MAPS + 256, HIGH_STRIDE, HIGH, UP, [20] = 2,
                    [21] = variants[v].group, [22] = ROWS};
                memcpy(p, block, sizeof(block));
                ZE(zeKernelSetArgumentValue(kernels[kind], 1, sizeof(p), &p));
                ZE(zeKernelSetArgumentValue(kernels[kind], 6, sizeof(items), &items));
                if (kind) {
                    ZE(zeKernelSetArgumentValue(kernels[kind], 7, sizeof(rounded[buffer]), &rounded[buffer]));
                    ZE(zeKernelSetArgumentValue(kernels[kind], 8, sizeof(scales[buffer]), &scales[buffer]));
                }
                launch(lists[k][v], i, kernels[kind], (ze_group_count_t){kind == 2 ? (ROWS+7)/8 : ROWS, 1, GRID_Z});
            }
        }
    }
    printf("int8_probe version=1 rows=%d grid_z=%d launches=%d cases=%d variants=%u matrix=%u low=%d high=%d "
           "warm_ms=%d budget_ms=%d timer_resolution=%" PRIu64 " timestamp_bits=%u\n", ROWS, GRID_Z, LAUNCHES, CASES,
           made, matrix, LOW, HIGH, WARM_MS, BUDGET_MS, (uint64_t)props.timerResolution, bits);
    fflush(stdout);
    // Every position is rounded once before any product reads it.
    for (uint32_t i = 0; i < (matrix ? 4u : 2u); ++i) ZE(zeCommandQueueExecuteCommandLists(queue, 1, &fill_all[i], NULL));

    // The lists of every variant of every case and of the roundings, back
    // to back: unrecorded until WARM_MS have passed, then in rounds, each
    // from another start and every other one reversed, while the budget
    // lasts. The ticks of a launch are those between its timestamps.
    enum { TIMED = CASES*VARIANTS + ROUNDINGS };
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
            const uint32_t k = e / VARIANTS, v = e % VARIANTS, r = e - CASES*VARIANTS;
            if (e < CASES*VARIANTS ? v >= made : !matrix && r >= ROUNDINGS/2) continue;
            ZE(zeCommandQueueExecuteCommandLists(queue, 1, e < CASES*VARIANTS ? &lists[k][v] : &rounders[r], NULL));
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

    // The rounded inputs against the rounding here: a byte may differ by
    // one where the division of the GPU rounds another way, no more.
    static signed char q[WIDTH], want_q[WIDTH];
    static float s[WIDTH/32], want_s[WIDTH/32];
    uint32_t round_wrong[4] = {0}, round_differ[4] = {0};
    for (uint32_t buffer = 0; buffer < (matrix ? 4u : 2u); ++buffer) {
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &fill_all[buffer], NULL));
        for (uint32_t pos = 0; pos < MOST; ++pos) {
            unpack(buffer, pos, q, s);
            round_host(arena + X + pos*WIDTH, buffer & 1 ? 128 : 64, want_q, want_s);
            for (uint32_t i = 0; i < WIDTH; ++i) {
                round_differ[buffer] += q[i] != want_q[i];
                round_wrong[buffer] += abs(q[i] - want_q[i]) > 1;
            }
            for (uint32_t i = 0; i < WIDTH/32; ++i) round_wrong[buffer] += !(fabsf(s[i] - want_s[i]) <= 1e-6f*want_s[i]);
        }
    }
    // Every list once more, timed by nothing. Its launches write the same
    // slots, so the last one is checked: every row of a
    // live slot is a number and no other word is written. Three rows are
    // compared with the float product, or with the rounded product of the
    // inputs that the GPU rounded.
    static uint32_t wrong[CASES][VARIANTS];
    for (uint32_t k = 0; k < CASES; ++k) for (uint32_t v = 0; v < made; ++v) {
        const Case *c = &cases[k];
        const uint32_t slots = 8*c->positions, pentary = c->levels == 5;
        const uint32_t buffer = 2*variants[v].bytes + (variants[v].group == 128);
        memset(arena + GATE, 0xff, 2*SLOTS*512*sizeof(float));
        ZE(zeCommandQueueExecuteCommandLists(queue, 1, &lists[k][v], NULL));
        const float *ids = arena + IDS + (k*SETS + (LAUNCHES-1) % c->sets)*SLOTS;
        for (uint32_t slot = 0; slot < SLOTS; ++slot) for (uint32_t row = 0; row < 512; ++row) {
            const int live = slot < slots && ids[slot] >= 0.0f && row < ROWS;
            for (uint32_t side = 0; side < 2; ++side)
                wrong[k][v] += (isnan(arena[(side ? UP : GATE) + slot*512 + row]) != 0) == live;
        }
        for (uint32_t slot = 0; slot < slots; ++slot) {
            if (!(ids[slot] >= 0.0f)) continue;
            if (v) unpack(buffer, slot/8, q, s);
            for (uint32_t i = 0; i < SAMPLES; ++i) {
                const uint32_t row = i*(ROWS-1)/(SAMPLES-1);
                const size_t expert = (size_t)ids[slot] - (pentary ? LOW : 0);
                const size_t offset = (expert*512 + row)*(pentary ? HIGH_STRIDE : LOW_STRIDE);
                const unsigned char *gate = weights[pentary] + offset, *up = weights[2+pentary] + offset;
                float want[2];
                if (v) rounded_product(q, s, gate, up, (int)pentary, want);
                else reference(arena + X + slot/8*WIDTH, gate, up, (int)pentary, want);
                wrong[k][v] += !(fabsf(arena[GATE + slot*512 + row] - want[0]) <= 1e-2f);
                wrong[k][v] += !(fabsf(arena[UP + slot*512 + row] - want[1]) <= 1e-2f);
            }
        }
    }

    uint64_t round_ticks[ROUNDINGS] = {0};
    for (uint32_t r = 0; r < (matrix ? ROUNDINGS : ROUNDINGS/2); ++r) {
        uint64_t *w = ticks[CASES*VARIANTS + r];
        qsort(w, samples, sizeof(*w), by_value);
        round_ticks[r] = w[samples/2];
        printf("round layout=%s group=%d positions=%u samples=%u min_ticks=%" PRIu64 " p10_ticks=%" PRIu64
               " median_ticks=%" PRIu64 " p90_ticks=%" PRIu64 " max_ticks=%" PRIu64 " wrong=%u q_differ=%u\n",
               r/6 ? "bytes" : "packed", r/3 & 1 ? 128 : 64, used_counts[r%3], samples, w[0], w[samples/10],
               w[samples/2], w[samples-1-samples/10], w[samples-1], round_wrong[r/3], round_differ[r/3]);
    }
    // `round_ticks` is the median rounding of the positions that the case
    // uses, and `total_ticks` adds it to the median of the product.
    static uint64_t totals[CASES][VARIANTS];
    for (uint32_t k = 0; k < CASES; ++k) for (uint32_t v = 0; v < made; ++v) {
        const Case *c = &cases[k];
        uint64_t *w = ticks[k*VARIANTS + v], rounding = 0;
        qsort(w, samples, sizeof(*w), by_value);
        for (uint32_t i = 0; v && i < 3; ++i)
            if (used_counts[i] == c->used) rounding = round_ticks[(2*variants[v].bytes + (variants[v].group == 128))*3 + i];
        totals[k][v] = w[samples/2] + rounding;
        printf("gu variant=%s group=%u levels=%u positions=%u members=%u items=%u live=%u computed=%u "
               "expert_sets=%u rounded_positions=%u samples=%u min_ticks=%" PRIu64 " p10_ticks=%" PRIu64
               " median_ticks=%" PRIu64 " p90_ticks=%" PRIu64 " max_ticks=%" PRIu64 " round_ticks=%" PRIu64
               " total_ticks=%" PRIu64 " wrong=%u\n",
               variants[v].name, variants[v].group, c->levels, c->positions, c->members, c->items, c->live,
               c->computed, c->sets, v ? c->used : 0, samples, w[0], w[samples/10], w[samples/2],
               w[samples-1-samples/10], w[samples-1], rounding, totals[k][v], wrong[k][v]);
    }

    // The error of the rounded product against the float product, here on
    // the processor: per output the relative error, its largest value and
    // its root mean square, and the root mean square of the error over
    // that of the outputs, which outputs near zero do not dominate. Once
    // for the uniform inputs of the launches and once for their cubes,
    // where most inputs are small next to the largest one of a scale.
    static float x[WIDTH];
    for (uint32_t cubed = 0; cubed < 2; ++cubed) for (uint32_t pentary = 0; pentary < 2; ++pentary)
            for (unsigned group = 32; group <= 128; group *= 2) {
        double largest = 0.0, squares = 0.0, errors = 0.0, values = 0.0;
        uint32_t outputs = 0;
        for (uint32_t pos = 0; pos < ERROR_POSITIONS; ++pos) {
            for (uint32_t i = 0; i < WIDTH; ++i) {
                const float v = arena[X + pos*WIDTH + i];
                x[i] = cubed ? v*v*v : v;
            }
            round_host(x, group, q, s);
            for (uint32_t expert = 0; expert < ERROR_EXPERTS; ++expert) for (uint32_t i = 0; i < ERROR_ROWS; ++i) {
                const size_t offset = ((size_t)expert*512 + i*(ROWS-1)/(ERROR_ROWS-1))*(pentary ? HIGH_STRIDE : LOW_STRIDE);
                const unsigned char *gate = weights[pentary] + offset, *up = weights[2+pentary] + offset;
                float exact[2], got[2];
                reference(x, gate, up, (int)pentary, exact);
                rounded_product(q, s, gate, up, (int)pentary, got);
                for (uint32_t side = 0; side < 2; ++side, ++outputs) {
                    const double error = (double)got[side] - exact[side], relative = fabs(error / exact[side]);
                    if (relative > largest) largest = relative;
                    squares += relative*relative;
                    errors += error*error;
                    values += (double)exact[side]*exact[side];
                }
            }
        }
        printf("q8_error inputs=%s levels=%u group=%u outputs=%u max_relative=%.6g rms_relative=%.6g "
               "rms_error_over_rms_output=%.6g\n", cubed ? "cubed" : "uniform", pentary ? 5 : 3, group, outputs,
               largest, sqrt(squares/outputs), sqrt(errors/values));
    }

    // The limit fixed before the run: a rounded variant, its rounding
    // included, at least twice as fast as the control with distinct
    // weights at 4 members and 128 positions, and no wrong value.
    for (uint32_t k = 0; k < CASES; ++k) {
        const Case *c = &cases[k];
        if (c->members != 4 || c->positions != MOST) continue;
        uint32_t best = 1, clean = !wrong[k][0];
        for (uint32_t v = 1; v < made; ++v) {
            if (totals[k][v] < totals[k][best]) best = v;
            clean &= !wrong[k][v] && !round_wrong[2*variants[v].bytes + (variants[v].group == 128)];
        }
        const double ratio = (double)totals[k][0] / (double)totals[k][best];
        printf("limit levels=%u positions=%u members=%u control_ticks=%" PRIu64 " best=%s group=%u best_total_ticks=%" PRIu64
               " ratio=%.3f needed=2.000 clean=%u pass=%u\n", c->levels, c->positions, c->members, totals[k][0],
               variants[best].name, variants[best].group, totals[k][best], ratio, clean, clean && ratio >= 2.0);
    }
    return 0;
}

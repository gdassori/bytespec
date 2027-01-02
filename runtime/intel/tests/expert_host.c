// Compare the wide expert kernels with the serial routed projections, and
// run them between inaccessible pages to catch any access outside the
// weights, the items or the arena.
#define _DEFAULT_SOURCE
// One launch group may lead every slot of a window: two sums per member.
#define BS_ACCUMULATORS 4096
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "mat_host.c"

typedef struct {
    const uchar *w[4];
    const uint *items;
    int which;
} Launch;
enum { WIDE_GU, WIDE_DOWN, SERIAL_GU, SERIAL_DOWN };

static void call(const Launch *l, float *arena, const uint *p) {
    if (l->which == WIDE_GU) wide_gu(arena, p, l->w[0], l->w[1], l->w[2], l->w[3], l->items);
    else if (l->which == WIDE_DOWN) wide_down(arena, p, l->w[0], l->items);
    else if (l->which == SERIAL_GU) route_gu(arena, p, l->w[0], l->w[1], l->w[2], l->w[3]);
    else mat64(arena, p, l->w[0]);
}

// Launch the listed rows on a grid two rows wide with `layers` Z groups.
// Lane zero stores the results, so it runs last. Returns the number of
// reductions.
static uint launch(const Launch *l, float *arena, const uint *p, const uint *rows, uint count,
                   uint layers) {
    uint reductions = 0;
    grid[0] = 2;
    grid[1] = 2048;
    grid[2] = layers;
    for (uint i = 0; i < count; ++i) {
        group[0] = rows[i] % 2;
        group[1] = rows[i] / 2;
        for (group[2] = 0; group[2] < layers; ++group[2]) {
            memset(accumulators, 0, sizeof(accumulators));
            for (active_lane = 16; active_lane--;) {
                result_index = 0;
                call(l, arena, p);
            }
            reductions += result_index;
        }
    }
    return reductions;
}

// Sixteen lanes per group, as recorded, over `lanes` slots or more.
void group_items(const float *arena, const uint *p, uint *items, uint lanes) {
    group[1] = group[2] = 0;
    for (uint lane = 0; lane < lanes; ++lane) {
        group[0] = lane / 16;
        active_lane = lane % 16;
        expert_items(arena, p, items);
    }
}

// A rejected grouping launch returns before it reads the selection.
void probe_items(const uint *p, uint lane, uint y, uint z) {
    group[0] = lane / 16;
    group[1] = y;
    group[2] = z;
    active_lane = lane % 16;
    expert_items(NULL, p, NULL);
}

uint run_wide_gu(float *arena, const uint *p, const uchar *gate_lo, const uchar *gate_hi,
                 const uchar *up_lo, const uchar *up_hi, const uint *items,
                 const uint *rows, uint count, uint layers) {
    const Launch l = {{gate_lo, gate_hi, up_lo, up_hi}, items, WIDE_GU};
    return launch(&l, arena, p, rows, count, layers);
}

uint run_wide_down(float *arena, const uint *p, const uchar *w, const uint *items,
                   const uint *rows, uint count, uint layers) {
    const Launch l = {{w, NULL, NULL, NULL}, items, WIDE_DOWN};
    return launch(&l, arena, p, rows, count, layers);
}

// The serial references: one position, eight slots.
void run_serial_gu(float *arena, const uint *p, const uchar *gate_lo, const uchar *gate_hi,
                   const uchar *up_lo, const uchar *up_hi, const uint *rows, uint count) {
    const Launch l = {{gate_lo, gate_hi, up_lo, up_hi}, NULL, SERIAL_GU};
    launch(&l, arena, p, rows, count, 8);
}

void run_serial_down(float *arena, const uint *p, const uchar *w, const uint *rows, uint count) {
    const Launch l = {{w, NULL, NULL, NULL}, NULL, SERIAL_DOWN};
    launch(&l, arena, p, rows, count, 8);
}

void clear_reads(void) {
    narrow_reads = unaligned_reads = block_reads = 0;
}

// One-element reads summed over all lanes, or the maximum if any of them
// missed a four-byte boundary or an eight-word read occurred.
uint count_reads(void) {
    return unaligned_reads || block_reads ? UINT32_MAX : narrow_reads;
}

// A rejected launch must return before it reads any buffer.
void probe_wide(int down, const uint *p, uint row, uint z, uint layers) {
    const Launch l = {{NULL, NULL, NULL, NULL}, NULL, down ? WIDE_DOWN : WIDE_GU};
    grid[0] = 2;
    grid[2] = layers;
    group[0] = row % 2;
    group[1] = row / 2;
    group[2] = z;
    active_lane = 0;
    call(&l, NULL, p);
}

static sigjmp_buf escape;
static void on_fault(int signal) {
    (void)signal;
    siglongjmp(escape, 1);
}

// A copy of `bytes` between two inaccessible pages, against the upper
// one or against the lower one.
static uchar *fenced(const void *src, size_t bytes, int low) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t span = (bytes + page-1) / page * page;
    uchar *base = mmap(NULL, span + 2*page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) return NULL;
    uchar *at = low ? base + page : base + page + span - bytes;
    memcpy(at, src, bytes);
    if (mprotect(base, page, PROT_NONE) || mprotect(base + page + span, page, PROT_NONE)) return NULL;
    return at;
}

// Run one wide launch with every buffer fenced: the arena and the items
// against the upper page, the weights against the lower page if `low`.
// Sizes are in bytes. Returns 0 if the launch touches a fence, and
// otherwise copies the arena back.
int guarded_wide(int down, float *arena, size_t arena_bytes, const uint *p,
                 const uchar *const *weights, const size_t *weight_bytes,
                 const uint *items, size_t item_bytes, const uint *rows, uint count,
                 uint layers, int low) {
    Launch l = {{NULL, NULL, NULL, NULL}, NULL, down ? WIDE_DOWN : WIDE_GU};
    for (uint i = 0; i < (down ? 1u : 4u); ++i) {
        // Block reads need a four-byte boundary, as on the device.
        if (weight_bytes[i] % 4) return 0;
        l.w[i] = fenced(weights[i], weight_bytes[i], low);
        if (!l.w[i]) return 0;
    }
    float *a = (float *)fenced(arena, arena_bytes, 0);
    l.items = (const uint *)fenced(items, item_bytes, 0);
    if (!a || !l.items || arena_bytes % 4 || item_bytes % 4) return 0;
    struct sigaction catch = {.sa_handler = on_fault}, before;
    sigemptyset(&catch.sa_mask);
    sigaction(SIGSEGV, &catch, &before);
    int ok = 0;
    if (!sigsetjmp(escape, 1)) {
        launch(&l, a, p, rows, count, layers);
        memcpy(arena, a, arena_bytes);
        ok = 1;
    }
    sigaction(SIGSEGV, &before, NULL);
    // The test process is short-lived: the mappings stay until it exits.
    return ok;
}

// Compare the narrow block-read kernels and the position split with dense3
// and router3, and run them between inaccessible pages to catch any read
// outside the weights.
#define _DEFAULT_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "router_host.c"

void simulate_dense3_block(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, dense3_block, NULL);
}

void simulate_router3_block(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, router3_block, NULL);
}

static Projection narrow_kernel(uint id) {
    return id == 0 ? dense3 : id == 1 ? dense3_block : id == 2 ? router3 :
           id == 3 ? router3_block : dense3_split;
}

// dense3_split has one Z layer per position. Each layer reduces on its
// own, and one spare group follows the grid on the Y and Z axes.
static void launch(uint id, float *arena, uint *p, const uchar *weights) {
    if (id != 4) {
        simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, narrow_kernel(id), NULL);
        return;
    }
    grid[0] = 2;
    grid[1] = (p[3] + 1) / 2;
    grid[2] = 3;
    for (group[2] = 0; group[2] <= grid[2]; ++group[2])
        for (group[1] = 0; group[1] <= grid[1]; ++group[1])
            for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
                memset(accumulators, 0, sizeof(accumulators));
                for (active_lane = 16; active_lane--;) {
                    result_index = 0;
                    dense3_split(arena, p, weights);
                }
            }
}

void simulate_dense3_split(float *arena, uint *p, const uchar *weights) {
    launch(4, arena, p, weights);
}

// One launch with the counters cleared. Returns the narrow reads, and the
// eight-word reads through `wide`, summed over all sixteen lanes. A read
// off a four-byte boundary returns UINT32_MAX.
uint count_reads(uint id, float *arena, uint *p, const uchar *weights, uint *wide) {
    narrow_reads = unaligned_reads = block_reads = 0;
    launch(id, arena, p, weights);
    *wide = block_reads;
    return unaligned_reads ? UINT32_MAX : narrow_reads;
}

// A rejected launch must return before it reads any buffer.
void probe_narrow(uint id, const uint *p, uint row, uint z) {
    group[0] = row;
    group[1] = 0;
    group[2] = z;
    grid[0] = 1;
    active_lane = 0;
    narrow_kernel(id)(NULL, p, NULL);
}

// Compare both widenings for every binary16 pattern, including NaNs.
uint half_widen_mismatches(void) {
    uint bad = 0;
    for (uint h = 0; h < 65536; ++h) {
        const ushort raw = (ushort)h;
        bad += as_uint(bs_half_widen(h)) != as_uint(bs_half_load((const uchar *)&raw));
    }
    return bad;
}

static sigjmp_buf escape;
static void on_fault(int signal) {
    (void)signal;
    siglongjmp(escape, 1);
}

// Returns 0 if the launch touches an inaccessible page.
static int survives(uint id, float *arena, uint *p, const uchar *weights) {
    if (sigsetjmp(escape, 1)) return 0;
    launch(id, arena, p, weights);
    return 1;
}

// Place `bytes` of weights between two inaccessible pages, first against
// the lower page and then against the upper one, and put the end of the
// three input vectors against a third. Returns 1 if no launch faulted.
int guarded(uint id, const float *arena, size_t floats, uint *p, const uchar *weights, size_t bytes) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t span = (bytes + page-1) / page * page;
    const size_t inputs = (size_t)p[0] + 3u*p[2];
    const size_t room = (inputs*sizeof(float) + page-1) / page * page;
    // Block reads need a four-byte boundary, as on the device.
    if (inputs > floats || p[1] + 3u*p[3] > p[0] || bytes % 4) return 0;
    uchar *w = mmap(NULL, span + 2*page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    uchar *x = mmap(NULL, room + page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED || x == MAP_FAILED) return 0;
    if (mprotect(w, page, PROT_NONE) || mprotect(w + page + span, page, PROT_NONE) ||
        mprotect(x + room, page, PROT_NONE)) return 0;
    float *a = (float *)(x + room - inputs*sizeof(float));
    memcpy(a, arena, inputs*sizeof(float));
    struct sigaction catch = {.sa_handler = on_fault}, before;
    sigemptyset(&catch.sa_mask);
    sigaction(SIGSEGV, &catch, &before);
    memcpy(w + page, weights, bytes);
    int ok = survives(id, a, p, w + page);
    memcpy(w + page + span - bytes, weights, bytes);
    ok &= survives(id, a, p, w + page + span - bytes);
    sigaction(SIGSEGV, &before, NULL);
    munmap(w, span + 2*page);
    munmap(x, room + page);
    return ok;
}

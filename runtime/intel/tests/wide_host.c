// Compare the wide prompt kernels with the serial projection and dense3,
// and run them between inaccessible pages to catch any read outside the
// weights or the inputs.
#define _DEFAULT_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "mat_host.c"

// `count` is the number of positions of a subgroup. The kernels that own
// two rows add 256 to it.
static Projection wide_kernel(uint count) {
    return count == 8 ? dense_w8 : count == 16 ? dense_w16 :
           count == 256 + 8 ? dense_r2w8 : dense_r2w12;
}

// Launch `rows + spare` row groups and `layers` Z groups. Lane zero stores
// the results, so it runs last.
static void launch(Projection run, float *arena, const uint *p, const uchar *weights,
                   uint spare, uint layers) {
    grid[0] = 2;
    grid[1] = (p[3] + spare + 1) / 2;
    grid[2] = layers;
    for (group[2] = 0; group[2] < layers; ++group[2])
        for (group[1] = 0; group[1] < grid[1]; ++group[1])
            for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
                memset(accumulators, 0, sizeof(accumulators));
                for (active_lane = 16; active_lane--;) {
                    result_index = 0;
                    run(arena, p, weights);
                }
            }
}

// The recorded grid has one Z group per `count` positions. The test adds
// one more, and one more row pair, to exercise the guards.
void simulate_wide(uint count, float *arena, uint *p, const uchar *weights) {
    launch(wide_kernel(count), arena, p, weights, 2, p[4]/(count & 255) + 1);
}

// The serial reference: one position with mat66.
void simulate_serial(float *arena, uint *p, const uchar *weights) {
    simulate(arena, p, weights, 0);
}

// One launch with the counters cleared. Returns the one-element reads and
// the eight-word reads through `wide`, summed over all sixteen lanes.
uint count_wide_reads(uint count, float *arena, uint *p, const uchar *weights, uint *wide) {
    narrow_reads = unaligned_reads = block_reads = 0;
    launch(wide_kernel(count), arena, p, weights, 0, p[4]/(count & 255));
    *wide = block_reads;
    return unaligned_reads ? UINT32_MAX : narrow_reads;
}

// A rejected launch must return before it reads any buffer.
void probe_wide(uint count, const uint *p, uint row, uint z) {
    group[0] = row;
    group[1] = 0;
    group[2] = z;
    grid[0] = 1;
    active_lane = 0;
    wide_kernel(count)(NULL, p, NULL);
}

static sigjmp_buf escape;
static void on_fault(int signal) {
    (void)signal;
    siglongjmp(escape, 1);
}

// Returns 0 if the launch touches an inaccessible page.
static int survives(uint count, float *arena, uint *p, const uchar *weights) {
    if (sigsetjmp(escape, 1)) return 0;
    launch(wide_kernel(count), arena, p, weights, 0, p[4]/(count & 255));
    return 1;
}

// Place `bytes` of weights between two inaccessible pages, first against
// the lower page and then against the upper one, and put the end of the
// input vectors against a third. Returns 1 if no launch faulted.
int guarded_wide(uint count, const float *arena, size_t floats, uint *p,
                 const uchar *weights, size_t bytes) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t span = (bytes + page-1) / page * page;
    const size_t inputs = (size_t)p[0] + (size_t)p[4]*p[2];
    const size_t room = (inputs*sizeof(float) + page-1) / page * page;
    // Block reads need a four-byte boundary, as on the device.
    if (inputs > floats || p[1] + (size_t)p[4]*p[3] > p[0] || bytes % 4) return 0;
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
    int ok = survives(count, a, p, w + page);
    memcpy(w + page + span - bytes, weights, bytes);
    ok &= survives(count, a, p, w + page + span - bytes);
    sigaction(SIGSEGV, &before, NULL);
    munmap(w, span + 2*page);
    munmap(x, room + page);
    return ok;
}

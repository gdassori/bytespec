// Run prefetch_lines beside the narrow kernels, and between inaccessible
// pages to catch any load outside the matrix or store outside the sink.
#include "narrow_host.c"

// One launch. A spare group in every dimension exercises the grid guards.
void simulate_prefetch(uint *sink, const uint *p, const uchar *weights, uint groups) {
    grid[0] = groups;
    grid[1] = grid[2] = 1;
    for (group[2] = 0; group[2] < 2; ++group[2])
        for (group[1] = 0; group[1] < 2; ++group[1])
            for (group[0] = 0; group[0] <= groups; ++group[0])
                for (active_lane = 16; active_lane--;) prefetch_lines(sink, p, weights);
}

// A rejected launch must return before it touches either buffer.
void probe_prefetch(const uint *p, uint x, uint y, uint z) {
    group[0] = x;
    group[1] = y;
    group[2] = z;
    grid[0] = grid[1] = grid[2] = 1;
    for (active_lane = 16; active_lane--;) prefetch_lines(NULL, p, NULL);
}

static int prefetch_survives(uint *sink, const uint *p, const uchar *weights, uint groups) {
    if (sigsetjmp(escape, 1)) return 0;
    simulate_prefetch(sink, p, weights, groups);
    return 1;
}

// Place `bytes` of weights between two inaccessible pages, first against
// the lower page and then against the upper one, and the 16*groups sink
// words likewise. The sums of the second launch go to `sums`. Returns 1 if
// no launch faulted and both launches stored the same sums.
int prefetch_guarded(const uint *p, const uchar *weights, size_t bytes, uint groups, uint *sums) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t span = (bytes + page-1) / page * page;
    const size_t words = 16u*(size_t)groups*sizeof(uint), room = (words + page-1) / page * page;
    if (!bytes || !groups) return 0;
    uchar *w = mmap(NULL, span + 2*page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    uchar *s = mmap(NULL, room + 2*page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED || s == MAP_FAILED) return 0;
    if (mprotect(w, page, PROT_NONE) || mprotect(w + page + span, page, PROT_NONE) ||
        mprotect(s, page, PROT_NONE) || mprotect(s + page + room, page, PROT_NONE)) return 0;
    struct sigaction catch = {.sa_handler = on_fault}, before;
    sigemptyset(&catch.sa_mask);
    sigaction(SIGSEGV, &catch, &before);
    uint *low = (uint *)(s + page), *high = (uint *)(s + page + room - words);
    memset(s + page, 0xa5, room);
    memcpy(w + page, weights, bytes);
    int ok = prefetch_survives(low, p, w + page, groups);
    memcpy(sums, low, words);
    memset(s + page, 0x5a, room);
    memcpy(w + page + span - bytes, weights, bytes);
    ok = ok && prefetch_survives(high, p, w + page + span - bytes, groups);
    ok = ok && !memcmp(sums, high, words);
    if (ok) memcpy(sums, high, words);
    sigaction(SIGSEGV, &before, NULL);
    munmap(w, span + 2*page);
    munmap(s, room + 2*page);
    return ok;
}

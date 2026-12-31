// Use the existing lane simulator for triple and the Intel block-read layout.
#include "mat_host.c"

#include "../router.cl"

void simulate_router3(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, router3, NULL);
}

void invalid_router3(const uint *p, uint row, uint z) {
    group[0] = row;
    group[1] = 0;
    group[2] = z;
    grid[0] = 1;
    active_lane = 0;
    router3(NULL, p, NULL);
}

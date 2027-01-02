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

// The recorded grid has one Z group per position. The test adds one more,
// and one more row pair, to exercise the guards.
void simulate_router_wide(float *arena, uint *p, const uchar *weights) {
    grid[0] = 2;
    grid[1] = (p[3] + 3) / 2;
    grid[2] = p[4] + 1;
    for (group[2] = 0; group[2] < grid[2]; ++group[2])
        for (group[1] = 0; group[1] < grid[1]; ++group[1])
            for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
                memset(accumulators, 0, sizeof(accumulators));
                for (active_lane = 16; active_lane--;) {
                    result_index = 0;
                    router_wide(arena, p, weights);
                }
            }
}

// The serial reference: one position with mat0 or mat1.
void simulate_serial(float *arena, uint *p, const uchar *weights) {
    simulate(arena, p, weights, 0);
}

void invalid_router_wide(const uint *p, uint row, uint z) {
    group[0] = row;
    group[1] = 0;
    group[2] = z;
    grid[0] = 1;
    active_lane = 0;
    router_wide(NULL, p, NULL);
}

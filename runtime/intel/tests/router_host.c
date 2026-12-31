// Use the existing lane simulator for triple and the Intel block-read layout.
#include "mat_host.c"

typedef uint uint8 __attribute__((vector_size(32)));
#define ROUTER_WORD(ptr, i) ((ptr)[active_lane + 16*(i)])
#define intel_sub_group_block_read8(ptr) ((uint8){ \
    ROUTER_WORD(ptr, 0), ROUTER_WORD(ptr, 1), ROUTER_WORD(ptr, 2), ROUTER_WORD(ptr, 3), \
    ROUTER_WORD(ptr, 4), ROUTER_WORD(ptr, 5), ROUTER_WORD(ptr, 6), ROUTER_WORD(ptr, 7)})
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

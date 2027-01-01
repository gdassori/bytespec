#include "mat_host.c"

int main(void) {
    enum { blocks = 8192*2, inputs = 3*256, outputs = 3*8192 };
    static uchar w[82*blocks] __attribute__((aligned(64)));
    static float reference[inputs+outputs+1], actual[inputs+outputs+1];
    uint p[16] = {0, inputs, 256, 8192, 3, 66, 2*82, 0, 0, 0, 0, 1};
    uint seed = 12345;
    for (uint i = 0; i < 80*blocks; ++i) {
        seed = seed*1664525u + 1013904223u;
        w[i] = seed >> 24;
    }
    for (uint i = 0; i < blocks; ++i) {
        w[80*blocks+2*i] = i;
        w[80*blocks+2*i+1] = 48 + i%12;
    }
    for (uint i = 0; i < inputs; ++i) reference[i] = (int)(i%113)-56;
    assert(simulate_tile3_planes_block(reference, p, w) == 4096);
    Projection kernels[] = {mixer_s2048, mixer_s4096};
    for (uint k = 0; k < 2; ++k) {
        memcpy(actual, reference, inputs*sizeof(float));
        memset(actual+inputs, 0xff, outputs*sizeof(float));
        const uint reductions = 6;
        grid[0] = outputs / (2*reductions);
        grid[1] = grid[2] = 1;
        for (group[2] = 0; group[2] <= 1; ++group[2])
            for (group[1] = 0; group[1] <= 1; ++group[1])
                for (group[0] = 0; group[0] < grid[0]; ++group[0])
                    for (active_lane = 32; active_lane--;) {
                        if (get_sub_group_local_id() == 15) memset(accumulators, 0, sizeof(accumulators));
                        result_index = 0;
                        kernels[k](actual, p, w);
                        assert(result_index == (group[1] || group[2] ? 0 : reductions));
                    }
        assert(!memcmp(actual, reference, sizeof(actual)));
    }
}

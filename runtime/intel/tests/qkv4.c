#include "mat_host.c"

int main(void) {
    enum { blocks = 12288*16, inputs = 3*2048, outputs = 3*12288,
           x = 17, y = x+inputs+9, length = y+outputs+16 };
    static uchar w[82*blocks] __attribute__((aligned(64)));
    static float reference[length], actual[length];
    uint p[32] = {x, y, 2048, 12288, 3, 66, 16*82, 0, 0, 0, 0, 1};
    uint seed = 12345;
    for (uint i = 0; i < 80*blocks; ++i) {
        seed = seed*1664525u + 1013904223u;
        w[i] = seed >> 24;
    }
    for (uint i = 0; i < blocks; ++i) {
        w[80*blocks+2*i] = i;
        w[80*blocks+2*i+1] = 48 + i%12;
    }
    for (uint i = 0; i < length; ++i) reference[i] = 1234567.0f;
    for (uint i = 0; i < inputs; ++i)
        reference[x+i] = ((int)(i%113)-56) / 113.0f;
    assert(simulate_tile3_planes(reference, p, w) == 6144);
    Projection kernels[] = {qkv4_adjacent, qkv4_striped};
    for (uint k = 0; k < 2; ++k) {
        memcpy(actual, reference, sizeof(actual));
        memset(actual+y, 0xff, outputs*sizeof(float));
        grid[0] = 1536;
        grid[1] = grid[2] = 1;
        for (group[2] = 0; group[2] <= 1; ++group[2])
            for (group[1] = 0; group[1] <= 1; ++group[1])
                for (group[0] = 0; group[0] < grid[0]; ++group[0])
                    for (active_lane = 32; active_lane--;) {
                        if (get_sub_group_local_id() == 15) memset(accumulators, 0, sizeof(accumulators));
                        result_index = 0;
                        kernels[k](actual, p, w);
                        assert(result_index == (group[1] || group[2] ? 0 : 12));
                    }
        assert(!memcmp(actual, reference, sizeof(actual)));
        // Reject malformed descriptors without touching either allocation.
        static const uint invalid[][2] = {{2,2047},{3,12287},{4,4},{5,68},
                                          {6,1311},{7,8},{10,1},{11,2},{13,1}};
        group[0] = group[1] = group[2] = active_lane = 0;
        for (uint i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
            uint field = invalid[i][0], saved = p[field];
            p[field] = invalid[i][1];
            result_index = 0;
            kernels[k](NULL, p, NULL);
            assert(result_index == 0);
            p[field] = saved;
        }
    }
}

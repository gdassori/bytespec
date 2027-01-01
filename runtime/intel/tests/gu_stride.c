#include "mat_host.c"

int main(void) {
    static float ref[33000], out[33000];
    static uchar gate[512*800], up[512*800];
    uint p[32] = {0, 6144, 2048, 512, 3, 67, 528, 8, 31000, 31100, 0, 1, 256, 31400, 800, 255, 18432, [20]=1};
    uint members[24] = {1, 2 | (10 << 8), 3 | (11 << 8) | (19 << 16)};
    for (uint i = 0; i < 6144; ++i) ref[i] = ((int)(i%113)-56)*0.001f;
    for (uint high = 0; high < 2; ++high) {
        const uint pitch = high ? 800 : 528;
        uint seed = 17;
        for (uint i = 0; i < 512*pitch; ++i) {
            seed = seed*1664525u + 1013904223u;
            gate[i] = seed >> 24;
            up[i] = seed >> 16;
            if (high && i%pitch >= 768 && i%2) gate[i] = up[i] = 48 + i%10;
        }
        ref[p[9]] = high ? -1 : 0;
        memset(ref+p[1], 0xff, 2*24*512*sizeof(float));
        memcpy(out, ref, sizeof(ref));
        assert(simulate_reuse_gu2(ref, p, gate, gate, up, up, members) == 6*2*512);
        for (group[2] = 0; group[2] < 12; ++group[2])
            for (group[0] = 0; group[0] < 256; ++group[0]) {
                memset(accumulators, 0, sizeof(accumulators));
                for (active_lane = 16; active_lane--;) {
                    result_index = 0;
                    reuse_gu2_s256(out, p, gate, gate, up, up, members);
                }
            }
        assert(!memcmp(ref, out, sizeof(ref)));
    }
}

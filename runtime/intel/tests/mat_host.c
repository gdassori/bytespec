// Offline simulator for the storage and arithmetic surrounding the vISA
// intrinsic. Only the physical ThinkPad run tests the instruction itself.
#include "../pack.h"
#include <assert.h>
#include <math.h>

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef uint32_t uint;
typedef uint16_t half;
#define BS_MAT_TEST
#define kernel
#define global
#define constant const
#define local static
#define fma fmaf
#define as_char(v) ((int8_t)(v))
#define get_local_id(i) active_lane
#define get_sub_group_local_id() (active_lane % 16)
#define get_sub_group_id() (active_lane / 16)
#define get_group_id(i) group[i]
#define get_num_groups(i) grid[i]
typedef uint uint8 __attribute__((vector_size(32)));
static uint block_reads;
#define BLOCK_WORD(ptr, i) ((ptr)[get_sub_group_local_id() + 16*(i)])
#define intel_sub_group_block_read8(ptr) (++block_reads, (uint8){ \
    BLOCK_WORD(ptr, 0), BLOCK_WORD(ptr, 1), BLOCK_WORD(ptr, 2), BLOCK_WORD(ptr, 3), \
    BLOCK_WORD(ptr, 4), BLOCK_WORD(ptr, 5), BLOCK_WORD(ptr, 6), BLOCK_WORD(ptr, 7)})
// The narrow kernels also read one, four or eight elements per lane, as
// words, bytes or binary16 values. Count those reads separately.
typedef uint uint4 __attribute__((vector_size(16)));
typedef ushort ushort8 __attribute__((vector_size(16)));
// The device needs a four-byte boundary for each of them, bytes included.
static uint narrow_reads, unaligned_reads;
#define NARROW_READ(ptr) (unaligned_reads += (uintptr_t)(ptr) % 4 != 0, ++narrow_reads)
#define intel_sub_group_block_read(ptr) (NARROW_READ(ptr), BLOCK_WORD(ptr, 0))
#define intel_sub_group_block_read_uc(ptr) (NARROW_READ(ptr), BLOCK_WORD(ptr, 0))
#define intel_sub_group_block_read4(ptr) (NARROW_READ(ptr), (uint4){ \
    BLOCK_WORD(ptr, 0), BLOCK_WORD(ptr, 1), BLOCK_WORD(ptr, 2), BLOCK_WORD(ptr, 3)})
#define intel_sub_group_block_read_us8(ptr) (NARROW_READ(ptr), (ushort8){ \
    BLOCK_WORD(ptr, 0), BLOCK_WORD(ptr, 1), BLOCK_WORD(ptr, 2), BLOCK_WORD(ptr, 3), \
    BLOCK_WORD(ptr, 4), BLOCK_WORD(ptr, 5), BLOCK_WORD(ptr, 6), BLOCK_WORD(ptr, 7)})
#define barrier(flags) do { if (filling) return; } while (0)
static uint active_lane, group[3], grid[3], result_index;
static int filling;
// Two compact B3 ranks, up to three members and four independent outputs.
#ifndef BS_ACCUMULATORS
#define BS_ACCUMULATORS (2*3*4)
#endif
static float accumulators[BS_ACCUMULATORS];
static float vload_half(uint i, const half *x);
static float as_float(uint bits) {
    float value;
    memcpy(&value, &bits, 4);
    return value;
}
static uint as_uint(float value) {
    uint bits;
    memcpy(&bits, &value, 4);
    return bits;
}
static float sub_group_reduce_add(float value) {
    assert(result_index < sizeof(accumulators)/sizeof(*accumulators));
    return accumulators[result_index++] += value;
}
#include "../mat.cl"

static float vload_half(uint i, const half *x) {
    return bs_half_load((const uchar *)(x + i));
}

size_t packed_bytes(uint kind, uint width) {
    return packed_row_bytes(kind, width);
}

void pack(uint kind, uint width, uint rows, const uchar *src, uchar *dst) {
    pack_rows(kind, width, rows, src, dst);
}

int repack_signed(const uchar *src, uchar *dst, uint width, size_t rows) {
    return bs_signed_u27_rows(src, dst, width, rows);
}

void unpack_signed_lane(uint lo, uint hi, float *digits) {
    for (uint j = 0; j < 8; ++j) digits[j] = bs_u27_weight3(lo, hi, j, 1);
}

float t3_scale(uint code) {
    return bs_t3_scale(code);
}

typedef void (*Projection)(float *, const uint *, const uchar *);

static void simulate_groups(float *arena, uint *p, const uchar *gate_lo, uint raw,
                            const uchar *gate_hi, const uchar *up_lo, const uchar *up_hi,
                            Projection dense, const uint *members) {
    // Reproduce the fixed compact launch exactly. Other tests add
    // excess groups to exercise the out-of-range guards.
    const uint compact = members && p[20] == 1;
    grid[0] = compact ? p[3] : 2;
    grid[1] = compact ? 1 : (p[3] + 1) / 2;
    grid[2] = compact ? 4*p[4] : p[7] ? p[7] * p[4] : 1;
    for (group[2] = 0; group[2] < grid[2] + !compact; ++group[2])
        for (group[1] = 0; group[1] < grid[1] + !compact; ++group[1])
            for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
                memset(accumulators, 0, sizeof(accumulators));
                if (dense == wide66) {
                    // Publish all 128 lanes to shared storage before replay.
                    // The first 16 repeat their own writes unchanged.
                    filling = 1;
                    for (active_lane = 128; active_lane--;) dense(arena, p, gate_lo);
                    filling = 0;
                }
                // Lane zero consumes the result, so execute it last.
                for (active_lane = 16; active_lane--;) {
                    result_index = 0;
                    if (members && up_lo) reuse_gu(arena, p, gate_lo, gate_hi, up_lo, up_hi, members);
                    else if (members) reuse_down(arena, p, gate_lo, members);
                    else if (dense) dense(arena, p, gate_lo);
                    else if (up_lo) route_gu(arena, p, gate_lo, gate_hi, up_lo, up_hi);
                    else bs_project(arena, p, gate_lo, p[5], raw);
                }
            }
}

void simulate(float *arena, uint *p, const uchar *weights, uint raw) {
    simulate_groups(arena, p, weights, raw, NULL, NULL, NULL, NULL, NULL);
}

void simulate_q8(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, mat8, NULL);
}

void simulate_q8_quad(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, mat8_quad, NULL);
}

void simulate_u27(float *arena, uint *p, const uchar *weights, uint wide) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, wide ? wide66 : dense66, NULL);
}

void simulate_triple(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, triple, NULL);
}

void simulate_dense3(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, dense3, NULL);
}

void simulate_dense3_signed(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, dense3_signed, NULL);
}

static uint simulate_tiles(float *arena, uint *p, const uchar *weights, Projection project, uint batch) {
    // Two SIMD16 subgroups each reduce a pair of rows. Count active
    // subgroups to catch duplicate work in the padded X/Y and Z groups.
    uint active = 0;
    grid[0] = 32;
    grid[1] = ((p[3]+3)/4 + grid[0]-1) / grid[0];
    grid[2] = 1;
    for (group[2] = 0; group[2] <= grid[2]; ++group[2])
        for (group[1] = 0; group[1] <= grid[1]; ++group[1])
            for (group[0] = 0; group[0] < grid[0]; ++group[0])
                for (active_lane = 32; active_lane--;) {
                    if (get_sub_group_local_id() == 15) memset(accumulators, 0, sizeof(accumulators));
                    result_index = 0;
                    project(arena, p, weights);
                    if (!result_index) continue;
                    const uint row = 4*(group[0] + grid[0]*group[1]) + 2*get_sub_group_id();
                    if (group[2] || row >= p[3] || result_index != (row+1 == p[3] ? batch : 2*batch))
                        return UINT32_MAX;
                    if (!get_sub_group_local_id()) ++active;
                }
    return active;
}

uint simulate_tile3(float *arena, uint *p, const uchar *weights) {
    return simulate_tiles(arena, p, weights, tile3, 3);
}

uint simulate_tile3_block(float *arena, uint *p, const uchar *weights) {
    block_reads = 0;
    uint active = simulate_tiles(arena, p, weights, tile3_block, 3);
    // Each full pair executes three reads per block in all 16 lanes.
    // The odd tail uses dense3 and inactive groups must not read at all.
    uint expected = active ? (p[3]/2)*(p[2]/128)*3*16 : 0;
    return block_reads == expected ? active : UINT32_MAX;
}

uint simulate_tile3_signed(float *arena, uint *p, const uchar *weights) {
    return simulate_tiles(arena, p, weights, tile3_signed, 3);
}

uint simulate_tile3_qkv(float *arena, uint *p, const uchar *weights) {
    return simulate_tiles(arena, p, weights, tile3_qkv, 3);
}

uint simulate_tile3_mixer(float *arena, uint *p, const uchar *weights) {
    return simulate_tiles(arena, p, weights, tile3_mixer, 3);
}

uint simulate_tile3_planes_block(float *arena, uint *p, const uchar *weights) {
    block_reads = 0;
    uint active = simulate_tiles(arena, p, weights, tile3_planes_block, 3);
    // Planar odd tails still read one activation tile for the last row.
    return block_reads == active*(p[2]/128)*3*16 ? active : UINT32_MAX;
}

uint simulate_tile3_planes(float *arena, uint *p, const uchar *weights) {
    return simulate_tiles(arena, p, weights, tile3_planes, 3);
}

uint simulate_tile4(float *arena, uint *p, const uchar *weights) {
    return simulate_tiles(arena, p, weights, tile4, 4);
}

void simulate_quad(float *arena, uint *p, const uchar *weights) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, quad, NULL);
}

void simulate_gu(float *arena, uint *p, const uchar *gate_lo, const uchar *gate_hi,
                 const uchar *up_lo, const uchar *up_hi) {
    simulate_groups(arena, p, gate_lo, 0, gate_hi, up_lo, up_hi, NULL, NULL);
}

void simulate_reuse_down(float *arena, uint *p, const uchar *weights, const uint *members) {
    simulate_groups(arena, p, weights, 0, NULL, NULL, NULL, NULL, members);
}

typedef void (*DownKernel)(float *, const uint *, const uchar *, const uint *);

static uint simulate_reuse_grid(float *arena, const uint *p, const uchar *lo, const uchar *hi,
                                const uchar *up_lo, const uchar *up_hi, const uint *members,
                                uint groups_x, DownKernel down, int mode) {
    // Keep launch geometry independent of the descriptor under test.
    grid[0] = groups_x;
    grid[1] = 1;
    grid[2] = 12;
    uint reductions = 0;
    group[1] = 0;
    for (group[2] = 0; group[2] < grid[2]; ++group[2])
        for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
            memset(accumulators, 0, sizeof(accumulators));
            for (active_lane = 16; active_lane--;) {
                result_index = 0;
                if (down) down(arena, p, lo, members);
                else if (mode == 1) reuse_gu2_block(arena, p, lo, hi, up_lo, up_hi, members);
                else if (mode == 2) reuse_gu2_signed(arena, p, lo, hi, up_lo, up_hi, members);
                else reuse_gu2(arena, p, lo, hi, up_lo, up_hi, members);
            }
            // Lane zero consumes one reduction per output row and slot.
            reductions += result_index;
        }
    return reductions;
}

uint simulate_reuse_down2(float *arena, const uint *p, const uchar *weights, const uint *members) {
    return simulate_reuse_grid(arena, p, weights, NULL, NULL, NULL, members, 1024, reuse_down2, 0);
}

uint simulate_reuse_down4(float *arena, const uint *p, const uchar *weights, const uint *members) {
    return simulate_reuse_grid(arena, p, weights, NULL, NULL, NULL, members, 512, reuse_down4, 0);
}

uint simulate_reuse_gu2(float *arena, const uint *p, const uchar *gate_lo, const uchar *gate_hi,
                        const uchar *up_lo, const uchar *up_hi, const uint *members) {
    return simulate_reuse_grid(arena, p, gate_lo, gate_hi, up_lo, up_hi, members, 256, NULL, 0);
}

uint simulate_reuse_gu2_block(float *arena, const uint *p, const uchar *gate_lo, const uchar *gate_hi,
                              const uchar *up_lo, const uchar *up_hi, const uint *members) {
    block_reads = 0;
    uint reductions = simulate_reuse_grid(arena, p, gate_lo, gate_hi, up_lo, up_hi, members, 256, NULL, 1);
    // Four reductions per member; sixteen blocks and sixteen simulated
    // lanes each issue one eight-word read. No reads on rejected groups.
    return block_reads == reductions*64 ? reductions : UINT32_MAX;
}

// The signed kernels read rows recoded by recode_signed.
uint simulate_reuse_gu2_signed(float *arena, const uint *p, const uchar *gate_lo, const uchar *gate_hi,
                               const uchar *up_lo, const uchar *up_hi, const uint *members) {
    return simulate_reuse_grid(arena, p, gate_lo, gate_hi, up_lo, up_hi, members, 256, NULL, 2);
}

uint simulate_reuse_down4_signed(float *arena, const uint *p, const uchar *weights, const uint *members) {
    return simulate_reuse_grid(arena, p, weights, NULL, NULL, NULL, members, 512, reuse_down4_signed, 0);
}

int recode_signed(uint kind, uint width, size_t rows, const uchar *src, uchar *dst) {
    return bs_signed_code_rows(kind, width, rows, src, dst);
}

// Visit every 16-bit ternary or 24-bit five-level lane word in every lane.
// A word made only of valid digits must decode to the same eight weights
// in both layouts. Any other word must be rejected without a write.
// Returns the number of valid words, or zero after the first disagreement.
uint check_signed_words(int pentary) {
    const uint kind = pentary ? 64 : 67, width = pentary ? 128 : 512;
    const uint planes = pentary ? 3 : 2, limit = pentary ? 4 : 2;
    const size_t stride = packed_row_bytes(kind, width);
    // Scales and padding follow the digit planes and must be copied verbatim.
    const size_t codes = 16*planes*(width/128);
    uchar row[136] = {0}, out[136], bad[136], untouched[136];
    if (stride < codes + 2 || stride > sizeof(row)) return 0;
    row[codes] = 0x31;
    row[stride-1] = 0x7c;
    uint valid = 0, pending = 0;
    memset(untouched, 0xa5, sizeof(untouched));
    for (uint word = 0; word < 1u << (8*planes); ++word) {
        int ok = 1;
        for (uint j = 0; j < 8; ++j)
            ok &= (((word >> (2*j)) & 3u) | (((word >> (16+j)) & 1u) << 2)) <= limit;
        if (ok) {
            // Fill the sixteen lanes of block zero with consecutive valid words.
            for (uint k = 0; k < planes; ++k) row[16*k + pending] = (uchar)(word >> (8*k));
            ++valid;
            if (++pending < 16 && word + 1 < 1u << (8*planes)) continue;
        } else {
            memset(bad, 0, sizeof(bad));
            const uint lane = word % 16;
            for (uint k = 0; k < planes; ++k) bad[16*k + lane] = (uchar)(word >> (8*k));
            memcpy(out, untouched, sizeof(out));
            if (bs_signed_code_rows(kind, width, 1, bad, out) || memcmp(out, untouched, sizeof(out)))
                return 0;
            if (word + 1 < 1u << (8*planes)) continue;
        }
        if (!pending) continue;
        if (!bs_signed_code_rows(kind, width, 1, row, out) ||
            memcmp(out + codes, row + codes, stride - codes)) return 0;
        for (active_lane = 0; active_lane < pending; ++active_lane) {
            const uint before = bs_row_codes(row, active_lane, pentary, 0);
            const uint after = bs_row_codes(out, active_lane, pentary, 1);
            for (uint j = 0; j < 8; ++j) {
                const float want = bs_row_weight(before, j, pentary, 0);
                const float got = bs_row_weight(after, j, pentary, 1);
                if (memcmp(&want, &got, 4)) return 0;
            }
        }
        memset(row, 0, 16*planes);
        pending = 0;
    }
    active_lane = 0;
    return valid;
}

void probe_signed_grid(const uint *p, int down, uint x, uint y, uint z) {
    grid[0] = x;
    grid[1] = y;
    grid[2] = z;
    group[0] = group[1] = group[2] = active_lane = 0;
    if (down) reuse_down4_signed(NULL, p, NULL, NULL);
    else reuse_gu2_signed(NULL, p, NULL, NULL, NULL, NULL, NULL);
}

uint simulate_reuse_gu2_wg32(float *arena, const uint *p, const uchar *gate_lo, const uchar *gate_hi,
                             const uchar *up_lo, const uchar *up_hi, const uint *members) {
    grid[0] = 128;
    grid[1] = 1;
    grid[2] = 12;
    uint reductions = 0;
    group[1] = 0;
    for (group[2] = 0; group[2] < grid[2]; ++group[2])
        for (group[0] = 0; group[0] < grid[0]; ++group[0])
            for (active_lane = 32; active_lane--;) {
                if (get_sub_group_local_id() == 15) memset(accumulators, 0, sizeof(accumulators));
                result_index = 0;
                reuse_gu2_wg32(arena, p, gate_lo, gate_hi, up_lo, up_hi, members);
                if (!get_sub_group_local_id()) reductions += result_index;
            }
    return reductions;
}

void probe_gu2_wg32_grid(const uint *p, uint x, uint y, uint z) {
    grid[0] = x;
    grid[1] = y;
    grid[2] = z;
    group[0] = group[1] = group[2] = 0;
    // Both subgroups must reject before any descriptor or arena read.
    active_lane = 0;
    reuse_gu2_wg32(NULL, p, NULL, NULL, NULL, NULL, NULL);
    active_lane = 16;
    reuse_gu2_wg32(NULL, p, NULL, NULL, NULL, NULL, NULL);
}

void probe_gu2_block_grid(const uint *p, uint x, uint y, uint z) {
    grid[0] = x;
    grid[1] = y;
    grid[2] = z;
    group[0] = group[1] = group[2] = active_lane = 0;
    reuse_gu2_block(NULL, p, NULL, NULL, NULL, NULL, NULL);
}

void probe_down2_grid(const uint *p, uint x, uint y, uint z) {
    grid[0] = x;
    grid[1] = y;
    grid[2] = z;
    group[0] = group[1] = group[2] = active_lane = 0;
    reuse_down2(NULL, p, NULL, NULL);
}

void probe_down4_grid(const uint *p, uint x, uint y, uint z) {
    grid[0] = x;
    grid[1] = y;
    grid[2] = z;
    group[0] = group[1] = group[2] = active_lane = 0;
    reuse_down4(NULL, p, NULL, NULL);
}

void probe_gu2_grid(const uint *p, uint x, uint y, uint z) {
    grid[0] = x;
    grid[1] = y;
    grid[2] = z;
    group[0] = group[1] = group[2] = active_lane = 0;
    reuse_gu2(NULL, p, NULL, NULL, NULL, NULL, NULL);
}

uint reuse_stride(uint batch, uint compact, uint groups_z) {
    grid[2] = groups_z;
    return bs_reuse_stride(batch, compact);
}

void simulate_reuse_gu(float *arena, uint *p, const uchar *gate_lo, const uchar *gate_hi,
                       const uchar *up_lo, const uchar *up_hi, const uint *members) {
    simulate_groups(arena, p, gate_lo, 0, gate_hi, up_lo, up_hi, NULL, members);
}

int repack_planes(const uchar *src, uchar *dst, uint width, size_t rows, size_t first, size_t count) {
    return bs_signed_u27_planes(src, dst, width, rows, first, count);
}

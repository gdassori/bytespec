// One frame holds a 2048-element U27_1 token row followed by 16 Q8_0
// n-gram heads. The sparse gathers happen before submission. All
// dequantization and HC replication happen on the device.
static inline int bs_digit(uchar code, uint power) {
    return (int)((((uint)code * power) & 255u) * 3u >> 8) - 1;
}

static inline float bs_token_value(global const uchar *raw, uint i) {
    const uint c = i / 32 % 4, j = i / 4 % 8, k = i % 4;
    const uint b = j < 5 ? 2 + 4*c + k : j < 7 ? 18 + 2*c + j-5 :
                   k < 2 ? 18 + 2*c + k : c/2;
    const uint digit = j < 5 ? j : j < 7 ? k : k < 2 ? 4 : 2*(c%2) + k-2;
    const uint power = digit == 0 ? 1 : digit == 1 ? 3 : digit == 2 ? 9 : digit == 3 ? 27 : 81;
    global const uchar *w = raw + 80u * (i / 128u);
    int value = bs_digit(w[b+2], power);
    value = 3*value + bs_digit(w[b < 2 ? 52+b : 26+b], power);
    value = 3*value + bs_digit(w[b+54], power);
    return (float)value * bs_half_load(w);
}

__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void embed(global float *a, global const uint *p, global const uchar *frames) {
    const uint t = get_group_id(1), i = get_global_id(0);
    global const uchar *raw = frames + 3456u * t;
    const float x = bs_token_value(raw, i);
    for (uint lane_id = 0; lane_id < 4; ++lane_id)
        a[p[0] + (t*4 + lane_id)*2048 + i] = x;

    global const uchar *q = raw + 1280 + 34*(i/32);
    float v = (float)as_char(q[2 + i%32]) * bs_half_load(q);
    a[p[1] + t*2048 + i] = v * as_float(p[2]);
}

// Each HC lane pairs the same normalized token with its own normalized
// residual. Ordinary proposals and cache repair use only the token row.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void mtp_pair(global float *a, global const uint *p, global uchar *frames) {
    local float s[128];
    const uint hc = get_group_id(0), lid = get_local_id(0);
    const float alpha = a[1];
    if (hc >= 4 || get_group_id(1) || get_group_id(2) || !(alpha >= 0.0f && alpha <= 1.0f)) return;
    const uint hidden = p[0] + hc*2048, out = p[1] + hc*4096;
    const float eps = as_float(p[4]);
    float token[16], squares = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        token[j] = bs_token_value(frames, lid + j*128);
        squares += token[j] * token[j];
    }
    const float einv = rsqrt(bs_sum(s, squares) / 2048.0f + eps);
    const float hinv = bs_rms(a + hidden, s, 2048, eps);
    if (alpha == 0.0f) {
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const uint i = lid + j*128;
            a[out + i] = token[j] * einv * a[p[2] + i];
            a[out + 2048 + i] = a[hidden + i] * hinv * a[p[3] + hc*2048 + i];
        }
        return;
    }

    // Only a corrected proposal reads the preceding verified and predicted
    // states. Each lane exclusively owns its stripe of the persistent mean.
    global float *verified = (global float *)(frames + 1280) + hc*2048;
    global float *predicted = verified + 8192;
    global float *bias = predicted + 8192;
    const float vinv = bs_rms(verified, s, 2048, eps);
    const float pinv = bs_rms(predicted, s, 2048, eps);
    float corrected[16];
    squares = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const uint i = lid + j*128;
        a[out + i] = token[j] * einv * a[p[2] + i];
        const float error = verified[i]*vinv - predicted[i]*pinv;
        float mean = error;
        if (alpha != 1.0f) {
            const float old = bias[i];
            mean = old + alpha*(error - old);
        }
        bias[i] = mean;
        corrected[j] = a[hidden + i]*hinv + mean;
        squares += corrected[j] * corrected[j];
    }
    const float cinv = rsqrt(bs_sum(s, squares) / 2048.0f + eps);
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const uint i = lid + j*128;
        a[out + 2048 + i] = corrected[j] * cinv * a[p[3] + hc*2048 + i];
    }
}

// Stage one draft row of a window (GUI-248): its verified state, its
// position and the plain normalization of mtp_pair. The list of
// bs_mtp_prime_rows runs it before the prime commands of each row, in the
// place of the host upload of bs_mtp_step.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void mtp_stage(global float *a, global const uint *p, global const float *states) {
    const uint i = get_global_id(0);
    if (i >= 8192 || get_group_id(1) || get_group_id(2)) return;
    a[p[0] + i] = states[p[1]*8192 + i];
    if (!i) {
        a[0] = (float)p[2];
        a[1] = 0.0f;
    }
}

// op15 has already applied the vocabulary permutation and reduced each tile.
__attribute__((reqd_work_group_size(1, 1, 1)))
kernel void winner(global float *a, global const uint *p) {
    uint base = p[0] + 512 * get_group_id(1);
    float best = -INFINITY, id = INFINITY;
    for (uint i = 0; i < 256; ++i) {
        const float score = a[base + 2*i], token = a[base + 2*i+1];
        if (score > best || (score == best && token < id)) {
            best = score;
            id = token;
        }
    }
    a[base] = best;
    a[base+1] = id;
}

// Streaming read diagnostic over 256 MiB of resident packed weights. Each
// workgroup reads 64 KiB in contiguous 2 KiB stripes. A checksum per lane
// makes every input word observable. No part of this is in a decode list.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void stream_read(global const uint4 *src, global uint *checksums) {
    const uint lane = get_local_id(0);
    const uint base = get_group_id(0) * 4096u + lane;
    uint4 x = 0;
    #pragma unroll 8
    for (uint j=0; j<32; ++j) x ^= src[base+128u*j];
    checksums[get_global_id(0)] = x.s0 ^ x.s1 ^ x.s2 ^ x.s3;
}

// Synthetic launch control. One observable dependency across each barrier.
__attribute__((reqd_work_group_size(1, 1, 1)))
kernel void dispatch_marker(global uint *counter) {
    counter[0] += 1u;
}

// A top-8 block has at most one occurrence of an expert per position.
// Ignore inactive lanes before touching the narrower selector array.
// Only its earliest slot owns matrix work. Keep the original slot numbers
// so each output goes to exactly the location the serial reduction expects.
__attribute__((reqd_work_group_size(32, 1, 1)))
kernel void expert_groups(global const float *a, global const uint *p, global uint *record) {
    const uint slot = get_local_id(0);
    const uint slots = p[2], compact = p[20];
    if (slots != 16 && slots != 24 && slots != 32) return;
    if (compact && (compact != 1 || (slots != 24 && slots != 32))) return;
    // Even inactive lanes must participate in the compact workgroup scan.
    global const float *ids = a + p[0];
    const float id = slot < slots ? ids[slot] : -1.0f;
    uint members = 0, shift = 0;
    if (id >= 0.0f && id < 256.0f && (float)(uint)id == id) {
        for (uint i = 0; i < slots; ++i) {
            if (ids[i] != id) continue;
            if (i < slot || shift == 32) {
                members = 0;
                break;
            }
            members |= (i+1) << shift;
            shift += 8;
        }
        record[slot] = (uint)id;
    } else if (slot < slots) {
        record[slot] = 256;
    }
    global uint *words = record + 32;
    if (!compact) {
        if (slot < slots) words[slot] = members;
        return;
    }

    // Stable compaction keeps the original slot numbers in each word.
    // Nonleaders fill the unused tail in reverse, disjoint from the prefix.
    const uint rank = work_group_scan_exclusive_add((uint)(members != 0));
    if (members) words[rank] = members;
    else if (slot < slots) words[slots-1-(slot-rank)] = 0;
}

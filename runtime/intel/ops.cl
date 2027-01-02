// Qwen4 non-matrix kernels. All offsets are in float elements of a single
// arena. The host supplies an immutable 32-word argument slice per dispatch.
// Workgroup Y selects a token (or an expert slot for the activation pass).
#define BS_OP __attribute__((reqd_work_group_size(128, 1, 1))) kernel void
#define BS_LANE ((uint)get_local_id(0))
#define BS_GROUP ((uint)get_group_id(0))
#define BS_TOKEN ((uint)get_group_id(1))
#define BS_INDEX ((uint)get_global_id(0))

static inline float bs_sigmoid(float x) {
    float z = exp(-fabs(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

// A fixed reduction tree keeps all batch sizes in the same
// summation order. The final fence protects a subsequent reuse of scratch.
static inline float bs_sum(local float *s, float value) {
    const uint i = BS_LANE;
    s[i] = value;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint n = 64; n; n >>= 1) {
        if (i < n) s[i] += s[i + n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float result = s[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return result;
}

static inline float bs_rms(global const float *x, local float *s, uint width, float epsilon) {
    float sum = 0.0f;
    for (uint j = BS_LANE; j < width; j += 128) sum += x[j] * x[j];
    return rsqrt(bs_sum(s, sum) / (float)width + epsilon);
}

// Each group publishes a score and its logical ID. Ties prefer smaller IDs.
static inline void bs_winner(local float *s, float score, uint id) {
    uint i = BS_LANE;
    s[i] = score;
    s[128 + i] = (float)id;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint n = 64; n; n >>= 1) {
        if (i < n && (s[i] < s[i + n] ||
            (s[i] == s[i + n] && s[128 + i] > s[128 + i + n]))) {
            s[i] = s[i + n];
            s[128 + i] = s[128 + i + n];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Hyperconnection normalization, nonlinear rank mixer and gated injection.
BS_OP op0(global float *a, global const uint *p) {
    local float s[128];
    uint d = p[3], offset = (BS_TOKEN * p[4] + BS_GROUP) * d;
    float scale = bs_rms(a + p[0] + offset, s, d, as_float(p[5]));
    for (uint j = BS_LANE; j < d; j += 128)
        a[p[1] + offset + j] = a[p[0] + offset + j] * scale * a[p[2] + BS_GROUP * d + j];
}

BS_OP op1(global float *a, global const uint *p) {
    uint i = BS_INDEX, rank = p[2];
    if (i >= rank) return;
    float x = a[p[0] + BS_TOKEN * p[3] + i] / (float)p[4];
    a[p[1] + BS_TOKEN * rank + i] = x * bs_sigmoid(x);
}

BS_OP op2(global float *a, global const uint *p) {
    uint i = BS_INDEX, d = p[3], count = p[4];
    if (i >= d) return;
    float sum = 0.0f;
    for (uint k = 0; k < count; ++k) {
        uint j = (BS_TOKEN * count + k) * d + i;
        sum += a[p[0] + j] * bs_sigmoid(a[p[1] + j]);
    }
    a[p[2] + BS_TOKEN * d + i] = sum / (float)count;
}

BS_OP op3(global float *a, global const uint *p) {
    uint i = BS_INDEX, d = p[3], count = p[4], rank = p[5];
    if (i >= d * count) return;
    float inject = a[p[2] + BS_TOKEN * (rank + count) + rank + i / d] / (float)count;
    a[p[0] + BS_TOKEN * d * count + i] += 2.0f * bs_sigmoid(inject) * a[p[1] + BS_TOKEN * d + i % d];
}

// Signed block Hadamard. Reorder recurrent value heads before applying signs.
BS_OP op4(global float *a, global const uint *p) {
    local float s[4096];
    uint width = p[2], block = p[3], heads = p[5], groups = p[6];
    uint base = BS_GROUP * block, offset = BS_TOKEN * width;
    for (uint i = BS_LANE; i < block; i += 128) {
        uint j = base + i, src = j;
        if (heads) {
            uint d = width / heads, h = j / d, ratio = heads / groups;
            src = ((h % ratio) * groups + h / ratio) * d + j % d;
        }
        float sign_value = p[4] ? a[p[4] + j] : 1.0f;
        s[i] = a[p[0] + offset + src] * sign_value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 1; step < block; step <<= 1) {
        for (uint i = BS_LANE; i < block / 2; i += 128) {
            uint j = i + (i & ~(step - 1u));
            float x = s[j], y = s[j + step];
            s[j] = x + y;
            s[j + step] = x - y;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float factor = rsqrt((float)block);
    for (uint j = BS_LANE; j < block; j += 128) {
        const uint out = offset + base + j;
        const float value = s[j] * factor;
        // Only an immediately consumed, private projection input can opt in.
        if (p[7]) vstore_half_rte(value, out, (global half *)(a + p[1]));
        else a[p[1] + out] = value;
    }
}

// Stable top-k routing over at most 256 experts. Only lane zero publishes
// IDs and normalizes the selected weights.
BS_OP op5(global float *a, global const uint *p) {
    local float s[512];
    uint n = p[3], k = p[4], start = p[0] + BS_TOKEN * n, out = BS_TOKEN * k;
    for (uint i = BS_LANE; i < n; i += 128) s[256 + i] = a[start + i];
    barrier(CLK_LOCAL_MEM_FENCE);
    float mass = 0.0f, peak = 0.0f;
    for (uint rank = 0; rank < k; ++rank) {
        uint id = BS_LANE;
        float best = id < n ? s[256 + id] : -INFINITY;
        if (id + 128 < n && s[384 + id] > best) {
            best = s[384 + id];
            id += 128;
        }
        bs_winner(s, best, id);
        if (BS_LANE == 0) {
            if (rank == 0) peak = s[0];
            a[p[1] + out + rank] = s[128];
            s[256 + (uint)s[128]] = -INFINITY;
            float weight = exp(s[0] - peak);
            a[p[2] + out + rank] = weight;
            mass += weight;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (BS_LANE == 0)
        for (uint j = 0; j < k; ++j) a[p[2] + out + j] *= as_float(p[5]) / mass;
}

// SwiGLU accepts both separate and concatenated gate/up projections.
BS_OP op6(global float *a, global const uint *p) {
    uint i = BS_INDEX, d = p[3];
    if (i >= d) return;
    uint j = BS_TOKEN * p[4] + i;
    float x = a[p[0] + j];
    a[p[2] + BS_TOKEN * d + i] = x * bs_sigmoid(x) * a[p[1] + j];
}

BS_OP op7(global float *a, global const uint *p) {
    uint i = BS_INDEX, d = p[5], k = p[6];
    if (i >= d) return;
    float sum = 0.0f;
    for (uint j = 0; j < k; ++j)
        sum += a[p[0] + (BS_TOKEN * k + j) * d + i] * a[p[1] + BS_TOKEN * k + j];
    uint out = BS_TOKEN * d + i;
    a[p[4] + out] = sum + a[p[2] + out] * bs_sigmoid(a[p[3] + BS_TOKEN]);
}

// Keep taps-1 rows of committed history plus up to three rejected rows.
// Each lane owns its channels and writes history in chronological order.
// Read same-batch inputs directly from the QKV projection.
// The first input always commits. Keep taps-1 preceding inputs even
// after the remaining R-1 speculative writes have been rejected.
#ifdef BS_VERIFY8
#define BS_ROLLBACK 8u
#else
#define BS_ROLLBACK 4u
#endif
BS_OP op8(global float *a, global const uint *p) {
    local float s[128];
    uint d = p[5], groups = p[6], taps = p[8], channels = (2 * groups + p[7]) * d;
    uint start = (uint)a[0], ring = taps + BS_ROLLBACK - 2u;
    for (uint step = 0; step < p[9]; ++step) {
        uint pos = start + step;
        float v[2] = {0.0f, 0.0f};
        for (uint j = BS_LANE; j < d; j += 128) {
            uint ch = BS_GROUP * d + j;
            float sum = 0.0f;
            for (uint lag = min(taps - 1u, pos); ; --lag) {
                uint at = pos - lag;
                uint src = at < start ? p[3] + (at % ring) * channels
                                      : p[0] + (at - start) * p[1];
                sum += a[src + ch] * a[p[2] + ch * taps + taps - 1u - lag];
                if (!lag) break;
            }
            a[p[3] + (pos % ring) * channels + ch] = a[p[0] + step * p[1] + ch];
            v[j / 128] = sum * bs_sigmoid(sum);
        }
        float scale = 1.0f;
        if (BS_GROUP < 2 * groups)
            scale = rsqrt(bs_sum(s, v[0] * v[0] + v[1] * v[1]) + as_float(p[10]));
        for (uint j = BS_LANE; j < d; j += 128)
            a[p[4] + step * channels + BS_GROUP * d + j] = scale * v[j / 128];
    }
}

// One workgroup updates one value channel. Its four outputs occupy distinct
// slots. The fourth may replace the initial state because the first input
// always commits. The host selects the last committed slot on resumption.
BS_OP op9(global float *a, global const uint *p) {
    local float s[128];
    uint d = p[8], groups = p[9], inner = p[10] * d;
    uint head = BS_GROUP / d, group = head % groups;
    uint previous = (uint)a[1], row = p[6] + BS_GROUP * d;
    float state[2] = {0.0f, 0.0f};
    for (uint j = BS_LANE; j < d; j += 128)
        state[j / 128] = a[row + previous * inner * d + j];
    for (uint step = 0; step < p[11]; ++step) {
        uint control = step * p[3] + head;
        float alpha = a[p[2] + control] + a[p[4] + head];
        float dt = fmax(alpha, 0.0f) + log(1.0f + exp(-fabs(alpha)));
        float decay = exp(a[p[5] + head] * dt);
        float beta = bs_sigmoid(a[p[1] + control]);
        uint src = p[0] + step * (2 * groups * d + inner);
        float key[2] = {0.0f, 0.0f}, query[2] = {0.0f, 0.0f};
        for (uint j = BS_LANE; j < d; j += 128) {
            query[j / 128] = a[src + group * d + j];
            key[j / 128] = a[src + (groups + group) * d + j];
        }
        state[0] *= decay;
        state[1] *= decay;
        float predicted = bs_sum(s, state[0] * key[0] + state[1] * key[1]);
        float residual = beta * (a[src + 2 * groups * d + BS_GROUP] - predicted);
        state[0] += residual * key[0];
        state[1] += residual * key[1];
        float value = bs_sum(s, state[0] * query[0] + state[1] * query[1]) * rsqrt((float)d);
        if (BS_LANE == 0) a[p[7] + step * inner + BS_GROUP] = value;
        uint next = (previous + step + 1u) % BS_ROLLBACK;
        for (uint j = BS_LANE; j < d; j += 128)
            a[row + next * inner * d + j] = state[j / 128];
    }
}

// B3/B4 delta. Each lane owns the same column in eight stripes.
// Preserve op9's 128-element reduction tree. Its products round before
// the shared-memory reduction, so keep them separate from the first adds.
#ifdef __OPENCL_C_VERSION__
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF
#endif
static inline float bs_delta_dot(const float *state, const float *x) {
    float v[8];
    for (uint i = 0; i < 8; ++i) v[i] = state[i] * x[i] + 0.0f;
    for (uint i = 0; i < 4; ++i) v[i] += v[i + 4];
    v[0] += v[2];
    v[1] += v[3];
    float sum = v[0] + v[1];
    sum += intel_sub_group_shuffle_xor(sum, 8u);
    sum += intel_sub_group_shuffle_xor(sum, 4u);
    sum += intel_sub_group_shuffle_xor(sum, 2u);
    sum += intel_sub_group_shuffle_xor(sum, 1u);
    return intel_sub_group_shuffle(sum, 0u);
}
#ifdef __OPENCL_C_VERSION__
#pragma OPENCL FP_CONTRACT ON
#endif

static inline __attribute__((always_inline)) void bs_delta16(global float *a, global const uint *p, uint steps,
                                                            const uint limit) {
    const uint d = p[8], groups = p[9], inner = p[10] * d, channel = BS_GROUP;
    const uint stride = p[3];
    if (d != 128 || groups != 16 || p[10] != 32 || steps < 3 || steps > limit ||
        (stride != 32 && stride != 64) || channel >= inner || BS_TOKEN || get_group_id(2)) return;
    const uint head = channel / d, group = head % groups;
    const uint previous = (uint)a[1], row = p[6] + channel * d + BS_LANE;
    float state[8];
    for (uint i = 0; i < 8; ++i)
        state[i] = a[row + previous * inner * d + 16*i];
    for (uint step = 0; step < steps; ++step) {
        const uint control = step * stride + head;
        const float alpha = a[p[2] + control] + a[p[4] + head];
        const float dt = fmax(alpha, 0.0f) + log(1.0f + exp(-fabs(alpha)));
        const float decay = exp(a[p[5] + head] * dt);
        const float beta = bs_sigmoid(a[p[1] + control]);
        const uint src = p[0] + step * (2 * groups * d + inner);
        float key[8], query[8];
        for (uint i = 0; i < 8; ++i) {
            const uint j = BS_LANE + 16*i;
            query[i] = a[src + group * d + j];
            key[i] = a[src + (groups + group) * d + j];
            state[i] *= decay;
        }
        const float predicted = bs_delta_dot(state, key);
        const float residual = beta * (a[src + 2 * groups * d + channel] - predicted);
        for (uint i = 0; i < 8; ++i) state[i] += residual * key[i];
        const float value = bs_delta_dot(state, query) * rsqrt((float)d);
        if (BS_LANE == 0) a[p[7] + step * inner + channel] = value;
        // The fourth step replaces the initial snapshot. At least one
        // step commits, so only the four new snapshots can be resumed.
        const uint next = (previous + step + 1u) % BS_ROLLBACK;
        for (uint i = 0; i < 8; ++i)
            a[row + next * inner * d + 16*i] = state[i];
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void delta16(global float *a, global const uint *p) {
    bs_delta16(a, p, p[11], 4);
}

// Keep the variable-width control available for a matched crossover.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void delta16_b3(global float *a, global const uint *p) {
    if (p[11] != 3) return;
    bs_delta16(a, p, 3, 4);
}

// Opt-in candidate for a prompt window of up to 16 positions, which all
// commit. The steps run in order and rotate through the four slots, so the
// slots end with the last four states, as after narrower windows.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
kernel void delta16_wide(global float *a, global const uint *p) {
    bs_delta16(a, p, p[11], 16);
}

BS_OP op10(global float *a, global const uint *p) {
    local float s[128];
    uint d = p[5], start = (BS_TOKEN * p[6] + BS_GROUP) * d;
    float inv = bs_rms(a + p[0] + start, s, d, as_float(p[7]));
    for (uint j = BS_LANE; j < d; j += 128) {
        float z = a[p[1] + BS_TOKEN * p[2] + BS_GROUP * d + j];
        a[p[4] + start + j] = a[p[0] + start + j] * inv * a[p[3] + j] * bs_sigmoid(z);
    }
}

// Cache base pointers always use FP32 arena offsets. The index counts
// logical K/V elements, including the time and head dimensions.
static inline void bs_kv_store(global float *base, uint i, float value, uint compact) {
    if (compact) vstore_half_rte(value, i, (global half *)base);
    else base[i] = value;
}

static inline float bs_kv_load(global const float *base, uint i, uint compact) {
    return compact ? vload_half(i, (global const half *)base) : base[i];
}

// Split-half text RoPE and KV append. Each Q projection includes its gate.
static inline void bs_rope_append(global float *a, global const uint *p, local float *s, uint g) {
    uint d = p[8], heads = p[9], kv = p[10], pairs = p[11] / 2;
    uint pos = (uint)a[0] + BS_TOKEN;
    bool query = g < heads;
    uint src = query ? p[0] + (BS_TOKEN * heads + g) * 2 * d
                     : p[1] + (BS_TOKEN * kv + g - heads) * d;
    uint gain = query ? p[3] : p[4];
    global float *dest = a + (query ? p[5] : p[6]);
    uint row = (query ? BS_TOKEN * heads + g : pos * kv + g - heads) * d;
    uint compact = !query && p[14];
    float inv = bs_rms(a + src, s, d, as_float(p[13]));
    for (uint j = BS_LANE; j < pairs; j += 128) {
        float angle = (float)pos * pow(as_float(p[12]), -(float)j / (float)pairs);
        float c = cos(angle), sn = sin(angle);
        float x = a[src + j] * inv * a[gain + j];
        float y = a[src + j + pairs] * inv * a[gain + j + pairs];
        bs_kv_store(dest, row + j, x * c - y * sn, compact);
        bs_kv_store(dest, row + j + pairs, x * sn + y * c, compact);
    }
    for (uint j = p[11] + BS_LANE; j < d; j += 128)
        bs_kv_store(dest, row + j, a[src + j] * inv * a[gain + j], compact);
    if (!query) {
        uint vsrc = p[2] + (BS_TOKEN * kv + g - heads) * d;
        for (uint j = BS_LANE; j < d; j += 128)
            bs_kv_store(a + p[7], row + j, a[vsrc + j], compact);
    }
}

BS_OP op11(global float *a, global const uint *p) {
    local float s[128];
    bs_rope_append(a, p, s, BS_GROUP);
}

// Repair only the persisted draft keys and values, using the same arithmetic.
BS_OP mtp_kv_prime(global float *a, global const uint *p) {
    local float s[128];
    if (BS_GROUP >= p[10]) return;
    bs_rope_append(a, p, s, BS_GROUP + p[9]);
}

// Lanes stripe the visible positions. Up to 128 positions each lane owns
// at most one, which keeps the 65-slot summation order bit for bit. The host
// limits context to BS_CONTEXT slots, and dense attention needs no selection.
#define BS_CONTEXT 2048
BS_OP op12(global float *a, global const uint *p) {
    local float s[129 + BS_CONTEXT];
    uint d = p[5], heads = p[6], kv = p[7];
    uint group = BS_GROUP / (heads / kv), count = (uint)a[0] + BS_TOKEN + 1u;
    uint start = (BS_TOKEN * heads + BS_GROUP) * d;
    if (count > BS_CONTEXT) return;
    for (uint i = BS_LANE; i < count; i += 128) {
        uint k = (i * kv + group) * d;
        float score = 0.0f;
        for (uint j = 0; j < d; ++j)
            score += a[p[0] + start + j] * bs_kv_load(a + p[2], k + j, p[8]);
        s[129 + i] = score * rsqrt((float)d);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (BS_LANE == 0) {
        float peak = s[129];
        for (uint j = 1; j < count; ++j) peak = fmax(peak, s[129 + j]);
        s[128] = peak;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float weight = 0.0f;
    for (uint i = BS_LANE; i < count; i += 128) {
        s[129 + i] = exp(s[129 + i] - s[128]);
        weight += s[129 + i];
    }
    float mass = bs_sum(s, weight);
    for (uint i = BS_LANE; i < count; i += 128) s[129 + i] /= mass;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = BS_LANE; j < d; j += 128) {
        float value = 0.0f;
        for (uint i = 0; i < count; ++i)
            value += s[129 + i] * bs_kv_load(a + p[3], (i * kv + group) * d + j, p[8]);
        a[p[4] + start + j] = value * bs_sigmoid(a[p[1] + 2 * start + d + j]);
    }
}

// PLE gating and time-major history. An uncommitted row is overwritten
// before any later query can read it.
BS_OP op13(global float *a, global const uint *p) {
    local float s[128];
    uint d = p[7], n = d * p[8], offset = BS_TOKEN * n + BS_GROUP * d;
    uint key = p[0] + offset, query = p[1] + offset;
    float eps = as_float(p[9]);
    float k = bs_rms(a + key, s, d, eps);
    float q = bs_rms(a + query, s, d, eps);
    float sum = 0.0f;
    for (uint j = BS_LANE; j < d; j += 128)
        sum += a[key + j] * k * a[p[3] + BS_GROUP * d + j] * a[query + j] * q * a[p[4] + BS_GROUP * d + j];
    float score = bs_sum(s, sum) * rsqrt((float)d);
    float factor = bs_sigmoid(sign(score) * sqrt(fmax(fabs(score), 1e-6f)));
    uint gated = p[5] + offset;
    float squares = 0.0f;
    for (uint j = BS_LANE; j < d; j += 128) {
        float v = factor * a[p[2] + BS_TOKEN * d + j];
        a[gated + j] = v;
        squares += v * v;
    }
    float scale = rsqrt(bs_sum(s, squares) / (float)d + eps);
    uint row = ((uint)a[0] + BS_TOKEN) * n + BS_GROUP * d;
    for (uint j = BS_LANE; j < d; j += 128)
        a[p[6] + row + j] = a[gated + j] * scale * a[p[10] + BS_GROUP * d + j];
}

BS_OP op14(global float *a, global const uint *p) {
    uint i = BS_INDEX, n = p[4], taps = p[5], order = p[6], pos = (uint)a[0] + BS_TOKEN;
    if (i >= n) return;
    float v = 0.0f;
    for (uint j = 0; j < taps && j * order <= pos; ++j)
        v += a[p[2] + (pos - j * order) * n + i] * a[p[3] + i * taps + taps - 1 - j];
    a[p[0] + BS_TOKEN * n + i] += a[p[1] + BS_TOKEN * n + i] + v * bs_sigmoid(v);
}

// Scan in logical ID order. Only the draft head sets p[6] to omit the
// low physical tier. A nonfinite score invalidates the whole selected tile.
BS_OP op15(global float *a, global const uint *p) {
    local float s[256];
    uint count = p[4], hi = p[5], tiles = (uint)get_num_groups(0);
    float value = -INFINITY;
    uint id = 0xffffffffu;
    for (uint i = BS_INDEX; i < count; i += tiles * 128) {
        uint row = (uint)a[p[2] + i];
        if (p[6] == 1u && row >= hi) continue;
        float score = row < hi ? a[p[0] + BS_TOKEN * hi + row]
                               : a[p[1] + BS_TOKEN * (count - hi) + row - hi];
        if (!isfinite(score)) { value = INFINITY; break; }
        if (score > value) { value = score; id = i; }
    }
    bs_winner(s, value, id);
    if (BS_LANE == 0) {
        uint j = p[3] + 2 * (BS_TOKEN * tiles + BS_GROUP);
        a[j] = s[0];
        a[j + 1] = s[128];
    }
}

#undef BS_CONTEXT
#undef BS_INDEX
#undef BS_TOKEN
#undef BS_GROUP
#undef BS_LANE
#undef BS_OP

// A workgroup owns one head. Preserve raw convolution inputs in a position
// ring, leaving one extra row for the possible second (uncommitted) token.
// A rejection changes only the host cursor; the next call overwrites that row.
void convolve() {
    uint d = p[5], groups = p[6], heads = p[7], taps = p[8];
    uint channels = (2u * groups + heads) * d;
    uint start = uint(a[0]);
    for (uint step = 0u; step < p[9]; ++step) {
        uint pos = start + step;
        vec2 v = vec2(0.0);
        for (uint j = lane; j < d; j += 128u) {
            uint ch = g * d + j;
            float sum = 0.0;
            // Read both current-batch inputs from the projection, never a
            // pending storage write. The taps are oldest first.
            for (uint lag = min(taps - 1u, pos); ; --lag) {
                uint at = pos - lag;
                uint src = at < start ? p[3] + (at % (taps + 1u)) * channels
                                      : p[0] + (at - start) * p[1];
                sum += a[src + ch] * a[p[2] + ch * taps + taps - 1u - lag];
                if (lag == 0u) break;
            }
            a[p[3] + (pos % (taps + 1u)) * channels + ch] = a[p[0] + step * p[1] + ch];
            v[j / 128u] = sum * sigmoid(sum);
        }
        float factor = 1.0;
        if (g < 2u * groups) factor = inversesqrt(total(dot(v, v)) + uintBitsToFloat(p[10]));
        for (uint j = lane; j < d; j += 128u)
            a[p[4] + step * channels + g * d + j] = factor * v[j / 128u];
    }
}

// One value channel per workgroup, at most 256 components in its memory
// row. Keep the first update in registers while evaluating a second step.
// The committed row remains untouched; the host publishes one of two slots.
void delta() {
    uint d = p[8], groups = p[9], heads = p[10];
    uint head = g / d, group = head % groups, inner = heads * d;
    uint previous = uint(a[1]);
    uint row = p[6] + g * d;
    vec2 state = vec2(0.0);
    for (uint j = lane; j < d; j += 128u)
        state[j / 128u] = a[row + previous * inner * d + j];
    for (uint step = 0u; step < p[11]; ++step) {
        uint control = step * p[3] + head;
        float alpha = a[p[2] + control] + a[p[4] + head];
        float dt = max(alpha, 0.0) + log(1.0 + exp(-abs(alpha)));
        float decay = exp(a[p[5] + head] * dt);
        float beta = sigmoid(a[p[1] + control]);
        uint src = p[0] + step * (2u * groups * d + inner);
        vec2 key = vec2(0.0), query = vec2(0.0);
        for (uint j = lane; j < d; j += 128u) {
            query[j / 128u] = a[src + group * d + j];
            key[j / 128u] = a[src + (groups + group) * d + j];
        }
        state *= decay;
        float prediction = total(dot(state, key));
        float value = a[src + 2u * groups * d + g];
        state += beta * (value - prediction) * key;
        float result = total(dot(state, query)) * inversesqrt(float(d));
        if (lane == 0u) a[p[7] + step * inner + g] = result;
        uint slot = (previous + step + 1u) % 3u;
        for (uint j = lane; j < d; j += 128u)
            a[row + slot * inner * d + j] = state[j / 128u];
    }
}

void gate() {
    uint d = p[5], start = (t * p[6] + g) * d;
    float inv = rms(p[0] + start, d, uintBitsToFloat(p[7]));
    for (uint j = lane; j < d; j += 128u) {
        float z = a[p[1] + t * p[2] + g * d + j];
        a[p[4] + start + j] = a[p[0] + start + j] * inv * a[p[3] + j] * sigmoid(z);
    }
}

// Normalize each Q/K head, rotate the split-half prefix, and append K and
// unrotated V. Q projections interleave a gate vector after each query.
void rotate() {
    uint d = p[8], heads = p[9], kv = p[10], pairs = p[11] / 2u;
    uint pos = uint(a[0]) + t;
    bool query = g < heads;
    uint src = query ? p[0] + (t * heads + g) * 2u * d
                     : p[1] + (t * kv + g - heads) * d;
    uint gain = query ? p[3] : p[4];
    uint dest = query ? p[5] + (t * heads + g) * d
                      : p[6] + (pos * kv + g - heads) * d;
    float inv = rms(src, d, uintBitsToFloat(p[13]));
    for (uint j = lane; j < pairs; j += 128u) {
        float angle = float(pos) * pow(uintBitsToFloat(p[12]), -float(j) / float(pairs));
        float c = cos(angle), sn = sin(angle);
        float x = a[src + j] * inv * a[gain + j];
        float y = a[src + j + pairs] * inv * a[gain + j + pairs];
        a[dest + j] = x * c - y * sn;
        a[dest + j + pairs] = x * sn + y * c;
    }
    for (uint j = p[11] + lane; j < d; j += 128u)
        a[dest + j] = a[src + j] * inv * a[gain + j];
    if (!query) {
        uint vsrc = p[2] + (t * kv + g - heads) * d;
        uint vdest = p[7] + (pos * kv + g - heads) * d;
        for (uint j = lane; j < d; j += 128u) a[vdest + j] = a[vsrc + j];
    }
}

// Each lane scores one visible position, bounded by the 65-position text
// protocol. Token zero cannot see the candidate even when both are cached.
void attention() {
    uint d = p[5], heads = p[6], kv = p[7];
    uint group = g / (heads / kv);
    uint count = uint(a[0]) + t + 1u;
    uint start = (t * heads + g) * d;
    if (lane < count) {
        uint k = p[2] + (lane * kv + group) * d;
        float score = 0.0;
        for (uint j = 0u; j < d; ++j) score += a[p[0] + start + j] * a[k + j];
        s[128u + lane] = score * inversesqrt(float(d));
    }
    barrier();
    if (lane == 0u) {
        float peak = s[128];
        for (uint j = 1u; j < count; ++j) peak = max(peak, s[128u + j]);
        s[256] = peak;
    }
    barrier();
    float weight = lane < count ? exp(s[128u + lane] - s[256]) : 0.0;
    float mass = total(weight);
    if (lane < count) s[128u + lane] = weight / mass;
    barrier();
    for (uint j = lane; j < d; j += 128u) {
        float y = 0.0;
        for (uint i = 0u; i < count; ++i)
            y += s[128u + i] * a[p[3] + (i * kv + group) * d + j];
        a[p[4] + start + j] = y * sigmoid(a[p[1] + 2u * start + d + j]);
    }
}

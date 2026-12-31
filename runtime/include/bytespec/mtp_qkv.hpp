#pragma once

#include "bytespec/qwen4_config.hpp"

#include <span>
#include <vector>

namespace bytespec {

// The model mapping must outlive these packed views. The small RMS weights
// are owned, so copying this binding does not invalidate their storage.
struct MtpQkvWeights {
    std::span<const std::byte> q, k, v;
    std::vector<float> q_norm, k_norm;
};

struct MtpQkv {
    // All arrays are head-major, before RoPE and cache updates.
    std::vector<float> q, k, v, raw_gate;
};

MtpQkvWeights bind_mtp_qkv(const ModelFile& model, const Qwen4Config& config);
MtpQkvWeights bind_mtp_qkv(const ModelFile&&, const Qwen4Config&) = delete;

// Qwen4 packs a query and a raw output gate consecutively for each head.
// Only Q and K are RMS-normalized. This is a scalar CPU reference boundary,
// not the full attention layer or a claim of bitwise accelerator parity.
MtpQkv mtp_qkv(const Qwen4Config& config, const MtpQkvWeights& weights,
               std::span<const float> mixed);

} // namespace bytespec

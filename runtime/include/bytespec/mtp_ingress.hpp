#pragma once
#include "bytespec/gguf.hpp"
#include "bytespec/qwen4_config.hpp"
#include <span>
#include <vector>

namespace bytespec {
// The caller supplies the pre-head HC residual, not a mixed final embedding.
// Returns [hc, embedding] in lane-major order. No attention, cache or logits.
std::vector<float> mtp_ingress(const ModelFile&, const Qwen4Config&,
                              std::uint32_t token, std::span<const float> hidden,
                              bool dense_reference=false);
std::vector<float> token_embedding(const ModelFile&, const Qwen4Config&, std::uint32_t token);
}

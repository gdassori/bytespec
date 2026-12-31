#pragma once

#include "bytespec/qwen4_config.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace bytespec {

// One token after the FFN HC mixer, before residual injection. Also valid for
// the NextN block, which has its own routed and shared expert weights.
std::vector<float> target_ffn(const ModelFile& model, const Qwen4Config& config,
                              std::uint32_t layer, std::span<const float> mixed);

// Route independently and evaluate common experts in a single projection pass.
std::array<std::vector<float>, 2> target_ffn_pair(
    const ModelFile& model, const Qwen4Config& config, std::uint32_t layer,
    std::span<const float> x0, std::span<const float> x1);

// Checked host bindings shared by the scalar and Vulkan implementations.
struct ExpertSlot {
    bool high;
    std::size_t local, count;
};
std::vector<ExpertSlot> expert_slots(const ModelFile&, const std::string& prefix,
                                     bool down, std::size_t count);
float expert_scale(const ModelFile&);
struct PleGeometry { std::uint32_t order, kernel; };
PleGeometry ple_geometry(const ModelFile&);
std::vector<float> ple_embedding(const ModelFile&, const ModelFile&, const Qwen4Config&,
                                 std::span<const std::uint32_t> tokens);

struct PleState {
    // Normalized gated values in time-major order, oldest token first.
    std::vector<float> history;
    const ModelFile* model = nullptr;
    const ModelFile* table = nullptr;
    std::uint32_t layer = 0;
};

// Apply once before the attention HC mixer of the PLE layer. tokens ends with
// the current token and includes its available predecessors. The lookup table
// may reside in a second GGUF. Keep a separate state per decoding sequence.
std::vector<float> target_ple(const ModelFile& model, const ModelFile& table,
                              const Qwen4Config& config, std::uint32_t layer,
                              std::span<const std::uint32_t> tokens,
                              std::span<const float> hidden, PleState& state);

} // namespace bytespec

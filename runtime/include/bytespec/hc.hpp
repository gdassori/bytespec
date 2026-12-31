#pragma once

#include "bytespec/qwen4_config.hpp"

#include <array>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace bytespec {

// Borrowed, contiguous GGUF rows. The caller keeps the storage alive and
// supplies weights in the basis of the activations (no implicit rotation).
struct HcMatrix {
    std::uint32_t type;
    std::size_t columns, rows;
    std::span<const std::byte> data;
    // The decoder supplies a bound kernel for signed/rotated checkpoints.
    std::function<void(std::span<const float>,std::span<float>)> apply{};
    std::function<void(std::span<const float>,std::span<const float>,
                       std::span<float>,std::span<float>)> apply_pair{};
};

struct HcWeights {
    std::span<const float> norm; // Lane-major folded gamma, [hc, embedding].
    HcMatrix down, up;
};

struct HcMix {
    std::vector<float> mixed;     // Input to the attention or FFN block.
    std::vector<float> injection; // One raw pre-sigmoid value per lane.
};

// Single-token residuals have shape [hc, embedding]. The merged down matrix
// has hc_rank rows followed by hc injection rows, each spanning all lanes.
HcMix hc_mix(const Qwen4Config& config, const HcWeights& weights,
             std::span<const float> residual);

std::array<HcMix,2> hc_pair(const Qwen4Config& config, const HcWeights& weights,
                            std::span<const float> first, std::span<const float> second,
                            bool with_injection=true);

// Scatter a block result into a fresh residual, preserving the incoming lanes.
std::vector<float> hc_combine(std::span<const float> residual,
                              std::span<const float> block,
                              std::span<const float> injection);

// The final HC head has exactly hc_rank down rows and no injection branch.
std::vector<float> hc_head(const Qwen4Config& config, const HcWeights& weights,
                           std::span<const float> residual);

} // namespace bytespec

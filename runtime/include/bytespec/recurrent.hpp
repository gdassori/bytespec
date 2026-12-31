#pragma once

#include "bytespec/qwen4_config.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace bytespec {

// One sequence and one recurrent target layer. Copy by value to checkpoint
// both the convolution history and the delta memory before speculative work.
// The mapped model must outlive every checkpoint made with it.
struct RecurrentState {
    RecurrentState() = default;

private:
    const ModelFile* model_ = nullptr;
    std::uint32_t layer_ = 0;
    std::vector<float> history_;  // Time-major raw QKV, oldest token first.
    std::vector<float> memory_;   // [value head, value channel, key channel].

    template<std::size_t N>
    static std::array<std::vector<float>, N> advance(
        const ModelFile&, const Qwen4Config&, std::uint32_t,
        const std::array<std::span<const float>, N>&, const std::array<RecurrentState*, N>&);

    friend std::array<std::vector<float>, 2> recurrent_pair(
        const ModelFile&, const Qwen4Config&, std::uint32_t, std::span<const float>,
        std::span<const float>, RecurrentState&, RecurrentState&);
    friend std::vector<float> recurrent_step(const ModelFile&, const Qwen4Config&,
                                              std::uint32_t, std::span<const float>,
                                              RecurrentState&);
};

// Consume one HC-mixed token. A failed step leaves the checkpoint unchanged.
std::vector<float> recurrent_step(const ModelFile& model, const Qwen4Config& config,
                                  std::uint32_t layer, std::span<const float> mixed,
                                  RecurrentState& state);

// Advance current by x0 and write the checkpoint after x0, x1 to proposed.
// The checkpoints must be distinct. Both remain unchanged on failure.
std::array<std::vector<float>, 2> recurrent_pair(
    const ModelFile& model, const Qwen4Config& config, std::uint32_t layer,
    std::span<const float> x0, std::span<const float> x1,
    RecurrentState& current, RecurrentState& proposed);

} // namespace bytespec

#pragma once

#include "bytespec/qwen4_config.hpp"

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

    friend std::vector<float> recurrent_step(const ModelFile&, const Qwen4Config&,
                                              std::uint32_t, std::span<const float>,
                                              RecurrentState&);
};

// Consume one HC-mixed token. A failed step leaves the checkpoint unchanged.
std::vector<float> recurrent_step(const ModelFile& model, const Qwen4Config& config,
                                  std::uint32_t layer, std::span<const float> mixed,
                                  RecurrentState& state);

} // namespace bytespec

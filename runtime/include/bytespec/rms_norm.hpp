#pragma once

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

// Weighted RMS normalization over one token. The caller supplies the gamma
// in the activation basis and the model's epsilon; no implicit weight folding.
inline std::vector<float> rms_norm(std::span<const float> input,
                                  std::span<const float> gamma,
                                  double epsilon) {
    if (input.empty() || input.size() != gamma.size() ||
        !std::isfinite(epsilon) || epsilon <= 0.0)
        throw std::invalid_argument("Invalid RMS normalization geometry or epsilon");
    double squares = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double x = input[i];
        if (!std::isfinite(x) || !std::isfinite(gamma[i]))
            throw std::invalid_argument("Nonfinite RMS normalization input or gamma");
        squares += x * x;
    }
    // FP64 accumulation avoids FP32 overflow and preserves subnormal squares.
    const double denominator = std::sqrt(squares / static_cast<double>(input.size()) + epsilon);
    std::vector<float> result(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double y = (static_cast<double>(input[i]) / denominator) * gamma[i];
        if (!std::isfinite(y) || std::abs(y) > std::numeric_limits<float>::max())
            throw std::overflow_error("RMS normalization result exceeds FP32 range");
        result[i] = static_cast<float>(y);
    }
    return result;
}

} // namespace bytespec

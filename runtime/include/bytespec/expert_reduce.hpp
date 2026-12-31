#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

// Reduce dispatched expert outputs in expert-major order. Routing weights are
// supplied by the caller; no normalization or expert selection is performed.
inline std::vector<float> reduce_expert_outputs(std::span<const float> weights,
                                                std::span<const float> outputs,
                                                std::size_t width) {
    if (weights.empty() || width == 0 || outputs.size() % width != 0 ||
        outputs.size() / width != weights.size())
        throw std::invalid_argument("Invalid expert output geometry");
    for (float weight : weights) {
        if (!std::isfinite(weight) || weight < 0)
            throw std::invalid_argument("Invalid expert routing weight");
    }
    for (float value : outputs) {
        if (!std::isfinite(value))
            throw std::invalid_argument("Nonfinite expert output");
    }
    std::vector<float> result(width);
    for (std::size_t channel = 0; channel < width; ++channel) {
        double sum = 0;
        double correction = 0;
        for (std::size_t expert = 0; expert < weights.size(); ++expert) {
            const double term = static_cast<double>(weights[expert]) *
                                outputs[expert * width + channel];
            const double next = sum + term;
            correction += std::abs(sum) >= std::abs(term)
                ? (sum - next) + term : (term - next) + sum;
            sum = next;
        }
        const double value = sum + correction;
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::overflow_error("Expert reduction exceeds float range");
        result[channel] = static_cast<float>(value);
    }
    return result;
}

} // namespace bytespec

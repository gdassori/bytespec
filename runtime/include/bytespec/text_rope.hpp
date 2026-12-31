#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

enum class RotaryPairing { adjacent, split_half };

// Scalar single-position text RoPE over head-major input. The caller must
// establish the trained model's rotary offset, pairing, base and scaling.
// This reference does not implement multi-axis or compressed-cache positions.
inline std::vector<float> text_rope(std::span<const float> input,
    std::size_t head_width, std::size_t offset, std::size_t rotary_width,
    std::uint32_t position, double base, RotaryPairing pairing) {
    if (!head_width || input.empty() || input.size() % head_width ||
        !rotary_width || rotary_width % 2 || offset > head_width ||
        rotary_width > head_width - offset || !std::isfinite(base) || base < 1.0 ||
        (pairing != RotaryPairing::adjacent && pairing != RotaryPairing::split_half))
        throw std::invalid_argument("Invalid text RoPE geometry or base");
    for (float value : input)
        if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite text RoPE input");
    std::vector<float> result(input.begin(), input.end());
    if (!position) return result;
    const auto pairs = rotary_width / 2;
    const auto limit = static_cast<double>(std::numeric_limits<float>::max());
    for (std::size_t j = 0; j < pairs; ++j) {
        const double exponent = -static_cast<double>(j) / static_cast<double>(pairs);
        const double angle = static_cast<double>(position) * std::pow(base, exponent);
        const double c = std::cos(angle), s = std::sin(angle);
        const auto first = pairing == RotaryPairing::adjacent ? 2*j : j;
        const auto second = pairing == RotaryPairing::adjacent ? first+1 : j+pairs;
        for (std::size_t head = 0; head < input.size(); head += head_width) {
            const auto a = head + offset + first, b = head + offset + second;
            const double x = input[a], y = input[b];
            const double u = x*c - y*s, v = x*s + y*c;
            if (!std::isfinite(u) || !std::isfinite(v) || std::abs(u) > limit || std::abs(v) > limit)
                throw std::overflow_error("Text RoPE output exceeds float range");
            result[a] = static_cast<float>(u);
            result[b] = static_cast<float>(v);
        }
    }
    return result;
}

} // namespace bytespec

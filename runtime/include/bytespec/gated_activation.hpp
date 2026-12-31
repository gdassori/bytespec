#pragma once

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {
namespace detail {

inline double stable_sigmoid(double x) {
    const double e = std::exp(-std::abs(x));
    return x >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

template<bool Silu>
std::vector<float> gate_values(std::span<const float> gate, std::span<const float> values) {
    if (gate.empty() || gate.size() != values.size())
        throw std::invalid_argument("Invalid gated activation geometry");
    std::vector<float> result;
    result.reserve(gate.size());
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const double g = gate[i];
        const double v = values[i];
        if (!std::isfinite(g) || !std::isfinite(v))
            throw std::invalid_argument("Nonfinite gated activation input");
        const double factor = stable_sigmoid(g) * (Silu ? g : 1.0);
        const double product = factor * v;
        if (std::abs(product) > std::numeric_limits<float>::max())
            throw std::overflow_error("Gated activation exceeds float range");
        result.push_back(static_cast<float>(product));
    }
    return result;
}

} // namespace detail

// Apply the raw sigmoid gate to matching flattened attention channels.
inline std::vector<float> sigmoid_gate(std::span<const float> gate,
                                       std::span<const float> values) {
    return detail::gate_values<false>(gate, values);
}

// Apply SiLU(gate) * up before the expert down projection.
inline std::vector<float> swiglu(std::span<const float> gate,
                                 std::span<const float> up) {
    return detail::gate_values<true>(gate, up);
}

} // namespace bytespec

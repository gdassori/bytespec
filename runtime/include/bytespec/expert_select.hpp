#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

struct SelectedExpert {
    std::size_t id;
    float weight;
};

// Rank by caller-provided scores, breaking ties by ascending expert ID.
// Mixture weights are independent of ranking scores and are returned unchanged.
// The caller owns all model-specific scoring, correction and normalization.
inline std::vector<SelectedExpert> select_experts(
    std::span<const float> scores, std::span<const float> weights,
    std::size_t count) {
    if (scores.size() != weights.size() || count == 0 || count > scores.size()) {
        throw std::invalid_argument("invalid expert selection geometry");
    }
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i]) || !std::isfinite(weights[i]) || weights[i] < 0.0F) {
            throw std::invalid_argument("invalid expert score or weight");
        }
    }
    std::vector<std::size_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    const auto middle = ids.begin() + static_cast<std::ptrdiff_t>(count);
    std::partial_sort(ids.begin(), middle, ids.end(), [&](std::size_t a, std::size_t b) {
        if (scores[a] != scores[b]) {
            return scores[a] > scores[b];
        }
        return a < b;
    });
    std::vector<SelectedExpert> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        result.push_back({ids[i], weights[ids[i]]});
    }
    return result;
}

} // namespace bytespec

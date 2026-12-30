#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

// Scalar single-head reduction over explicitly selected rows of a visible KV
// prefix. Keys and values are row-major; their widths may differ. Selection
// must be strictly increasing and cannot reference rows outside this prefix.
// This primitive does not implement QSA indexing, compression, RoPE or gating.
inline std::vector<float> selected_attention(
    std::span<const float> query, std::span<const float> keys,
    std::span<const float> values, std::size_t value_width,
    std::span<const std::size_t> selected, double scale) {
    if (query.empty() || value_width == 0 || selected.empty() ||
        !std::isfinite(scale) || scale <= 0.0 ||
        keys.size() % query.size() != 0 || values.size() % value_width != 0 ||
        keys.size() / query.size() != values.size() / value_width) {
        throw std::invalid_argument("invalid attention geometry or scale");
    }
    const auto rows = keys.size() / query.size();
    if (selected.size() > rows) throw std::invalid_argument("too many selected KV rows");
    for (const auto q : query) {
        if (!std::isfinite(q)) throw std::invalid_argument("nonfinite query");
    }
    std::vector<double> scores;
    scores.reserve(selected.size());
    auto maximum = -std::numeric_limits<double>::infinity();
    for (const auto row : selected) {
        if (row >= rows || (!scores.empty() && row <= selected[scores.size()-1])) {
            throw std::invalid_argument("invalid selected KV row");
        }
        const auto key = keys.subspan(row * query.size(), query.size());
        double score = 0.0;
        for (std::size_t j = 0; j < query.size(); ++j) {
            if (!std::isfinite(key[j])) throw std::invalid_argument("nonfinite key");
            score += static_cast<double>(query[j]) * static_cast<double>(key[j]);
        }
        score *= scale;
        if (!std::isfinite(score)) throw std::overflow_error("nonfinite attention score");
        scores.push_back(score);
        maximum = std::max(maximum, score);
    }
    // Max subtraction prevents exponent overflow, including saturated logits.
    double denominator = 0.0;
    for (auto& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
    }
    std::vector<double> result(value_width, 0.0);
    for (std::size_t i = 0; i < selected.size(); ++i) {
        const auto value = values.subspan(selected[i] * value_width, value_width);
        const double probability = scores[i] / denominator;
        for (std::size_t j = 0; j < value_width; ++j) {
            if (!std::isfinite(value[j])) throw std::invalid_argument("nonfinite value");
            result[j] += probability * static_cast<double>(value[j]);
        }
    }
    std::vector<float> output;
    output.reserve(value_width);
    for (const auto x : result) {
        // A rounded convex combination can exceed the FP32 maximum by a few
        // FP64 ulps. Clamp only that representational boundary.
        constexpr double limit = std::numeric_limits<float>::max();
        output.push_back(static_cast<float>(std::clamp(x, -limit, limit)));
    }
    return output;
}

} // namespace bytespec

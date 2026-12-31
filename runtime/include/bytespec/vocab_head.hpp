#pragma once

#include "bytespec/quant.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

// Native Qwen4 split output weights: U81_1 high shard followed by U27_1 low
// shard. The checkpoint's I32 output_inv_perm maps token ID to physical row.
// Packed spans are borrowed and must remain immutable for this object's life.
// The caller supplies the post-HC, post-normalization activation.
class SplitVocabularyHead {
public:
    SplitVocabularyHead(std::size_t width, std::size_t hi_rows,
                        std::span<const std::byte> hi, std::size_t lo_rows,
                        std::span<const std::byte> lo,
                        std::span<const std::byte> permutation)
        : width_(width), hi_rows_(hi_rows), hi_(hi), lo_(lo) {
        constexpr auto max_rows = std::size_t(std::numeric_limits<std::int32_t>::max());
        if (!width || width % 128 || !hi_rows || !lo_rows ||
            hi_rows > max_rows || lo_rows > max_rows - hi_rows)
            throw std::invalid_argument("Invalid split vocabulary geometry");
        const auto blocks = width / 128;
        if (blocks > std::numeric_limits<std::size_t>::max() / 108)
            throw std::invalid_argument("Vocabulary row size overflow");
        hi_stride_ = blocks * 108;
        lo_stride_ = blocks * 80;
        const auto n = hi_rows + lo_rows;
        if (hi.size() % hi_stride_ || hi.size() / hi_stride_ != hi_rows ||
            lo.size() % lo_stride_ || lo.size() / lo_stride_ != lo_rows ||
            permutation.size() % 4 || permutation.size() / 4 != n)
            throw std::invalid_argument("Split vocabulary storage mismatch");
        row_to_token_.assign(n, std::numeric_limits<std::uint32_t>::max());
        for (std::size_t token = 0; token < n; ++token) {
            std::uint32_t row = 0;
            for (unsigned j = 0; j < 4; ++j)
                row |= std::to_integer<std::uint32_t>(permutation[4 * token + j]) << (8 * j);
            if (row >= n || row_to_token_[row] != std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("Vocabulary permutation is not bijective");
            row_to_token_[row] = static_cast<std::uint32_t>(token);
        }
    }

    SplitVocabularyHead(const SplitVocabularyHead&) = delete;
    SplitVocabularyHead& operator=(const SplitVocabularyHead&) = delete;
    SplitVocabularyHead(SplitVocabularyHead&&) = delete;
    SplitVocabularyHead& operator=(SplitVocabularyHead&&) = delete;

    // Traverse physical rows for locality without materializing dense weights.
    // The evaluator receives the actual GGML type and one exact packed row.
    template<class RowDot>
    std::vector<float> logits_with(std::span<const float> activation, RowDot&& dot) const {
        if (activation.size() != width_)
            throw std::invalid_argument("Vocabulary activation width mismatch");
        for (float v : activation)
            if (!std::isfinite(v)) throw std::invalid_argument("Non-finite vocabulary activation");
        std::vector<float> out(row_to_token_.size());
        for (std::size_t row = 0; row < out.size(); ++row) {
            const bool high = row < hi_rows_;
            const auto local = high ? row : row - hi_rows_;
            const auto stride = high ? hi_stride_ : lo_stride_;
            const auto packed = (high ? hi_ : lo_).subspan(local * stride, stride);
            const double value = dot(high ? 68u : 66u, packed, activation);
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw std::runtime_error("Invalid vocabulary logit");
            out[row_to_token_[row]] = static_cast<float>(value);
        }
        return out;
    }

    std::vector<float> logits(std::span<const float> activation) const {
        return logits_with(activation, dot_row);
    }

private:
    std::size_t width_, hi_rows_, hi_stride_ = 0, lo_stride_ = 0;
    std::span<const std::byte> hi_, lo_;
    std::vector<std::uint32_t> row_to_token_;
};

// Choose the lowest token ID on a tie, after logits are in token order.
inline std::size_t greedy_token(std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("Empty vocabulary logits");
    std::size_t best = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) throw std::invalid_argument("Non-finite vocabulary logit");
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

} // namespace bytespec

#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace bytespec {

// Dense, uncompressed per-layer KV state. Keys must already have the desired
// positional transform. No QSA compression or attention policy is implied.
// Token-major storage: all key heads followed by all value heads per token.
// Returned views are borrowed and must not survive a mutating operation.
class DenseKvState {
public:
    DenseKvState(std::size_t heads, std::size_t key_width,
                 std::size_t value_width, std::size_t capacity)
        : heads_(heads), key_width_(key_width), value_width_(value_width),
          capacity_(capacity), key_row_(product(heads, key_width)),
          value_row_(product(heads, value_width)),
          stride_(sum(key_row_, value_row_)) {
        if (capacity == 0 || product(capacity, stride_) > data_.max_size()) {
            throw std::invalid_argument("invalid KV capacity");
        }
    }

    // State belongs to one layer. Avoid implicit copies of potentially large
    // caches and partially assigned geometry on allocation failure.
    DenseKvState(const DenseKvState&) = delete;
    DenseKvState& operator=(const DenseKvState&) = delete;
    DenseKvState(DenseKvState&&) = delete;
    DenseKvState& operator=(DenseKvState&&) = delete;

    [[nodiscard]] std::size_t size() const noexcept {
        return data_.size() / stride_;
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t heads() const noexcept { return heads_; }
    [[nodiscard]] std::size_t key_width() const noexcept { return key_width_; }
    [[nodiscard]] std::size_t value_width() const noexcept { return value_width_; }

    // Each input is token-major, then head-major. The whole block is validated
    // before publication. Staging permits input views into the current state.
    void append(std::span<const float> keys, std::span<const float> values) {
        if (keys.size() % key_row_ != 0 || values.size() % value_row_ != 0) {
            throw std::invalid_argument("incomplete KV row");
        }
        const auto count = keys.size() / key_row_;
        if (count != values.size() / value_row_) {
            throw std::invalid_argument("mismatched KV token count");
        }
        if (count > capacity_ - size()) {
            throw std::length_error("KV capacity exceeded");
        }
        if (count == 0) return;
        validate(keys);
        validate(values);
        std::vector<float> staged;
        staged.reserve(count * stride_);
        for (std::size_t i = 0; i < count; ++i) {
            const auto k = keys.subspan(i * key_row_, key_row_);
            const auto v = values.subspan(i * value_row_, value_row_);
            staged.insert(staged.end(), k.begin(), k.end());
            staged.insert(staged.end(), v.begin(), v.end());
        }
        data_.insert(data_.end(), staged.begin(), staged.end());
    }

    void truncate(std::size_t retained) {
        if (retained > size()) {
            throw std::out_of_range("KV truncation beyond current prefix");
        }
        data_.resize(retained * stride_);
    }

    [[nodiscard]] std::span<const float> key(std::size_t token,
                                             std::size_t head) const {
        return row(token, head, 0, key_width_);
    }
    [[nodiscard]] std::span<const float> value(std::size_t token,
                                               std::size_t head) const {
        return row(token, head, key_row_, value_width_);
    }

private:
    static std::size_t product(std::size_t a, std::size_t b) {
        if (a == 0 || b == 0 || a > std::numeric_limits<std::size_t>::max() / b) {
            throw std::invalid_argument("invalid KV dimension product");
        }
        return a * b;
    }
    static std::size_t sum(std::size_t a, std::size_t b) {
        if (a > std::numeric_limits<std::size_t>::max() - b) {
            throw std::invalid_argument("invalid KV stride");
        }
        return a + b;
    }
    static void validate(std::span<const float> row) {
        for (float x : row) {
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite KV value");
        }
    }
    [[nodiscard]] std::span<const float> row(std::size_t token, std::size_t head,
                                              std::size_t offset,
                                              std::size_t width) const {
        if (token >= size() || head >= heads_) {
            throw std::out_of_range("KV index out of range");
        }
        return std::span<const float>(data_).subspan(
            token * stride_ + offset + head * width, width);
    }

    std::size_t heads_, key_width_, value_width_, capacity_;
    std::size_t key_row_, value_row_, stride_;
    std::vector<float> data_;
};

} // namespace bytespec

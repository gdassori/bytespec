#include "bytespec/vocab_head.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using bytespec::SplitVocabularyHead;
using bytespec::greedy_token;

namespace {
std::vector<std::byte> encode(const std::vector<std::uint32_t>& rows) {
    std::vector<std::byte> result;
    for (auto row : rows)
        for (unsigned j = 0; j < 4; ++j)
            result.push_back(static_cast<std::byte>((row >> (8 * j)) & 255u));
    return result;
}

template<class F> void rejects(F&& f) {
    bool caught = false;
    try { f(); } catch (const std::exception&) { caught = true; }
    assert(caught);
}

void permutation_control() {
    constexpr std::size_t hi_n = 127, lo_n = 137, n = hi_n + lo_n;
    constexpr std::size_t width = 256, hi_stride = 216, lo_stride = 160;
    std::vector<std::byte> hi(hi_n * hi_stride), lo(lo_n * lo_stride);
    for (std::size_t row = 0; row < hi_n; ++row)
        std::fill_n(hi.begin() + static_cast<std::ptrdiff_t>(row * hi_stride), hi_stride,
                    static_cast<std::byte>(row));
    for (std::size_t row = 0; row < lo_n; ++row)
        std::fill_n(lo.begin() + static_cast<std::ptrdiff_t>(row * lo_stride), lo_stride,
                    static_cast<std::byte>(row));
    std::vector<std::uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937 rng(1739);
    std::array<float, width> x{};
    for (unsigned trial = 0; trial < 100; ++trial) {
        std::shuffle(perm.begin(), perm.end(), rng);
        x[0] = static_cast<float>(trial + 1);
        auto bytes = encode(perm);
        SplitVocabularyHead head(width, hi_n, hi, lo_n, lo, bytes);
        std::size_t calls = 0;
        const auto logits = head.logits_with(x, [&](std::uint32_t type, auto row, auto input) {
            const bool high = calls < hi_n;
            const auto local = high ? calls : calls - hi_n;
            ++calls;
            assert(type == (high ? 68u : 66u));
            assert(row.size() == (high ? hi_stride : lo_stride));
            assert(std::all_of(row.begin(), row.end(), [&](std::byte b) {
                return b == static_cast<std::byte>(local);
            }));
            assert(input.data() == x.data());
            return static_cast<double>(input[0]) * static_cast<double>(local + (high ? 0u : hi_n));
        });
        assert(calls == n);
        for (std::size_t token = 0; token < n; ++token)
            assert(logits[token] == x[0] * static_cast<float>(perm[token]));
        assert(perm[greedy_token(logits)] == n - 1);
    }
}

void invalid_controls() {
    std::vector<std::byte> hi(108), lo(80);
    auto p = encode({1, 0});
    std::array<float, 128> x{};
    const auto zero = [](auto, auto, auto) { return 0.0; };
    SplitVocabularyHead head(128, 1, hi, 1, lo, p);
    assert(greedy_token(head.logits_with(x, zero)) == 0);
    rejects([&] { SplitVocabularyHead h(127, 1, hi, 1, lo, p); });
    rejects([&] { SplitVocabularyHead h(128, 0, hi, 1, lo, p); });
    rejects([&] { SplitVocabularyHead h(128, 2, hi, 1, lo, p); });
    rejects([&] { SplitVocabularyHead h(128, 1, hi, 1, lo, encode({0, 0})); });
    rejects([&] { SplitVocabularyHead h(128, 1, hi, 1, lo, encode({0, 2})); });
    rejects([&] { SplitVocabularyHead h(128, 1, hi, 1, lo, encode({0, 0xffffffffu})); });
    rejects([&] { SplitVocabularyHead h(128, 1, hi, 1, lo, std::span(p).first(7)); });
    rejects([&] { (void)head.logits_with(std::span(x).first(127), zero); });
    x[0] = std::numeric_limits<float>::infinity();
    rejects([&] { (void)head.logits_with(x, zero); });
    x[0] = 0;
    rejects([&] { (void)head.logits_with(x, [](auto, auto, auto) { return 1e100; }); });
    rejects([&] { (void)head.logits_with(x, [](auto, auto, auto) {
        return std::numeric_limits<double>::quiet_NaN();
    }); });
    rejects([] { (void)greedy_token({}); });
    rejects([] { (void)greedy_token(std::array{1.0f, std::numeric_limits<float>::quiet_NaN()}); });
}

#ifdef BYTESPEC_TEST_REAL_QUANT
void native_quant_control() {
    // Every packed trit is -1 with a zero byte. FP16 scale is 0.5 (0x3800).
    // U81_1 gives -40 * 0.5, U27_1 gives -13 * 0.5, for every channel.
    std::vector<std::byte> hi(108), lo(80);
    hi[1] = lo[1] = std::byte{0x38};
    std::array<float, 128> x{};
    x.fill(1.0f);
    const auto p = encode({1, 0});
    const SplitVocabularyHead head(128, 1, hi, 1, lo, p);
    const auto logits = head.logits(x);
    assert(logits == std::vector<float>({-832.0f, -2560.0f}));
    assert(greedy_token(logits) == 0);
}
#endif
} // namespace

int main() {
    permutation_control();
    invalid_controls();
#ifdef BYTESPEC_TEST_REAL_QUANT
    native_quant_control();
#endif
}

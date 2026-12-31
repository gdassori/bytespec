#include "bytespec/rms_norm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition) {
    if (!condition) throw std::runtime_error("RMS normalization test failed");
}

// Use a long-double Euclidean norm instead of the implementation's square sum.
void compare(std::span<const float> x, std::span<const float> gamma, double eps) {
    long double length = 0;
    for (const auto v : x) length = std::hypot(length, static_cast<long double>(v));
    const long double denom = std::hypot(length / std::sqrt(static_cast<long double>(x.size())),
                                        std::sqrt(static_cast<long double>(eps)));
    const auto got = bytespec::rms_norm(x, gamma, eps);
    require(got.size() == x.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float expected = static_cast<float>((static_cast<long double>(x[i]) / denom) * gamma[i]);
        const auto error = std::abs(static_cast<double>(got[i]) - expected);
        const auto tolerance = 2.0 * std::numeric_limits<float>::epsilon() * std::abs(expected) +
                               std::numeric_limits<float>::denorm_min();
        require(std::isfinite(got[i]) && error <= tolerance);
    }
}

template<class Exception, class F> void rejects(F&& f) {
    try { f(); } catch (const Exception&) { return; }
    throw std::runtime_error("Invalid RMS normalization was accepted");
}
} // namespace

int main() {
    constexpr float max = std::numeric_limits<float>::max();
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr double tiny_eps = std::numeric_limits<double>::denorm_min();
    const std::array<float, 4> x{3, -4, 0, 0}, gamma{2, -1, 0, 3};
    const auto analytic = bytespec::rms_norm(x, gamma, 0.75);
    require(analytic[0] == static_cast<float>(6.0 / std::sqrt(7.0)));
    require(analytic[1] == static_cast<float>(4.0 / std::sqrt(7.0)));
    require(analytic[2] == 0 && analytic[3] == 0);
    compare(std::array<float, 4>{max, -max, tiny, -tiny}, gamma, tiny_eps);
    compare(std::array<float, 4>{tiny, -tiny, tiny, 0}, gamma, tiny_eps);
    compare(std::array<float, 4>{0, -0.0F, 0, 0}, gamma, tiny_eps);
    compare(x, gamma, std::numeric_limits<double>::max());
    compare(std::array<float, 1>{-max}, std::array<float, 1>{max}, tiny_eps);

    std::mt19937 rng(7019);
    constexpr std::array<std::size_t, 7> widths{1, 2, 7, 32, 127, 512, 2048};
    std::size_t comparisons = 0;
    for (const auto width : widths) {
        std::vector<float> values(width), weights(width);
        for (int trial = 0; trial < 40; ++trial) {
            for (std::size_t i = 0; i < width; ++i) {
                const auto n = static_cast<int>(rng() % 2049U) - 1024;
                const auto e = static_cast<int>(rng() % 241U) - 120;
                values[i] = std::ldexp(static_cast<float>(n) / 1024.0F, e);
                weights[i] = static_cast<float>(static_cast<int>(rng() % 513U) - 256) / 32.0F;
            }
            const double epsilon = std::ldexp(1.0, -4 * trial);
            compare(values, weights, epsilon);
            comparisons += width;
        }
    }
    rejects<std::invalid_argument>([&]{ (void)bytespec::rms_norm({}, {}, 1); });
    rejects<std::invalid_argument>([&]{ (void)bytespec::rms_norm(x, std::span(gamma).first(3), 1); });
    for (const double eps : {0.0, -1.0, static_cast<double>(inf), static_cast<double>(nan)})
        rejects<std::invalid_argument>([&]{ (void)bytespec::rms_norm(x, gamma, eps); });
    for (const float invalid : {inf, -inf, nan}) {
        auto bad = x; bad[2] = invalid;
        rejects<std::invalid_argument>([&]{ (void)bytespec::rms_norm(bad, gamma, 1); });
        rejects<std::invalid_argument>([&]{ (void)bytespec::rms_norm(x, bad, 1); });
    }
    rejects<std::overflow_error>([&]{
        (void)bytespec::rms_norm(std::array<float, 2>{max, 0}, std::array<float, 2>{max, 1}, 1);
    });
    std::cout << comparisons << " seeded RMS channel comparisons passed\n";
}

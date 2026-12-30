#include "bytespec/selected_attention.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

using bytespec::selected_attention;

template <class Exception = std::invalid_argument, class F>
void rejects(F fn) {
    bool caught = false;
    try { fn(); } catch (const Exception&) { caught = true; }
    assert(caught);
}

int main() {
    const std::array<float, 2> q{1, 0};
    const std::array<float, 6> k{0, 0, 1000, 0, 1, 0};
    const std::array<float, 9> v{2, 4, 6, 90, 90, 90, 6, 8, 10};
    const std::array<std::size_t, 2> chosen{0, 2};
    const auto out = selected_attention(q, k, v, 3, chosen, std::log(3.0));
    assert(out.size() == 3);
    for (std::size_t j = 0; j < out.size(); ++j) {
        assert(std::abs(out[j] - static_cast<float>(5 + 2*j)) < 1e-6F);
    }
    const std::array<std::size_t, 2> extremes{0, 1};
    assert(selected_attention(q, k, v, 3, extremes, 1.0) ==
           (std::vector<float>{90, 90, 90}));
    const std::array<std::size_t, 1> one{2};
    assert(selected_attention(q, k, v, 3, one, 1.0) ==
           (std::vector<float>{6, 8, 10}));
    const std::array<float, 2> zero{};
    assert(selected_attention(zero, k, v, 3, chosen, 1.0) ==
           (std::vector<float>{4, 6, 8}));

    const auto kp = std::span<const float>(k).first(4);
    const auto vp = std::span<const float>(v).first(6);
    rejects([&] { selected_attention(q, kp, vp, 3, chosen, 1.0); });
    const std::array<std::size_t, 4> oversized{0, 1, 2, 3};
    rejects([&] { selected_attention(q, k, v, 3, oversized, 1.0); });
    const std::array<std::size_t, 2> duplicate{0, 0}, reversed{2, 0};
    rejects([&] { selected_attention(q, k, v, 3, duplicate, 1.0); });
    rejects([&] { selected_attention(q, k, v, 3, reversed, 1.0); });
    rejects([&] { selected_attention(q, k, v, 3, {}, 1.0); });
    rejects([&] { selected_attention(q, k, v, 0, chosen, 1.0); });
    rejects([&] { selected_attention({}, k, v, 3, chosen, 1.0); });
    rejects([&] { selected_attention(q, kp, v, 3, extremes, 1.0); });
    rejects([&] { selected_attention(q, k, v, 3, chosen, 0.0); });
    rejects([&] { selected_attention(q, k, v, 3, chosen, -1.0); });
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 2> badq{nan, 0};
    rejects([&] { selected_attention(badq, k, v, 3, chosen, 1.0); });
    auto badk = k;
    badk[0] = nan;
    rejects([&] { selected_attention(q, badk, v, 3, chosen, 1.0); });
    auto badv = v;
    badv[0] = nan;
    rejects([&] { selected_attention(q, k, badv, 3, chosen, 1.0); });
    rejects<std::overflow_error>([&] {
        selected_attention(q, k, v, 3, extremes, std::numeric_limits<double>::max());
    });
    const float limit = std::numeric_limits<float>::max();
    const std::array<float, 3> huge{limit, limit, limit};
    assert(selected_attention(q, k, huge, 1, chosen, 1.0).front() == limit);

    // Independent long-double direct exponential control on bounded logits.
    std::mt19937 rng(1729);
    std::uniform_real_distribution<float> sample(-2.0F, 2.0F);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, 3> rq{};
        std::array<float, 15> rk{};
        std::array<float, 10> rv{};
        for (auto& x : rq) x = sample(rng);
        for (auto& x : rk) x = sample(rng);
        for (auto& x : rv) x = sample(rng);
        const std::array<std::size_t, 3> subset{0, 2, 4};
        std::array<long double, 2> numerator{};
        long double total = 0.0L;
        for (const auto i : subset) {
            long double dot = 0.0L;
            for (std::size_t j = 0; j < rq.size(); ++j) {
                dot += static_cast<long double>(rq[j]) * rk[i*rq.size()+j];
            }
            const auto weight = std::exp(dot * 0.5L);
            total += weight;
            for (std::size_t j = 0; j < numerator.size(); ++j) {
                numerator[j] += weight * rv[i*numerator.size()+j];
            }
        }
        const auto actual = selected_attention(rq, rk, rv, 2, subset, 0.5);
        for (std::size_t j = 0; j < actual.size(); ++j) {
            assert(std::abs(static_cast<long double>(actual[j]) - numerator[j]/total) < 2e-7L);
        }
    }
}

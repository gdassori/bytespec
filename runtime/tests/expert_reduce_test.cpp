#include "bytespec/expert_reduce.hpp"

#include <array>
#include <cassert>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
template<class Error, class Function>
void rejects(Function f) {
    bool caught = false;
    try { f(); } catch (const Error&) { caught = true; }
    assert(caught);
}
} // namespace

int main() {
    using bytespec::reduce_expert_outputs;
    const std::array<float, 2> weights{0.25F, 2.F};
    const std::array<float, 4> outputs{4, -8, 3, 5};
    assert(reduce_expert_outputs(weights, outputs, 2) == std::vector<float>({7, 8}));
    const std::array<float, 2> zeros{0, 0};
    assert(reduce_expert_outputs(zeros, outputs, 2) == std::vector<float>({0, 0}));
    const float max = std::numeric_limits<float>::max();
    const std::array<float, 3> huge_weights{max, 1, max};
    const std::array<float, 3> cancellation{max, 3, -max};
    assert(reduce_expert_outputs(huge_weights, cancellation, 1)[0] == 3);

    std::mt19937 rng(816);
    std::uniform_int_distribution<int> coefficients(0, 64), values(-4096, 4096);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, 8> w{};
        std::array<float, 8 * 19> x{};
        for (auto& v : w) v = static_cast<float>(coefficients(rng)) / 64.F;
        for (auto& v : x) v = static_cast<float>(values(rng)) / 8.F;
        const auto actual = reduce_expert_outputs(w, x, 19);
        for (std::size_t channel = 0; channel < 19; ++channel) {
            long double expected = 0;
            for (std::size_t expert = 0; expert < 8; ++expert)
                expected += static_cast<long double>(w[expert]) * x[expert * 19 + channel];
            assert(actual[channel] == static_cast<float>(expected));
        }
    }
    const std::array<float, 1> one{1}, negative{-1}, huge{max},
        nan{std::numeric_limits<float>::quiet_NaN()}, inf{std::numeric_limits<float>::infinity()};
    rejects<std::invalid_argument>([&] { reduce_expert_outputs({}, {}, 1); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(one, one, 0); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(weights, outputs, 3); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(one, outputs, 2); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(one, one, std::numeric_limits<std::size_t>::max()); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(negative, one, 1); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(nan, one, 1); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(inf, one, 1); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(one, nan, 1); });
    rejects<std::invalid_argument>([&] { reduce_expert_outputs(one, inf, 1); });
    rejects<std::overflow_error>([&] { reduce_expert_outputs(huge, huge, 1); });
}

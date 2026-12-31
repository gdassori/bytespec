#include "bytespec/gated_activation.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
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

void close(float actual, long double expected) {
    const auto rounded = static_cast<float>(expected);
    const double error = std::abs(static_cast<double>(actual) - rounded);
    const double tolerance = 2e-6 * std::abs(static_cast<double>(rounded))
                           + 2.0 * std::numeric_limits<float>::denorm_min();
    assert(std::isfinite(actual) && error <= tolerance);
}

} // namespace

int main() {
    using bytespec::sigmoid_gate;
    using bytespec::swiglu;
    const std::array<float, 3> zero{0, 0, 0};
    const std::array<float, 3> values{-4, 2, 0};
    assert(sigmoid_gate(zero, values) == std::vector<float>({-2, 1, 0}));
    assert(swiglu(zero, values) == std::vector<float>({0, 0, 0}));

    const float max = std::numeric_limits<float>::max();
    const std::array<float, 4> extremes{-max, max, -100, 100};
    const std::array<float, 4> inputs{max, max, max, 1};
    const auto gated = sigmoid_gate(extremes, inputs);
    assert(gated[0] == 0 && gated[1] == max && gated[3] == 1);
    close(gated[2], static_cast<long double>(max) / (1 + std::exp(100.L)));
    const std::array<float, 4> up{max, 0.5F, max, 1};
    const auto glu = swiglu(extremes, up);
    assert(glu[0] == 0 && glu[1] == max / 2 && glu[3] == 100);
    close(glu[2], -100.L * max / (1 + std::exp(100.L)));

    std::mt19937 rng(761);
    std::uniform_real_distribution<float> gates(-120.F, 120.F);
    std::uniform_real_distribution<float> activations(-1000.F, 1000.F);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, 17> g{}, v{};
        for (auto& x : g) x = gates(rng);
        for (auto& x : v) x = activations(rng);
        const auto a = sigmoid_gate(g, v);
        const auto b = swiglu(g, v);
        for (std::size_t i = 0; i < g.size(); ++i) {
            const long double sig = 1.L / (1.L + std::exp(-static_cast<long double>(g[i])));
            close(a[i], sig * v[i]);
            close(b[i], sig * g[i] * v[i]);
        }
    }
    const std::array<float, 1> one{1}, huge{max}, nan{std::numeric_limits<float>::quiet_NaN()},
        inf{std::numeric_limits<float>::infinity()};
    rejects<std::invalid_argument>([&] { sigmoid_gate({}, {}); });
    rejects<std::invalid_argument>([&] { swiglu(one, values); });
    rejects<std::invalid_argument>([&] { sigmoid_gate(nan, one); });
    rejects<std::invalid_argument>([&] { sigmoid_gate(one, inf); });
    rejects<std::invalid_argument>([&] { swiglu(inf, one); });
    rejects<std::invalid_argument>([&] { swiglu(one, nan); });
    rejects<std::overflow_error>([&] { swiglu(huge, huge); });
}

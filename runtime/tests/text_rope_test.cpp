#include "bytespec/text_rope.hpp"

#include <cassert>
#include <complex>
#include <random>
#include <utility>

using bytespec::RotaryPairing;
using bytespec::text_rope;

template<class Exception, class F> void rejects(F&& f) {
    bool caught = false;
    try { std::forward<F>(f)(); } catch (const Exception&) { caught = true; }
    assert(caught);
}

int main() {
    const std::vector<float> simple{9, 1, 0, 0, 1, 8};
    assert(text_rope(simple, 6, 1, 4, 0, 10000, RotaryPairing::adjacent) == simple);
    const auto a = text_rope(simple, 6, 1, 4, 1, 10000, RotaryPairing::adjacent);
    assert(a.front() == 9 && a.back() == 8);
    assert(std::abs(a[1]-std::cos(1.0)) < 1e-7 && std::abs(a[2]-std::sin(1.0)) < 1e-7);
    assert(std::abs(a[3]+std::sin(0.01)) < 1e-7 && std::abs(a[4]-std::cos(0.01)) < 1e-7);
    std::mt19937 rng(401);
    std::uniform_real_distribution<float> dist(-5, 5);
    for (std::uint32_t trial = 0; trial < 120; ++trial) {
        constexpr std::size_t width = 32, offset = 4, pairs = 12;
        std::vector<float> input(3*width);
        for (auto& x : input) x = dist(rng);
        const auto pos = trial*137;
        const double base = trial % 2 ? 10000.0 : 1000000.0;
        for (auto pairing : {RotaryPairing::adjacent, RotaryPairing::split_half}) {
            const auto out = text_rope(input, width, offset, pairs*2, pos, base, pairing);
            for (std::size_t head = 0; head < input.size(); head += width) {
                for (std::size_t k = 0; k < width; ++k) {
                    if (k < offset || k >= offset+2*pairs) assert(out[head+k] == input[head+k]);
                }
                for (std::size_t j = 0; j < pairs; ++j) {
                    const auto i = head+offset+(pairing == RotaryPairing::adjacent ? 2*j : j);
                    const auto k = pairing == RotaryPairing::adjacent ? i+1 : i+pairs;
                    const long double phase = static_cast<long double>(pos) /
                        std::exp(std::log(static_cast<long double>(base))*static_cast<long double>(j)/pairs);
                    const auto expected = std::complex<long double>(input[i], input[k]) * std::polar(1.0L, phase);
                    assert(std::abs(out[i]-expected.real()) < 2e-6L);
                    assert(std::abs(out[k]-expected.imag()) < 2e-6L);
                }
            }
        }
    }
    rejects<std::invalid_argument>([&]{text_rope(simple, 0, 1, 4, 1, 10000, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 5, 1, 4, 1, 10000, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 6, 1, 3, 1, 10000, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 6, 7, 4, 1, 10000, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 6, 4, 4, 1, 10000, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 6, 1, 4, 1, 0.5, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 6, 1, 4, 1, INFINITY, RotaryPairing::adjacent);});
    rejects<std::invalid_argument>([&]{text_rope(simple, 6, 1, 4, 1, 10000, static_cast<RotaryPairing>(99));});
    const std::vector<float> bad{NAN, 1};
    rejects<std::invalid_argument>([&]{text_rope(bad, 2, 0, 2, 0, 10000, RotaryPairing::adjacent);});
    const auto max = std::numeric_limits<float>::max();
    const std::vector<float> extreme{max, max};
    rejects<std::overflow_error>([&]{text_rope(extreme, 2, 0, 2, 1, 10000, RotaryPairing::adjacent);});
}

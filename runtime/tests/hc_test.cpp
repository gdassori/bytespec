#include "bytespec/hc.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace bytespec;
using Bytes = std::vector<std::byte>;
constexpr auto inf = std::numeric_limits<float>::infinity();

void require(bool ok) {
    if (!ok) throw std::runtime_error("HC control failed");
}

template<class F>
void rejects(F test) {
    try { test(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Invalid HC input accepted");
}

void near(std::span<const float> actual, std::initializer_list<double> expected) {
    require(actual.size() == expected.size());
    auto it = expected.begin();
    for (const auto value : actual) require(std::abs(value - *it++) < 1e-6);
}

Bytes f32(std::initializer_list<float> values) {
    Bytes output;
    for (float x : values) {
        auto bits = std::bit_cast<std::uint32_t>(x);
        for (unsigned i = 0; i < 4; ++i)
            output.push_back(static_cast<std::byte>((bits >> (8 * i)) & 255U));
    }
    return output;
}

void small_control() {
    // Analytical example shared with test_qwen4_mtp_hc.py.
    Qwen4Config c{};
    c.embedding = 2;
    c.hc = 2;
    c.hc_rank = 1;
    c.norm_epsilon = 0.5;
    std::array<float, 4> x{1, 0, 0, 1}, norm{1, 3, 4, 2};
    const auto down = f32({2, 0, 0, -2, 2, 0, 0, 0, 0, 0, 0, -1});
    const auto up = f32({1, 2, 3, -1});
    HcWeights w{norm, {0, 4, 3, down}, {0, 1, 4, up}};
    const auto out = hc_mix(c, w, x);
    const double low = -1 / (1 + std::exp(1.0));
    near(out.mixed, {0.5 / (1 + std::exp(-low)), 1 / (1 + std::exp(low))});
    near(out.injection, {1, -1});
    rejects([&] { hc_head(c, w, x); });
    auto head = w;
    head.down = {0, 4, 1, std::span(down).first(16)};
    require(hc_head(c, head, x) == out.mixed);
    rejects([&] { hc_mix(c, head, x); });

    auto bad = w;
    bad.up.columns = 4;
    bad.up.rows = 1;
    rejects([&] { hc_mix(c, bad, x); });
    bad = w;
    bad.down.data = std::span(down).first(down.size() - 1);
    rejects([&] { hc_mix(c, bad, x); });
    bad = w;
    bad.norm = std::span(norm).first(3);
    rejects([&] { hc_mix(c, bad, x); });
    bad = w;
    bad.up.type = 8;
    rejects([&] { hc_mix(c, bad, x); });
    auto invalid = f32({1, 2, 3, inf});
    bad = w;
    bad.up.data = invalid;
    rejects([&] { hc_mix(c, bad, x); });
    rejects([&] { hc_mix(c, w, std::span(x).first(3)); });
    x[0] = inf;
    rejects([&] { hc_mix(c, w, x); });
    x[0] = 1;
    norm[3] = inf;
    rejects([&] { hc_mix(c, w, x); });
    norm[3] = 2;
    c.norm_epsilon = 0;
    rejects([&] { hc_mix(c, w, x); });
    c.norm_epsilon = inf;
    rejects([&] { hc_mix(c, w, x); });
    c.norm_epsilon = 0.5;
    c.hc_rank = 0;
    rejects([&] { hc_mix(c, w, x); });
}

void scatter_control() {
    const std::array<float, 4> x{1, 2, 3, 4};
    const std::array<float, 2> block{2, -1};
    const float a = std::log(3.0F);
    near(hc_combine(x, block, std::array{0.F, 0.F}), {3, 1, 5, 3});
    near(hc_combine(x, block, std::array{a, -a}), {4, 0.5, 4, 3.5});
    near(hc_combine(x, block, std::array{1000.F, -1000.F}), {5, 0, 3, 4});
    rejects([&] { hc_combine(x, block, std::array{0.F}); });
    rejects([&] { hc_combine(x, block, std::array{inf, 0.F}); });
    rejects([&] { hc_combine(x, std::array{0.F, inf}, block); });
    rejects([&] { hc_combine(x, std::array{std::numeric_limits<float>::max(), 0.F}, block); });
}

Bytes packed(std::size_t rows, std::size_t seed) {
    Bytes output;
    for (std::size_t row = 0; row < rows; ++row) {
        // Q8_0 binary16 scale alternates -1/32, +1/32.
        output.push_back(std::byte{0});
        output.push_back(row % 2 ? std::byte{0x28} : std::byte{0xa8});
        for (std::size_t i = 0; i < 32; ++i) {
            const auto q = static_cast<int>((row * 13 + i * 7 + seed) % 31) - 15;
            output.push_back(static_cast<std::byte>(static_cast<unsigned char>(q)));
        }
    }
    return output;
}

void packed_control() {
    Qwen4Config c{};
    c.embedding = 16;
    c.hc = 2;
    c.hc_rank = 32;
    c.norm_epsilon = 0.015625;
    std::array<float, 32> x{}, norm{};
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = (static_cast<float>((i * 17 + 2) % 29) - 14) / (i < 16 ? 8.F : 32.F);
        norm[i] = (static_cast<float>((i * 13 + 5) % 27) - 7) / 16.F;
    }
    const auto down = packed(34, 2), up = packed(32, 5);
    HcWeights w{norm, {8, 32, 34, down}, {8, 32, 32, up}};
    const auto out = hc_mix(c, w, x);
    const auto other=hc_mix(c,w,norm);
    const auto pair=hc_pair(c,w,x,norm);
    require(pair[0].mixed==out.mixed && pair[1].mixed==other.mixed);
    require(pair[0].injection==out.injection && pair[1].injection==other.injection);
    rejects([&] { hc_pair(c,w,x,std::span(norm).first(30)); });
    // Independent Python mix_reference using the exact dyadic weights above.
    near(out.mixed, {0.008786112896, 0.037732207042, 0.153865694754, 0.113450326441,
                     0.232940102103, -0.237478928603, 0.336664666638, -0.143693458146,
                     -0.264331722089, -0.064053691570, -0.271739093950, -0.026482124555,
                     -0.276208284161, 0.103748419044, -0.099928822923, 0.126449022354});
    near(out.injection, {0.286878884296, 0.722798024455});
    w.down = {8, 32, 32, std::span(down).first(32 * 34)};
    require(hc_head(c, w, x) == out.mixed);
}
} // namespace

int main() {
    try {
        small_control();
        scatter_control();
        packed_control();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

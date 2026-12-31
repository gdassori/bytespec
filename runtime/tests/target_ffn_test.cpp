#include "bytespec/target_ffn.hpp"

#include "bytespec/profile.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

using namespace bytespec;
using Bytes = std::vector<std::byte>;

void require(bool ok) {
    if (!ok) throw std::runtime_error("Target FFN / PLE control failed");
}

void close(float actual, double expected) {
    require(std::abs(actual - expected) < 2e-6 * (1 + std::abs(expected)));
}

template<class Op> void rejects(Op op) {
    try { op(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Malformed FFN / PLE input was accepted");
}

void number(Bytes& bytes, std::uint64_t value, unsigned n) {
    for (unsigned i = 0; i < n; ++i)
        bytes.push_back(static_cast<std::byte>((value >> (8*i)) & 255));
}

void text(Bytes& bytes, std::string_view name) {
    number(bytes, name.size(), 8);
    for (auto c : name) bytes.push_back(static_cast<std::byte>(c));
}

enum class Layout { plain, fused, tiers, invalid_map, invalid_table };

void fixture(const char* path, Layout layout) {
    Bytes metadata, directory, data;
    text(metadata, "general.architecture");
    number(metadata, 8, 4);
    text(metadata, "qwen4exp");
    text(metadata, "qwen4exp.expert_weights_scale");
    number(metadata, 6, 4);
    number(metadata, std::bit_cast<std::uint32_t>(1.5F), 4);
    const auto scalar = [&](const std::string& name, unsigned value) {
        text(metadata, "qwen4exp.ple." + name);
        number(metadata, 4, 4);
        number(metadata, value, 4);
    };
    const auto array = [&](const std::string& name, std::initializer_list<unsigned> values) {
        text(metadata, "qwen4exp.ple." + name);
        number(metadata, 9, 4);
        number(metadata, 10, 4);
        number(metadata, values.size(), 8);
        for (auto value : values) number(metadata, value, 8);
    };
    scalar("ngram_size", 3);
    scalar("heads_per_ngram", 1);
    scalar("conv_kernel", 2);
    scalar("eos_token_id", 0);
    array("layer_multipliers", {1, 2, 4});
    array("head_offsets", {0, 5});
    array("head_vocab_sizes", {5, layout == Layout::invalid_table ? 8U : 7U});

    std::size_t count = 0;
    const auto weight = [&](const std::string& name, std::initializer_list<unsigned> shape,
                            std::initializer_list<float> elements, bool integer = false) {
        ++count;
        data.resize((data.size() + 31) & ~std::size_t(31));
        text(directory, name.starts_with("per_layer") ? name : "blk.0." + name + ".weight");
        number(directory, shape.size(), 4);
        for (auto dim : shape) number(directory, dim, 8);
        number(directory, integer ? 26 : 0, 4);
        number(directory, data.size(), 8);
        for (auto x : elements)
            number(data, integer ? std::bit_cast<std::uint32_t>(static_cast<std::int32_t>(x))
                                 : std::bit_cast<std::uint32_t>(x), 4);
    };
    weight("ffn_gate_inp", {2, 3}, {100,1, 102,-1, 101,0});
    if (layout == Layout::tiers || layout == Layout::invalid_map) {
        weight("ffn_gate_exps", {2,1,2}, {9,0, -1,0});
        weight("ffn_up_exps", {2,1,2}, {9,0, 3,0});
        weight("ffn_gate_exps_hi", {2,1,1}, {1,0});
        weight("ffn_up_exps_hi", {2,1,1}, {2,0});
        weight("ffn_gu_map_lo", {1,3}, {0, -1, 1}, true);
        weight("ffn_gu_map_hi", {1,3}, {-1, 0, layout == Layout::invalid_map ? 0.F : -1.F}, true);
        weight("ffn_down_exps", {1,2,1}, {1, 2});
        weight("ffn_down_exps_hi", {1,2,2}, {9,9, -2,1});
        weight("ffn_down_map_lo", {1,3}, {-1,0,-1});
        weight("ffn_down_map_hi", {1,3}, {0,-1,1});
    } else {
        if (layout == Layout::fused) {
            weight("ffn_gate_up_exps", {2,2,3}, {9,0,9,0, 1,0,2,0, -1,0,3,0});
        } else {
            weight("ffn_gate_exps", {2,1,3}, {9,0, 1,0, -1,0});
            weight("ffn_up_exps", {2,1,3}, {9,0, 2,0, 3,0});
        }
        weight("ffn_down_exps", {1,2,3}, {9,9, 1,2, -2,1});
    }
    weight("ffn_gate_inp_shexp", {2}, {.25F,0});
    weight("ffn_gate_shexp", {2,1}, {2,0});
    weight("ffn_up_shexp", {2,1}, {-1,0});
    weight("ffn_down_shexp", {1,2}, {3,-4});

    weight("per_layer_token_embd.weight", {1,12}, {1,2,3,4,5,6,7,8,9,10,11,12});
    weight("per_layer_token_embd.scale", {1}, {.5F});
    weight("ple_key", {2,4}, {1,0, 0,1, -1,0, 0,-1});
    weight("ple_value", {2,2}, {1,0, 0,1});
    weight("ple_norm_key", {2,2}, {1,1,1,1});
    weight("ple_norm_query", {4}, {1,1,1,1});
    weight("ple_norm_conv", {2,2}, {1,1,1,1});
    weight("ple_conv1d", {2,1,4}, {1,0, 0,1, -1,0, 0,-1});

    Bytes header;
    number(header, 0x46554747, 4);
    number(header, 3, 4);
    number(header, count, 8);
    number(header, 9, 8);
    header.insert(header.end(), metadata.begin(), metadata.end());
    header.insert(header.end(), directory.begin(), directory.end());
    header.resize((header.size() + 31) & ~std::size_t(31));
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    file.close();
    require(file.good());
}

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

void test(const char* path, Layout layout) {
    fixture(path, layout);
    ModelFile model(path);
    Qwen4Config c{};
    c.layers = 2;
    c.nextn_layers = 1;
    c.embedding = c.hc = 2;
    c.experts = 3;
    c.active_experts = 2;
    c.expert_width = c.shared_width = 1;
    c.norm_epsilon = 1;
    c.recurrent = {true, false};
    c.ple_layers = {0};
    c.ple_embedding = 1;
    c.vocab = 8;
    const std::array mixed{1.F, 0.F};
    if (layout == Layout::invalid_map) {
        rejects([&] { target_ffn(model, c, 0, mixed); });
        rejects([&] { target_ffn_pair(model, c, 0, mixed, mixed); });
        return;
    }
    const auto y = target_ffn(model, c, 0, mixed);
    require(y.size() == 2);
    const double a = 1.5 * sigmoid(1) * silu(1) * 2;
    const double b = 1.5 * sigmoid(-1) * silu(-1) * 3;
    const double shared = -sigmoid(.25) * silu(2);
    close(y[0], a - 2*b + 3*shared);
    close(y[1], 2*a + b - 4*shared);
    rejects([&] { target_ffn(model, c, 2, mixed); });
    rejects([&] { target_ffn(model, c, 0, std::span(mixed).first(1)); });

    // Same, reversed and tied scores cover disjoint sets, partial overlap and
    // matching global IDs at different ranks in each expert layout.
    for (auto second : {std::array{.75F, 0.F}, std::array{-.5F, 0.F}, std::array{.5F, .5F}}) {
        for (auto active : {1U, 2U, 3U}) {
            auto config = c;
            config.active_experts = active;
            decode_profile = {};
            const auto pair = target_ffn_pair(model, config, 0, mixed, second);
            const auto stats = decode_profile.matrices[0];
            const unsigned overlap = active == 3 || second[0] == .75F ? active : active - 1;
            const unsigned projections = layout == Layout::fused ? 2 : 3;
            // Router and four shared projections are paired for every route.
            require(stats.pairs == 5 + projections * overlap);
            require(stats.calls == 5 + projections * (2 * active - overlap));
            require(pair[0] == target_ffn(model, config, 0, mixed));
            require(pair[1] == target_ffn(model, config, 0, second));
        }
    }
    rejects([&] { target_ffn_pair(model, c, 0, mixed, {}); });
    rejects([&] { target_ffn_pair(model, c, 0, {}, mixed); });
    rejects([&] { target_ffn_pair(model, c, 2, mixed, mixed); });

    PleState state;
    const std::array tokens{3U, 1U, 2U, 0U, 4U};
    const std::array hidden{1.F, 0.F, 1.F, 0.F};
    if (layout == Layout::invalid_table) {
        rejects([&] { target_ple(model, model, c, 0, tokens, hidden, state); });
        require(state.history.empty());
        return;
    }
    // Hand-computed row pairs exercise sequence start, a current EOS, and
    // an EOS predecessor. Convolution history crosses these hash resets.
    constexpr unsigned ids[5][2] = {{3,8}, {2,5}, {0,10}, {4,5}, {4,9}};
    double normalized[5][4]{};
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const auto actual = target_ple(model, model, c, 0, std::span(tokens).first(t+1), hidden, state);
        require(actual.size() == 4 && state.history.size() == 4*std::min(t+1, std::size_t{3}));
        const double x = .5*(1 + ids[t][0]), z = .5*(1 + ids[t][1]);
        const double square = (x*x + z*z)/2;
        const double root = std::sqrt(x/std::sqrt(3*(square + 1)));
        for (unsigned channel = 0; channel < 4; ++channel) {
            const double sign = channel < 2 ? 1 : -1;
            const double g = sigmoid(sign*root);
            const double v = g*(channel % 2 ? z : x);
            normalized[t][channel] = v/std::sqrt(1 + g*g*square);
            const double conv = channel % 2 ? normalized[t][channel] :
                                t >= 3 ? normalized[t-3][channel] : 0;
            close(actual[channel], hidden[channel] + v + silu(sign*conv));
        }
    }
    const auto before = state.history;
    auto bad = hidden;
    bad.back() = std::numeric_limits<float>::infinity();
    rejects([&] { target_ple(model, model, c, 0, tokens, bad, state); });
    ModelFile other(path);
    rejects([&] { target_ple(model, other, c, 0, tokens, hidden, state); });
    require(state.history == before);
    state.history.push_back(1);
    rejects([&] { target_ple(model, model, c, 0, tokens, hidden, state); });
}

} // namespace

int main() {
    char path[] = "/tmp/bytespec-target-ffn-XXXXXX";
    int file = mkstemp(path);
    if (file < 0) return 1;
    ::close(file);
    try {
        for (auto layout : {Layout::plain, Layout::fused, Layout::tiers,
                            Layout::invalid_map, Layout::invalid_table})
            test(path, layout);
        std::remove(path);
        std::cout << "Target FFN and PLE controls passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::remove(path);
        std::cerr << e.what() << '\n';
        return 1;
    }
}

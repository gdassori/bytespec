#include "bytespec/recurrent.hpp"

#include "bytespec/profile.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using namespace bytespec;
using Bytes = std::vector<std::byte>;
using Values = std::vector<float>;

void require(bool ok) {
    if (!ok) throw std::runtime_error("Recurrent control failed");
}

template<class F> void rejects(F operation) {
    try { operation(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Invalid recurrent input accepted");
}

void put(Bytes& b, std::uint64_t n, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
        b.push_back(static_cast<std::byte>((n >> (8 * i)) & 255));
}

void text(Bytes& b, std::string_view s) {
    put(b, s.size(), 8);
    for (char c : s) b.push_back(static_cast<std::byte>(c));
}

void align(Bytes& b) {
    b.resize((b.size() + 31) & ~std::size_t(31));
}

Values pattern(unsigned n, unsigned seed) {
    Values values;
    for (unsigned i = 0; i < n; ++i)
        values.push_back((static_cast<float>((17 * i + seed) % 29) - 14) / 16);
    return values;
}

enum class Fault { none, conv_shape, conv_rotation, rate, output };

ModelFile fixture(bool merged, Fault fault = Fault::none) {
    Bytes header, data;
    put(header, 0x46554747, 4);
    put(header, 3, 4);
    put(header, merged ? 7 : 9, 8);
    put(header, fault == Fault::conv_rotation ? 2 : 1, 8);
    text(header, "general.architecture");
    put(header, 8, 4);
    text(header, "qwen4exp");
    if (fault == Fault::conv_rotation) {
        text(header, "prism.hadamard.weight_names");
        put(header, 9, 4);
        put(header, 8, 4);
        put(header, 1, 8);
        text(header, "blk.0.ssm_conv1d.weight");
    }
    const auto tensor = [&](const std::string& name, unsigned cols, unsigned rows,
                            const Values& values) {
        require(values.size() == cols * (rows ? rows : 1));
        align(data);
        text(header, "blk.0." + name);
        put(header, rows ? 2 : 1, 4);
        put(header, cols, 8);
        if (rows) put(header, rows, 8);
        put(header, 0, 4);
        put(header, data.size(), 8);
        for (float x : values) put(data, std::bit_cast<std::uint32_t>(x), 4);
    };
    auto qkvz = pattern(48, 5);
    auto ba = pattern(16, 6);
    if (merged) {
        tensor("attn_qkv_gate.weight", 2, 24, qkvz);
        tensor("ssm_beta_alpha.weight", 2, 8, ba);
    } else {
        tensor("attn_qkv.weight", 2, 16, {qkvz.begin(), qkvz.begin() + 32});
        tensor("attn_gate.weight", 2, 8, {qkvz.begin() + 32, qkvz.end()});
        tensor("ssm_beta.weight", 2, 4, {ba.begin(), ba.begin() + 8});
        tensor("ssm_alpha.weight", 2, 4, {ba.begin() + 8, ba.end()});
    }
    if (fault == Fault::conv_shape) tensor("ssm_conv1d.weight", 16, 3, pattern(48, 9));
    else tensor("ssm_conv1d.weight", 3, 16, pattern(48, 9));
    tensor("ssm_dt.bias", 4, 0, {0.125f, -0.25f, 0.5f, -1});
    tensor("ssm_a", 4, 0, {fault == Fault::rate ? 0.5f : -0.5f, -1, -1.5f, -0.125f});
    tensor("ssm_norm.weight", 2, 0, {1.25f, -0.75f});
    if (fault == Fault::output) tensor("ssm_out.weight", 2, 8, pattern(16, 13));
    else tensor("ssm_out.weight", 8, 2, pattern(16, 13));
    align(header);
    struct File {
        char path[64] = "/tmp/bytespec-recurrent-XXXXXX";
        int fd = ::mkstemp(path);
        ~File() {
            if (fd >= 0) { ::close(fd); ::unlink(path); }
        }
    } file;
    require(file.fd >= 0);
    for (const Bytes* bytes : {&header, &data})
        require(::write(file.fd, bytes->data(), bytes->size()) == static_cast<ssize_t>(bytes->size()));
    return ModelFile(file.path);
}

Qwen4Config config() {
    Qwen4Config c{};
    c.layers = 2;
    c.nextn_layers = 1;
    c.recurrent = {true, false};
    c.embedding = 2;
    c.ssm_state = 2;
    c.ssm_groups = 2;
    c.ssm_rank = 4;
    c.ssm_inner = 8;
    c.ssm_conv = 3;
    c.norm_epsilon = 0.03125;
    return c;
}

void sequence(bool merged) {
    const auto model = fixture(merged);
    const auto c = config();
    const std::array<Values, 4> tokens{{{0.75f, -1.25f}, {1.5f, 0.5f},
                                        {-0.625f, 1.25f}, {0.25f, -1.5f}}};
    // Independent FP64 matrix recurrence in [key, value] order:
    // S' = decay * (I - beta * k k^T) S + beta * k v^T.
    // Each token exercises two Q/K groups shared cyclically by four value heads.
    constexpr double expected[4][2] = {{ 0.21446550131, -0.11263355912},
                                       {-0.47750454901,  0.08578084346},
                                       {-0.74831996517,  0.30081990396},
                                       { 0.43350021619, -0.29289188565}};
    RecurrentState state;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        auto checkpoint = state;
        const auto y = recurrent_step(model, c, 0, tokens[i], state);
        require(y.size() == 2);
        for (std::size_t j = 0; j < 2; ++j)
            require(std::abs(y[j] - expected[i][j]) < 2e-6);
        (void)recurrent_step(model, c, 0, tokens[0], state);
        state = checkpoint;
        require(recurrent_step(model, c, 0, tokens[i], state) == y);
    }

    // Compare both checkpoints by resuming from them. Exercise a cold pair,
    // a rejection with a different successor, and an accepted warm pair.
    RecurrentState current, proposed, serial;
    for (std::size_t i = 0; i < tokens.size(); i += 2) {
        decode_profile = {};
        const auto pair = recurrent_pair(model, c, 0, tokens[i], tokens[i + 1], current, proposed);
        const auto stats = decode_profile.matrices[0];
        require(stats.calls == (merged ? 3U : 5U) && stats.pairs == stats.calls);
        require(pair[0] == recurrent_step(model, c, 0, tokens[i], serial));
        auto rejected = serial;
        require(pair[1] == recurrent_step(model, c, 0, tokens[i + 1], serial));
        auto accepted = proposed;
        auto reference = serial;
        for (const auto& token : tokens) {
            require(recurrent_step(model, c, 0, token, current) ==
                    recurrent_step(model, c, 0, token, rejected));
            require(recurrent_step(model, c, 0, token, accepted) ==
                    recurrent_step(model, c, 0, token, reference));
        }
        current = proposed;
    }
    rejects([&] { recurrent_pair(model, c, 0, tokens[0], tokens[1], current, current); });
    rejects([&] { recurrent_pair(model, c, 0, tokens[0], {}, current, proposed); });
    rejects([&] { recurrent_pair(model, c, 0, tokens[0],
                                 Values{0, std::numeric_limits<float>::infinity()}, current, proposed); });
    const auto resumed = recurrent_step(model, c, 0, tokens[0], serial);
    require(recurrent_step(model, c, 0, tokens[0], current) == resumed);
    require(recurrent_step(model, c, 0, tokens[0], proposed) == resumed);

    const auto other = fixture(merged);
    rejects([&] { recurrent_step(other, c, 0, tokens[0], state); });
    rejects([&] { recurrent_step(model, c, 1, tokens[0], state); });
    rejects([&] { recurrent_step(model, c, 0, {}, state); });
    rejects([&] { recurrent_step(model, c, 0, Values{0, std::numeric_limits<float>::infinity()}, state); });
    auto bad = c;
    bad.ssm_groups = 3;
    rejects([&] { recurrent_step(model, bad, 0, tokens[0], state); });
    bad = c;
    bad.norm_epsilon = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { recurrent_step(model, bad, 0, tokens[0], state); });
}

} // namespace

int main() {
    sequence(false);
    sequence(true);
    for (auto fault : {Fault::conv_shape, Fault::conv_rotation, Fault::rate, Fault::output}) {
        const auto model = fixture(true, fault);
        const auto valid = fixture(true);
        RecurrentState state;
        rejects([&] { recurrent_step(model, config(), 0, Values{1, 2}, state); });
        RecurrentState proposed;
        rejects([&] { recurrent_pair(model, config(), 0, Values{1, 2}, Values{2, 1}, state, proposed); });
        // Even a final projection error must leave both checkpoints unbound.
        require(recurrent_step(valid, config(), 0, Values{0, 0}, proposed) == Values(2));
        require(recurrent_step(valid, config(), 0, Values{0, 0}, state) == Values(2));
    }
    std::cout << "Recurrent target controls passed\n";
}

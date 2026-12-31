#include "bytespec/mtp_qkv.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using namespace bytespec;
using Buffer = std::vector<std::byte>;

void require(bool ok) {
    if (!ok) throw std::runtime_error("MTP QKV control failed");
}

template<class F> void rejects(F operation) {
    try { operation(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Expected invalid MTP QKV input to be rejected");
}

void integer(Buffer& b, std::uint64_t x, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i)
        b.push_back(static_cast<std::byte>((x >> (8 * i)) & 255));
}

void text(Buffer& b, std::string_view s) {
    integer(b, s.size(), 8);
    for (char c : s) b.push_back(static_cast<std::byte>(c));
}

enum class Fault { none, rotation, shape, type, gamma, scale };

void fixture(const std::string& path, Fault fault) {
    Buffer header, data;
    integer(header, 0x46554747, 4);
    integer(header, 3, 4);
    integer(header, 5, 8);
    integer(header, 2, 8);
    text(header, "general.architecture");
    integer(header, 8, 4);
    text(header, "qwen4exp");
    text(header, "prism.hadamard.weight_names");
    integer(header, 9, 4);
    integer(header, 8, 4);
    integer(header, 1, 8);
    text(header, fault == Fault::rotation ? "blk.40.attn_q.weight" : "blk.0.other.weight");
    const auto tensor = [&](const std::string& name, std::size_t columns,
                            std::size_t rows, unsigned type) {
        data.resize((data.size() + 31) & ~std::size_t(31));
        text(header, "blk.40." + name + ".weight");
        integer(header, rows ? 2 : 1, 4);
        integer(header, columns, 8);
        if (rows) integer(header, rows, 8);
        integer(header, type, 4);
        integer(header, data.size(), 8);
    };
    const auto projection = [&](const std::string& name, unsigned rows, unsigned base) {
        const bool wrong_type = name == "attn_v" && fault == Fault::type;
        tensor(name, 32, rows, wrong_type ? 0 : 8);
        for (unsigned row = 0; row < rows; ++row) {
            if (wrong_type) {
                data.resize(data.size() + 32 * 4);
                continue;
            }
            // Each row has distinct signed coefficients and scale. The
            // reference below computes the dot independently of the decoder.
            integer(data, fault == Fault::scale && name == "attn_k" && row == 0
                          ? 0x7c00 : 0x3800, 2);
            integer(data, base + row, 1);
            integer(data, 255 - row, 1);
            data.resize(data.size() + 30);
        }
    };
    projection("attn_q", fault == Fault::shape ? 12 : 16, 1);
    projection("attn_k", 4, 3);
    projection("attn_v", 4, 5);
    for (unsigned n = 0; n < 2; ++n) {
        tensor(n ? "attn_k_norm" : "attn_q_norm", 2, 0, 0);
        const float gamma = fault == Fault::gamma && n == 1
            ? std::numeric_limits<float>::infinity() : static_cast<float>(n + 1);
        integer(data, std::bit_cast<std::uint32_t>(gamma), 4);
        integer(data, std::bit_cast<std::uint32_t>(-gamma), 4);
    }
    header.resize((header.size() + 31) & ~std::size_t(31));
    auto* f = std::fopen(path.c_str(), "wb");
    require(f != nullptr);
    const bool ok = std::fwrite(header.data(), 1, header.size(), f) == header.size() &&
                    std::fwrite(data.data(), 1, data.size(), f) == data.size();
    require(std::fclose(f) == 0 && ok);
}

Qwen4Config config() {
    Qwen4Config c{};
    c.layers = 41;
    c.nextn_layers = 1;
    c.embedding = 32;
    c.heads = 4;
    c.kv_heads = 2;
    c.key_width = c.value_width = 2;
    c.norm_epsilon = 0.25;
    return c;
}

double dot(unsigned base, std::size_t row) {
    return static_cast<double>(base) + 1.5 * static_cast<double>(row) + 0.5;
}

void close(float actual, double expected) {
    require(std::abs(static_cast<double>(actual) - expected) < 1e-6);
}

void test(const std::string& path, Fault fault) {
    fixture(path, fault);
    ModelFile model(path);
    auto c = config();
    if (fault != Fault::none && fault != Fault::scale) {
        rejects([&] { (void)bind_mtp_qkv(model, c); });
        return;
    }
    const auto w = bind_mtp_qkv(model, c);
    require(w.q.data() == model.tensor("blk.40.attn_q.weight").data());
    require(w.k.data() == model.tensor("blk.40.attn_k.weight").data());
    require(w.v.data() == model.tensor("blk.40.attn_v.weight").data());
    std::vector<float> x(32);
    x[0] = 2;
    x[1] = -1;
    if (fault == Fault::scale) {
        rejects([&] { (void)mtp_qkv(c, w, x); });
        return;
    }
    const auto out = mtp_qkv(c, w, x);
    require(out.q.size() == 8 && out.raw_gate.size() == 8 &&
            out.k.size() == 4 && out.v.size() == 4);
    for (std::size_t h = 0; h < 4; ++h) {
        const double a = dot(1, h * 4), b = dot(1, h * 4 + 1);
        const double denom = std::sqrt((a*a + b*b)/2 + 0.25);
        close(out.q[h*2], a/denom);
        close(out.q[h*2+1], -b/denom);
        close(out.raw_gate[h*2], dot(1, h*4+2));
        close(out.raw_gate[h*2+1], dot(1, h*4+3));
    }
    for (std::size_t h = 0; h < 2; ++h) {
        const double a = dot(3, h*2), b = dot(3, h*2+1);
        const double denom = std::sqrt((a*a + b*b)/2 + 0.25);
        close(out.k[h*2], 2*a/denom);
        close(out.k[h*2+1], -2*b/denom);
        close(out.v[h*2], dot(5, h*2));
        close(out.v[h*2+1], dot(5, h*2+1));
    }
    const auto zero = mtp_qkv(c, w, std::vector<float>(32));
    require(zero.q == std::vector<float>(8) && zero.k == std::vector<float>(4) &&
            zero.v == std::vector<float>(4) && zero.raw_gate == std::vector<float>(8));
    auto bad = w;
    bad.q = w.q.first(w.q.size() - 1);
    rejects([&] { (void)mtp_qkv(c, bad, x); });
    bad = w;
    bad.k_norm.pop_back();
    rejects([&] { (void)mtp_qkv(c, bad, x); });
    rejects([&] { (void)mtp_qkv(c, w, std::span(x).first(31)); });
    x[0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { (void)mtp_qkv(c, w, x); });
    c.kv_heads = 3;
    rejects([&] { (void)bind_mtp_qkv(model, c); });
    c = config();
    c.norm_epsilon = 0;
    rejects([&] { (void)bind_mtp_qkv(model, c); });
}

} // namespace

int main() {
    try {
        auto path = (std::filesystem::temp_directory_path() / "bytespec-mtp-qkv-XXXXXX").string();
        const int fd = ::mkstemp(path.data());
        require(fd >= 0);
        ::close(fd);
        struct Cleanup {
            std::string path;
            ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
        } cleanup{path};
        for (auto fault : {Fault::none, Fault::rotation, Fault::shape, Fault::type,
                           Fault::gamma, Fault::scale})
            test(path, fault);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

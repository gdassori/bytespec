#include "bytespec/mtp_hc.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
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
    if (!ok) throw std::runtime_error("MTP HC binding control failed");
}

void integer(Buffer& b, std::uint64_t x, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i)
        b.push_back(static_cast<std::byte>((x >> (8 * i)) & 255));
}

void text(Buffer& b, std::string_view s) {
    integer(b, s.size(), 8);
    for (char c : s) b.push_back(static_cast<std::byte>(c));
}

enum class Fault { none, forward, inverse, malformed, shape, type, missing, gamma };

// Exact block-40 tensor dimensions. Only gamma and a few Q8_0 coefficients
// need nonzero values for this analytical projection and split-order control.
void fixture(const std::string& path, Fault fault) {
    Buffer header, data;
    integer(header, 0x46554747, 4);
    integer(header, 3, 4);
    integer(header, 9, 8);
    integer(header, 2, 8);
    text(header, "general.architecture");
    integer(header, 8, 4);
    text(header, "qwen4exp");
    text(header, fault == Fault::inverse ? "prism.hadamard.inverse_weight_names"
                                         : "prism.hadamard.weight_names");
    integer(header, 9, 4);
    integer(header, fault == Fault::malformed ? 4 : 8, 4);
    integer(header, 1, 8);
    if (fault == Fault::malformed) integer(header, 42, 4);
    else if (fault == Fault::forward) text(header, "blk.40.hc_ffn_up.weight");
    else if (fault == Fault::inverse) text(header, "blk.40.nextn.hc_head_down.weight");
    else text(header, "blk.0.ffn_gate_exps.weight");

    const auto tensor = [&](const std::string& name, std::size_t columns,
                            std::size_t rows, unsigned type) {
        text(header, name);
        integer(header, rows ? 2 : 1, 4);
        integer(header, columns, 8);
        if (rows) integer(header, rows, 8);
        integer(header, type, 4);
        integer(header, data.size(), 8);
    };
    data.reserve(14 * 1024 * 1024);
    for (unsigned i = 0; i < 3; ++i) {
        const std::string stem = i == 0 ? "blk.40.hc_attn" :
                                 i == 1 ? "blk.40.hc_ffn" : "blk.40.nextn.hc_head";
        const float gamma = fault == Fault::gamma && i == 1
            ? std::numeric_limits<float>::infinity() : static_cast<float>(i + 1);
        tensor(stem + "_norm.weight", 8192, 0, 0);
        for (unsigned j = 0; j < 8192; ++j)
            integer(data, std::bit_cast<std::uint32_t>(gamma), 4);
        const unsigned rows = i == 2 ? 256 : 260;
        tensor(stem + (i == 2 ? "_down.weight" : "_down_inject.weight"), 8192, rows, 8);
        const std::size_t start = data.size(), stride = 8192 / 32 * 34;
        data.resize(start + stride * rows);
        for (unsigned row = 256; row < rows; ++row) {
            const auto pos = start + row * stride;
            data[pos + 1] = std::byte{0x3c}; // FP16 unit scale.
            data[pos + 2] = static_cast<std::byte>(row - 255);
        }
        const bool wrong_type = i == 2 && fault == Fault::type;
        const bool transpose = i == 0 && fault == Fault::shape;
        tensor(stem + (fault == Fault::missing && i == 1 ? "_other.weight" : "_up.weight"),
               transpose ? 8192 : 256, transpose ? 256 : 8192, wrong_type ? 1 : 8);
        data.resize(data.size() + (wrong_type ? 256 * 8192 * 2 : 256 * 8192 / 32 * 34));
    }
    header.resize((header.size() + 31) & ~std::size_t(31));
    auto* file = std::fopen(path.c_str(), "wb");
    require(file != nullptr);
    const bool ok = std::fwrite(header.data(), 1, header.size(), file) == header.size() &&
                    std::fwrite(data.data(), 1, data.size(), file) == data.size();
    require(std::fclose(file) == 0 && ok);
}

void test(const std::string& path, Fault fault) {
    fixture(path, fault);
    ModelFile model(path);
    Qwen4Config c{};
    c.layers = 41;
    c.nextn_layers = 1;
    c.embedding = 2048;
    c.hc = 4;
    c.hc_rank = 256;
    c.norm_epsilon = 0.75;
    if (fault != Fault::none) {
        try { (void)bind_mtp_hc(model, c); }
        catch (const std::out_of_range&) { require(fault == Fault::missing); return; }
        catch (const std::runtime_error&) { require(fault != Fault::missing); return; }
        throw std::runtime_error("Expected malformed HC binding to be rejected");
    }
    const auto bound = bind_mtp_hc(model, c);
    require(bound.attention.down.data.data() == model.tensor("blk.40.hc_attn_down_inject.weight").data());
    require(bound.ffn.up.data.data() == model.tensor("blk.40.hc_ffn_up.weight").data());
    require(bound.head.down.data.data() == model.tensor("blk.40.nextn.hc_head_down.weight").data());
    const auto copy = bound;
    require(copy.head.view().norm.data() != bound.head.view().norm.data());
    const std::vector<float> residual(8192, 0.5F);
    const auto attention = hc_mix(c, bound.attention.view(), residual);
    const auto ffn = hc_mix(c, bound.ffn.view(), residual);
    const auto head = hc_head(c, bound.head.view(), residual);
    require(attention.mixed == std::vector<float>(2048, 0.25F));
    require(ffn.mixed == std::vector<float>(2048, 0.5F));
    require(head == std::vector<float>(2048, 0.75F));
    require(attention.injection == std::vector<float>{0.125F, 0.25F, 0.375F, 0.5F});
    require(ffn.injection == std::vector<float>{0.25F, 0.5F, 0.75F, 1.F});
}

} // namespace

int main() {
    try {
        auto path = (std::filesystem::temp_directory_path() / "bytespec-mtp-hc-XXXXXX").string();
        const int fd = ::mkstemp(path.data());
        require(fd >= 0);
        ::close(fd);
        struct Cleanup {
            std::string path;
            ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
        } cleanup{path};
        for (auto fault : {Fault::none, Fault::forward, Fault::inverse, Fault::malformed,
                           Fault::shape, Fault::type, Fault::missing, Fault::gamma})
            test(path, fault);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

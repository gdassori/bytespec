#include "bytespec/infer_mat.hpp"
#include "bytespec/profile.hpp"
#include "bytespec/quant.hpp"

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
constexpr auto grouped = "blk.0.ssm_out.weight";
constexpr auto experts = "blk.0.ffn_down_exps.weight";
constexpr auto shared = "blk.0.ffn_up_shexp.weight";
constexpr auto plain = "blk.0.ffn_gate_inp_shexp.weight";
constexpr std::array signs12{1,-1,-1,1, -1,1,-1,1, 1,1,-1,-1};
constexpr std::array signs4{-1,-1,1,-1};

void require(bool ok) {
    if (!ok) throw std::runtime_error("Projection control failed");
}

void near(double actual, double expected) {
    require(std::abs(actual - expected) < 1e-5);
}

template<class F> void rejects(F operation) {
    try { operation(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Invalid projection was accepted");
}

void integer(Bytes& data, std::uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
        data.push_back(static_cast<std::byte>((value >> (8*i)) & 255));
}

void text(Bytes& data, std::string_view value) {
    integer(data, value.size(), 8);
    for (char c : value) data.push_back(static_cast<std::byte>(c));
}

enum class Fault { none, identity, version, duplicate, block, count, sign, widths, groups, inverse };

void fixture(const char* path, Fault fault) {
    Bytes header, data;
    integer(header, 0x46554747, 4);
    integer(header, 3, 4);
    integer(header, 4, 8);
    integer(header, 13 + static_cast<unsigned>(fault == Fault::inverse), 8);
    const auto field = [&](const std::string& key, unsigned type) {
        text(header, key);
        integer(header, type, 4);
    };
    const auto array = [&](const std::string& key, unsigned type, unsigned count) {
        field("prism.hadamard." + key, 9);
        integer(header, type, 4);
        integer(header, count, 8);
    };
    field("general.architecture", 8);
    text(header, "qwen4exp");
    field("prism.hadamard.version", 4);
    integer(header, fault == Fault::version ? 4 : 3, 4);
    field("prism.hadamard.axis", 8);
    text(header, "input-last-dimension");
    field("prism.hadamard.transform", 8);
    text(header, "normalized-sylvester-walsh-hadamard");
    field("prism.hadamard.block_size", 4);
    integer(header, 4, 4);
    array("weight_names", 8, 3);
    text(header, grouped);
    text(header, experts);
    text(header, fault == Fault::duplicate ? grouped : shared);
    array("block_sizes", 4, fault == Fault::count ? 2 : 3);
    integer(header, 4, 4);
    integer(header, fault == Fault::block ? 3 : 2, 4);
    if (fault != Fault::count) integer(header, 0, 4);
    field("prism.hadamard.sign_mode", 8);
    text(header, fault == Fault::identity ? "identity" : "explicit");
    array("sign_widths", 5, 2);
    integer(header, 12, 4);
    integer(header, fault == Fault::widths ? 5 : 4, 4);
    array("sign_values", 5, 16);
    for (int s : signs12) integer(header, static_cast<std::uint32_t>(s), 4);
    for (int s : signs4) integer(header, static_cast<std::uint32_t>(fault == Fault::sign ? 0 : s), 4);
    field("prism.hadamard.gdn_v_grouped", 7);
    integer(header, 1, 1);
    field("qwen4exp.ssm.group_count", 4);
    integer(header, fault == Fault::groups ? 4 : 2, 4);
    field("qwen4exp.ssm.time_step_rank", 4);
    integer(header, 6, 4);
    if (fault == Fault::inverse) {
        array("inverse_weight_names", 8, 1);
        text(header, grouped);
    }
    const auto tensor = [&](const char* name, std::initializer_list<unsigned> shape,
                            std::initializer_list<float> values) {
        data.resize((data.size() + 31) & ~std::size_t(31));
        text(header, name);
        integer(header, shape.size(), 4);
        for (auto n : shape) integer(header, n, 8);
        integer(header, 0, 4);
        integer(header, data.size(), 8);
        for (float v : values) integer(data, std::bit_cast<std::uint32_t>(v), 4);
    };
    tensor(grouped, {12,2}, {1,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,1,0,0,0,0,0,0,-2});
    tensor(experts, {4,2,2}, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
    tensor(shared, {4,1}, {0,0,1,0});
    tensor(plain, {4}, {0,1,0,0});
    header.resize((header.size() + 31) & ~std::size_t(31));
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    stream.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    stream.close();
    require(stream.good());
}

// Dense closed-form entries of a normalized Sylvester matrix, without using
// the implementation's in-place butterfly or its head index calculation.
double expected(std::span<const float> x, std::span<const int> signs, bool identity,
                unsigned block, unsigned row) {
    double sum = 0;
    for (unsigned column = 0; column < block; ++column) {
        const auto i = row - (row % block) + column;
        const int h = std::popcount(row & column) % 2 ? -1 : 1;
        sum += static_cast<double>(x[i])*h*(identity ? 1 : signs[i]);
    }
    return sum/std::sqrt(block);
}

void check_basis(const char* path, Fault fault) {
    fixture(path, fault);
    const ModelFile m(path);
    const std::array tiled{1.F,2.F,3.F,4.F,5.F,6.F,7.F,8.F,9.F,10.F,11.F,12.F};
    const bool identity = fault == Fault::identity;
    if (fault != Fault::none && !identity) {
        rejects([&] { transform_input(m, grouped, tiled); });
        return;
    }
    // Two groups, six heads of width two. Group before applying signs.
    const std::array grouped_order{1.F,2.F,5.F,6.F,9.F,10.F,3.F,4.F,7.F,8.F,11.F,12.F};
    const auto rotated = transform_input(m, grouped, tiled);
    require(rotated.size() == tiled.size());
    for (unsigned i = 0; i < tiled.size(); ++i)
        near(rotated[i], expected(grouped_order, signs12, identity, 4, i));
    const auto y = project(m, grouped, tiled, 2);
    require(y.size() == 2);
    near(y[0], rotated[0]);
    near(y[1], rotated[4] - 2*rotated[11]);

    const std::array x{1.F,2.F,4.F,8.F};
    for (unsigned id = 0; id < 2; ++id) {
        const auto z = project_expert(m, experts, x, 2, id, 2);
        require(z.size() == 2);
        for (unsigned i = 0; i < 2; ++i)
            near(z[i], expected(x, signs4, identity, 2, 2*id + i));
    }
    near(project(m, shared, x, 1).at(0), expected(x, signs4, identity, 4, 2));
    near(project(m, plain, x, 1).at(0), 2);
    require(read_vector(m, plain, 4) == std::vector<float>({0,1,0,0}));
    rejects([&] { read_vector(m, grouped, 24); });
    rejects([&] { read_vector(m, plain, 3); });
    rejects([&] { transform_input(m, grouped, x); });
    rejects([&] { transform_input(m, shared, std::span(x).first(3)); });
    rejects([&] { project(m, shared, x, 2); });
    rejects([&] { project_expert(m, experts, x, 2, 2, 2); });
    rejects([&] { project_expert(m, experts, x, 2, 0, 1); });
}

void check_parallel() {
    // Cross the parallel threshold and leave a remainder when split six ways.
    constexpr std::size_t width = 256, rows = 65;
    std::vector<float> weights(width*rows), x(width), y(rows);
    x[0] = 2;
    x.back() = -1;
    for (std::size_t i = 0; i < rows; ++i) {
        weights[width*i] = static_cast<float>(i);
        weights[width*i + width - 1] = 3;
    }
    const auto bytes = std::as_bytes(std::span(weights));
    parallel_matvec(0, bytes, x, y);
    for (std::size_t i = 0; i < rows; ++i) near(y[i], 2*static_cast<double>(i) - 3);
    decode_profile = {};
    std::vector<float> a(rows), b(rows);
    parallel_pair(0,bytes,x,x,a,b);
    require(a==y && b==y);
    require(decode_profile.matrices[0].packed_bytes==bytes.size()*2);
    std::vector<std::byte> u27(rows*width/128*80);
    parallel_pair(66,u27,x,x,a,b);
    const auto passes=ternary_avx2_available()?1u:2u;
    require(decode_profile.matrices[66].packed_bytes==u27.size()*passes);
    rejects([&] { parallel_matvec(0, bytes, x, {}); });
    rejects([&] { parallel_matvec(0, bytes.subspan(1), x, y); });
    weights.back() = std::numeric_limits<float>::infinity();
    rejects([&] { parallel_matvec(0, bytes, x, y); });
}

} // namespace

int main() {
    char path[] = "/tmp/bytespec-infer-mat-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    ::close(fd);
    try {
        for (auto fault : {Fault::none, Fault::identity, Fault::version, Fault::duplicate, Fault::block,
                           Fault::count, Fault::sign, Fault::widths, Fault::groups, Fault::inverse})
            check_basis(path, fault);
        check_parallel();
        std::remove(path);
        std::cout << "Projection and PRISM controls passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::remove(path);
        std::cerr << e.what() << '\n';
        return 1;
    }
}

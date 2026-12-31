#include "bytespec/mtp_qkv.hpp"
#include "bytespec/quant.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace bytespec {
namespace {

struct Geometry {
    std::size_t width, heads, kv_heads, dim;
};

Geometry geometry(const Qwen4Config& c) {
    if (c.layers < 2 || c.layers > 4096 || c.nextn_layers != 1 ||
        !c.embedding || c.embedding > 65536 || c.embedding % 32 ||
        !c.heads || c.heads > 1024 || !c.kv_heads || c.heads % c.kv_heads ||
        !c.key_width || c.key_width > 8192 || c.key_width != c.value_width ||
        !std::isfinite(c.norm_epsilon) || c.norm_epsilon <= 0 ||
        c.norm_epsilon < std::numeric_limits<float>::min() ||
        c.norm_epsilon > std::numeric_limits<float>::max())
        throw std::runtime_error("Invalid MTP QKV geometry");
    return {c.embedding, c.heads, c.kv_heads, c.key_width};
}

std::span<const std::byte> checked(const ModelFile& model, const std::string& name,
                                   std::uint32_t type, const std::vector<std::uint64_t>& shape) {
    const auto& tensor = model.directory().at(name);
    if (tensor.layout.id != type || tensor.shape != shape)
        throw std::runtime_error("Invalid MTP QKV weight type or shape: " + name);
    model.require_unrotated(name);
    return model.tensor(name);
}

void validate_norm(std::span<const float> norm, std::size_t dim) {
    if (norm.size() != dim || !std::all_of(norm.begin(), norm.end(),
                                          [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid MTP QKV RMS weights");
}

void normalize(std::span<float> x, std::span<const float> gamma, double epsilon) {
    double sum = 0;
    for (float value : x) sum += static_cast<double>(value) * value;
    const double denom = std::sqrt(sum / static_cast<double>(x.size()) + epsilon);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double value = static_cast<double>(x[i]) * gamma[i] / denom;
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::runtime_error("Non-finite MTP QKV RMS output");
        x[i] = static_cast<float>(value);
    }
}

} // namespace

MtpQkvWeights bind_mtp_qkv(const ModelFile& model, const Qwen4Config& c) {
    const auto g = geometry(c);
    if (model.directory().architecture != "qwen4exp")
        throw std::runtime_error("Expected Qwen4 architecture");
    const auto prefix = "blk." + std::to_string(c.layers - 1) + ".";
    const auto packed = [&](const std::string& stem, std::size_t rows) {
        return checked(model, prefix + stem + ".weight", 8, {g.width, rows});
    };
    const auto norm = [&](const std::string& stem) {
        std::vector<float> values(g.dim);
        decode_row(0, checked(model, prefix + stem + ".weight", 0, {g.dim}), values);
        validate_norm(values, g.dim);
        return values;
    };
    return {packed("attn_q", 2 * g.heads * g.dim),
            packed("attn_k", g.kv_heads * g.dim),
            packed("attn_v", g.kv_heads * g.dim),
            norm("attn_q_norm"), norm("attn_k_norm")};
}

MtpQkv mtp_qkv(const Qwen4Config& c, const MtpQkvWeights& w, std::span<const float> mixed) {
    const auto g = geometry(c);
    if (mixed.size() != g.width)
        throw std::runtime_error("Invalid MTP QKV activation width");
    validate_norm(w.q_norm, g.dim);
    validate_norm(w.k_norm, g.dim);
    const auto stride = g.width / 32 * 34;
    // Division avoids multiplying an untrusted row count by the stride.
    const auto check = [stride](std::span<const std::byte> data, std::size_t rows) {
        if (data.size() % stride || data.size() / stride != rows)
            throw std::runtime_error("Invalid MTP QKV packed matrix size");
    };
    check(w.q, 2 * g.heads * g.dim);
    check(w.k, g.kv_heads * g.dim);
    check(w.v, g.kv_heads * g.dim);
    MtpQkv result;
    result.q.resize(g.heads * g.dim);
    result.raw_gate.resize(result.q.size());
    result.k.resize(g.kv_heads * g.dim);
    result.v.resize(result.k.size());

    // Consume each Q/gate head pair from the mapped rows without a dense
    // weight buffer or a temporary concatenated query/gate activation.
    for (std::size_t h = 0; h < g.heads; ++h) {
        auto q = std::span(result.q).subspan(h * g.dim, g.dim);
        auto gate = std::span(result.raw_gate).subspan(h * g.dim, g.dim);
        const auto offset = 2 * h * g.dim * stride;
        matvec(8, w.q.subspan(offset, g.dim * stride), mixed, q);
        matvec(8, w.q.subspan(offset + g.dim * stride, g.dim * stride), mixed, gate);
        normalize(q, w.q_norm, c.norm_epsilon);
    }
    matvec(8, w.k, mixed, result.k);
    matvec(8, w.v, mixed, result.v);
    for (std::size_t h = 0; h < g.kv_heads; ++h)
        normalize(std::span(result.k).subspan(h * g.dim, g.dim), w.k_norm, c.norm_epsilon);
    return result;
}

} // namespace bytespec

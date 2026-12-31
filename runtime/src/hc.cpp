#include "bytespec/hc.hpp"
#include "bytespec/quant.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace bytespec {
namespace {

// Match the bounded Qwen4Config reader even for manually constructed configs.
constexpr std::size_t max_lanes = 64, max_width = 65536, max_rank = 8192;

float narrow(double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw std::runtime_error("HC result exceeds FP32 range");
    return static_cast<float>(value);
}

double sigmoid(double x) {
    if (x >= 0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

void validate_matrix(const HcMatrix& m, std::size_t columns, std::size_t rows) {
    if (m.columns != columns || m.rows != rows)
        throw std::runtime_error("HC projection dimensions do not match the model");
    const auto layout = quant_layout(m.type);
    if (columns % layout.elements || m.data.size() % rows ||
        m.data.size() / rows != columns / layout.elements * layout.bytes)
        throw std::runtime_error("Invalid packed HC projection size");
}

HcMix mix(const Qwen4Config& c, const HcWeights& w,
          std::span<const float> residual, bool with_injection) {
    const std::size_t lanes = c.hc, d = c.embedding, rank = c.hc_rank;
    if (lanes < 2 || lanes > max_lanes || !d || d > max_width || !rank ||
        rank > max_rank || !std::isfinite(c.norm_epsilon) || c.norm_epsilon <= 0)
        throw std::runtime_error("Invalid HC configuration");
    const std::size_t n = lanes * d, down_rows = rank + (with_injection ? lanes : 0);
    if (residual.size() != n || w.norm.size() != n)
        throw std::runtime_error("Invalid HC residual or norm shape");
    validate_matrix(w.down, n, down_rows);
    validate_matrix(w.up, rank, n);

    // RMS is per lane. The learned gamma is already folded into the checkpoint.
    std::vector<float> flat(n);
    for (std::size_t start = 0; start < n; start += d) {
        double sum = 0;
        for (const double x : residual.subspan(start, d)) sum += x * x;
        const double scale = 1 / std::sqrt(sum / static_cast<double>(d) + c.norm_epsilon);
        for (std::size_t i = start; i < start + d; ++i)
            flat[i] = narrow(residual[i] * scale * w.norm[i]);
    }

    const double inv_lanes = 1.0 / static_cast<double>(lanes);
    std::vector<float> down(down_rows), gate(n);
    auto project_matrix=[](const HcMatrix& m, std::span<const float> in, std::span<float> out) {
        if(m.apply) m.apply(in,out);
        else matvec_optimized(m.type,m.data,in,out);
    };
    project_matrix(w.down, flat, down);
    for (std::size_t i = 0; i < rank; ++i) {
        const double low = down[i] * inv_lanes;
        down[i] = narrow(low * sigmoid(low));
    }
    project_matrix(w.up, std::span(down).first(rank), gate);

    HcMix output;
    output.mixed.resize(d);
    for (std::size_t j = 0; j < d; ++j) {
        double sum = 0;
        for (std::size_t i = j; i < n; i += d) sum += flat[i] * sigmoid(gate[i]);
        output.mixed[j] = narrow(sum * inv_lanes);
    }
    if (with_injection) {
        output.injection.resize(lanes);
        for (std::size_t i = 0; i < lanes; ++i)
            output.injection[i] = narrow(down[rank + i] * inv_lanes);
    }
    return output;
}

} // namespace

HcMix hc_mix(const Qwen4Config& config, const HcWeights& weights,
             std::span<const float> residual) {
    return mix(config, weights, residual, true);
}

std::vector<float> hc_head(const Qwen4Config& config, const HcWeights& weights,
                           std::span<const float> residual) {
    return mix(config, weights, residual, false).mixed;
}

std::vector<float> hc_combine(std::span<const float> residual,
                              std::span<const float> block,
                              std::span<const float> injection) {
    const auto d = block.size(), lanes = injection.size();
    if (lanes < 2 || lanes > max_lanes || !d || d > max_width || residual.size() != d * lanes)
        throw std::runtime_error("Invalid HC scatter geometry");
    std::vector<float> out(residual.size());
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        if (!std::isfinite(injection[lane])) throw std::runtime_error("Non-finite HC injection");
        const double scale = 2 * sigmoid(injection[lane]);
        for (std::size_t j = 0; j < d; ++j) {
            const auto i = lane * d + j;
            out[i] = narrow(residual[i] + scale * block[j]);
        }
    }
    return out;
}

} // namespace bytespec

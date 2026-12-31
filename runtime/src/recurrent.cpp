#include "bytespec/recurrent.hpp"

#include "bytespec/gated_activation.hpp"
#include "bytespec/infer_mat.hpp"
#include "bytespec/rms_norm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace bytespec {
namespace {

std::vector<float> project_pair(const ModelFile& model, const std::string& prefix,
                                std::span<const float> input, const char* combined,
                                const char* first, std::size_t first_rows,
                                const char* second, std::size_t second_rows) {
    const auto name = prefix + combined + ".weight";
    const auto& tensors = model.directory().tensors;
    if (std::any_of(tensors.begin(), tensors.end(),
                    [&](const Tensor& t) { return t.name == name; }))
        return project(model, name, input, first_rows + second_rows);
    auto result = project(model, prefix + first + ".weight", input, first_rows);
    const auto tail = project(model, prefix + second + ".weight", input, second_rows);
    result.insert(result.end(), tail.begin(), tail.end());
    return result;
}

void convolve(const ModelFile& model, const std::string& name, std::size_t taps,
              std::span<float> qkv, std::span<const float> history,
              std::vector<float>& next_history) {
    const auto& kernel = model.directory().at(name);
    if (kernel.layout.id != 0 || kernel.shape.size() != 2 ||
        kernel.shape[0] != taps || kernel.shape[1] != qkv.size())
        throw std::invalid_argument("Invalid recurrent convolution: " + name);
    const auto coeff = read_vector(model, name, taps * qkv.size());

    const auto last = taps - 1;
    if (last) {
        next_history.resize(last * qkv.size());
        if (!history.empty()) {
            const auto retained = history.subspan(qkv.size());
            std::copy(retained.begin(), retained.end(), next_history.begin());
        }
        std::copy(qkv.begin(), qkv.end(), std::span(next_history).last(qkv.size()).begin());
    }
    for (std::size_t i = 0; i < qkv.size(); ++i) {
        float y = 0;
        if (!history.empty())
            for (std::size_t t = 0; t < last; ++t)
                y += history[t * qkv.size() + i] * coeff[i * taps + t];
        y += qkv[i] * coeff[i * taps + last];
        if (!std::isfinite(y)) throw std::overflow_error("Recurrent convolution overflow");
        qkv[i] = y * static_cast<float>(detail::stable_sigmoid(y));
    }
}

void normalize_qk(std::span<float> head, double epsilon) {
    double sum = 0;
    for (double x : head) sum += x * x;
    const double scale = 1.0 / std::sqrt(sum + epsilon);
    for (float& x : head) x = static_cast<float>(x * scale);
}

// Each row predicts one value channel from the decayed memory. Correct
// the row along the current key, then read it with the current query.
float update_row(std::span<float> row, std::span<const float> key,
                 std::span<const float> query, float value, float decay, float beta) {
    float prediction = 0;
    for (std::size_t i = 0; i < row.size(); ++i) {
        row[i] *= decay;
        prediction += row[i] * key[i];
    }
    const float residual = beta * (value - prediction);
    float output = 0;
    for (std::size_t i = 0; i < row.size(); ++i) {
        row[i] += residual * key[i];
        output += row[i] * query[i];
    }
    return output;
}

} // namespace

std::vector<float> recurrent_step(const ModelFile& model, const Qwen4Config& c,
                                  std::uint32_t layer, std::span<const float> mixed,
                                  RecurrentState& state) {
    const std::size_t d = c.ssm_state, groups = c.ssm_groups, heads = c.ssm_rank;
    const std::size_t inner = c.ssm_inner, taps = c.ssm_conv;
    if (model.directory().architecture != "qwen4exp" ||
        c.nextn_layers >= c.layers || layer >= c.layers - c.nextn_layers ||
        c.recurrent.size() != c.layers || !c.recurrent[layer] ||
        !c.embedding || c.embedding > 65536 || mixed.size() != c.embedding ||
        !d || !groups || !heads ||
        heads % groups || !inner || inner > 65536 || inner % d || inner / d != heads ||
        !taps || taps > 1024 || !std::isfinite(c.norm_epsilon) ||
        c.norm_epsilon < std::numeric_limits<float>::min() ||
        c.norm_epsilon > std::numeric_limits<float>::max())
        throw std::invalid_argument("Invalid recurrent target geometry");
    if (!std::all_of(mixed.begin(), mixed.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Nonfinite recurrent input");

    const auto key_width = groups * d;
    const auto channels = 2 * key_width + inner;
    if (state.model_ && (state.model_ != &model || state.layer_ != layer ||
                        state.history_.size() != (taps - 1) * channels ||
                        state.memory_.size() != inner * d))
        throw std::invalid_argument("Incompatible recurrent checkpoint");

    const std::string prefix = "blk." + std::to_string(layer) + ".";
    auto qkvz = project_pair(model, prefix, mixed, "attn_qkv_gate",
                             "attn_qkv", channels, "attn_gate", inner);
    const auto ba = project_pair(model, prefix, mixed, "ssm_beta_alpha",
                                 "ssm_beta", heads, "ssm_alpha", heads);
    const auto control = [&](const std::string& name, std::size_t count) {
        const auto& tensor = model.directory().at(name);
        if (tensor.shape.size() != 1 || tensor.shape.front() != count)
            throw std::invalid_argument("Invalid recurrent control shape: " + name);
        return read_vector(model, name, count);
    };
    const auto bias = control(prefix + "ssm_dt.bias", heads);
    const auto rate = control(prefix + "ssm_a", heads);
    const auto gamma = control(prefix + "ssm_norm.weight", d);

    RecurrentState next;
    next.model_ = &model;
    next.layer_ = layer;
    auto qkv = std::span(qkvz).first(channels);
    convolve(model, prefix + "ssm_conv1d.weight", taps, qkv, state.history_, next.history_);
    for (std::size_t i = 0; i < 2 * key_width; i += d)
        normalize_qk(qkv.subspan(i, d), c.norm_epsilon);

    next.memory_ = state.memory_;
    next.memory_.resize(inner * d);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> output(inner);
    for (std::size_t h = 0; h < heads; ++h) {
        if (!std::isfinite(rate[h]) || rate[h] > 0)
            throw std::invalid_argument("Invalid recurrent decay coefficient");
        const double alpha = static_cast<double>(ba[heads + h]) + bias[h];
        const double dt = std::max(alpha, 0.0) + std::log1p(std::exp(-std::abs(alpha)));
        const float decay = static_cast<float>(std::exp(rate[h] * dt));
        const float beta = static_cast<float>(detail::stable_sigmoid(ba[h]));
        const auto group = (h % groups) * d;
        const auto query = qkv.subspan(group, d);
        const auto key = qkv.subspan(key_width + group, d);
        auto head = std::span(output).subspan(h * d, d);
        for (std::size_t j = 0; j < d; ++j) {
            const auto index = h * d + j;
            auto row = std::span(next.memory_).subspan(index * d, d);
            const float value = qkv[2 * key_width + index];
            head[j] = scale * update_row(row, key, query, value, decay, beta);
        }
        const auto normalized = rms_norm(head, gamma, c.norm_epsilon);
        std::copy(normalized.begin(), normalized.end(), head.begin());
    }
    const auto gated = sigmoid_gate(std::span(qkvz).last(inner), output);
    auto result = project(model, prefix + "ssm_out.weight", gated, c.embedding);
    state = std::move(next);
    return result;
}

} // namespace bytespec

#include "bytespec/target_ffn.hpp"

#include "bytespec/expert_reduce.hpp"
#include "bytespec/expert_select.hpp"
#include "bytespec/gated_activation.hpp"
#include "bytespec/infer_mat.hpp"
#include "bytespec/quant.hpp"
#include "bytespec/rms_norm.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

namespace bytespec {
namespace {

using Floats = std::vector<float>;
using Input = std::span<const float>;
using Shape = std::vector<std::uint64_t>;

bool has(const ModelFile& model, const std::string& name) {
    return std::ranges::any_of(model.directory().tensors,
        [&](const Tensor& tensor) { return tensor.name == name; });
}

float checked(double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw std::overflow_error("Qwen4 layer value outside FP32 range");
    return static_cast<float>(value);
}

std::uint64_t little(std::span<const std::byte> bytes) {
    std::uint64_t word = 0;
    for (auto b : std::views::reverse(bytes))
        word = (word << 8) | std::to_integer<unsigned char>(b);
    return word;
}

double route_scale(const ModelFile& model) {
    constexpr auto name = "qwen4exp.expert_weights_scale";
    for (const auto& field : model.directory().metadata) {
        if (field.name != name) continue;
        const auto data = model.metadata_value(name);
        if (field.type != 6 || data.size() != 4)
            throw std::runtime_error("Expected FP32 expert weight scale");
        const float value = std::bit_cast<float>(static_cast<std::uint32_t>(little(data)));
        if (!std::isfinite(value) || value < 0)
            throw std::runtime_error("Invalid expert weight scale");
        return value == 0 ? 1 : value;
    }
    return 1;
}

using Slot = ExpertSlot;

// Tiered checkpoints partition global IDs independently for gate/up and down.
// Exactly one map owns each ID. The other map has the skipped-slot sentinel -1.
std::vector<Slot> bind_slots(const ModelFile& model, const std::string& prefix,
                            bool down, std::size_t count) {
    const std::string stack = prefix + (down ? "down_exps" : "gate_exps");
    const std::string map = prefix + (down ? "down_map_" : "gu_map_");
    const bool high = has(model, stack + "_hi.weight");
    if (high != has(model, map + "hi.weight") || high != has(model, map + "lo.weight") ||
        (!down && high != has(model, prefix + "up_exps_hi.weight")))
        throw std::runtime_error("Incomplete expert tier metadata");
    std::vector<Slot> slots;
    slots.reserve(count);
    if (!high) {
        for (std::size_t i = 0; i < count; ++i) slots.push_back({false, i, count});
        return slots;
    }
    const auto depth = [&](const std::string& suffix) {
        const auto& shape = model.directory().at(stack + suffix).shape;
        if (shape.size() != 3 || shape[2] == 0 || shape[2] > count)
            throw std::runtime_error("Invalid expert stack depth");
        return static_cast<std::size_t>(shape[2]);
    };
    const auto lo = depth(".weight");
    const auto hi = depth("_hi.weight");
    if (lo + hi != count) throw std::runtime_error("Invalid expert tier counts");
    const auto indices = [&](const std::string& name) {
        const auto& t = model.directory().at(name);
        model.require_unrotated(name);
        if (t.shape != Shape{1, count} || (t.layout.id != 0 && t.layout.id != 26))
            throw std::runtime_error("Invalid expert ID map");
        const auto data = model.tensor(name);
        std::vector<int> out;
        out.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto bits = static_cast<std::uint32_t>(little(data.subspan(4*i, 4)));
            const double id = t.layout.id == 0 ? static_cast<double>(std::bit_cast<float>(bits))
                                               : static_cast<double>(std::bit_cast<std::int32_t>(bits));
            if (!std::isfinite(id) || std::trunc(id) != id || id < -1 || id >= static_cast<double>(count))
                throw std::runtime_error("Invalid expert ID");
            out.push_back(static_cast<int>(id));
        }
        return out;
    };
    const auto low_ids = indices(map + "lo.weight");
    const auto high_ids = indices(map + "hi.weight");
    std::vector<bool> used(count);
    for (std::size_t i = 0; i < count; ++i) {
        const bool upper = high_ids[i] >= 0;
        if (upper == (low_ids[i] >= 0)) throw std::runtime_error("Ambiguous expert ID");
        const auto local = static_cast<std::size_t>(upper ? high_ids[i] : low_ids[i]);
        const auto n = upper ? hi : lo;
        const auto index = local + (upper ? lo : 0);
        if (local >= n || used[index]) throw std::runtime_error("Invalid expert tier mapping");
        used[index] = true;
        slots.push_back({upper, local, n});
    }
    return slots;
}

std::uint32_t scalar(const ModelFile& model, const std::string& key) {
    const std::string name = "qwen4exp.ple." + key;
    const auto data = model.metadata_value(name);
    if (model.directory().field(name).type != 4 || data.size() != 4)
        throw std::runtime_error("Expected UINT32 PLE metadata: " + name);
    return static_cast<std::uint32_t>(little(data));
}

std::vector<std::uint64_t> array(const ModelFile& model, const std::string& key, std::size_t n) {
    const std::string name = "qwen4exp.ple." + key;
    const auto data = model.metadata_value(name);
    if (model.directory().field(name).type != 9 || data.size() != 12 + 8*n ||
        little(data.first(4)) != 10 || little(data.subspan(4, 8)) != n)
        throw std::runtime_error("Expected UINT64 PLE array: " + name);
    std::vector<std::uint64_t> values(n);
    for (std::size_t i = 0; i < n; ++i) values[i] = little(data.subspan(12 + 8*i, 8));
    return values;
}

Floats gather(const ModelFile& model, const ModelFile& table, const Qwen4Config& c,
              std::span<const std::uint32_t> tokens, std::size_t order) {
    const auto per_order = scalar(model, "heads_per_ngram");
    const auto eos = scalar(model, "eos_token_id");
    const std::size_t heads = per_order * (order - 1);
    if (!heads || heads > 64 || heads * c.ple_embedding != c.embedding || eos >= c.vocab)
        throw std::runtime_error("Invalid PLE head configuration");
    const auto multipliers = array(model, "layer_multipliers", order);
    const auto offsets = array(model, "head_offsets", heads);
    const auto sizes = array(model, "head_vocab_sizes", heads);
    constexpr auto name = "per_layer_token_embd.weight";
    constexpr auto scale_name = "per_layer_token_embd.scale";
    const auto& t = table.directory().at(name);
    table.require_unrotated(name);
    if (t.shape.size() != 2 || t.shape[0] != c.ple_embedding)
        throw std::runtime_error("Invalid PLE table geometry");
    float scale = 1;
    if (has(table, scale_name) || has(model, scale_name)) {
        const auto& source = has(table, scale_name) ? table : model;
        if (source.directory().at(scale_name).layout.id != 0)
            throw std::runtime_error("Expected FP32 PLE table scale");
        scale = read_vector(source, scale_name, 1).front();
        if (!std::isfinite(scale) || scale <= 0) throw std::runtime_error("Invalid PLE scale");
    }
    const auto data = table.tensor(name);
    const std::size_t stride = data.size() / t.shape[1];
    Floats embedding(c.embedding);
    std::uint64_t hash = tokens.back() * multipliers.front();
    bool cut = false;
    for (std::size_t age = 1; age < order; ++age) {
        const auto token = cut || age >= tokens.size() ? eos : tokens[tokens.size() - 1 - age];
        if (token >= c.vocab) throw std::invalid_argument("Invalid PLE predecessor");
        cut = token == eos;
        hash ^= token * multipliers[age];
        for (std::size_t h = (age - 1)*per_order; h < age*per_order; ++h) {
            const auto limit = std::min<std::uint64_t>(t.shape[1], INT32_MAX);
            if (!sizes[h] || offsets[h] >= limit || sizes[h] > limit - offsets[h])
                throw std::runtime_error("Invalid PLE head range");
            const auto id = offsets[h] + hash % sizes[h];
            auto row = std::span(embedding).subspan(h*c.ple_embedding, c.ple_embedding);
            decode_row(t.layout.id, data.subspan(id*stride, stride), row);
            for (auto& x : row) x = checked(static_cast<double>(x)*scale);
        }
    }
    return embedding;
}

std::vector<SelectedExpert> route(Input logits, std::size_t active, double weight_scale) {
    const double max_logit = *std::max_element(logits.begin(), logits.end());
    Floats exp_logits;
    exp_logits.reserve(logits.size());
    for (float logit : logits) exp_logits.push_back(checked(std::exp(logit - max_logit)));
    // Normalizing only the selected mass cancels the full softmax denominator.
    auto selected = select_experts(logits, exp_logits, active);
    double mass = 0;
    for (auto item : selected) mass += item.weight;
    const double scale = weight_scale / mass;
    for (auto& item : selected) item.weight = checked(item.weight * scale);
    return selected;
}

struct Experts {
    const ModelFile& model;
    const std::string& prefix;
    const Qwen4Config& config;
    bool fused;
    std::vector<Slot> gu, down;

    template<std::size_t N>
    std::array<Floats, N> evaluate(std::size_t id, const std::array<Input, N>& mixed) const {
        const auto expert = [&](const char* part, const Slot& slot, const std::array<Input, N>& x,
                                std::size_t rows) -> std::array<Floats, N> {
            const auto name = prefix + part + (slot.high ? "_exps_hi.weight" : "_exps.weight");
            if constexpr (N == 1)
                return {project_expert(model, name, x[0], rows, slot.local, slot.count)};
            else
                return project_expert_pairwise(model, name, x[0], x[1], rows, slot.local, slot.count);
        };
        const std::size_t width = config.expert_width;
        std::array<Floats, N> activation;
        if (fused) {
            const auto both = expert("gate_up", gu[id], mixed, 2*width);
            for (std::size_t i = 0; i < N; ++i)
                activation[i] = swiglu(Input(both[i]).first(width), Input(both[i]).last(width));
        } else {
            const auto gate = expert("gate", gu[id], mixed, width);
            const auto up = expert("up", gu[id], mixed, width);
            for (std::size_t i = 0; i < N; ++i) activation[i] = swiglu(gate[i], up[i]);
        }
        std::array<Input, N> inputs;
        for (std::size_t i = 0; i < N; ++i) inputs[i] = activation[i];
        return expert("down", down[id], inputs, config.embedding);
    }
};

template<std::size_t N>
std::array<Floats, N> ffn(const ModelFile& model, const Qwen4Config& c,
                          std::uint32_t layer, const std::array<Input, N>& mixed) {
    if (model.directory().architecture != "qwen4exp" || c.embedding > 65536 ||
        c.expert_width > 65536 || c.shared_width > 65536 ||
        layer >= c.layers || !c.embedding || !c.expert_width || !c.shared_width ||
        !c.active_experts || c.experts > 65536 || c.active_experts > c.experts)
        throw std::invalid_argument("Invalid FFN geometry");
    for (auto x : mixed)
        if (x.size() != c.embedding) throw std::invalid_argument("Invalid FFN geometry");

    const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
    const auto dense = [&](const char* part, const std::array<Input, N>& x,
                           std::size_t rows) -> std::array<Floats, N> {
        const auto name = prefix + part + ".weight";
        if constexpr (N == 1) return {project(model, name, x[0], rows)};
        else return project_pairwise(model, name, x[0], x[1], rows);
    };
    const auto logits = dense("gate_inp", mixed, c.experts);
    const auto scale = route_scale(model);
    std::array<std::vector<SelectedExpert>, N> routes;
    for (std::size_t i = 0; i < N; ++i) routes[i] = route(logits[i], c.active_experts, scale);
    const bool fused = has(model, prefix + "gate_up_exps.weight");
    if (fused && (has(model, prefix + "gate_exps.weight") || has(model, prefix + "up_exps.weight") ||
                  has(model, prefix + "gate_exps_hi.weight")))
        throw std::runtime_error("Ambiguous expert gate/up weights");
    const Experts experts{model, prefix, c, fused, bind_slots(model, prefix, false, c.experts),
                          bind_slots(model, prefix, true, c.experts)};

    // Match global IDs before resolving their independent gate/up and down tiers.
    // Keep common results in rank order for each token's compensated reduction.
    std::array<std::vector<Floats>, N> common;
    if constexpr (N == 2) {
        std::vector<std::size_t> second_rank(c.experts, c.active_experts);
        for (std::size_t j = 0; j < c.active_experts; ++j) second_rank[routes[1][j].id] = j;
        for (auto& token : common) token.resize(c.active_experts);
        for (std::size_t j = 0; j < c.active_experts; ++j) {
            const auto id = routes[0][j].id;
            const auto k = second_rank[id];
            if (k == c.active_experts) continue;
            auto pair = experts.evaluate(id, mixed);
            common[0][j] = std::move(pair[0]);
            common[1][k] = std::move(pair[1]);
        }
    }

    const auto gate = dense("gate_shexp", mixed, c.shared_width);
    const auto up = dense("up_shexp", mixed, c.shared_width);
    std::array<Floats, N> activation;
    std::array<Input, N> inputs;
    for (std::size_t i = 0; i < N; ++i) {
        activation[i] = swiglu(gate[i], up[i]);
        inputs[i] = activation[i];
    }
    const auto shared = dense("down_shexp", inputs, c.embedding);
    const auto score = dense("gate_inp_shexp", mixed, 1);

    std::array<Floats, N> result;
    for (std::size_t i = 0; i < N; ++i) {
        Floats weights, outputs;
        weights.reserve(c.active_experts + 1);
        outputs.reserve((std::size_t{c.active_experts} + 1) * c.embedding);
        for (std::size_t j = 0; j < c.active_experts; ++j) {
            const auto item = routes[i][j];
            Floats output;
            if constexpr (N == 2) output = std::move(common[i][j]);
            if (output.empty()) {
                auto single = experts.evaluate<1>(item.id, {mixed[i]});
                output = std::move(single[0]);
            }
            weights.push_back(item.weight);
            outputs.insert(outputs.end(), output.begin(), output.end());
        }
        weights.push_back(checked(detail::stable_sigmoid(score[i].front())));
        outputs.insert(outputs.end(), shared[i].begin(), shared[i].end());
        result[i] = reduce_expert_outputs(weights, outputs, c.embedding);
    }
    return result;
}

} // namespace

std::vector<ExpertSlot> expert_slots(const ModelFile& model, const std::string& prefix,
                                     bool down, std::size_t count) {
    return bind_slots(model, prefix, down, count);
}

float expert_scale(const ModelFile& model) {
    return static_cast<float>(route_scale(model));
}

PleGeometry ple_geometry(const ModelFile& model) {
    PleGeometry shape{scalar(model,"ngram_size"),scalar(model,"conv_kernel")};
    if (shape.order < 2 || shape.order > 8 || !shape.kernel || shape.kernel > 1024)
        throw std::runtime_error("Invalid PLE convolution parameters");
    return shape;
}

std::vector<float> ple_embedding(const ModelFile& model, const ModelFile& table,
                                 const Qwen4Config& c, std::span<const std::uint32_t> tokens) {
    if (tokens.empty() || tokens.back() >= c.vocab) throw std::invalid_argument("Invalid PLE token");
    return gather(model,table,c,tokens,ple_geometry(model).order);
}

std::vector<float> target_ffn(const ModelFile& model, const Qwen4Config& c,
                              std::uint32_t layer, Input mixed) {
    auto result = ffn<1>(model, c, layer, {mixed});
    return std::move(result[0]);
}

std::array<Floats, 2> target_ffn_pair(const ModelFile& model, const Qwen4Config& c,
                                     std::uint32_t layer, Input x0, Input x1) {
    return ffn<2>(model, c, layer, {x0, x1});
}

std::vector<float> target_ple(const ModelFile& model, const ModelFile& table,
                              const Qwen4Config& c, std::uint32_t layer,
                              std::span<const std::uint32_t> tokens,
                              std::span<const float> hidden, PleState& state) {
    const std::size_t d = c.embedding;
    const std::size_t channels = d * c.hc;
    if (model.directory().architecture != "qwen4exp" ||
        c.nextn_layers >= c.layers || layer >= c.layers - c.nextn_layers ||
        c.recurrent.size() != c.layers || !c.recurrent[layer] ||
        !d || d > 65536 || c.hc < 2 || c.hc > 64 || !c.ple_embedding ||
        c.ple_layers.size() != 1 || layer != c.ple_layers.front() || hidden.size() != channels ||
        tokens.empty() || tokens.back() >= c.vocab)
        throw std::invalid_argument("Invalid PLE layer or token");
    const auto [order, kernel] = ple_geometry(model);
    const std::size_t capacity = (kernel - 1)*order;
    const auto history = std::span<const float>(state.history);
    const auto stored = history.size()/channels;
    if ((state.model && (state.model != &model || state.table != &table || state.layer != layer)) ||
        (!state.model && !history.empty()) || history.size() % channels || stored > capacity ||
        !std::ranges::all_of(history, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Invalid PLE history or checkpoint");

    const auto prefix = "blk." + std::to_string(layer) + ".ple_";
    const auto embedding = gather(model, table, c, tokens, order);
    const auto key = project(model, prefix + "key.weight", embedding, channels);
    const auto value = project(model, prefix + "value.weight", embedding, d);
    const auto gamma = [&](const std::string& name) {
        const auto weight = prefix + "norm_" + name + ".weight";
        const auto& shape = model.directory().at(weight).shape;
        if (shape != Shape{d, c.hc} && shape != Shape{channels})
            throw std::runtime_error("Invalid PLE normalization geometry");
        return read_vector(model, weight, channels);
    };
    const auto key_gamma = gamma("key");
    const auto query_gamma = gamma("query");
    const auto conv_gamma = gamma("conv");
    const auto conv_name = prefix + "conv1d.weight";
    const auto& shape = model.directory().at(conv_name).shape;
    if (shape != Shape{kernel, 1, channels} && shape != Shape{kernel, channels})
        throw std::runtime_error("Invalid PLE depthwise kernel geometry");
    const auto taps = read_vector(model, conv_name, kernel*channels);
    Floats gated(channels), current(channels);
    for (std::size_t offset = 0; offset < channels; offset += d) {
        const auto norm = [&](std::span<const float> x, std::span<const float> g) {
            return rms_norm(x.subspan(offset, d), g.subspan(offset, d), c.norm_epsilon);
        };
        const auto k = norm(key, key_gamma);
        const auto q = norm(hidden, query_gamma);
        double dot = 0;
        for (std::size_t j = 0; j < d; ++j) dot += static_cast<double>(k[j])*q[j];
        const double score = dot / std::sqrt(static_cast<double>(d));
        const double root = score == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(score), 1e-6)), score);
        const double gate = detail::stable_sigmoid(root);
        for (std::size_t j = 0; j < d; ++j) gated[offset+j] = checked(gate*value[j]);
        const auto normalized = norm(gated, conv_gamma);
        std::ranges::copy(normalized, std::span(current).subspan(offset, d).begin());
    }

    // The final tap reads this token. Earlier taps advance by one full
    // n-gram each, with zeros to the left of the start of the sequence.
    Floats output(channels);
    for (std::size_t i = 0; i < channels; ++i) {
        const auto w = std::span(taps).subspan(i*kernel, kernel);
        double y = static_cast<double>(current[i])*w.back();
        for (std::size_t lag = order; lag <= stored; lag += order)
            y += static_cast<double>(history[(stored-lag)*channels+i])*w[kernel-1-lag/order];
        const double conv = checked(y);
        output[i] = checked(static_cast<double>(hidden[i]) + gated[i] + conv*detail::stable_sigmoid(conv));
    }
    if (capacity) {
        const auto keep = stored == capacity ? history.subspan(channels) : history;
        Floats next;
        next.reserve(keep.size() + channels);
        next.insert(next.end(), keep.begin(), keep.end());
        next.insert(next.end(), current.begin(), current.end());
        state.history.swap(next);
    }
    state.model = &model;
    state.table = &table;
    state.layer = layer;
    return output;
}

} // namespace bytespec

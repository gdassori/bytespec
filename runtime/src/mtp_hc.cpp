#include "bytespec/mtp_hc.hpp"
#include "bytespec/quant.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace bytespec {
namespace {

std::span<const std::byte> checked_weight(const ModelFile& model, const std::string& name,
                                          std::uint32_t type,
                                          const std::vector<std::uint64_t>& expected) {
    const auto& tensor = model.directory().at(name);
    if (tensor.layout.id != type || tensor.shape != expected)
        throw std::runtime_error("Invalid MTP HC weight type or shape: " + name);
    model.require_unrotated(name);
    // The GGUF reader validated the byte range, block alignment and dimensions.
    return model.tensor(name);
}

HcMatrix projection(const ModelFile& model, const std::string& name,
                    std::size_t columns, std::size_t rows) {
    constexpr std::uint32_t q8_0 = 8;
    return {q8_0, columns, rows, checked_weight(model, name, q8_0, {columns, rows})};
}

} // namespace

MtpHcBindings bind_mtp_hc(const ModelFile& model, const Qwen4Config& c) {
    if (model.directory().architecture != "qwen4exp" || c.layers < 2 || c.layers > 4096 ||
        c.nextn_layers != 1 || c.hc < 2 || c.hc > 16 || !c.embedding || c.embedding > 8192 ||
        !c.hc_rank || c.hc_rank > 8192 || !std::isfinite(c.norm_epsilon) || c.norm_epsilon <= 0)
        throw std::runtime_error("Invalid Qwen4 MTP HC configuration");

    const auto prefix = "blk." + std::to_string(c.layers - 1) + ".";
    const auto n = std::size_t(c.embedding) * c.hc;
    const auto bind = [&](const std::string& stem, bool inject) {
        const auto base = prefix + stem;
        const auto raw = checked_weight(model, base + "_norm.weight", 0, {n});
        MtpHcProjection w;
        w.norm.resize(n);
        decode_row(0, raw, w.norm);
        w.down = projection(model, base + (inject ? "_down_inject.weight" : "_down.weight"),
                            n, c.hc_rank + (inject ? c.hc : 0));
        w.up = projection(model, base + "_up.weight", c.hc_rank, n);
        return w;
    };
    return {bind("hc_attn", true), bind("hc_ffn", true), bind("nextn.hc_head", false)};
}

} // namespace bytespec

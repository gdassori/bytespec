#pragma once

#include "bytespec/gguf.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace bytespec {

// Borrowed views into an immutable ModelFile. The model must outlive the views.
// This binds storage only; the projection validates permutation values.
struct SplitVocabularyBinding {
    std::size_t width, hi_rows, lo_rows;
    std::span<const std::byte> hi, lo, permutation;
};

inline SplitVocabularyBinding bind_split_vocabulary(const ModelFile& model,
                                                     std::uint32_t width,
                                                     std::uint32_t vocab) {
    const auto& d = model.directory();
    if (d.architecture != "qwen4exp" || !width || width % 128 || vocab < 2 ||
        vocab > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("Invalid split vocabulary configuration");
    if (std::any_of(d.tensors.begin(), d.tensors.end(), [](const Tensor& t) {
            return t.name == "output.weight";
        }))
        throw std::runtime_error("Ambiguous vocabulary output weights");
    const auto& emb = d.at("token_embd.weight");
    const auto& hi = d.at("output_hi.weight");
    const auto& lo = d.at("output_lo.weight");
    const auto& perm = d.at("output_inv_perm");
    if (emb.shape != std::vector<std::uint64_t>{width, vocab} ||
        hi.layout.id != 68 || lo.layout.id != 66 || perm.layout.id != 26 ||
        hi.shape.size() != 2 || lo.shape.size() != 2 ||
        hi.shape[0] != width || lo.shape[0] != width ||
        !hi.shape[1] || hi.shape[1] >= vocab || lo.shape[1] != vocab - hi.shape[1] ||
        perm.shape != std::vector<std::uint64_t>{vocab})
        throw std::runtime_error("Invalid split vocabulary tensor geometry or type");
    for (const auto* t : {&hi, &lo, &perm}) model.require_unrotated(t->name);
    // Directory::parse already checked storage sizes and mapped ranges.
    return {width, static_cast<std::size_t>(hi.shape[1]), static_cast<std::size_t>(lo.shape[1]),
            model.tensor(hi.name), model.tensor(lo.name), model.tensor(perm.name)};
}

// A temporary mapping would invalidate the returned spans immediately.
SplitVocabularyBinding bind_split_vocabulary(const ModelFile&&, std::uint32_t,
                                             std::uint32_t) = delete;

} // namespace bytespec

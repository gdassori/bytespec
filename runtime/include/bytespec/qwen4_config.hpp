#pragma once

#include "bytespec/gguf.hpp"

#include <cstdint>
#include <vector>

namespace bytespec {

struct Qwen4Config {
    std::uint32_t layers, nextn_layers, context, embedding, vocab;
    std::uint32_t heads, kv_heads, key_width, value_width, rope_width;
    std::uint32_t hc, hc_rank, experts, active_experts, expert_width, shared_width;
    std::uint32_t indexer_heads, indexer_width, indexer_top_k;
    std::uint32_t ssm_conv, ssm_state, ssm_groups, ssm_rank, ssm_inner;
    double norm_epsilon, rope_base;
    std::vector<bool> recurrent;
    std::vector<std::uint32_t> compress_ratios, rope_sections;
    std::vector<std::uint32_t> ple_layers;
    std::uint32_t ple_embedding=0;

    // Read only model metadata and verify shared embedding geometry.
    // Complete target/MTP layer shape and execution validation follow separately.
    static Qwen4Config read(const ModelFile& model);
};

} // namespace bytespec

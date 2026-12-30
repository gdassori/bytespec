#include "bytespec/qwen4_config.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace bytespec {
namespace {

std::uint64_t integer(std::span<const std::byte> data) {
    if(data.empty() || data.size()>8) throw std::runtime_error("Invalid integer metadata width");
    std::uint64_t value=0;
    for(std::size_t i=0;i<data.size();++i)
        value|=std::uint64_t(std::to_integer<unsigned char>(data[i]))<<(8*i);
    return value;
}

std::size_t unsigned_width(std::uint32_t type) {
    switch(type) {
    case 0:return 1;
    case 2:return 2;
    case 4:return 4;
    case 10:return 8;
    default:throw std::runtime_error("Expected unsigned GGUF metadata");
    }
}

std::string key(std::string_view suffix) { return "qwen4exp."+std::string(suffix); }

std::uint32_t positive(const ModelFile& model,std::string_view suffix,std::uint32_t cap) {
    const auto name=key(suffix);
    const auto& field=model.directory().field(name);
    const auto value=model.metadata_value(name);
    if(value.size()!=unsigned_width(field.type)) throw std::runtime_error("Invalid metadata width: "+name);
    const auto n=integer(value);
    if(!n || n>cap) throw std::runtime_error("Invalid metadata value: "+name);
    return static_cast<std::uint32_t>(n);
}

double real(const ModelFile& model,std::string_view suffix) {
    const auto name=key(suffix);
    const auto kind=model.directory().field(name).type;
    const auto data=model.metadata_value(name);
    double value;
    if(kind==6 && data.size()==4) value=std::bit_cast<float>(static_cast<std::uint32_t>(integer(data)));
    else if(kind==12 && data.size()==8) value=std::bit_cast<double>(integer(data));
    else throw std::runtime_error("Expected GGUF floating scalar: "+name);
    if(!std::isfinite(value) || value<=0) throw std::runtime_error("Invalid positive floating metadata: "+name);
    return value;
}

std::vector<std::uint32_t> uint_array(const ModelFile& model,std::string_view suffix,
                                     std::size_t cap,bool boolean=false) {
    const auto name=key(suffix);
    if(model.directory().field(name).type!=9) throw std::runtime_error("Expected metadata array: "+name);
    const auto data=model.metadata_value(name);
    if(data.size()<12) throw std::runtime_error("Invalid array header");
    const auto kind=static_cast<std::uint32_t>(integer(data.first(4)));
    const auto n=integer(data.subspan(4,8));
    if(n>cap) throw std::runtime_error("Invalid metadata array size: "+name);
    if(boolean && kind!=7) throw std::runtime_error("Expected boolean array");
    const auto width=boolean?1:kind==5?4:unsigned_width(kind);
    if(data.size()-12!=n*width) throw std::runtime_error("Invalid metadata array byte length");
    std::vector<std::uint32_t> result;
    result.reserve(static_cast<std::size_t>(n));
    for(std::size_t i=0;i<n;++i) {
        const auto value=integer(data.subspan(12+i*width,width));
        if(value>std::numeric_limits<std::uint32_t>::max() || (kind==5 && value>std::numeric_limits<std::int32_t>::max()) || (boolean && value>1))
            throw std::runtime_error("Invalid metadata array value");
        result.push_back(static_cast<std::uint32_t>(value));
    }
    return result;
}

bool present(const ModelFile& model,std::string_view suffix) {
    const auto name=key(suffix);
    return std::any_of(model.directory().metadata.begin(),model.directory().metadata.end(),
                       [&](const MetadataEntry& f){return f.name==name;});
}

} // namespace

Qwen4Config Qwen4Config::read(const ModelFile& model) {
    if(model.directory().architecture!="qwen4exp") throw std::runtime_error("Expected Qwen4 architecture");
    Qwen4Config c{};
    c.layers=positive(model,"block_count",4096);
    c.nextn_layers=positive(model,"nextn_predict_layers",1);
    c.context=positive(model,"context_length",1U<<24);
    c.embedding=positive(model,"embedding_length",65536);
    c.heads=positive(model,"attention.head_count",1024);
    c.kv_heads=positive(model,"attention.head_count_kv",1024);
    c.key_width=positive(model,"attention.key_length",8192);
    c.value_width=positive(model,"attention.value_length",8192);
    c.rope_width=positive(model,"rope.dimension_count",8192);
    c.hc=positive(model,"hyper_connection.count",64);
    c.hc_rank=positive(model,"hyper_connection.low_rank",8192);
    c.experts=positive(model,"expert_count",65536);
    c.active_experts=positive(model,"expert_used_count",65536);
    c.expert_width=positive(model,"expert_feed_forward_length",65536);
    c.shared_width=positive(model,"expert_shared_feed_forward_length",65536);
    c.indexer_heads=positive(model,"attention.indexer.head_count",1024);
    c.indexer_width=positive(model,"attention.indexer.key_length",8192);
    c.indexer_top_k=positive(model,"attention.indexer.top_k",1U<<24);
    c.ssm_conv=positive(model,"ssm.conv_kernel",1024);
    c.ssm_state=positive(model,"ssm.state_size",65536);
    c.ssm_groups=positive(model,"ssm.group_count",65536);
    c.ssm_rank=positive(model,"ssm.time_step_rank",65536);
    c.ssm_inner=positive(model,"ssm.inner_size",65536);
    c.rope_sections=uint_array(model,"rope.dimension_sections",4);
    if(c.rope_sections.size()!=4 || std::accumulate(c.rope_sections.begin(),c.rope_sections.end(),
                                                 std::uint64_t{0})*2!=c.rope_width)
        throw std::runtime_error("Invalid Qwen4 multi-axis rotary sections");
    c.norm_epsilon=real(model,"attention.layer_norm_rms_epsilon");
    c.rope_base=real(model,"rope.freq_base");
    if(c.layers<=c.nextn_layers || c.heads%c.kv_heads || c.rope_width>c.key_width ||
       c.rope_width%2 || c.hc<2 || c.active_experts>c.experts || c.indexer_top_k>c.context)
        throw std::runtime_error("Inconsistent Qwen4 model dimensions");
    const auto recurrent=uint_array(model,"attention.recurrent_layers",c.layers,true);
    c.compress_ratios=uint_array(model,"attention.compress_ratios",c.layers);
    if(recurrent.size()!=c.layers || c.compress_ratios.size()!=c.layers ||
       recurrent.back()!=0 || !c.compress_ratios.back())
        throw std::runtime_error("Invalid Qwen4 per-layer state configuration");
    for(std::size_t i=0;i<c.layers;++i) {
        if(c.compress_ratios[i]>64 || (recurrent[i] && c.compress_ratios[i]) ||
           (c.compress_ratios[i] && (c.compress_ratios[i]<=1 ||
             c.compress_ratios[i]!=c.compress_ratios.back() || c.indexer_top_k%c.compress_ratios[i])))
            throw std::runtime_error("Unsupported Qwen4 attention state");
        c.recurrent.push_back(recurrent[i]!=0);
    }
    if(present(model,"ple.layers")!=present(model,"embedding_length_per_layer_input"))
        throw std::runtime_error("Incomplete Qwen4 PLE configuration");
    if(present(model,"ple.layers")) {
        c.ple_embedding=positive(model,"embedding_length_per_layer_input",65536);
        c.ple_layers=uint_array(model,"ple.layers",c.layers);
        if(c.ple_layers.size()!=1 || !std::is_sorted(c.ple_layers.begin(),c.ple_layers.end()) ||
           std::adjacent_find(c.ple_layers.begin(),c.ple_layers.end())!=c.ple_layers.end() ||
           c.ple_layers.back()>=c.layers-c.nextn_layers)
            throw std::runtime_error("Invalid Qwen4 PLE layer list");
        for(auto layer:c.ple_layers)
            if(!c.recurrent[layer]) throw std::runtime_error("PLE layer must be recurrent");
    }
    const auto& emb=model.directory().at("token_embd.weight");
    if(emb.shape.size()!=2 || emb.shape[0]!=c.embedding || !emb.shape[1] ||
       emb.shape[1]>1000000)
        throw std::runtime_error("Invalid token embedding geometry");
    c.vocab=static_cast<std::uint32_t>(emb.shape[1]);
    return c;
}

} // namespace bytespec

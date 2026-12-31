#include "bytespec/decoder.hpp"
#include "bytespec/gated_activation.hpp"
#include "bytespec/hc.hpp"
#include "bytespec/infer_mat.hpp"
#include "bytespec/kv_state.hpp"
#include "bytespec/recurrent.hpp"
#include "bytespec/rms_norm.hpp"
#include "bytespec/selected_attention.hpp"
#include "bytespec/target_ffn.hpp"
#include "bytespec/text_rope.hpp"
#include "bytespec/vocab_binding.hpp"
#include "bytespec/vocab_head.hpp"

#include <bit>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>

namespace bytespec {
namespace {
using Vector=std::vector<float>;
using Input=std::span<const float>;
constexpr std::uint32_t capacity=65;

struct Mixer {
    Vector norm;
    HcMatrix down, up;
    HcWeights weights() const {return {norm,down,up};}
};

Mixer bind_mixer(const ModelFile& model,const Qwen4Config& c,const std::string& stem,bool head=false) {
    auto bind=[&](const std::string& suffix) {
        const auto name=stem+suffix+".weight";
        const auto& t=model.directory().at(name);
        if(t.shape.size()!=2) throw std::runtime_error("Invalid HC rank "+name);
        const auto data=model.tensor(name);
        const auto id=t.layout.id;
        return HcMatrix{id,t.shape[0],t.shape[1],data,[&model,name,id,data](Input x,std::span<float> y) {
            parallel_matvec(id,data,transform_input(model,name,x),y);
        }};
    };
    return {read_vector(model,stem+"norm.weight",c.hc*c.embedding),
            bind(head?"down":"down_inject"),bind("up")};
}

Vector attention(const ModelFile& m,const Qwen4Config& c,const std::string& prefix,Input x,
                 std::uint32_t pos,DenseKvState& cache) {
    const std::size_t width=c.key_width, heads=c.heads, groups=c.kv_heads;
    const auto raw=project(m,prefix+"attn_q.weight",x,2*heads*width);
    auto k=project(m,prefix+"attn_k.weight",x,groups*width);
    const auto v=project(m,prefix+"attn_v.weight",x,groups*width);
    const auto qnorm=read_vector(m,prefix+"attn_q_norm.weight",width);
    const auto knorm=read_vector(m,prefix+"attn_k_norm.weight",width);
    Vector q, gates;
    for(std::size_t h=0;h<heads;++h) {
        auto row=Input(raw).subspan(h*2*width,2*width);
        auto normalized=rms_norm(row.first(width),qnorm,c.norm_epsilon);
        q.insert(q.end(),normalized.begin(),normalized.end());
        gates.insert(gates.end(),row.last(width).begin(),row.last(width).end());
    }
    for(std::size_t h=0;h<groups;++h) {
        auto row=std::span(k).subspan(h*width,width);
        auto normalized=rms_norm(row,knorm,c.norm_epsilon);
        std::copy(normalized.begin(),normalized.end(),row.begin());
    }
    // All text axes carry the same position, with split-half rotary pairs.
    auto rotate=[&](Input values) {
        return text_rope(values,width,0,c.rope_width,pos,c.rope_base,RotaryPairing::split_half);
    };
    q=rotate(q);
    cache.append(rotate(k),v);
    // The whole visible prefix fits inside the QSA selection budget.
    std::vector<std::size_t> selected(cache.size());
    std::iota(selected.begin(),selected.end(),0u);
    Vector joined;
    for(std::size_t group=0;group<groups;++group) {
        Vector keys, values;
        for(auto row:selected) {
            const auto key=cache.key(row,group), value=cache.value(row,group);
            keys.insert(keys.end(),key.begin(),key.end());
            values.insert(values.end(),value.begin(),value.end());
        }
        for(std::size_t j=0;j<heads/groups;++j) {
            auto query=Input(q).subspan((group*(heads/groups)+j)*width,width);
            auto out=selected_attention(query,keys,values,width,selected,1/std::sqrt(double(width)));
            joined.insert(joined.end(),out.begin(),out.end());
        }
    }
    return project(m,prefix+"attn_output.weight",sigmoid_gate(gates,joined),c.embedding);
}

struct Layer {
    Mixer attn, ffn;
    RecurrentState recurrent;
    std::unique_ptr<DenseKvState> cache;
};

class Target {
    const ModelFile& m;
    const ModelFile& table;
    Qwen4Config c;
    SplitVocabularyBinding vocab;
    Mixer head;
    std::vector<Layer> layers;
    std::vector<std::uint32_t> history, permutation;
    PleState ple;

public:
    Target(const ModelFile& core,const ModelFile& shard)
        : m(core),table(shard),c(Qwen4Config::read(m)),
          vocab(bind_split_vocabulary(m,c.embedding,c.vocab)),head(bind_mixer(m,c,"output_hc_",true)) {
        if(c.layers!=41 || c.nextn_layers!=1 || c.embedding!=2048 || c.hc!=4 || c.vocab!=248320 ||
           c.key_width!=256 || c.key_width!=c.value_width || c.rope_width!=64 ||
           c.rope_sections!=std::vector<std::uint32_t>{11,11,10,0} || c.ple_layers.size()!=1 ||
           c.indexer_top_k<capacity || c.context<capacity || !ternary_avx2_available())
            throw std::runtime_error("Expected the pinned Qwen4 text model and AVX2");
        m.require_unrotated("token_embd.weight");
        permutation.resize(c.vocab);
        std::memcpy(permutation.data(),vocab.permutation.data(),vocab.permutation.size());
        std::vector<bool> seen(c.vocab);
        for(auto row:permutation) {
            if(row>=c.vocab || seen[row]) throw std::runtime_error("Invalid vocabulary permutation");
            seen[row]=true;
        }
        for(std::uint32_t i=0;i<c.layers-c.nextn_layers;++i) {
            const auto prefix="blk."+std::to_string(i)+".hc_";
            layers.push_back({bind_mixer(m,c,prefix+"attn_"),bind_mixer(m,c,prefix+"ffn_"),{},nullptr});
            if(!c.recurrent[i])
                layers.back().cache=std::make_unique<DenseKvState>(c.kv_heads,c.key_width,c.value_width,capacity);
        }
    }

    std::pair<std::uint32_t,Vector> step(std::uint32_t token) {
        if(token>=c.vocab || history.size()>=capacity) throw std::runtime_error("Invalid token or text context");
        const auto pos=static_cast<std::uint32_t>(history.size());
        history.push_back(token);
        auto weights=m.tensor("token_embd.weight");
        const auto stride=weights.size()/c.vocab;
        Vector hidden(c.embedding*c.hc);
        decode_row(m.directory().at("token_embd.weight").layout.id,weights.subspan(token*stride,stride),
                   std::span(hidden).first(c.embedding));
        for(std::size_t lane=1;lane<c.hc;++lane)
            std::copy_n(hidden.data(),c.embedding,hidden.data()+lane*c.embedding);
        for(std::uint32_t i=0;i<layers.size();++i) {
            auto& layer=layers[i];
            if(c.ple_layers.front()==i) hidden=target_ple(m,table,c,i,history,hidden,ple);
            auto a=hc_mix(c,layer.attn.weights(),hidden);
            auto block=c.recurrent[i]?recurrent_step(m,c,i,a.mixed,layer.recurrent):
                attention(m,c,"blk."+std::to_string(i)+".",a.mixed,pos,*layer.cache);
            hidden=hc_combine(hidden,block,a.injection);
            auto f=hc_mix(c,layer.ffn.weights(),hidden);
            hidden=hc_combine(hidden,target_ffn(m,c,i,f.mixed),f.injection);
        }
        const auto x=hc_head(c,head.weights(),hidden);
        Vector physical(c.vocab), logits(c.vocab);
        parallel_matvec(68,vocab.hi,x,std::span(physical).first(vocab.hi_rows));
        parallel_matvec(66,vocab.lo,x,std::span(physical).last(vocab.lo_rows));
        for(std::size_t i=0;i<logits.size();++i) logits[i]=physical[permutation[i]];
        return {static_cast<std::uint32_t>(greedy_token(logits)),std::move(hidden)};
    }
};
}

void decode_stream(const std::filesystem::path& core,const std::filesystem::path& table,
                   std::istream& input,std::ostream& output) {
    static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
    ModelFile m(core), shard(table,true);
    Target target(m,shard);
    std::uint32_t token;
    while(input.read(reinterpret_cast<char*>(&token),sizeof(token))) {
        auto [next,hidden]=target.step(token);
        output.write(reinterpret_cast<const char*>(&next),sizeof(next));
        output.write(reinterpret_cast<const char*>(hidden.data()),static_cast<std::streamsize>(hidden.size()*sizeof(float)));
        if(!output.flush()) throw std::runtime_error("Failed to write target state");
    }
    if(!input.eof() || input.gcount()) throw std::runtime_error("Malformed target request");
}
}

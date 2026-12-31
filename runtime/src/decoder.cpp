#include "bytespec/decoder.hpp"
#include "bytespec/gated_activation.hpp"
#include "bytespec/hc.hpp"
#include "bytespec/infer_mat.hpp"
#include "bytespec/kv_state.hpp"
#include "bytespec/recurrent.hpp"
#include "bytespec/profile.hpp"
#include "bytespec/rms_norm.hpp"
#include "bytespec/selected_attention.hpp"
#include "bytespec/target_ffn.hpp"
#include "bytespec/text_rope.hpp"
#include "bytespec/vocab_binding.hpp"
#include "bytespec/vocab_head.hpp"

#include <array>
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
        },[&model,name,id,data](Input x,Input z,std::span<float> y,std::span<float> w) {
            parallel_pair(id,data,transform_input(model,name,x),transform_input(model,name,z),y,w);
        }};
    };
    return {read_vector(model,stem+"norm.weight",c.hc*c.embedding),
            bind(head?"down":"down_inject"),bind("up")};
}

// The projection of both positions can be fused. Cache insertion and causal
// attention stay ordered so the first query never sees the candidate key.
Vector attend(const Qwen4Config& c,Input raw,Vector& k,Input v,Input qnorm,Input knorm,
              std::uint32_t pos,DenseKvState& cache) {
    const std::size_t width=c.key_width, heads=c.heads, groups=c.kv_heads;
    if(cache.size()!=pos) throw std::runtime_error("Inconsistent committed KV prefix");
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
    return sigmoid_gate(gates,joined);
}

template<std::size_t N>
using Batch=std::array<Vector,N>;

template<std::size_t N>
Batch<N> attention(const ModelFile& m,const Qwen4Config& c,const std::string& prefix,
                   const std::array<HcMix,N>& input,std::uint32_t pos,DenseKvState& cache) {
    auto project_heads=[&](const std::string& suffix,std::size_t width) -> Batch<N> {
        const auto name=prefix+suffix+".weight";
        if constexpr(N==2) return project_pairwise(m,name,input[0].mixed,input[1].mixed,width);
        else return {project(m,name,input[0].mixed,width)};
    };
    const auto d=c.key_width;
    const auto q=project_heads("attn_q",2*c.heads*d);
    auto k=project_heads("attn_k",c.kv_heads*d);
    const auto v=project_heads("attn_v",c.kv_heads*d);
    const auto qnorm=read_vector(m,prefix+"attn_q_norm.weight",d);
    const auto knorm=read_vector(m,prefix+"attn_k_norm.weight",d);
    Batch<N> context;
    for(std::uint32_t t=0;t<N;++t)
        context[t]=attend(c,q[t],k[t],v[t],qnorm,knorm,pos+t,cache);
    const auto output=prefix+"attn_output.weight";
    if constexpr(N==2) return project_pairwise(m,output,context[0],context[1],c.embedding);
    else return {project(m,output,context[0],c.embedding)};
}

template<std::size_t N>
std::array<HcMix,N> mix_batch(const Qwen4Config& c,const Mixer& mixer,const Batch<N>& hidden) {
    ProfileScope scope(DecodeProfile::mixer);
    if constexpr(N==2) return hc_pair(c,mixer.weights(),hidden[0],hidden[1]);
    else return {hc_mix(c,mixer.weights(),hidden[0])};
}

struct Reply {
    std::uint32_t token;
    Vector hidden;
};

struct Layer {
    Mixer attn, ffn;
    RecurrentState recurrent, candidate;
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
    Target(const ModelFile& core,const ModelFile& shard,DecodeShape expected)
        : m(core),table(shard),c(Qwen4Config::read(m)),
          vocab(bind_split_vocabulary(m,c.embedding,c.vocab)),head(bind_mixer(m,c,"output_hc_",true)) {
        if(c.layers!=expected.layers || c.layers>41 || c.nextn_layers!=1 ||
           c.embedding!=expected.embedding || c.hc!=expected.lanes || c.vocab!=expected.vocab ||
           c.key_width!=expected.key_width || c.key_width!=c.value_width || c.rope_width!=64 ||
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
            layers.push_back({bind_mixer(m,c,prefix+"attn_"),bind_mixer(m,c,prefix+"ffn_"),{},{},nullptr});
            if(!c.recurrent[i])
                layers.back().cache=std::make_unique<DenseKvState>(c.kv_heads,c.key_width,c.value_width,capacity);
        }
    }

private:
    Vector embed(std::uint32_t token) const {
        const auto weights=m.tensor("token_embd.weight");
        const auto stride=weights.size()/c.vocab;
        Vector hidden(c.embedding*c.hc);
        decode_row(m.directory().at("token_embd.weight").layout.id,weights.subspan(token*stride,stride),
                   std::span(hidden).first(c.embedding));
        for(std::size_t lane=1;lane<c.hc;++lane)
            std::copy_n(hidden.data(),c.embedding,hidden.data()+lane*c.embedding);
        return hidden;
    }

    template<std::size_t N>
    std::array<std::uint32_t,N> classify(const Batch<N>& hidden) const {
        ProfileScope scope(DecodeProfile::vocabulary);
        Batch<N> x, physical;
        if constexpr(N==2) {
            auto pair=hc_pair(c,head.weights(),hidden[0],hidden[1],false);
            x={std::move(pair[0].mixed),std::move(pair[1].mixed)};
        } else {
            x[0]=hc_head(c,head.weights(),hidden[0]);
        }
        for(auto& scores:physical) scores.resize(c.vocab);
        auto project_shard=[&](std::uint32_t kind,std::span<const std::byte> bytes,
                               std::size_t offset,std::size_t length) {
            auto first=std::span(physical[0]).subspan(offset,length);
            if constexpr(N==2) {
                auto second=std::span(physical[1]).subspan(offset,length);
                parallel_pair(kind,bytes,x[0],x[1],first,second);
            } else parallel_matvec(kind,bytes,x[0],first);
        };
        project_shard(68,vocab.hi,0,vocab.hi_rows);
        project_shard(66,vocab.lo,vocab.hi_rows,vocab.lo_rows);
        std::array<std::uint32_t,N> result{};
        for(std::size_t t=0;t<N;++t) {
            Vector logits(c.vocab);
            for(std::size_t i=0;i<logits.size();++i) logits[i]=physical[t][permutation[i]];
            result[t]=static_cast<std::uint32_t>(greedy_token(logits));
        }
        return result;
    }

public:
    template<std::size_t N>
    std::array<Reply,N> advance(std::array<std::uint32_t,N> tokens) {
        static_assert(N==1 || N==2);
        if(history.size()+N>capacity || std::any_of(tokens.begin(),tokens.end(),
                [this](auto id){return id>=c.vocab;}))
            throw std::runtime_error("Invalid token or text context");
        const auto pos=static_cast<std::uint32_t>(history.size());
        history.insert(history.end(),tokens.begin(),tokens.end());
        Batch<N> hidden, block;
        for(std::size_t t=0;t<N;++t) hidden[t]=embed(tokens[t]);
        PleState candidate_ple;
        for(std::uint32_t i=0;i<layers.size();++i) {
            ProfileScope layer_time(decode_profile.layer_ns.at(i));
            auto& layer=layers[i];
            if(c.ple_layers.front()==i) {
                ProfileScope scope(DecodeProfile::ple);
                hidden[0]=target_ple(m,table,c,i,std::span(history).first(pos+1),hidden[0],ple);
                if constexpr(N==2) {
                    candidate_ple=ple;
                    hidden[1]=target_ple(m,table,c,i,history,hidden[1],candidate_ple);
                }
            }
            auto a=mix_batch(c,layer.attn,hidden);
            if(c.recurrent[i]) {
                ProfileScope scope(DecodeProfile::recurrent);
                if constexpr(N==2)
                    block=recurrent_pair(m,c,i,a[0].mixed,a[1].mixed,layer.recurrent,layer.candidate);
                else block[0]=recurrent_step(m,c,i,a[0].mixed,layer.recurrent);
            } else {
                ProfileScope scope(DecodeProfile::attention);
                block=attention(m,c,"blk."+std::to_string(i)+".",a,pos,*layer.cache);
            }
            for(std::size_t t=0;t<N;++t)
                hidden[t]=hc_combine(hidden[t],block[t],a[t].injection);
            auto f=mix_batch(c,layer.ffn,hidden);
            {
                ProfileScope scope(DecodeProfile::ffn);
                if constexpr(N==2) block=target_ffn_pair(m,c,i,f[0].mixed,f[1].mixed);
                else block[0]=target_ffn(m,c,i,f[0].mixed);
            }
            for(std::size_t t=0;t<N;++t)
                hidden[t]=hc_combine(hidden[t],block[t],f[t].injection);
        }
        const auto ids=classify(hidden);
        if constexpr(N==2) {
            // The first position always commits. Only a greedy match publishes
            // the second checkpoint and bonus. A failure discards this process.
            const bool accept=ids[0]==tokens[1];
            if(accept) ple=std::move(candidate_ple);
            else history.pop_back();
            for(auto& layer:layers) {
                if(layer.cache) {
                    if(!accept) layer.cache->truncate(history.size());
                } else if(accept) layer.recurrent=std::move(layer.candidate);
                else layer.candidate=RecurrentState{};
            }
            ++decode_profile.pairs;
        }
        decode_profile.positions+=N;
        std::array<Reply,N> result;
        for(std::size_t t=0;t<N;++t) result[t]={ids[t],std::move(hidden[t])};
        return result;
    }
};

void respond(std::ostream& output,const Reply& r) {
    output.write(reinterpret_cast<const char*>(&r.token),sizeof(r.token));
    output.write(reinterpret_cast<const char*>(r.hidden.data()),
                 static_cast<std::streamsize>(r.hidden.size()*sizeof(float)));
}
}

void decode_stream(const std::filesystem::path& core,const std::filesystem::path& table,
                   std::istream& input,std::ostream& output,bool verify,DecodeShape expected) {
    static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
    ModelFile m(core), shard(table,true);
    Target target(m,shard,expected);
    std::uint32_t token;
    bool first=true;
    decode_profile={};
    while(input.read(reinterpret_cast<char*>(&token),sizeof(token))) {
        std::uint32_t draft=UINT32_MAX;
        if(verify && !input.read(reinterpret_cast<char*>(&draft),sizeof(draft)))
            throw std::runtime_error("Missing target proposal");
        if(draft==UINT32_MAX) {
            respond(output,target.advance<1>({token})[0]);
        } else {
            if(first) throw std::runtime_error("Warm-up must be a single position");
            const auto replies=target.advance<2>({token,draft});
            respond(output,replies[0]);
            if(replies[0].token==draft) respond(output,replies[1]);
        }
        if(!output.flush()) throw std::runtime_error("Failed to write target state");
        if(first) {
            decode_profile={};
            first=false;
        }
    }
    if(!input.eof() || input.gcount() || first) throw std::runtime_error("Malformed target request");
    decode_profile.write(std::cerr);
}
}

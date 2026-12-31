#include "bytespec/vulkan.hpp"
#include "bytespec/infer_mat.hpp"
#include "bytespec/quant.hpp"
#include "bytespec/target_ffn.hpp"
#include "bytespec/vocab_binding.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>

namespace bytespec::vk {
namespace {
constexpr U capacity=65;
constexpr U tiles=256;
U bits(double x) { return std::bit_cast<U>(static_cast<float>(x)); }
U blocks(U n) { return (n+127)/128; }

// State, constants and the public input/output frames grow from the bottom.
// Scratch grows from the top and can be reused after each residual update.
// Both recorded batch shapes reference the same immutable weights and state.
class Target {
    const ModelFile& m;
    const ModelFile& table;
    const Qwen4Config c;
    const U d=c.embedding, lanes=c.hc, size=d*lanes, eps=bits(c.norm_epsilon);
    Device device;
    std::span<float> a=device.arena();
    U next=2, top=static_cast<U>(a.size()), batch=1;
    U hidden{}, lookup{}, winners{}, perm{};
    std::map<std::string,U> persistent, weights;
    std::vector<U> history;

    U allocate(U n) {
        if (!n || n>top-next) throw std::runtime_error("Vulkan state exceeds arena");
        next+=n;
        return next-n;
    }
    U temp(U width,U count=1) {
        if (!width || !count || width>(top-next)/batch/count)
            throw std::runtime_error("Vulkan scratch exceeds arena");
        top-=width*batch*count;
        return top;
    }
    U state(const std::string& name,U n) {
        auto& offset=persistent[name];
        if (!offset) offset=allocate(n);
        return offset;
    }
    U constant(const std::string& name,std::span<const float> values) {
        const U offset=state(name,static_cast<U>(values.size()));
        std::copy(values.begin(),values.end(),a.data()+offset);
        return offset;
    }
    U vector(const std::string& name,U n) {
        if (auto it=persistent.find(name);it!=persistent.end()) return it->second;
        return constant(name,read_vector(m,name,n));
    }
    bool has(const std::string& name) const {
        return std::ranges::any_of(m.directory().tensors,[&](const Tensor& x){return x.name==name;});
    }

    U transform(const std::string& name,U x,U width,U count) {
        const auto plan=projection_transform(m,name,width);
        if (!plan.block) return x;
        if (plan.block>4096) throw std::runtime_error("Unsupported Vulkan PRISM block "+name);
        const U signs=plan.signs.empty()?0:constant("signs/"+std::to_string(width),plan.signs);
        const U out=temp(width,count);
        device.op(hadamard,width/plan.block,batch*count,
                  {x,out,width,plan.block,signs,plan.heads,plan.groups});
        return out;
    }

    // The expert map holds either a validated local row or -1 for the other
    // storage tier. Only the matching tier writes each routed output slot.
    void project(const std::string& name,U x,U y,U width,U rows,U depth=1,
                 U selection=0,U mapping=0,bool per_slot=false) {
        const auto& tensor=m.directory().at(name);
        const auto& shape=tensor.shape;
        const U kind=tensor.layout.id;
        if (shape.empty() || shape.size()>3 || shape[0]!=width ||
            (shape.size()>1?shape[1]:1)!=rows || (shape.size()>2?shape[2]:1)!=depth ||
            (kind!=0 && kind!=1 && kind!=8 && kind!=64 && kind!=66 && kind!=67 && kind!=68))
            throw std::runtime_error("Unsupported Vulkan projection "+name);
        const U stride=width/tensor.layout.elements*tensor.layout.bytes;
        auto& id=weights[name];
        if (!id) id=device.weights(m.tensor(name));
        const U saved=top;
        x=transform(name,x,width,per_slot?c.active_experts:1);
        device.mat(id,{x,y,width,rows,batch,kind,stride,selection?c.active_experts:0,
                       selection,mapping,static_cast<U>(per_slot)});
        top=saved;
    }
    U dense(const std::string& stem,U x,U width,U rows) {
        const auto out=temp(rows);
        project(stem+".weight",x,out,width,rows);
        return out;
    }

    struct Mixed { U x, down; };
    Mixed mixer(const std::string& stem,bool head=false) {
        const U rank=c.hc_rank, rows=rank+(head?0:lanes);
        const U flat=temp(size);
        device.op(normalize,lanes,batch,{hidden,flat,vector(stem+"norm.weight",size),d,lanes,eps});
        const auto down=dense(stem+(head?"down":"down_inject"),flat,size,rows);
        const U low=temp(rank);
        device.op(low_rank,blocks(rank),batch,{down,low,rank,rows,lanes});
        const auto up=dense(stem+"up",low,rank,size);
        const U x=temp(d);
        device.op(mix,blocks(d),batch,{flat,up,x,d,lanes});
        return {x,down};
    }

    void inject(U result,U down) {
        device.op(scatter,blocks(size),batch,{hidden,result,down,d,lanes,c.hc_rank});
        top=static_cast<U>(a.size());
    }

    void ple(const std::string& prefix) {
        const auto [order,kernel]=ple_geometry(m);
        const U key=dense(prefix+"key",lookup,d,size);
        const U value=dense(prefix+"value",lookup,d,d);
        const U gated=temp(size), rows=state("ple",capacity*size);
        device.op(ple_gate,lanes,batch,{key,hidden,value,vector(prefix+"norm_key.weight",size),
            vector(prefix+"norm_query.weight",size),gated,rows,d,lanes,eps,
            vector(prefix+"norm_conv.weight",size)});
        device.op(ple_add,blocks(size),batch,{hidden,gated,rows,vector(prefix+"conv1d.weight",size*kernel),
            size,kernel,order});
        top=static_cast<U>(a.size());
    }

    U experts(const std::string& prefix,const std::string& part,U input,U width,U rows,
              U selection,const std::vector<ExpertSlot>& slots) {
        const U y=temp(rows,c.active_experts);
        for (bool high:{false,true}) {
            U depth=0;
            std::vector<float> map(c.experts,-1);
            for (U i=0;i<c.experts;++i) {
                if (slots[i].high!=high) continue;
                depth=static_cast<U>(slots[i].count);
                map[i]=static_cast<float>(slots[i].local);
            }
            if (!depth) continue;
            const auto name=prefix+part+(high?"_exps_hi.weight":"_exps.weight");
            project(name,input,y,width,rows,depth,selection,constant("map/"+name,map),part=="down");
        }
        return y;
    }
    U ffn(const std::string& prefix,U x) {
        const U k=c.active_experts, width=c.expert_width, shared=c.shared_width;
        const auto logits=dense(prefix+"gate_inp",x,d,c.experts);
        const U selection=temp(k), mass=temp(k);
        device.op(route,1,batch,{logits,selection,mass,c.experts,k,bits(expert_scale(m))});
        const auto gu=expert_slots(m,prefix,false,c.experts);
        const auto down=expert_slots(m,prefix,true,c.experts);
        const U active=temp(width,k);
        if (has(prefix+"gate_up_exps.weight")) {
            if (has(prefix+"gate_exps.weight") || has(prefix+"up_exps.weight") ||
                has(prefix+"gate_exps_hi.weight")) throw std::runtime_error("Ambiguous expert bindings");
            const U both=experts(prefix,"gate_up",x,d,2*width,selection,gu);
            device.op(swiglu,blocks(width),batch*k,{both,both+width,active,width,2*width});
        } else {
            const U gate_x=experts(prefix,"gate",x,d,width,selection,gu);
            const U up=experts(prefix,"up",x,d,width,selection,gu);
            device.op(swiglu,blocks(width),batch*k,{gate_x,up,active,width,width});
        }
        const U routed=experts(prefix,"down",active,width,d,selection,down);
        const U gate_x=dense(prefix+"gate_shexp",x,d,shared);
        const U up=dense(prefix+"up_shexp",x,d,shared);
        const U shared_x=temp(shared);
        device.op(swiglu,blocks(shared),batch,{gate_x,up,shared_x,shared,shared});
        const U output=dense(prefix+"down_shexp",shared_x,shared,d);
        const U score=dense(prefix+"gate_inp_shexp",x,d,1);
        const U result=temp(d);
        device.op(reduce,blocks(d),batch,{routed,mass,output,score,result,d,k});
        return result;
    }

    U recurrent(const std::string& prefix,U x) {
        const U width=c.ssm_state, groups=c.ssm_groups, heads=c.ssm_rank;
        const U inner=c.ssm_inner, channels=2*groups*width+inner, taps=c.ssm_conv;
        const bool combined=has(prefix+"attn_qkv_gate.weight");
        const U stride=channels+(combined?inner:0);
        const U qkv=dense(prefix+(combined?"attn_qkv_gate":"attn_qkv"),x,d,stride);
        const U z=combined?qkv+channels:dense(prefix+"attn_gate",x,d,inner);
        const bool fused=has(prefix+"ssm_beta_alpha.weight");
        const U ba=fused?2*heads:heads;
        const U beta=dense(prefix+(fused?"ssm_beta_alpha":"ssm_beta"),x,d,ba);
        const U alpha=fused?beta+heads:dense(prefix+"ssm_alpha",x,d,heads);
        const U conv=temp(channels), raw=temp(inner), result=temp(inner);
        const U coeff=vector(prefix+"ssm_conv1d.weight",taps*channels);
        const U ring=state(prefix+"history",(taps+1)*channels);
        device.op(convolve,2*groups+heads,1,{qkv,stride,coeff,ring,conv,width,groups,heads,taps,batch,eps});
        const U rates=vector(prefix+"ssm_a",heads);
        for (float rate:a.subspan(rates,heads))
            if (rate>0) throw std::runtime_error("Invalid decay rate");
        device.op(delta,inner,1,{conv,beta,alpha,ba,vector(prefix+"ssm_dt.bias",heads),rates,
            state(prefix+"memory",3*inner*width),raw,width,groups,heads,batch});
        device.op(gate,heads,batch,{raw,z,combined?stride:inner,vector(prefix+"ssm_norm.weight",width),
            result,width,heads,eps});
        return dense(prefix+"ssm_out",result,inner,d);
    }

    U attend(const std::string& prefix,U x) {
        const U width=c.key_width, heads=c.heads, groups=c.kv_heads;
        const U qsize=heads*width, kvsize=groups*width;
        const U q=dense(prefix+"attn_q",x,d,2*qsize);
        const U k=dense(prefix+"attn_k",x,d,kvsize);
        const U v=dense(prefix+"attn_v",x,d,kvsize);
        const U kcache=state(prefix+"keys",capacity*kvsize), vcache=state(prefix+"values",capacity*kvsize);
        const U rot=temp(qsize), result=temp(qsize);
        device.op(rotate,heads+groups,batch,{q,k,v,vector(prefix+"attn_q_norm.weight",width),
            vector(prefix+"attn_k_norm.weight",width),rot,kcache,vcache,width,heads,groups,
            c.rope_width,bits(c.rope_base),eps});
        device.op(attention,heads,batch,{rot,q,kcache,vcache,result,width,heads,groups});
        return dense(prefix+"attn_output",result,qsize,d);
    }

    void record(U count,U hi) {
        batch=count;
        device.begin(count-1);
        for (U i=0;i<c.layers-1;++i) {
            const auto prefix="blk."+std::to_string(i)+".";
            if (i==c.ple_layers.front()) ple(prefix+"ple_");
            const auto att=mixer(prefix+"hc_attn_");
            inject(c.recurrent[i]?recurrent(prefix,att.x):attend(prefix,att.x),att.down);
            const auto ff=mixer(prefix+"hc_ffn_");
            inject(ffn(prefix+"ffn_",ff.x),ff.down);
        }
        const auto head=mixer("output_hc_",true);
        const U upper=dense("output_hi",head.x,d,hi);
        const U lower=dense("output_lo",head.x,d,c.vocab-hi);
        device.op(argmax,tiles,batch,{upper,lower,perm,winners,c.vocab,hi});
        device.finish();
        top=static_cast<U>(a.size());
    }

    U best(U token) const {
        float score=-std::numeric_limits<float>::infinity();
        U id=UINT32_MAX;
        for (U i=0;i<tiles;++i) {
            const U offset=winners+2*(token*tiles+i);
            const float value=a[offset];
            if (value==-std::numeric_limits<float>::infinity()) continue;
            const float raw=a[offset+1];
            if (!std::isfinite(value) || !std::isfinite(raw) || raw<0 || raw>=static_cast<float>(c.vocab))
                throw std::runtime_error("Invalid Vulkan logit");
            const U row=static_cast<U>(raw);
            if (value>score || (value==score && row<id)) {
                score=value;
                id=row;
            }
        }
        if (id==UINT32_MAX) throw std::runtime_error("Missing vocabulary result");
        return id;
    }

public:
    Target(const ModelFile& core,const ModelFile& shard,DecodeShape shape,bool fixture)
        :m(core),table(shard),c(Qwen4Config::read(m)),device(fixture) {
        if (c.layers!=shape.layers || c.layers>41 || d!=shape.embedding || d>2048 ||
            lanes!=shape.lanes || lanes>4 || c.vocab!=shape.vocab || c.key_width!=shape.key_width ||
            c.value_width!=c.key_width || c.key_width>256 || c.rope_width!=64 ||
            c.rope_sections!=std::vector<U>{11,11,10,0} || c.ple_layers.size()!=1 ||
            c.context<capacity || c.indexer_top_k<capacity || c.experts>256 || c.active_experts>32 ||
            c.ssm_state>256 || c.ssm_rank%c.ssm_groups || c.ssm_inner!=c.ssm_rank*c.ssm_state ||
            c.ssm_inner>16384 || c.ssm_conv>64 || c.heads>64 || c.hc_rank>4096 ||
            c.expert_width>8192 || c.shared_width>8192)
            throw std::runtime_error("Unsupported Vulkan Qwen4 text geometry");
        m.require_unrotated("token_embd.weight");
        const auto vocab=bind_split_vocabulary(m,d,c.vocab);
        hidden=allocate(2*size);
        lookup=allocate(2*d);
        winners=allocate(4*tiles);
        perm=allocate(c.vocab);
        std::vector<bool> seen(c.vocab);
        for (U i=0;i<c.vocab;++i) {
            U row;
            std::memcpy(&row,vocab.permutation.data()+i*sizeof(U),sizeof(U));
            if (row>=c.vocab || seen[row]) throw std::runtime_error("Invalid vocabulary permutation");
            seen[row]=true;
            a[perm+i]=static_cast<float>(row);
        }
        for (U count:{2u,1u}) record(count,static_cast<U>(vocab.hi_rows));
    }

    void stream(std::istream& in,std::ostream& out) {
        static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
        U positions=0,pairs=0;
        const auto rows=m.tensor("token_embd.weight");
        const auto stride=rows.size()/c.vocab;
        const auto kind=m.directory().at("token_embd.weight").layout.id;
        std::array<U,2> tokens{};
        while (in.read(reinterpret_cast<char*>(tokens.data()),sizeof(tokens))) {
            const U count=tokens[1]==UINT32_MAX ? 1 : 2;
            const U pos=static_cast<U>(history.size());
            if ((!pos && count!=1) || pos+count>capacity)
                throw std::runtime_error("Invalid Vulkan request position");
            a[0]=static_cast<float>(pos);
            a[1]=static_cast<float>(pos%3);
            // Only sparse embedding lookups need the original file mapping.
            // PLE can be tens of GB, so gather just the rows for these IDs.
            for (U i=0;i<count;++i) {
                const U id=tokens[i];
                if (id>=c.vocab) throw std::runtime_error("Invalid token");
                history.push_back(id);
                auto residual=a.subspan(hidden+i*size,size);
                decode_row(kind,rows.subspan(id*stride,stride),residual.first(d));
                for (U j=1;j<lanes;++j) std::copy_n(residual.data(),d,residual.data()+j*d);
                const auto values=ple_embedding(m,table,c,history);
                std::copy(values.begin(),values.end(),a.data()+lookup+i*d);
            }
            device.run(count-1);
            const U first=best(0);
            const bool accepted=count==2 && first==tokens[1];
            if (count==2 && !accepted) history.pop_back();
            for (U i=0;i<(accepted?2u:1u);++i) {
                const U id=i?best(1):first;
                const auto values=a.subspan(hidden+i*size,size);
                for (float v:values)
                    if (!std::isfinite(v)) throw std::runtime_error("Nonfinite Vulkan residual");
                out.write(reinterpret_cast<const char*>(&id),sizeof(id));
                out.write(reinterpret_cast<const char*>(values.data()),static_cast<std::streamsize>(values.size_bytes()));
            }
            if (!out.flush()) throw std::runtime_error("Failed to write Vulkan reply");
            if (!pos) device.reset_stats();
            else { positions+=count; pairs+=count-1; }
        }
        if (!in.eof() || in.gcount() || history.empty()) throw std::runtime_error("Malformed Vulkan request");
        device.profile(std::cerr,positions,pairs);
    }
};
}

void verify(const std::filesystem::path& core,const std::filesystem::path& table,
            std::istream& input,std::ostream& output,DecodeShape shape,bool fixture) {
    ModelFile m(core), shard(table,true);
    Target(m,shard,shape,fixture).stream(input,output);
}
}

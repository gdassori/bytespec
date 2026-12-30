#include "bytespec/mtp_ingress.hpp"
#include "bytespec/quant.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace bytespec {
namespace {
float checked(double x) {
    if(!std::isfinite(x) || std::abs(x)>std::numeric_limits<float>::max())
        throw std::runtime_error("Invalid ingress floating point result");
    return static_cast<float>(x);
}

const Tensor* shape(const ModelFile& m,std::string_view name,std::vector<std::uint64_t> expected) {
    const auto& t=m.directory().at(name);
    if(t.shape!=expected) throw std::runtime_error("MTP tensor shape mismatch: "+std::string(name));
    return &t;
}

// Reject selected rotated weights rather than silently calculating in the wrong basis.
void check_rotation(const ModelFile& m,std::string_view name) {
    for(const auto key:{"prism.hadamard.weight_names","prism.hadamard.inverse_weight_names"}) {
        const auto& fields=m.directory().metadata;
        const auto it=std::find_if(fields.begin(),fields.end(),[&](const auto& f){return f.name==key;});
        if(it==fields.end()) continue;
        auto b=m.metadata_value(key);
        auto read=[&](std::size_t n) {
            if(b.size()<n) throw std::runtime_error("Truncated rotation metadata");
            std::uint64_t x=0;
            for(std::size_t i=0;i<n;++i) x|=std::uint64_t(std::to_integer<unsigned char>(b[i]))<<(8*i);
            b=b.subspan(n);
            return x;
        };
        if(it->type!=9 || read(4)!=8) throw std::runtime_error("Invalid rotation name array");
        const auto count=read(8);
        if(count>1000000) throw std::runtime_error("Oversized rotation name array");
        for(std::uint64_t i=0;i<count;++i) {
            const auto n=read(8);
            if(n>b.size()) throw std::runtime_error("Truncated rotation name");
            const std::string_view value(reinterpret_cast<const char*>(b.data()),static_cast<std::size_t>(n));
            if(value==name) throw std::runtime_error("Unsupported rotated ingress weight: "+std::string(name));
            b=b.subspan(static_cast<std::size_t>(n));
        }
        if(!b.empty()) throw std::runtime_error("Invalid rotation metadata size");
    }
}

std::vector<float> rms(std::span<const float> x,std::span<const float> weight,double epsilon) {
    if(x.empty() || x.size()!=weight.size()) throw std::runtime_error("Ingress RMS shape mismatch");
    double sum=0;
    for(float v:x) { if(!std::isfinite(v)) throw std::runtime_error("Non-finite ingress activation"); sum+=double(v)*v; }
    const double scale=1/std::sqrt(sum/static_cast<double>(x.size())+epsilon);
    std::vector<float> out(x.size());
    for(std::size_t i=0;i<x.size();++i) out[i]=checked(double(x[i])*scale*weight[i]);
    return out;
}
}

std::vector<float> token_embedding(const ModelFile& model,const Qwen4Config& c,std::uint32_t token) {
    if(token>=c.vocab) throw std::runtime_error("Token outside vocabulary");
    const auto& t=*shape(model,"token_embd.weight",{c.embedding,c.vocab});
    check_rotation(model,t.name);
    const auto row=static_cast<std::size_t>(t.bytes/c.vocab);
    std::vector<float> result(c.embedding);
    decode_row(t.layout.id,model.tensor(t.name).subspan(std::size_t(token)*row,row),result);
    return result;
}

std::vector<float> mtp_ingress(const ModelFile& model,const Qwen4Config& c,
                               std::uint32_t token,std::span<const float> hidden,bool reference) {
    const auto d=std::size_t(c.embedding), hc=std::size_t(c.hc);
    if(!d || !hc || d>8192 || hc>16 || c.layers<=c.nextn_layers || c.nextn_layers!=1 ||
       hidden.size()!=d*hc || !std::isfinite(c.norm_epsilon) || c.norm_epsilon<=0)
        throw std::runtime_error("Invalid MTP ingress geometry");
    const auto prefix="blk."+std::to_string(c.layers-1)+".nextn.";
    const auto& en=*shape(model,prefix+"enorm.weight",{d});
    const auto& hn=*shape(model,prefix+"hnorm.weight",{d*hc});
    const auto& ep=*shape(model,prefix+"eh_proj.weight",{2*d,d});
    for(const auto* t:{&en,&hn,&ep}) check_rotation(model,t->name);
    if(en.layout.id!=0 || hn.layout.id!=0) throw std::runtime_error("Expected FP32 RMS weights");
    std::vector<float> enorm(d), hnorm(d*hc), result(d*hc), joined(2*d), decoded(2*d);
    decode_row(en.layout.id,model.tensor(en.name),enorm);
    decode_row(hn.layout.id,model.tensor(hn.name),hnorm);
    const auto e=rms(token_embedding(model,c,token),enorm,c.norm_epsilon);
    std::copy(e.begin(),e.end(),joined.begin());
    const auto p=model.tensor(ep.name);
    const auto row=p.size()/d;
    for(std::size_t lane=0;lane<hc;++lane) {
        const auto h=rms(hidden.subspan(lane*d,d),std::span<const float>(hnorm).subspan(lane*d,d),c.norm_epsilon);
        std::copy(h.begin(),h.end(),joined.begin()+static_cast<std::ptrdiff_t>(d));
        auto out=std::span<float>(result).subspan(lane*d,d);
        if(reference) {
            for(std::size_t j=0;j<d;++j) {
                decode_row(ep.layout.id,p.subspan(j*row,row),decoded);
                double sum=0;
                for(std::size_t k=0;k<2*d;++k) sum+=double(decoded[k])*joined[k];
                out[j]=checked(sum);
            }
        } else {
            matvec_optimized(ep.layout.id,p,joined,out);
        }
    }
    return result;
}
}

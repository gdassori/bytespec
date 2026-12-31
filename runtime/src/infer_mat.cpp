#include "bytespec/infer_mat.hpp"
#include "bytespec/quant.hpp"
#include "bytespec/profile.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bytespec {
namespace {
struct Field {
    std::span<const std::byte> data;

    template<class T> T get() {
        static_assert(std::endian::native==std::endian::little);
        if(data.size()<sizeof(T)) throw std::runtime_error("Truncated PRISM parameter");
        T v;
        std::memcpy(&v,data.data(),sizeof(T));
        data=data.subspan(sizeof(T));
        return v;
    }

    std::string str() {
        auto n=get<std::uint64_t>();
        if(n>data.size() || n>4096) throw std::runtime_error("Invalid PRISM identifier");
        std::string s(reinterpret_cast<const char*>(data.data()),n);
        data=data.subspan(n);
        return s;
    }

    std::size_t count(std::uint32_t kind) {
        if(get<std::uint32_t>()!=kind) throw std::runtime_error("Invalid PRISM array type");
        auto n=get<std::uint64_t>();
        if(n>1000000) throw std::runtime_error("Oversized PRISM array");
        return n;
    }
};

bool has(const ModelFile& m, const std::string& key) {
    const auto& fields=m.directory().metadata;
    return std::any_of(fields.begin(),fields.end(),[&](const auto& f){return f.name==key;});
}

Field field(const ModelFile& m,const std::string& name,std::uint32_t type) {
    if(m.directory().field(name).type!=type) throw std::runtime_error("Invalid type for "+name);
    return {m.metadata_value(name)};
}
}

struct ProjectionBasis {
    std::map<std::string,std::uint32_t> blocks;
    std::map<std::size_t,std::vector<float>> signs;
    std::size_t groups=0, heads=0;

    explicit ProjectionBasis(const ModelFile& m) {
        const std::string p="prism.hadamard.";
        if(!has(m,p+"version") && !has(m,p+"weight_names") && !has(m,p+"inverse_weight_names")) return;
        auto number=[&](const std::string& key){return field(m,key,4).get<std::uint32_t>();};
        auto label=[&](const std::string& key){return field(m,p+key,8).str();};
        if(number(p+"version")!=3 || label("axis")!="input-last-dimension" ||
           label("transform")!="normalized-sylvester-walsh-hadamard")
            throw std::runtime_error("Unsupported PRISM basis");
        const auto default_size=number(p+"block_size");
        auto names=field(m,p+"weight_names",9);
        const auto count=names.count(8);
        if(!count || !std::has_single_bit(default_size) || default_size>65536 ||
           has(m,p+"inverse_block_sizes"))
            throw std::runtime_error("Invalid or unsupported PRISM metadata");
        Field sizes{};
        if(has(m,p+"block_sizes")) {
            sizes=field(m,p+"block_sizes",9);
            if(sizes.count(4)!=count) throw std::runtime_error("PRISM block count mismatch");
        }
        for(std::size_t i=0;i<count;++i) {
            auto name=names.str();
            auto b=sizes.data.empty()?0u:sizes.get<std::uint32_t>();
            if(!b) b=default_size;
            if(!std::has_single_bit(b) || b>65536 || !blocks.emplace(name,b).second)
                throw std::runtime_error("Invalid or duplicate PRISM block");
        }
        if(has(m,p+"inverse_weight_names") && field(m,p+"inverse_weight_names",9).count(8))
            throw std::runtime_error("Inverse lookup not supported for this checkpoint");
        const auto mode=label("sign_mode");
        if(mode=="explicit") {
            auto widths=field(m,p+"sign_widths",9), values=field(m,p+"sign_values",9);
            auto n=widths.count(5), remaining=values.count(5);
            if(!n) throw std::runtime_error("Missing PRISM widths");
            while(n--) {
                const auto width=widths.get<std::uint32_t>();
                if(!width || width>remaining || signs.contains(width)) throw std::runtime_error("Invalid sign width");
                auto& v=signs[width];
                for(std::size_t j=0;j<width;++j) {
                    auto x=values.get<std::int32_t>();
                    if(x!=-1 && x!=1) throw std::runtime_error("Invalid basis sign");
                    v.push_back(static_cast<float>(x));
                }
                remaining-=width;
            }
            if(remaining) throw std::runtime_error("Unexpected PRISM signs");
        } else if(mode!="identity") throw std::runtime_error("Unsupported sign mode");
        if(has(m,p+"gdn_v_grouped") && field(m,p+"gdn_v_grouped",7).get<std::uint8_t>()) {
            groups=number("qwen4exp.ssm.group_count");
            heads=number("qwen4exp.ssm.time_step_rank");
            if(!groups || !heads || heads%groups) throw std::runtime_error("Invalid PRISM value grouping");
        }
    }
};

const ProjectionBasis& ModelFile::basis() const {
    std::call_once(basis_once_,[this]{basis_=std::make_shared<ProjectionBasis>(*this);});
    return *basis_;
}

TransformPlan projection_transform(const ModelFile& m,const std::string& name,std::size_t width) {
    const auto& basis=m.basis();
    const auto entry=basis.blocks.find(name);
    if(entry==basis.blocks.end()) return {};
    TransformPlan plan;
    plan.block=entry->second;
    if(!width || width%plan.block) throw std::runtime_error("Invalid Hadamard width for "+name);
    if(basis.heads && name.ends_with(".ssm_out.weight")) {
        if(width%basis.heads) throw std::runtime_error("Invalid GDN head width");
        plan.groups=static_cast<std::uint32_t>(basis.groups);
        plan.heads=static_cast<std::uint32_t>(basis.heads);
    }
    if(!basis.signs.empty()) plan.signs=basis.signs.at(width);
    return plan;
}

// Apply the signed, block-normalized Sylvester transform in activation space.
std::vector<float> transform_input(const ModelFile& m,const std::string& name,std::span<const float> x) {
    const auto plan=projection_transform(m,name,x.size());
    std::vector<float> v(x.begin(),x.end());
    const auto b=plan.block;
    if(!b) return v;
    if(plan.heads) {
        const auto d=x.size()/plan.heads;
        for(std::size_t i=0;i<plan.heads;++i) {
            const auto dest=(i%plan.groups)*(plan.heads/plan.groups)+i/plan.groups;
            std::copy_n(x.data()+i*d,d,v.data()+dest*d);
        }
    }
    if(!plan.signs.empty())
        for(std::size_t i=0;i<v.size();++i) v[i]*=plan.signs[i];
    for(std::size_t step=1;step<b;step*=2)
        for(std::size_t start=0;start<v.size();start+=2*step)
            for(std::size_t j=start;j<start+step;++j) {
                const float a=v[j], other=v[j+step];
                v[j]=a+other;
                v[j+step]=a-other;
            }
    const float scale=1.0f/std::sqrt(static_cast<float>(b));
    for(auto& value:v) value*=scale;
    return v;
}

namespace {
template<bool Pair>
void dispatch(std::uint32_t type, std::span<const std::byte> data,
              std::span<const float> x, std::span<float> y,
              std::span<const float> x1={}, std::span<float> y1={}) {
    if(y.empty() || data.size()%y.size() || (Pair && (x.size()!=x1.size() || y.size()!=y1.size())))
        throw std::runtime_error("Invalid projection rows");
    auto& stats=decode_profile.matrices.at(type);
    ProfileScope scope(stats.ns);
    ++stats.calls;
    if constexpr(Pair) ++stats.pairs;
    // A scalar pair traverses the matrix twice, even for one logical call.
    stats.packed_bytes+=data.size()*(Pair && !fused_pair_available(type) ? 2u : 1u);
    const auto stride=data.size()/y.size();
    const auto evaluate=[&](std::size_t begin,std::size_t end) {
        if(begin==end) return;
        const auto bytes=data.subspan(begin*stride,(end-begin)*stride);
        auto out=y.subspan(begin,end-begin);
        if constexpr(Pair) matvec_pair_optimized(type,bytes,x,x1,out,y1.subspan(begin,end-begin));
        else matvec_optimized(type,bytes,x,out);
    };
#ifdef _OPENMP
    if(data.size()>=65536) {
        std::array<std::exception_ptr,6> errors{};
#pragma omp parallel num_threads(6)
        {
            const auto i=static_cast<std::size_t>(omp_get_thread_num());
            const auto n=static_cast<std::size_t>(omp_get_num_threads());
            try {
                if(n!=6) throw std::runtime_error("Need six projection workers");
                evaluate(y.size()*i/n,y.size()*(i+1)/n);
            } catch (...) {errors[i]=std::current_exception();}
        }
        for(const auto& e:errors) if(e) std::rethrow_exception(e);
        return;
    }
#endif
    evaluate(0,y.size());
}

const Tensor& projection_tensor(const ModelFile& m,const std::string& name,std::size_t width,
                                std::size_t rows,std::size_t expert,std::size_t count) {
    const auto& t=m.directory().at(name);
    const auto& s=t.shape;
    if(!rows || !width || expert>=count || s.size()>3 || s.at(0)!=width ||
       (s.size()>1?s[1]:1)!=rows || (s.size()>2?s[2]:1)!=count)
        throw std::runtime_error("Mismatched projection "+name);
    return t;
}
}

void parallel_matvec(std::uint32_t type,std::span<const std::byte> data,
                     std::span<const float> x,std::span<float> y) {
    dispatch<false>(type,data,x,y);
}

void parallel_pair(std::uint32_t type,std::span<const std::byte> data,
                   std::span<const float> x,std::span<const float> x1,
                   std::span<float> y,std::span<float> y1) {
    dispatch<true>(type,data,x,y,x1,y1);
}

std::vector<float> read_vector(const ModelFile& m,const std::string& name,std::size_t count) {
    const auto& t=m.directory().at(name);
    if(!count || t.bytes/t.layout.bytes*t.layout.elements!=count || m.basis().blocks.contains(name))
        throw std::runtime_error("Invalid unrotated vector "+name);
    std::vector<float> out(count);
    decode_row(t.layout.id,m.tensor(name),out);
    return out;
}

std::vector<float> project_expert(const ModelFile& m,const std::string& name,std::span<const float> x,
                                   std::size_t rows,std::size_t expert,std::size_t count) {
    const auto& t=projection_tensor(m,name,x.size(),rows,expert,count);
    std::vector<float> y(rows);
    const auto bytes=t.bytes/count;
    parallel_matvec(t.layout.id,m.tensor(name).subspan(expert*bytes,bytes),transform_input(m,name,x),y);
    return y;
}

std::vector<float> project(const ModelFile& m,const std::string& name,std::span<const float> x,std::size_t rows) {
    return project_expert(m,name,x,rows,0,1);
}

ProjectionPair project_expert_pairwise(const ModelFile& m,const std::string& name,
                                       std::span<const float> x,std::span<const float> z,
                                       std::size_t rows,std::size_t expert,std::size_t count) {
    if(x.size()!=z.size()) throw std::runtime_error("Mismatched batch widths");
    const auto& t=projection_tensor(m,name,x.size(),rows,expert,count);
    ProjectionPair y{std::vector<float>(rows),std::vector<float>(rows)};
    const auto bytes=t.bytes/count;
    parallel_pair(t.layout.id,m.tensor(name).subspan(expert*bytes,bytes),
                  transform_input(m,name,x),transform_input(m,name,z),y[0],y[1]);
    return y;
}

ProjectionPair project_pairwise(const ModelFile& m,const std::string& name,
                                std::span<const float> x,std::span<const float> z,std::size_t rows) {
    return project_expert_pairwise(m,name,x,z,rows,0,1);
}
}

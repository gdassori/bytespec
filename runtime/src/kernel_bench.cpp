#include "bytespec/gguf.hpp"
#include "bytespec/decoder.hpp"
#ifdef BYTESPEC_VULKAN
#include "bytespec/vulkan.hpp"
#endif
#include "bytespec/quant.hpp"
#include "bytespec/mtp_ingress.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {
constexpr std::size_t threads=6, row_cap=16384, width_cap=8192, repeats=5;
constexpr std::array<unsigned,3> types{63,67,69};

struct Selection {
    const bytespec::Tensor* tensor=nullptr;
    std::size_t width=0, rows=0, bytes=0;
};

Selection select(const bytespec::Directory& directory,unsigned type) {
    Selection best;
    for (const auto& t:directory.tensors) {
        if (t.layout.id!=type || t.shape.size()<2 || t.shape[0]>width_cap) continue;
        const auto width=static_cast<std::size_t>(t.shape[0]);
        const auto row_bytes=width/t.layout.elements*t.layout.bytes;
        const auto rows=static_cast<std::size_t>(std::min<std::uint64_t>(row_cap,t.bytes/row_bytes));
        if (rows<threads) continue;
        const auto bytes=rows*row_bytes;
        if (bytes>best.bytes || (bytes==best.bytes && best.tensor && t.name<best.tensor->name))
            best={&t,width,rows,bytes};
    }
    return best;
}

void json_string(std::string_view value) {
    std::cout << '"';
    for (char c:value) {
        if(c=='"' || c=='\\') std::cout << '\\';
        std::cout << c;
    }
    std::cout << '"';
}

void write_output(const char* path,std::span<const float> output) {
    // The test result is a new private file, never an overwrite.
    const int fd=::open(path,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if(fd<0) throw std::system_error(errno,std::generic_category(),"open result");
    std::vector<std::byte> data;
    try {
        data.reserve(output.size()*4);
        for (float x:output) {
            if (!std::isfinite(x)) throw std::runtime_error("Invalid result");
            const auto bits=std::bit_cast<std::uint32_t>(x);
            for(unsigned i=0;i<4;++i) data.push_back(static_cast<std::byte>((bits>>(8*i))&255));
        }
        std::size_t pos=0;
        while(pos<data.size()) {
            const auto n=::write(fd,data.data()+pos,data.size()-pos);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw std::system_error(n<0?errno:EIO,std::generic_category(),"write result");
            pos+=static_cast<std::size_t>(n);
        }
    } catch(...) {
        ::close(fd);
        throw;
    }
    if(::close(fd)<0) throw std::system_error(errno,std::generic_category(),"close result");
}

double measure(unsigned type,std::span<const std::byte> raw,std::span<const float> x,
               std::span<float> out,bool optimized) {
    const auto row_bytes=raw.size()/out.size();
    std::array<std::exception_ptr,threads> errors{};
    std::vector<std::jthread> workers;
    workers.reserve(threads);
    const auto start=std::chrono::steady_clock::now();
    for(std::size_t i=0;i<threads;++i) {
        const auto begin=out.size()*i/threads, end=out.size()*(i+1)/threads;
        workers.emplace_back([&,i,begin,end] {
            try {
                const auto weights=raw.subspan(begin*row_bytes,(end-begin)*row_bytes);
                auto result=out.subspan(begin,end-begin);
                if(optimized) bytespec::matvec_optimized(type,weights,x,result);
                else bytespec::matvec(type,weights,x,result);
            } catch(...) {errors[i]=std::current_exception();}
        });
    }
    for(auto& worker:workers) worker.join();
    const auto stop=std::chrono::steady_clock::now();
    for(const auto& error:errors) if(error) std::rethrow_exception(error);
    const auto seconds=std::chrono::duration<double>(stop-start).count();
    if(!(seconds>0) || !std::isfinite(seconds)) throw std::runtime_error("Invalid timing");
    return seconds;
}

} // namespace

int main(int argc,char** argv) {
    try {
#ifdef BYTESPEC_VULKAN
        if(argc==4 && std::string_view(argv[2])=="--vulkan-verify") {
            bytespec::vk::verify(argv[1],argv[3],std::cin,std::cout);
            return 0;
        }
#endif
        if(argc==4 && (std::string_view(argv[2])=="--decode" || std::string_view(argv[2])=="--verify")) {
            bytespec::decode_stream(argv[1],argv[3],std::cin,std::cout,std::string_view(argv[2])=="--verify");
            return 0;
        }
        if(argc==3 && std::string_view(argv[2])=="--list") {
            bytespec::ModelFile model(argv[1]);
            std::cout << "[";
            bool comma=false;
            for(auto type:types) {
                if(!select(model.directory(),type).tensor) continue;
                if(comma) std::cout << ",";
                std::cout << type;
                comma=true;
            }
            std::cout << "]\n";
            return 0;
        }
        if(argc==6 && std::string_view(argv[2])=="--mtp-ingress") {
            // A real checkpoint projection smoke test, not a target hidden state or token proposal.
            const std::string_view token_text(argv[3]), mode(argv[4]);
            std::uint32_t token=0;
            const auto parsed=std::from_chars(token_text.data(),token_text.data()+token_text.size(),token);
            if(parsed.ec!=std::errc{} || parsed.ptr!=token_text.data()+token_text.size() ||
                (mode!="packed" && mode!="dense")) throw std::runtime_error("Invalid MTP probe options");
            bytespec::ModelFile model(argv[1]);
            const auto c=bytespec::Qwen4Config::read(model);
            if(c.embedding>8192 || c.hc>16 || c.vocab<c.hc+1 || token>=c.vocab-c.hc)
                throw std::runtime_error("Invalid MTP probe geometry");
            std::vector<float> hidden;
            for(std::uint32_t lane=0;lane<c.hc;++lane) {
                const auto row=bytespec::token_embedding(model,c,token+lane+1);
                hidden.insert(hidden.end(),row.begin(),row.end());
            }
            const auto start=std::chrono::steady_clock::now();
            const auto out=bytespec::mtp_ingress(model,c,token,hidden,mode=="dense");
            const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            write_output(argv[5],out);
            std::cout << "{\"mode\":";
            json_string(mode);
            std::cout << ",\"token\":" << token << ",\"hidden_source\":\"adjacent_checkpoint_embeddings_not_target_state\","
                      << "\"embedding\":" << c.embedding << ",\"hc\":" << c.hc << ",\"layers\":" << c.layers
                      << ",\"vocab\":" << c.vocab << ",\"mtp_layer\":" << c.layers-1
                      << ",\"rows\":" << out.size() << ",\"seconds\":" << std::setprecision(17) << elapsed << "}\n";
            return 0;
        }
        if(argc!=5) throw std::runtime_error("Usage: bytespec-kernel-bench CORE.gguf TYPE scalar|avx2 RESULT.bin");
        const std::string_view type_arg(argv[2]), mode(argv[3]);
        const unsigned type=type_arg=="63"?63:type_arg=="67"?67:type_arg=="69"?69:0;
        if(!type || (mode!="scalar" && mode!="avx2")) throw std::runtime_error("Invalid mode/type");
        if(mode=="avx2" && !bytespec::ternary_avx2_available())
            throw std::runtime_error("AVX2 unavailable; refusing fallback benchmark");
        bytespec::ModelFile model(argv[1]);
        const auto selected=select(model.directory(),type);
        if(!selected.tensor) throw std::runtime_error("No eligible packed tensor");
        auto raw=model.tensor(selected.tensor->name).first(selected.bytes);
        std::vector<float> x(selected.width), out(selected.rows), expected(selected.rows);
        for(std::size_t i=0;i<x.size();++i)
            x[i]=static_cast<float>(static_cast<int>((73*i+19)%257)-128)/128.0F;
        const auto optimized=mode=="avx2";
        (void)measure(type,raw,x,expected,optimized); // Untimed warmup.
        std::array<double,repeats> samples{};
        for(auto& seconds:samples) {
            seconds=measure(type,raw,x,out,optimized);
            for(std::size_t i=0;i<out.size();++i)
                if(std::bit_cast<std::uint32_t>(out[i])!=std::bit_cast<std::uint32_t>(expected[i]))
                    throw std::runtime_error("Non-deterministic repeated result");
        }
        write_output(argv[4],out);
        std::cout << "{\"type\":" << type << ",\"mode\":";
        json_string(mode);
        std::cout << ",\"tensor\":";
        json_string(selected.tensor->name);
        std::cout << ",\"width\":" << selected.width << ",\"rows\":" << selected.rows
                  << ",\"packed_bytes\":" << selected.bytes << ",\"threads\":" << threads
                  << ",\"avx2_available\":" << (bytespec::ternary_avx2_available()?"true":"false")
                  << ",\"seconds\":[" << std::setprecision(17);
        for(std::size_t i=0;i<samples.size();++i) {
            if(i) std::cout << ",";
            std::cout << samples[i];
        }
        std::cout << "]}\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

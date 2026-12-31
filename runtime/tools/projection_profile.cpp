// Synthetic packed projections only. No model weights, tokens or device claims.
#include "bytespec/infer_mat.hpp"
#include "bytespec/quant.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace bytespec;

void run(std::uint32_t type, std::size_t width, std::size_t rows, bool paired) {
    std::mt19937 gen(229);
    const auto layout=quant_layout(type);
    const auto count=width*rows/layout.elements;
    std::vector<std::byte> bytes(count*layout.bytes);
    for(auto& b:bytes) b=std::byte(gen()&255);
    for(std::size_t i=0;i<count;++i) {
        const auto offset=i*layout.bytes+(type==64?38:0);
        if(type!=67) {
            bytes[offset]=std::byte{0};
            bytes[offset+1]=std::byte{0x20};
        }
    }
    std::vector<float> x(width), z(width), first(rows), second(rows);
    for(auto v:{std::span(x),std::span(z)})
        for(float& b:v) b=static_cast<float>(static_cast<int>(gen()%511)-255)/256;
    auto invoke=[&]{
#ifdef BYTESPEC_PAIR
        if(paired) {
            parallel_pair(type,bytes,x,z,first,second);
            return;
        }
#endif
        parallel_matvec(type,bytes,x,first);
        if(paired) parallel_matvec(type,bytes,z,second);
    };
    invoke();
    std::array<double,7> ms{};
    for(auto& value:ms) {
        const auto start=std::chrono::steady_clock::now();
        invoke();
        value=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    std::sort(ms.begin(),ms.end());
    std::cout<<layout.name<<" "<<width<<"x"<<rows<<" "<<(paired?2:1)<<" "<<ms[3]
             <<" "<<first.front()<<" "<<second.back()<<std::endl;
}
}

int main() {
    std::cout<<"type width_x_rows inputs median_ms checksum_first checksum_last\n";
    for(auto t:{66u,68u,64u,67u}) {
        run(t,2048,8192,false);
        run(t,2048,8192,true);
    }
}

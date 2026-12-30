#include "bytespec/quant.hpp"

#include <bit>
#include <array>
#include <algorithm>
#include <random>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<typename Callable> void rejected(Callable&& fn) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected failure");
}

unsigned hex_digit(char c) {
    if (c>='0' && c<='9') return static_cast<unsigned>(c-'0');
    if (c>='a' && c<='f') return static_cast<unsigned>(c-'a'+10);
    throw std::runtime_error("Bad fixture hex");
}

std::vector<std::byte> hex_bytes(std::string_view value) {
    if (value.size()%2 || value.size()>1048576) throw std::runtime_error("Bad fixture size");
    std::vector<std::byte> data(value.size()/2);
    for(std::size_t i=0;i<data.size();++i)
        data[i]=static_cast<std::byte>(16*hex_digit(value[i*2])+hex_digit(value[i*2+1]));
    return data;
}

void controls() {
    auto q8=hex_bytes("0034"+std::string(64,'f'));
    std::vector<float> decoded(32), x(32,2.0F);
    bytespec::decode_row(8,q8,decoded);
    for(float y:decoded) require(y==-0.25F,"Q8_0 signed code");
    require(bytespec::dot_row(8,q8,x)==-16.0,"dot product");
    auto two=q8;
    for(std::size_t i=2;i<q8.size();++i) q8[i]=std::byte{8};
    two.insert(two.end(),q8.begin(),q8.end());
    std::array<float,2> result{};
    bytespec::matvec(8,two,x,result);
    require(result[0]==-16.0F && result[1]==128.0F,"matrix row order");
    rejected([&]{bytespec::decode_row(8,std::span(q8).first(33),decoded);});
    rejected([&]{bytespec::decode_row(6,q8,decoded);});
    rejected([&]{bytespec::decode_row(8,q8,std::span(decoded).first(31));});
    rejected([&]{bytespec::matvec(8,two,x,std::span(result).first(1));});
    x[0]=std::numeric_limits<float>::infinity();
    rejected([&]{(void)bytespec::dot_row(8,q8,x);});
    auto huge=hex_bytes("ffff7f7f"); // Largest finite FP32.
    std::array<float,1> huge_x{2.0F}, huge_y{};
    rejected([&]{bytespec::matvec(0,huge,huge_x,huge_y);});
    auto large_trit=hex_bytes("ff7b"+std::string(52,'f'));
    std::vector<float> large_x(128,std::numeric_limits<float>::max());
    rejected([&]{bytespec::matvec_optimized(63,large_trit,large_x,huge_y);});
    q8[0]=std::byte{0};q8[1]=std::byte{0x7c};
    rejected([&]{bytespec::decode_row(8,q8,decoded);});
    q8[0]=std::byte{0};q8[1]=std::byte{0x80};
    bytespec::decode_row(8,q8,decoded);
    require(decoded[0]==0.0F && std::signbit(decoded[0]),"binary16 negative zero");
    q8[0]=std::byte{1};q8[1]=std::byte{0};
    bytespec::decode_row(8,q8,decoded);
    require(decoded[0]==std::ldexp(8.0F,-24),"binary16 subnormal");
}

void ternary_controls() {
    std::mt19937 gen(1729);
    std::uniform_int_distribution<unsigned> random_byte(0,255);
    std::uniform_int_distribution<int> random_value(-10000,10000);
    for (const auto type : {63U,67U,69U}) {
        const std::size_t block_size=type==63?28:type==67?108:30;
        const std::size_t block_width=type==67?512:128;
        for (const auto blocks : {1U,3U,16U}) {
            std::vector<std::byte> storage(1+blocks*block_size);
            std::vector<float> inputs(1+blocks*block_width);
            auto raw=std::span(storage).subspan(1);
            auto x=std::span(inputs).subspan(1);
            for (unsigned iteration=0;iteration<64;++iteration) {
                for (auto& value:raw) value=static_cast<std::byte>(random_byte(gen));
                for (std::size_t i=0;i<blocks;++i) {
                    if (type==67) continue; // All 256 scale codes are valid.
                    raw[i*block_size]=std::byte{0};
                    raw[i*block_size+1]=std::byte{0x34}; // 0.25
                    if (type==69) {
                        raw[i*block_size+2]=std::byte{0};
                        raw[i*block_size+3]=std::byte{0xb8}; // -0.5
                    }
                }
                for (std::size_t j=0;j<x.size();++j)
                    x[j]=std::ldexp(static_cast<float>(random_value(gen)),static_cast<int>(j%17)-8);
                std::vector<float> weights(x.size());
                bytespec::decode_row(type,raw,weights);
                double norm=0;
                for (std::size_t j=0;j<x.size();++j)
                    norm+=std::abs(static_cast<double>(weights[j])*x[j]);
                const double scalar=bytespec::dot_row(type,raw,x);
                const double optimized=bytespec::dot_row_optimized(type,raw,x);
                require(std::abs(scalar-optimized)<=1e-12*(norm+1),"AVX2 ternary parity");
            }
            std::vector<std::byte> matrix(raw.begin(),raw.end());
            matrix.insert(matrix.end(),raw.begin(),raw.end());
            std::array<float,2> expected{}, actual{};
            bytespec::matvec(type,matrix,x,expected);
            bytespec::matvec_optimized(type,matrix,x,actual);
            for (std::size_t i=0;i<actual.size();++i)
                require(std::abs(static_cast<double>(expected[i])-actual[i])<=
                        1e-6*(1+std::abs(static_cast<double>(expected[i]))),"optimized matvec");
            auto invalid=x;
            invalid.back()=std::numeric_limits<float>::quiet_NaN();
            rejected([&]{(void)bytespec::dot_row_optimized(type,raw,invalid);});
            invalid.back()=1;
            rejected([&]{(void)bytespec::dot_row_optimized(type,raw.first(raw.size()-1),invalid);});
        }
    }
    std::cout << "Ternary optimized dispatch: "
              << (bytespec::ternary_avx2_available()?"AVX2":"scalar fallback") << '\n';
}

} // namespace

int main(int argc,char** argv) {
    try {
        if(argc==1) { controls(); ternary_controls(); return 0; }
        // Small deterministic fixture adapter for cross-language tests only.
        if(argc!=4) return 2;
        const auto type=std::stoul(argv[1]);
        const auto width=std::stoul(argv[2]);
        if(type>std::numeric_limits<std::uint32_t>::max() || !width || width>65536) return 2;
        const auto raw=hex_bytes(argv[3]);
        std::vector<float> row(width);
        bytespec::decode_row(static_cast<std::uint32_t>(type),raw,row);
        for(float v:row)
            std::cout<<std::hex<<std::setw(8)<<std::setfill('0')<<std::bit_cast<std::uint32_t>(v)<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}

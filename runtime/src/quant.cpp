#include "bytespec/gguf.hpp"
#include "bytespec/quant.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bytespec {
namespace {

constexpr std::size_t max_block = 512;

unsigned byte(std::span<const std::byte> data, std::size_t i) {
    return std::to_integer<unsigned char>(data[i]);
}

float finite(float value) {
    if (!std::isfinite(value)) throw std::runtime_error("Non-finite tensor value");
    return value;
}

float narrow(double value) {
    constexpr auto max=static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(value) || value>max || value<-max)
        throw std::runtime_error("Matvec result exceeds FP32 range");
    return static_cast<float>(value);
}

float half(std::span<const std::byte> data, std::size_t offset) {
    const auto bits = byte(data, offset) | (byte(data,offset+1)<<8);
    const auto exp = (bits>>10)&31;
    const auto fraction = bits&1023;
    if (exp==31) throw std::runtime_error("Non-finite binary16 scale");
    const float value = exp==0 ? std::ldexp(static_cast<float>(fraction),-24)
                               : std::ldexp(static_cast<float>(1024+fraction),static_cast<int>(exp)-25);
    return bits&0x8000 ? -value : value;
}

float f32(std::span<const std::byte> data) {
    std::uint32_t bits=0;
    for (std::size_t i=0; i<4; ++i) bits |= std::uint32_t(byte(data,i))<<(8*i);
    return finite(std::bit_cast<float>(bits));
}

struct Digit { std::size_t offset; unsigned digit; };

constexpr Digit trit_slot(std::size_t i) {
    const auto group=i/32, j=(i%32)/4, k=i%4;
    if (j<5) return {2+4*group+k,static_cast<unsigned>(j)};
    if (j<7) return {18+2*group+j-5,static_cast<unsigned>(k)};
    if (k<2) return {18+2*group+k,4};
    return {group/2,static_cast<unsigned>(2*(group%2)+k-2)};
}

constexpr auto trit_slots() {
    std::array<Digit,128> slots{};
    for (std::size_t i=0; i<slots.size(); ++i) slots[i]=trit_slot(i);
    return slots;
}

constexpr auto slots=trit_slots();

constexpr auto trit_table() {
    std::array<std::array<int,256>,5> table{};
    unsigned power=1;
    for (auto& row : table) {
        for (unsigned i=0; i<256; ++i) row[i]=static_cast<int>((((i*power)&255)*3)>>8)-1;
        power*=3;
    }
    return table;
}

constexpr auto trits=trit_table();

int trit(std::span<const std::byte> packed, std::size_t i) {
    const auto s=slots[i];
    return trits[s.digit][byte(packed,s.offset)];
}

float grid(unsigned code) {
    // The format defines one positive FP32 scale for each nonzero code.
    static const auto values=[] {
        std::array<float,256> v{};
        for (std::size_t i=1; i<v.size(); ++i)
            v[i]=static_cast<float>(std::exp2((static_cast<double>(i)-328.0)/32.0));
        return v;
    }();
    return values[code];
}

QuantLayout supported(std::uint32_t type) {
    switch(type) {
    case 0: case 1: case 30: case 8: case 64: case 63: case 66: case 67: case 68: case 69:
        return quant_layout(type);
    default: throw std::runtime_error("No native scalar kernel for tensor type");
    }
}

void decode_block(std::uint32_t type, std::span<const std::byte> packed, std::span<float> output) {
    switch(type) {
    case 1: output[0]=half(packed,0); return;
    case 30: output[0]=finite(std::bit_cast<float>(std::uint32_t(byte(packed,0)<<16 | byte(packed,1)<<24))); return;
    case 0:
        output[0]=f32(packed);
        return;
    case 8: {
        const auto scale=half(packed,0);
        for (std::size_t i=0; i<32; ++i) {
            const auto b=byte(packed,2+i);
            const int code=b<128?static_cast<int>(b):static_cast<int>(b)-256;
            output[i]=static_cast<float>(code)*scale;
        }
        return;
    }
    case 63: case 69: {
        const auto scale0=half(packed,0);
        const auto scale1=type==69?half(packed,2):scale0;
        const auto payload=packed.subspan(type==69?4:2);
        for (std::size_t i=0;i<128;++i)
            output[i]=static_cast<float>(trit(payload,i))*(i<64?scale0:scale1);
        return;
    }
    case 67: {
        // Four sub-blocks: scale codes, all high bytes, then all low bytes.
        for (std::size_t g=0;g<4;++g) {
            const auto scale=grid(byte(packed,g));
            for (std::size_t i=0;i<128;++i) {
                const auto s=slots[i];
                const auto offset=s.offset<2?4+2*g+s.offset:12+24*g+s.offset-2;
                output[128*g+i]=static_cast<float>(trits[s.digit][byte(packed,offset)])*scale;
            }
        }
        return;
    }
    case 64: {
        // P5_1 carries two base-five triples and a pair per lane. The scale
        // follows (rather than precedes) the 38 bytes of packed codes.
        const auto scale=half(packed,38);
        std::uint64_t high=0;
        for(unsigned j=0;j<6;++j) high|=std::uint64_t(byte(packed,32+j))<<(8*j);
        for(std::size_t lane=0;lane<16;++lane) {
            const auto i=8*(lane/4)+lane%4;
            const auto a=byte(packed,i), b=byte(packed,i+4);
            const auto pair=(a&1u)+2*(b&1u)+4*static_cast<unsigned>((high>>(3*lane))&7);
            const auto base=32*(lane/4)+lane%4;
            const auto unpack=[&](unsigned digits, unsigned end, unsigned value) {
                for(unsigned j=0;j<digits;++j) {
                    output[base+4*(end-j)]=scale*static_cast<float>(static_cast<int>(value%5)-2);
                    value/=5;
                }
            };
            unpack(3,2,(a>>1)*125/128);
            unpack(3,5,(b>>1)*125/128);
            unpack(2,7,pair*25/32);
        }
        return;
    }
    case 66: case 68: {
        const auto scale=half(packed,0);
        const std::size_t parts=type==66?3:4;
        for (std::size_t i=0;i<128;++i) {
            const auto s=slots[i];
            // The high trit bytes are interleaved between the low-byte groups.
            const std::array<std::size_t,4> high={2,52,54,104};
            const std::array<std::size_t,4> low={4,28,56,80};
            int code=0;
            for (std::size_t p=0;p<parts;++p) {
                const auto offset=s.offset<2?high[p]+s.offset:low[p]+s.offset-2;
                code=3*code+trits[s.digit][byte(packed,offset)];
            }
            output[i]=static_cast<float>(code)*scale;
        }
        return;
    }
    default: throw std::runtime_error("Unsupported scalar block");
    }
}

std::size_t row_bytes(QuantLayout layout,std::size_t width) {
    if (!width || width%layout.elements) throw std::runtime_error("Invalid row width");
    const auto blocks=width/layout.elements;
    if (blocks>std::numeric_limits<std::size_t>::max()/layout.bytes)
        throw std::runtime_error("Row byte count overflow");
    return blocks*layout.bytes;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
struct alignas(32) TritChunk {
    std::array<std::uint8_t,16> low;
    std::array<std::uint8_t,16> high;
    std::array<std::uint32_t,8> power;
};
static_assert(sizeof(TritChunk)==64 && offsetof(TritChunk, power)==32);

constexpr auto chunk_table() {
    std::array<TritChunk,16> table{};
    constexpr std::array<unsigned,5> powers={1,3,9,27,81};
    for (std::size_t chunk=0;chunk<table.size();++chunk) {
        auto& entry=table[chunk];
        entry.low.fill(0x80);
        entry.high.fill(0x80);
        for (std::size_t lane=0;lane<8;++lane) {
            const auto s=slots[8*chunk+lane];
            if (s.offset<16) entry.low[lane]=static_cast<std::uint8_t>(s.offset);
            else entry.high[lane]=static_cast<std::uint8_t>(s.offset-16);
            entry.power[lane]=powers[s.digit];
        }
    }
    return table;
}
constexpr auto chunks=chunk_table();

extern "C" double bytespec_trit_dot_avx2(const std::byte*,const float*,
                                          const TritChunk*,std::size_t);

double trit_sum(std::span<const std::byte> raw,std::span<const float> x,
                std::size_t first_chunk,std::size_t n) {
    // Stage only the compressed 26-byte payload. No dense weight buffer is
    // materialized, and SIMD loads never cross the legal source block.
    std::array<std::byte,32> staged{};
    std::copy(raw.begin(),raw.end(),staged.begin());
    return bytespec_trit_dot_avx2(staged.data(),x.data(),chunks.data()+first_chunk,n);
}
#endif


} // namespace

void decode_row(std::uint32_t type, std::span<const std::byte> packed,
                std::span<float> output) {
    const auto layout=supported(type);
    if (packed.size()!=row_bytes(layout,output.size())) throw std::runtime_error("Row storage mismatch");
    for (std::size_t i=0,j=0; i<output.size(); i+=layout.elements,j+=layout.bytes)
        decode_block(type,packed.subspan(j,layout.bytes),output.subspan(i,layout.elements));
}

double dot_row(std::uint32_t type,std::span<const std::byte> packed,
               std::span<const float> activation) {
    const auto layout=supported(type);
    if (packed.size()!=row_bytes(layout,activation.size())) throw std::runtime_error("Row storage mismatch");
    std::array<float,max_block> buffer{};
    double sum=0;
    for (std::size_t i=0,j=0; i<activation.size(); i+=layout.elements,j+=layout.bytes) {
        decode_block(type,packed.subspan(j,layout.bytes),std::span(buffer).first(layout.elements));
        for (std::size_t k=0;k<layout.elements;++k)
            sum+=static_cast<double>(buffer[k])*static_cast<double>(finite(activation[i+k]));
    }
    if (!std::isfinite(sum)) throw std::runtime_error("Non-finite dot product");
    return sum;
}

bool ternary_avx2_available() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

namespace {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
bool optimized_type(std::uint32_t type) noexcept {
    return ternary_avx2_available() && (type==63 || type==67 || type==69);
}

double trit_dot_validated(std::uint32_t type,QuantLayout layout,
                          std::span<const std::byte> packed,std::span<const float> activation) {
    double sum=0;
    for (std::size_t i=0,j=0;i<activation.size();i+=layout.elements,j+=layout.bytes) {
        auto block=packed.subspan(j,layout.bytes);
        auto x=activation.subspan(i,layout.elements);
        if (type==63) {
            sum+=trit_sum(block.subspan(2),x,0,16)*half(block,0);
        } else if (type==69) {
            auto payload=block.subspan(4);
            sum+=trit_sum(payload,x.first(64),0,8)*half(block,0);
            sum+=trit_sum(payload,x.subspan(64),8,8)*half(block,2);
        } else {
            for (std::size_t g=0;g<4;++g) {
                std::array<std::byte,26> payload{};
                std::copy_n(block.begin()+static_cast<std::ptrdiff_t>(4+2*g),2,payload.begin());
                std::copy_n(block.begin()+static_cast<std::ptrdiff_t>(12+24*g),24,payload.begin()+2);
                sum+=trit_sum(payload,x.subspan(128*g,128),0,16)*grid(byte(block,g));
            }
        }
    }
    if (!std::isfinite(sum)) throw std::runtime_error("Non-finite dot product");
    return sum;
}
#endif

} // namespace

double dot_row_optimized(std::uint32_t type,std::span<const std::byte> packed,
                         std::span<const float> activation) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (optimized_type(type)) {
        const auto layout=supported(type);
        if (packed.size()!=row_bytes(layout,activation.size()))
            throw std::runtime_error("Row storage mismatch");
        for (float v:activation) (void)finite(v);
        return trit_dot_validated(type,layout,packed,activation);
    }
#endif
    return dot_row(type,packed,activation);
}

void matvec(std::uint32_t type,std::span<const std::byte> packed,
            std::span<const float> activation,std::span<float> result) {
    const auto size=row_bytes(supported(type),activation.size());
    if (result.empty() || packed.size()%size || packed.size()/size!=result.size())
        throw std::runtime_error("Matrix storage mismatch");
    for (std::size_t i=0;i<result.size();++i)
        result[i]=narrow(dot_row(type,packed.subspan(i*size,size),activation));
}

void matvec_optimized(std::uint32_t type,std::span<const std::byte> packed,
                      std::span<const float> activation,std::span<float> result) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (optimized_type(type)) {
        const auto layout=supported(type);
        const auto size=row_bytes(layout,activation.size());
        if (result.empty() || packed.size()%size || packed.size()/size!=result.size())
            throw std::runtime_error("Matrix storage mismatch");
        for (float v:activation) (void)finite(v);
        for (std::size_t i=0;i<result.size();++i) {
            const auto row=packed.subspan(i*size,size);
            result[i]=narrow(trit_dot_validated(type,layout,row,activation));
        }
        return;
    }
#endif
    matvec(type,packed,activation,result);
}

} // namespace bytespec

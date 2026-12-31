#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <ostream>
#include <string_view>

namespace bytespec {

// Wall-clock scopes are owned by the decode thread. No clocks or counters
// run inside the six OpenMP workers. Matrix timings nest inside stage timings.
struct DecodeProfile {
    using Tick=std::uint64_t;
    struct Matrix { Tick ns{}, calls{}, pairs{}, packed_bytes{}; };
    enum Stage : std::size_t { ple, mixer, recurrent, attention, ffn, vocabulary, count };
    static constexpr std::array<std::string_view,count> names={
        "ple","mixer","recurrent","attention","ffn","vocabulary"
    };
    Tick positions{}, pairs{};
    std::array<Tick,40> layer_ns{};
    std::array<Tick,count> stages_ns{};
    std::array<Matrix,70> matrices{};

    void write(std::ostream& out) const {
        out<<"{\"positions\":"<<positions<<",\"pairs\":"<<pairs<<",\"stages_ns\":{";
        for(std::size_t i=0;i<count;++i) out<<(i?",\"":"\"")<<names[i]<<"\":"<<stages_ns[i];
        out<<"},\"layer_ns\":[";
        for(std::size_t i=0;i<layer_ns.size();++i) out<<(i?",":"")<<layer_ns[i];
        out<<"],\"matrices\":{";
        bool first=true;
        for(std::size_t i=0;i<matrices.size();++i) {
            const auto& m=matrices[i];
            if(!m.calls) continue;
            out<<(first?"\"":",\"")<<i<<"\":{\"ns\":"<<m.ns<<",\"calls\":"<<m.calls
               <<",\"pairs\":"<<m.pairs<<",\"packed_bytes\":"<<m.packed_bytes<<"}";
            first=false;
        }
        out<<"}}\n";
    }
};

inline thread_local DecodeProfile decode_profile;

class ProfileScope {
    using Clock=std::chrono::steady_clock;
    DecodeProfile::Tick& counter;
    Clock::time_point start=Clock::now();
public:
    explicit ProfileScope(DecodeProfile::Tick& value) : counter(value) {}
    explicit ProfileScope(DecodeProfile::Stage stage) : counter(decode_profile.stages_ns.at(stage)) {}
    ProfileScope(const ProfileScope&)=delete;
    ProfileScope& operator=(const ProfileScope&)=delete;
    ~ProfileScope() {
        auto duration=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start);
        counter+=static_cast<DecodeProfile::Tick>(duration.count());
    }
};
}

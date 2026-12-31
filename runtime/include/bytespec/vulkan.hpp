#pragma once

#include "bytespec/decoder.hpp"
#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>

namespace bytespec::vk {

using U = std::uint32_t;

// Specialization IDs shared with ops.comp. All arena offsets count floats.
enum Op : U {
    normalize, low_rank, mix, scatter, hadamard, route, swiglu, reduce,
    convolve, delta, gate, rotate, attention, ple_gate, ple_add, argmax
};

class Device {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Device(bool allow_cpu);
    ~Device();
    std::span<float> arena();
    U weights(std::span<const std::byte> data);
    void begin(U graph=0);
    void mat(U weight_id, const std::array<U,11>& args);
    void op(Op kind, U groups, U batch, std::initializer_list<U> args);
    void finish();
    void run(U graph=0);
    void reset_stats();
    void profile(std::ostream&, U positions, U pairs) const;
};

// Software Vulkan is allowed only by the separate fixture executable.
void verify(const std::filesystem::path& core, const std::filesystem::path& table,
            std::istream&, std::ostream&, DecodeShape shape=qwen4_text, bool fixture=false);
}

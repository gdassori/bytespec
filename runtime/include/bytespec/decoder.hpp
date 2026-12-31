#pragma once

#include <filesystem>
#include <cstdint>
#include <iosfwd>

namespace bytespec {
// External callers must bind the wire frame to a known geometry. The
// deployed binary always requires the pinned model, independent of its GGUF.
struct DecodeShape {
    std::uint32_t layers, embedding, lanes, vocab, key_width;
};
inline constexpr DecodeShape qwen4_text{41,2048,4,248320,256};

// One short causal text sequence per process. Any error discards the sequence.
void decode_stream(const std::filesystem::path& core, const std::filesystem::path& table,
                   std::istream& input, std::ostream& output, bool verify, DecodeShape expected=qwen4_text);
}

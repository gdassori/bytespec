#pragma once

#include <filesystem>
#include <iosfwd>

namespace bytespec {
// One short causal text sequence per process. Any error discards the sequence.
void decode_stream(const std::filesystem::path& core, const std::filesystem::path& table,
                   std::istream& input, std::ostream& output);
}

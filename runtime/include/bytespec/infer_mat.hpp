#pragma once

#include "bytespec/gguf.hpp"
#include <span>
#include <vector>

namespace bytespec {
std::vector<float> project(const ModelFile&,const std::string& name,std::span<const float> input,std::size_t rows);
std::vector<float> read_vector(const ModelFile&,const std::string& name,std::size_t count);
std::vector<float> project_expert(const ModelFile&,const std::string& name,std::span<const float> input,std::size_t rows,std::size_t expert,std::size_t count);
}

namespace bytespec {
std::vector<float> transform_input(const ModelFile&, const std::string&, std::span<const float>);
void parallel_matvec(std::uint32_t, std::span<const std::byte>, std::span<const float>, std::span<float>);
}

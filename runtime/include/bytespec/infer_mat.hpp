#pragma once

#include "bytespec/gguf.hpp"
#include <array>
#include <span>
#include <vector>

namespace bytespec {

// Borrowed transform parameters for backends that keep activations on device.
struct TransformPlan {
    std::uint32_t block{}, groups{}, heads{};
    std::span<const float> signs;
};
TransformPlan projection_transform(const ModelFile&, const std::string& name, std::size_t width);

using ProjectionPair = std::array<std::vector<float>,2>;
std::vector<float> project(const ModelFile&, const std::string& name, std::span<const float> input,
                           std::size_t rows);
std::vector<float> read_vector(const ModelFile&, const std::string& name, std::size_t count);
std::vector<float> project_expert(const ModelFile&, const std::string& name, std::span<const float> input,
                                  std::size_t rows, std::size_t expert, std::size_t count);
ProjectionPair project_pairwise(const ModelFile&, const std::string& name, std::span<const float> first,
                                std::span<const float> second, std::size_t rows);
ProjectionPair project_expert_pairwise(const ModelFile&, const std::string& name,
                                       std::span<const float> first, std::span<const float> second,
                                       std::size_t rows, std::size_t expert, std::size_t count);
std::vector<float> transform_input(const ModelFile&, const std::string&, std::span<const float>);
void parallel_matvec(std::uint32_t, std::span<const std::byte>, std::span<const float>, std::span<float>);
void parallel_pair(std::uint32_t, std::span<const std::byte>, std::span<const float>, std::span<const float>,
                   std::span<float>, std::span<float>);
}

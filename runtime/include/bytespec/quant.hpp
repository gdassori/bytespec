#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace bytespec {

// Scalar reference operations, intentionally independent of any accelerator
// runtime. The input and output storage must not overlap.
// Supported: F32, F16, BF16, P5_1, Q8_0, T3_1, T3_2, T3_3, U27_1, U81_1.
void decode_row(std::uint32_t type, std::span<const std::byte> packed,
                std::span<float> output);

// Float weights are decoded exactly; accumulation in FP64 is a numerical
// reference, not an assertion of bit-identical target activation arithmetic.
double dot_row(std::uint32_t type, std::span<const std::byte> packed,
               std::span<const float> activation);

// Dispatch T3_1/T3_2/T3_3, P5_1, U27_1 and U81_1 to handwritten row kernels
// on x86-64 CPUs with AVX2, FMA and F16C.
// The reference is used on unsupported architectures and for other formats.
// Parallel summation may differ slightly from the sequential FP64 reference.
bool ternary_avx2_available() noexcept;
// True when a pair unpacks the matrix once for both dot products.
bool fused_pair_available(std::uint32_t type) noexcept;
double dot_row_optimized(std::uint32_t type, std::span<const std::byte> packed,
                         std::span<const float> activation);

// Packed rows use GGML's innermost dimension as width. Supports a flattened
// expert stack, provided the caller selects the correct contiguous row range.
// Results must not overlap activation or packed weight storage.
void matvec(std::uint32_t type, std::span<const std::byte> packed,
            std::span<const float> activation, std::span<float> result);

void matvec_optimized(std::uint32_t type, std::span<const std::byte> packed,
                      std::span<const float> activation, std::span<float> result);

// The two input vectors may alias each other. Both outputs must be disjoint
// from each other, from the inputs and from the packed matrix.
void matvec_pair_optimized(std::uint32_t type, std::span<const std::byte> data,
                           std::span<const float> x0, std::span<const float> x1,
                           std::span<float> y0, std::span<float> y1);

} // namespace bytespec

#include "bytespec/gguf.hpp"
#include "bytespec/quant.hpp"
#include "bytespec/vulkan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using U = std::uint32_t;
constexpr U rows = 7;
constexpr float sentinel = -31992.0f;

// Exercise odd halfword row starts, multiple blocks per row, and both
// nonzero and zero logarithmic scales. Use the CPU decoder as the oracle.
std::vector<std::byte> matrix(U kind, U width, std::mt19937& rng) {
    const auto layout = bytespec::quant_layout(kind);
    std::vector<std::byte> data(2 * rows * (width / layout.elements) * layout.bytes);
    for (auto& b : data) b = static_cast<std::byte>(rng() & 255u);
    for (std::size_t i = 0; i < data.size(); i += layout.bytes) {
        if (kind == 0) {
            const float f = static_cast<float>(rng() % 129) / 64.0f - 1.0f;
            std::memcpy(data.data() + i, &f, sizeof(f));
        } else if (kind == 67) {
            data[i + (i / layout.bytes) % 4] = std::byte{0};
        } else {
            const auto off = i + (kind == 64 ? 38u : 0u);
            data[off + 1] = static_cast<std::byte>((rng() % 12 + 36) | (rng() & 128u));
        }
    }
    return data;
}

void exercise(bytespec::vk::Device& device, U kind, U width, std::span<const std::byte> data,
              std::mt19937& rng) {
    constexpr U sel = 2, map = 6, x = 13;
    const U y = x + 4 * width + 7;
    const U stride = static_cast<U>(data.size() / (2 * rows));
    const auto weight = device.weights(data);
    auto a = device.arena();
    if (a.size() <= y + 4 * rows) throw std::runtime_error("Test requires a larger arena");
    constexpr std::array<U, 4> selected{1, 2, 0, 1};
    constexpr std::array<int, 3> mapping{-1, 1, 0};
    for (U i = 0; i < selected.size(); ++i) a[sel + i] = static_cast<float>(selected[i]);
    for (U i = 0; i < mapping.size(); ++i) a[map + i] = static_cast<float>(mapping[i]);
    for (float& v : a.subspan(x, 4 * width)) v = static_cast<float>(rng() % 129) / 64.0f - 1.0f;
    for (const U batch : {1u, 2u}) {
        // Dense, routed gate/up (input per token), routed down (input per slot).
        for (const U mode : {0u, 1u, 2u}) {
            const U active = mode == 0 ? 0 : 2;
            const U slots = batch * std::max(1u, active);
            std::fill_n(a.data() + y - 1, 4 * rows + 2, sentinel);
            device.begin();
            device.mat(weight, {x, y, width, rows, batch, kind, stride, active, sel, map,
                                static_cast<U>(mode == 2)});
            device.run();
            if (a[y - 1] != sentinel || a[y + slots * rows] != sentinel)
                throw std::runtime_error("Vulkan projection wrote outside the output");
            for (U slot = 0; slot < slots; ++slot) {
                const int local = active ? mapping[selected[slot]] : 0;
                const U input = mode == 1 ? slot / active : slot;
                for (U r = 0; r < rows; ++r) {
                    const float got = a[y + slot * rows + r];
                    if (local < 0) {
                        if (got != sentinel) throw std::runtime_error("Inactive expert wrote a row");
                        continue;
                    }
                    const auto offset = (static_cast<U>(local) * rows + r) * stride;
                    const auto expected = bytespec::dot_row(kind, data.subspan(offset, stride),
                                                             a.subspan(x + input * width, width));
                    if (!std::isfinite(got) || std::abs(got - expected) > 3e-5 * (1 + std::abs(expected))) {
                        std::cerr << "kind=" << kind << " batch=" << batch << " mode=" << mode
                                  << " slot=" << slot << " row=" << r << " got=" << got
                                  << " expected=" << expected << '\n';
                        throw std::runtime_error("Vulkan projection diverged from CPU");
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        bytespec::vk::Device device(true);
        std::mt19937 rng(231);
        std::vector<std::vector<std::byte>> storage;
        for (const U kind : {0u, 1u, 8u, 64u, 66u, 67u, 68u}) {
            const U width = kind == 8 ? 544 : kind < 8 ? 257 : 1536;
            storage.push_back(matrix(kind, width, rng));
            exercise(device, kind, width, storage.back(), rng);
        }
        std::cout << "Vulkan single, paired and routed projections matched CPU\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

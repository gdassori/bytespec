#include "bytespec/expert_select.hpp"

#include <array>
#include <cassert>
#include <limits>
#include <random>
#include <vector>

namespace {
using bytespec::select_experts;

template <class Function>
void rejects(Function call) {
    bool rejected = false;
    try {
        call();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
}

void analytical() {
    const std::array scores{1.0F, 2.0F, 2.0F, -5.0F, 2.0F};
    const std::array weights{100.0F, 0.0F, 0.25F, 200.0F, 0.5F};
    const auto chosen = select_experts(scores, weights, 3);
    assert(chosen.size() == 3);
    assert(chosen[0].id == 1 && chosen[0].weight == 0.0F);
    assert(chosen[1].id == 2 && chosen[1].weight == 0.25F);
    assert(chosen[2].id == 4 && chosen[2].weight == 0.5F);
    const std::array zeros{-0.0F, 0.0F};
    const auto tied = select_experts(zeros, zeros, 2);
    assert(tied[0].id == 0 && tied[1].id == 1);
    assert(std::signbit(tied[0].weight));
    const float max = std::numeric_limits<float>::max();
    const std::array extreme{-max, max};
    const auto best = select_experts(extreme, std::span<const float>(weights).first(2), 1);
    assert(best[0].id == 1);
}

void differential() {
    std::mt19937 rng(481231U);
    std::uniform_int_distribution<int> score(-16, 16);
    std::uniform_int_distribution<int> weight(0, 64);
    std::vector<float> scores(256), weights(256);
    for (std::size_t trial = 0; trial < 200; ++trial) {
        for (std::size_t i = 0; i < scores.size(); ++i) {
            scores[i] = static_cast<float>(score(rng));
            weights[i] = static_cast<float>(weight(rng)) / 64.0F;
        }
        // Independent selection by repeated full scan, without sorting.
        for (const std::size_t count : {1U, 8U, 32U, 256U}) {
            const auto actual = select_experts(scores, weights, count);
            std::vector<bool> used(scores.size(), false);
            assert(actual.size() == count);
            for (std::size_t i = 0; i < count; ++i) {
                std::size_t best = scores.size();
                for (std::size_t j = 0; j < scores.size(); ++j) {
                    if (!used[j] && (best == scores.size() || scores[j] > scores[best])) {
                        best = j;
                    }
                }
                assert(actual[i].id == best && actual[i].weight == weights[best]);
                used[best] = true;
            }
        }
    }
}

void invalid() {
    const std::array valid{1.0F, 2.0F};
    const std::array negative{1.0F, -1.0F};
    const std::array nan{1.0F, std::numeric_limits<float>::quiet_NaN()};
    const std::array inf{1.0F, std::numeric_limits<float>::infinity()};
    rejects([&] { select_experts(valid, valid, 0); });
    rejects([&] { select_experts(valid, valid, 3); });
    rejects([&] { select_experts(valid, std::span<const float>{}, 1); });
    rejects([&] { select_experts({}, {}, 1); });
    rejects([&] { select_experts(valid, negative, 1); });
    rejects([&] { select_experts(nan, valid, 1); });
    rejects([&] { select_experts(inf, valid, 1); });
    rejects([&] { select_experts(valid, nan, 1); });
    rejects([&] { select_experts(valid, inf, 1); });
}
} // namespace

int main() {
    analytical();
    differential();
    invalid();
}

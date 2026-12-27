#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <latch>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1024 * 1024;

std::size_t parse(std::string_view text, std::size_t lower, std::size_t upper) {
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < lower || value > upper) {
        throw std::invalid_argument("Numeric argument is out of range");
    }
    return value;
}

struct Sample {
    double seconds;
    std::uint64_t checksum;
};

// Synchronize worker readiness before timing. Worker creation and page
// prefaulting happen outside the measured interval.
Sample run_pass(const std::vector<std::uint64_t>& input,
                std::vector<std::uint64_t>& output,
                std::size_t threads) {
    const bool copy = !output.empty();
    std::latch ready(static_cast<std::ptrdiff_t>(threads));
    std::promise<void> start_signal;
    auto start = start_signal.get_future().share();
    std::vector<std::future<std::uint64_t>> jobs;
    jobs.reserve(threads);

    try {
        for (std::size_t t = 0; t < threads; ++t) {
            // Split work in 64-byte increments to minimize boundary false sharing.
            const std::size_t lines = input.size() / 8;
            const std::size_t begin = (lines * t / threads) * 8;
            const std::size_t end = (lines * (t + 1) / threads) * 8;
            jobs.emplace_back(std::async(
                std::launch::async, [&, begin, end, start, copy]() -> std::uint64_t {
                    ready.count_down();
                    start.wait();
                    if (copy) {
                        std::memcpy(output.data() + begin, input.data() + begin,
                                    (end - begin) * sizeof(std::uint64_t));
                        return 0;
                    }
                    std::uint64_t sum = 0;
                    for (std::size_t i = begin; i < end; ++i) {
                        sum += input[i];
                    }
                    return sum;
                }));
        }
    } catch (...) {
        // Release already-started workers before futures are destroyed.
        start_signal.set_value();
        throw;
    }
    ready.wait();
    const auto begin = Clock::now();
    start_signal.set_value();
    std::uint64_t checksum = 0;
    for (auto& job : jobs) {
        checksum += job.get();
    }
    const auto end = Clock::now();
    return {std::chrono::duration<double>(end - begin).count(), checksum};
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6) {
            std::cerr << "Usage: memory-bench read|copy MIB THREADS REPEATS WARMUPS\n";
            return 2;
        }
        const std::string_view mode = argv[1];
        if (mode != "read" && mode != "copy") {
            throw std::invalid_argument("Mode must be read or copy");
        }
        const auto size = parse(argv[2], 1, 16384);
        const auto threads = parse(argv[3], 1, 256);
        const auto repeats = parse(argv[4], 1, 1000);
        const auto warmups = parse(argv[5], 0, 1000);
        if (size > std::numeric_limits<std::size_t>::max() / mib) {
            throw std::invalid_argument("Buffer size overflows size_t");
        }
        const std::size_t bytes = size * mib;
        std::vector<std::uint64_t> input(bytes / sizeof(std::uint64_t));
        // Use a reproducible index-dependent pattern; uniform data can hide
        // repeated reads and incorrect copy offsets. Unsigned wrap is defined.
        std::uint64_t expected = 0;
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<std::uint64_t>(i) * UINT64_C(0x9E3779B97F4A7C15) + 42;
            expected += input[i];
        }
        std::vector<std::uint64_t> output;
        if (mode == "copy") {
            output.resize(input.size(), 0);
        }
        const auto logical_bytes = std::uint64_t{bytes} * (mode == "copy" ? 2 : 1);
        for (std::size_t round = 0; round < warmups + repeats; ++round) {
            const Sample sample = run_pass(input, output, threads);
            if (sample.seconds <= 0 ||
                (mode == "read" && sample.checksum != expected)) {
                throw std::runtime_error("Timing or read checksum validation failed");
            }
            // Validate copies outside the timed interval, every pass.
            if (mode == "copy" && !std::equal(input.begin(), input.end(), output.begin())) {
                throw std::runtime_error("Copy validation failed");
            }
            if (round < warmups) {
                continue;
            }
            std::cout << std::setprecision(17)
                      << "{\"schema_version\":1,\"mode\":\"" << mode
                      << "\",\"source_bytes\":" << bytes
                      << ",\"logical_bytes\":" << logical_bytes
                      << ",\"threads\":" << threads
                      << ",\"sample\":" << (round - warmups)
                      << ",\"seconds\":" << sample.seconds
                      << ",\"logical_gb_s\":" << static_cast<double>(logical_bytes) / sample.seconds / 1e9
                      << ",\"validated\":true}\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "memory-bench: " << error.what() << '\n';
        return 2;
    }
}

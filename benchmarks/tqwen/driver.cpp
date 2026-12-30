// Single-threaded, text-only greedy decode. No sampling service or model code.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <tuple>
#include <vector>

extern "C" {
struct bs_event {
    uint64_t ns;
    const char *op, *format, *weight;
    unsigned active, slots;
};
int bs_u27_test();
void bs_u27_mode(int);
void bs_u27_stats(uint64_t *);
void bs_u27_release();
void bs_reset(int);
int bs_finish();
const bs_event *bs_event_at(int);
}

using Clock = std::chrono::steady_clock;
using Key = std::tuple<std::string, std::string, std::string>;
struct Total { uint64_t ns = 0, count = 0, active = 0, slots = 0; };

static uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

static uint64_t disk_reads() {
    std::ifstream file("/proc/self/io");
    std::string key;
    uint64_t bytes;
    while (file >> key >> bytes) if (key == "read_bytes:") return bytes;
    throw std::runtime_error("Missing process read counter");
}

static rusage usage() {
    rusage r{};
    if (getrusage(RUSAGE_SELF, &r)) throw std::runtime_error("getrusage failed");
    return r;
}

static std::string label(std::string value) {
    if (value.rfind("blk.", 0) == 0) {
        const auto pos = value.find('.', 4);
        if (pos != std::string::npos) value.erase(0, pos + 1);
    }
    for (char &ch : value) {
        if (ch < 32 || ch > 126 || ch == '"' || ch == '\\') ch = '_';
    }
    return value;
}

static void write_events(int count) {
    if (count < 0) throw std::runtime_error("Trace overflow");
    std::map<Key, Total> sums;
    for (int i = 0; i < count; ++i) {
        const auto &e = *bs_event_at(i);
        auto &s = sums[{label(e.op), label(e.format), label(e.weight)}];
        s.ns += e.ns;
        ++s.count;
        s.active += e.active;
        s.slots += e.slots;
    }
    bool comma = false;
    std::cout << "[";
    for (const auto &[key, v] : sums) {
        const auto &[op, type, weight] = key;
        if (comma) std::cout << ",";
        comma = true;
        std::cout << "[\"" << op << "\",\"" << type << "\",\"" << weight << "\","
                  << v.ns << "," << v.count << "," << v.active << "," << v.slots << "]";
    }
    std::cout << "]";
}

// Compare full logits after the timed region, including every prompt position.
struct Replay {
    std::vector<std::vector<float>> reference;
    size_t position = 0;
    bool recording = true;

    void check(const float *logits, size_t size) {
        if (recording) {
            reference.emplace_back(logits, logits + size);
        } else if (position >= reference.size() || reference[position].size() != size ||
                   std::memcmp(logits, reference[position].data(), size * sizeof(float))) {
            throw std::runtime_error("Logits mismatch at position " + std::to_string(position));
        }
        ++position;
    }
};

static llama_token step(Replay *replay, llama_context *ctx, llama_token input, int vocab, bool trace, bool output) {
    auto batch = llama_batch_get_one(&input, 1);
    const auto bytes = disk_reads();
    auto before = usage();
    bs_reset(trace);
    const auto start = Clock::now();
    if (llama_decode(ctx, batch)) throw std::runtime_error("Decode failed");
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) throw std::runtime_error("No logits");
    const auto decode = elapsed(start);
    const int count = bs_finish();
    const auto select = Clock::now();
    const auto token = static_cast<llama_token>(std::max_element(logits, logits + vocab) - logits);
    const auto greedy = elapsed(select);
    auto after = usage();
    const auto reads = disk_reads() - bytes;
    if (replay) replay->check(logits, vocab);
    if (output) {
        uint64_t fingerprint = 14695981039346656037ULL;
        for (int i = 0; i < vocab; ++i) {
            if (!std::isfinite(logits[i])) throw std::runtime_error("Non-finite logits");
            uint32_t word;
            std::memcpy(&word, logits + i, sizeof(word));
            fingerprint = (fingerprint ^ word) * 1099511628211ULL;
        }
        std::cout << "{\"input\":" << input << ",\"next\":" << token
                  << ",\"logit_id\":\"" << fingerprint << "\",\"decode_ns\":" << decode
                  << ",\"greedy_ns\":" << greedy << ",\"read_bytes\":" << reads
                  << ",\"majflt\":" << after.ru_majflt - before.ru_majflt
                  << ",\"minflt\":" << after.ru_minflt - before.ru_minflt << ",\"ops\":";
        write_events(count);
        std::cout << "}";
    }
    return token;
}

static void run(llama_model *model, const std::vector<llama_token> &prompt, bool trace,
                Replay *replay, bool cached) {
    bs_u27_mode(cached);
    if (replay) replay->position = 0;
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 32;
    params.n_ubatch = 32;
    params.n_threads = params.n_threads_batch = 1;
    auto *ctx = llama_init_from_model(model, params);
    if (!ctx) throw std::runtime_error("Context creation failed");
    const auto *vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    const auto begin = Clock::now();
    llama_token token = 0;
    for (auto input : prompt) token = step(replay, ctx, input, n, false, false);
    std::cout << "{\"prefill_ns\":" << elapsed(begin) << ",\"trace\":" << (trace ? "true" : "false")
              << ",\"tokens\":[";
    for (int i = 0; i < 16 && !llama_vocab_is_eog(vocab, token); ++i) {
        if (i) std::cout << ",";
        token = step(replay, ctx, token, n, trace, true);
    }
    std::cout << "]";
    if (replay) {
        if (replay->position != replay->reference.size()) throw std::runtime_error("Short replay");
        uint64_t counters[5]{};
        bs_u27_stats(counters);
        std::cout << ",\"cached\":" << (cached ? "true" : "false")
                  << ",\"positions\":" << replay->position
                  << ",\"matrices\":" << counters[0] << ",\"cache_bytes\":" << counters[1]
                  << ",\"setup_ns\":" << counters[2] << ",\"cached_rows\":" << counters[3]
                  << ",\"stock_rows\":" << counters[4];
        replay->recording = false;
    }
    std::cout << "}" << std::flush;
    llama_free(ctx);
}

int main(int argc, char **argv) try {
    if (argc == 2 && !std::strcmp(argv[1], "--check-u27")) {
        llama_backend_init();
        int result = bs_u27_test();
        llama_backend_free();
        std::cerr << "U27_1 test exit code " << result << std::endl;
        return result;
    }
    const bool compare = argc == 4 && !std::strcmp(argv[3], "--compare-u27");
    if (argc != 3 && !compare) return 2;
    llama_backend_init();
    auto options = llama_model_default_params();
    options.n_gpu_layers = 0;
    const char *paths[] = {argv[1], argv[2]};
    const auto start = Clock::now();
    auto *model = llama_model_load_from_splits(paths, 2, options);
    if (!model) throw std::runtime_error("Model load failed");
    const auto load = elapsed(start);
    bool core = false, table = false;
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line); ) {
        core |= line.find(argv[1]) != std::string::npos;
        table |= line.find(argv[2]) != std::string::npos;
    }
    if (!core || !table) throw std::runtime_error("Missing mapped shard");
    const char *text = "Explain how a solar panel converts sunlight into electricity.";
    std::vector<llama_token> prompt(128);
    int len = llama_tokenize(llama_model_get_vocab(model), text, std::strlen(text),
                             prompt.data(), prompt.size(), true, true);
    if (len <= 0) throw std::runtime_error("Tokenization failed");
    prompt.resize(len);
    std::cout << "{\"load_ns\":" << load << ",\"mapped_shards\":2,\"prompt_tokens\":" << len
              << ",\"passes\":[";
    // Compare plain ABBA first, then traced ABBA. Both start after one stock warm-up.
    Replay replay;
    for (int i = 0; i < (compare ? 9 : 5); ++i) {
        if (i) std::cout << ",";
        std::this_thread::sleep_for(std::chrono::seconds(8));
        const bool cached = compare && (i == 2 || i == 3 || i == 6 || i == 7);
        run(model, prompt, compare ? i >= 5 : i == 2 || i == 3, compare ? &replay : nullptr, cached);
    }
    std::cout << "]}" << std::endl;
    bs_u27_release();
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Profile failed: " << e.what() << std::endl;
    return 1;
}

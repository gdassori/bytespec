static bool test_gen(llama_context * ctx, int n_gen, int n_threads) {
    // Reference run 52917666105: warm-up prediction and first 63 emissions.
    // The 64th reference emission is 913 and is never fed back.
    constexpr llama_token seed = 248044;
    constexpr std::array<llama_token, 64> inputs = {{
        3710, 220, 16, 21, 16784, 913, 369, 2832,
        13, 3629, 417, 13, 417, 26881, 494, 359,
        760, 14250, 423, 4899, 1091, 67619, 198, 8580,
        13, 3629, 417, 13, 417, 26881, 494, 359,
        760, 14250, 423, 4899, 1091, 6, 628, 381,
        28186, 430, 449, 18704, 11361, 318, 814, 371,
        394, 517, 290, 11, 30132, 661, 11, 71058,
        11, 3495, 44800, 8, 16784, 913, 13, 1061,
    }};

    // llama-bench clears hybrid memory before warm-up and each repetition.
    // PLE obtains preceding token IDs from the attention cells of sequence 0.
    const auto memory = llama_get_memory(ctx);
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if ((n_gen != 1 && n_gen != 64) || n_threads <= 0 || vocab != 248320 ||
        !memory || llama_n_seq_max(ctx) != 1 || llama_n_ctx_seq(ctx) < 65 ||
        llama_memory_seq_pos_min(memory, 0) != -1 || llama_memory_seq_pos_max(memory, 0) != -1) {
        fprintf(stderr, "Expected an empty single-sequence Qwen4 context for fixed KV replay\n");
        return false;
    }

    llama_set_n_threads(ctx, n_threads, n_threads);
    common_batch batch(ctx);
    const auto predict = [&](llama_token token, llama_pos pos, llama_token & prediction) {
        batch.clear();
        if (batch.add(token, pos, 0, true) != 0 ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        // This accessor synchronizes the queue and returns the last output
        // row in vocabulary order. Strict comparison keeps the lowest tied ID.
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            return false;
        }
        prediction = 0;
        for (llama_token id = 0; id < vocab; ++id) {
            // Check IEEE-754 exponent bits even with finite-math optimizations.
            uint32_t bits;
            static_assert(sizeof(bits) == sizeof(float), "Expected binary32 logits");
            std::memcpy(&bits, logits + id, sizeof(bits));
            if ((bits & 0x7f800000u) == 0x7f800000u) {
                return false;
            }
            if (logits[id] > logits[prediction]) {
                prediction = id;
            }
        }
        return true;
    };

    llama_token first;
    const uint64_t warm_start = get_time_ns();
    if (!predict(seed, 0, first)) {
        return false;
    }
    const uint64_t warm_end = get_time_ns();
    if (warm_end <= warm_start || llama_memory_seq_pos_max(memory, 0) != 0) {
        return false;
    }
    if (n_gen == 1) {
        return true;
    }

    std::array<llama_token, 64> tokens;
    std::array<uint64_t, 64> steps;
    const uint64_t start = get_time_ns();
    uint64_t previous = start;
    for (int i = 0; i < n_gen; ++i) {
        if (!predict(inputs[i], i + 1, tokens[i])) {
            return false;
        }
        const uint64_t now = get_time_ns();
        if (now <= previous) {
            return false;
        }
        steps[i] = now - previous;
        previous = now;
    }
    const uint64_t elapsed = previous - start;
    if (llama_memory_seq_pos_max(memory, 0) != n_gen) {
        return false;
    }

    // Keep the stock JSON printer on stdout. Its outer timing also contains
    // the seed and reporting, so only this inner interval measures 64 steps.
    std::ostringstream receipt;
    receipt << "{\"seed\":" << seed << ",\"first_token\":" << first
            << ",\"warm_ns\":" << warm_end - warm_start << ",\"elapsed_ns\":" << elapsed;
    const auto append = [&](const char * key, const auto & values) {
        receipt << ",\"" << key << "\":[";
        for (size_t i = 0; i < values.size(); ++i) {
            receipt << (i ? "," : "") << values[i];
        }
        receipt << "]";
    };
    append("inputs", inputs);
    append("tokens", tokens);
    append("step_ns", steps);
    receipt << "}";
    return fprintf(stderr, "BYTESPEC_FIXED_KV %s\n", receipt.str().c_str()) > 0;
}

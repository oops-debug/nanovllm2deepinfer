#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nanovllm {

using Token = std::int64_t;
using SeqId = std::int64_t;

inline double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

enum class SequenceStatus {
    waiting = 1, running, stopped, length_capped, aborted, ignored, preempted,
};

struct SamplingScalars {
    double temperature = 1.0;
    int max_tokens = 64;
    bool ignore_eos = false;
    int n = 1;
    std::uint64_t seed = 0;
    int first_n_token_no_eos = 0;
    bool structured = false;
};

struct Sequence {
    SeqId id;
    int block_size;
    SamplingScalars sampling;
    SequenceStatus status = SequenceStatus::waiting;
    std::vector<Token> tokens;
    Token last_token;
    int num_tokens;
    int num_prompt_tokens;
    int num_cached_tokens = 0;
    int num_scheduled_tokens = 0;
    int total_inflight_tokens = 0;
    bool is_prefill = true;
    std::vector<int> block_table;
    double arrival_time = now_seconds();
    std::vector<double> token_times;
    int num_preemptions = 0;

    Sequence(SeqId id, int block_size, std::vector<Token> prompt, SamplingScalars sampling)
        : id(id), block_size(block_size), sampling(sampling), tokens(std::move(prompt)),
          last_token(tokens.empty() ? 0 : tokens.back()), num_tokens(static_cast<int>(tokens.size())),
          num_prompt_tokens(num_tokens) {
        if (block_size <= 0 || tokens.empty()) {
            throw std::invalid_argument("positive block size and nonempty prompt required");
        }
    }

    bool finished() const { return status >= SequenceStatus::stopped; }
    int completion_tokens() const { return num_tokens - num_prompt_tokens; }
    int num_blocks() const { return (num_tokens + total_inflight_tokens + block_size - 1) / block_size; }

    void reset_for_recompute() {
        num_cached_tokens = 0;
        num_scheduled_tokens = 0;
        total_inflight_tokens = 0;
        is_prefill = true;
    }

    void append_token(Token token) {
        tokens.push_back(token);
        last_token = token;
        ++num_tokens;
        token_times.push_back(now_seconds());
    }
};

}  // namespace nanovllm

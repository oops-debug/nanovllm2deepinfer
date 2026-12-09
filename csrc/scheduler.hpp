#pragma once

#include <deque>
#include <memory>
#include <unordered_set>

#include "block_manager.hpp"

namespace nanovllm {

using Seq = std::shared_ptr<Sequence>;
using Batch = std::vector<Seq>;

class Scheduler {
public:
    Scheduler(int max_seqs, int max_batched_tokens, int max_model_len, Token eos, int block_size,
              int num_blocks, int prefill_interval, double watermark, bool stop_preempted)
        : blocks(num_blocks, block_size), max_seqs_(max_seqs), max_batched_tokens_(max_batched_tokens),
          max_model_len_(max_model_len), eos_(eos), block_size_(block_size),
          prefill_interval_(prefill_interval), watermark_(watermark), stop_preempted_(stop_preempted) {}

    BlockManager blocks;
    Batch finished;
    std::vector<std::pair<SeqId, SeqId>> fork_pairs;
    std::vector<SeqId> preempted;
    std::vector<std::pair<int, int>> clone_pairs;
    std::int64_t recomputed_tokens = 0;

    Seq create(std::vector<Token> tokens, SamplingScalars sampling) {
        return std::make_shared<Sequence>(next_id_++, block_size_, std::move(tokens), sampling);
    }

    Seq add(std::vector<Token> tokens, SamplingScalars sampling) {
        auto seq = create(std::move(tokens), sampling);
        admit(seq);
        return seq;
    }

    void admit(const Seq& seq) {
        if (seq->num_prompt_tokens > max_model_len_ - 1) {
            seq->status = SequenceStatus::ignored;
        }
        waiting_.push_back(seq);
    }

    bool is_finished() const { return waiting_.empty() && running_.empty() && prompted_.empty(); }

    void abort(const std::vector<SeqId>& ids) {
        std::unordered_set<SeqId> targets(ids.begin(), ids.end());
        for (auto* queue : {&waiting_, &running_, &prompted_}) {
            for (auto& seq : *queue) {
                if (!seq->finished() && targets.contains(seq->id)) {
                    seq->status = SequenceStatus::aborted;
                }
            }
        }
    }

    std::pair<Batch, bool> schedule() {
        for (auto* queue : {&running_, &waiting_, &prompted_}) {
            auto live = std::remove_if(queue->begin(), queue->end(), [this](const Seq& seq) {
                if (!seq->finished()) {
                    return false;
                }
                finished.push_back(seq);
                return true;
            });
            queue->erase(live, queue->end());
        }
        if (!waiting_.empty() && (running_.empty() || (decode_step_ % prefill_interval_ == 0 &&
            1.0 - static_cast<double>(blocks.free_count()) / blocks.num_blocks() <= watermark_))) {
            auto batch = prefill();
            if (!batch.empty()) {
                decode_step_ = 0;
                return {std::move(batch), true};
            }
        }
        admit_prompted();
        if (running_.empty()) {
            return {{}, true};
        }
        ++decode_step_;
        return {decode(), false};
    }

    // Keep decoding live rows while the previous GPU result is pending.
    // Prefill, COW and pressure still drain before changing their KV owners.
    Batch reserve_overlap(const Batch& previous) {
        if (previous.empty() || !prompted_.empty() ||
            (!waiting_.empty() && decode_step_ % prefill_interval_ == 0 &&
             1.0 - static_cast<double>(blocks.free_count()) / blocks.num_blocks() <= watermark_)) {
            return {};
        }
        std::unordered_set<SeqId> previous_ids;
        for (const auto& seq : previous) {
            previous_ids.insert(seq->id);
        }
        Batch live;
        live.reserve(running_.size());
        int needed = 0;
        for (const auto& seq : running_) {
            if (seq->finished()) {
                continue;
            }
            if (seq->total_inflight_tokens != 1 || !previous_ids.contains(seq->id)) {
                return {};
            }
            needed += (seq->num_tokens + seq->total_inflight_tokens) % block_size_ == 1;
            live.push_back(seq);
        }
        if (live.empty() || needed > blocks.free_count()) {
            return {};
        }
        for (const auto& seq : live) {
            if ((seq->num_tokens + seq->total_inflight_tokens) % block_size_ == 1) {
                seq->block_table.push_back(blocks.allocate_block());
            }
        }
        auto keep = std::remove_if(running_.begin(), running_.end(), [this](const Seq& seq) {
            if (!seq->finished()) {
                return false;
            }
            finished.push_back(seq);
            return true;
        });
        running_.erase(keep, running_.end());
        ++decode_step_;
        return live;
    }

    void begin_decode(const Batch& batch) {
        for (const auto& seq : batch) {
            ++seq->total_inflight_tokens;
        }
    }

    void complete_decode(const Batch& batch, const std::vector<Token>& tokens) {
        for (const auto& seq : batch) {
            if (seq->total_inflight_tokens <= 0) {
                throw std::logic_error("decode completion without an in-flight token");
            }
        }
        for (const auto& seq : batch) {
            --seq->total_inflight_tokens;
            seq->num_scheduled_tokens = 1;
        }
        postprocess(batch, tokens, false);
    }

    // Ordinary decode has already reserved the block for the last committed
    // token. Reserve only the extra pages needed by the verifier's queries.
    std::vector<int> reserve_speculative(const Batch& batch, const std::vector<int>& requested) {
        if (batch.size() != requested.size()) {
            throw std::invalid_argument("one speculative depth per sequence required");
        }
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto& seq = *batch[i];
            if (requested[i] < 0 || seq.finished() || seq.is_prefill || seq.total_inflight_tokens ||
                seq.num_scheduled_tokens != 1 || seq.num_cached_tokens + 1 != seq.num_tokens) {
                throw std::invalid_argument("speculation requires a scheduled decode row without in-flight work");
            }
        }
        std::vector<int> depths;
        depths.reserve(batch.size());
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& seq = *batch[i];
            const int reachable = (std::ssize(seq.block_table) + blocks.free_count()) * block_size_;
            const int depth = std::max(0, std::min({requested[i], reachable - seq.num_tokens,
                max_model_len_ - seq.num_tokens - 1, seq.sampling.max_tokens - seq.completion_tokens() - 1}));
            const int needed = (seq.num_tokens + depth + block_size_ - 1) / block_size_;
            while (std::ssize(seq.block_table) < needed) {
                seq.block_table.push_back(blocks.allocate_block());
            }
            seq.num_scheduled_tokens = 1 + depth;
            depths.push_back(depth);
        }
        return depths;
    }

    // The second verification can touch up to two full query windows. Reserve
    // their pages atomically before either window is submitted to the host.
    bool reserve_speculative_pair(const Batch& batch) {
        if (!waiting_.empty() || !prompted_.empty() || batch.size() != running_.size()) {
            return false;
        }
        int extra = 0;
        for (const auto& seq : batch) {
            const int queries = seq->num_scheduled_tokens;
            const int bound = seq->num_cached_tokens + 2 * queries;
            if (!seq->sampling.ignore_eos || seq->finished() || queries < 2 ||
                bound >= max_model_len_ || seq->completion_tokens() + 2 * queries >= seq->sampling.max_tokens) {
                return false;
            }
            extra += std::max(0, (bound + block_size_ - 1) / block_size_ -
                              static_cast<int>(seq->block_table.size()));
        }
        if (extra > blocks.free_count()) {
            return false;
        }
        for (const auto& seq : batch) {
            const int bound = seq->num_cached_tokens + 2 * seq->num_scheduled_tokens;
            while (std::ssize(seq->block_table) * block_size_ < bound) {
                seq->block_table.push_back(blocks.allocate_block());
            }
        }
        ++decode_step_;
        return true;
    }

    int commit_speculative(const Batch& batch, const std::vector<std::vector<Token>>& tokens,
                           bool keep_next = false) {
        if (batch.size() != tokens.size()) {
            throw std::invalid_argument("one verified token list per sequence required");
        }
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto& seq = *batch[i];
            if (seq.is_prefill || seq.total_inflight_tokens || tokens[i].empty() ||
                std::ssize(tokens[i]) > seq.num_scheduled_tokens ||
                std::any_of(tokens[i].begin(), tokens[i].end(), [](Token token) { return token < 0; })) {
                throw std::invalid_argument("verified tokens must fit the scheduled decode queries");
            }
        }
        int committed = 0;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& seq = *batch[i];
            const int next_queries = keep_next ? seq.num_scheduled_tokens : 0;
            int count = 0;
            for (Token token : tokens[i]) {
                if (seq.finished()) {
                    break;
                }
                seq.append_token(token);
                ++count;
                if (!seq.sampling.ignore_eos && token == eos_ && seq.completion_tokens() > seq.sampling.first_n_token_no_eos) {
                    seq.status = SequenceStatus::stopped;
                } else if (seq.completion_tokens() >= seq.sampling.max_tokens || seq.num_tokens >= max_model_len_) {
                    seq.status = SequenceStatus::length_capped;
                }
            }
            seq.num_scheduled_tokens = count;
            blocks.hash_blocks(seq);
            seq.num_cached_tokens += count;
            seq.num_scheduled_tokens = next_queries;
            const int retained = (seq.num_cached_tokens + next_queries + block_size_ - 1) / block_size_;
            while (std::ssize(seq.block_table) > retained) {
                blocks.unpin(seq.block_table.back());
                seq.block_table.pop_back();
            }
            committed += count;
        }
        return committed;
    }

    void postprocess(const Batch& batch, const std::vector<Token>& tokens, bool is_prefill) {
        if (batch.size() != tokens.size()) {
            throw std::invalid_argument("one sampled token per scheduled sequence required");
        }
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& seq = *batch[i];
            if (seq.finished()) {
                continue;
            }
            blocks.hash_blocks(seq);
            seq.num_cached_tokens += seq.num_scheduled_tokens;
            seq.num_scheduled_tokens = 0;
            if (is_prefill && seq.num_cached_tokens < seq.num_tokens) {
                continue;
            }
            seq.append_token(tokens[i]);
            if (is_prefill && seq.completion_tokens() == 1) {
                for (int child = 1; child < seq.sampling.n; ++child) {
                    fork(seq);
                }
            }
            if (!seq.sampling.ignore_eos && tokens[i] == eos_ && seq.completion_tokens() > seq.sampling.first_n_token_no_eos) {
                seq.status = SequenceStatus::stopped;
            } else if (seq.completion_tokens() == seq.sampling.max_tokens || seq.num_tokens >= max_model_len_) {
                seq.status = SequenceStatus::length_capped;
            }
        }
    }

private:
    Batch prefill() {
        Batch batch;
        int remaining = max_batched_tokens_;
        while (!waiting_.empty() && std::ssize(batch) < max_seqs_ && remaining > 0) {
            const auto seq = waiting_.front();
            if (seq->block_table.empty()) {
                auto [status, cached] = blocks.can_allocate(*seq);
                if (status == AllocStatus::never) {
                    seq->status = SequenceStatus::ignored;
                    finished.push_back(seq);
                    waiting_.pop_front();
                    continue;
                }
                if (status == AllocStatus::later) {
                    break;
                }
                blocks.allocate(*seq, cached);
            }
            int available = seq->num_tokens - seq->num_cached_tokens;
            seq->num_scheduled_tokens = std::min(remaining, available);
            remaining -= seq->num_scheduled_tokens;
            if (seq->num_scheduled_tokens == available) {
                seq->status = SequenceStatus::running;
                waiting_.pop_front();
                running_.push_back(seq);
            }
            batch.push_back(seq);
            if (seq->num_scheduled_tokens < available) {
                break;
            }
        }
        return batch;
    }

    void schedule_decode(const Seq& seq) {
        seq->num_scheduled_tokens = 1;
        seq->is_prefill = false;
        blocks.may_append(*seq);
    }

    Batch decode() {
        if (std::ssize(running_) <= max_seqs_ && std::count_if(running_.begin(), running_.end(),
            [this](const Seq& seq) { return blocks.needs_append(*seq); }) <= blocks.free_count()) {
            for (const auto& seq : running_) {
                schedule_decode(seq);
            }
            return {running_.begin(), running_.end()};
        }
        Batch sorted(running_.begin(), running_.end());
        std::stable_sort(sorted.begin(), sorted.end(), [](const Seq& a, const Seq& b) {
            return a->completion_tokens() > b->completion_tokens();
        });
        auto begin = sorted.begin();
        auto end = sorted.end();
        Batch scheduled;
        while (begin < end && std::ssize(scheduled) < max_seqs_) {
            const auto& seq = *(end - 1);
            while (!blocks.can_append(*seq) && end - begin > 1) {
                preempt(*begin++);
            }
            if (blocks.can_append(*seq)) {
                schedule_decode(seq);
                scheduled.push_back(seq);
            } else {
                preempt(seq);
            }
            --end;
        }
        if (scheduled.empty()) {
            throw std::logic_error("no sequence can make decode progress");
        }
        running_.assign(begin, end);
        running_.insert(running_.end(), scheduled.begin(), scheduled.end());
        return scheduled;
    }

    void fork(const Sequence& parent) {
        auto sampling = parent.sampling;
        sampling.n = 1;
        sampling.seed += ++fork_seed_offset_;
        std::vector<Token> prompt(parent.tokens.begin(), parent.tokens.begin() + parent.num_prompt_tokens);
        auto child = std::make_shared<Sequence>(next_id_++, block_size_, std::move(prompt), sampling);
        if (sampling.structured) {
            fork_pairs.emplace_back(parent.id, child->id);
        }
        child->arrival_time = parent.arrival_time;
        child->block_table = parent.block_table;
        child->num_cached_tokens = std::min(parent.num_cached_tokens, child->num_tokens - 1);
        blocks.pin(child->block_table);
        prompted_.push_back(std::move(child));
    }

    void admit_prompted() {
        while (!prompted_.empty() && std::ssize(running_) < max_seqs_ && blocks.free_count() > 0) {
            auto seq = prompted_.front();
            // A one-token prompt still has one computed block to clone.
            int num_blocks = std::max(1, (seq->num_cached_tokens + block_size_ - 1) / block_size_);
            int src = seq->block_table.at(num_blocks - 1);
            int dst = blocks.allocate_block();
            clone_pairs.emplace_back(src, dst);
            for (int i = num_blocks - 1; i < std::ssize(seq->block_table); ++i) {
                blocks.unpin(seq->block_table[i]);
            }
            seq->block_table.resize(num_blocks);
            seq->block_table.back() = dst;
            seq->status = SequenceStatus::running;
            running_.push_back(std::move(seq));
            prompted_.pop_front();
        }
    }

    void preempt(const Seq& seq) {
        preempted.push_back(seq->id);
        recomputed_tokens += seq->num_tokens;
        ++seq->num_preemptions;
        blocks.deallocate(*seq);
        if (stop_preempted_ || seq->sampling.structured) {
            seq->status = SequenceStatus::preempted;
            finished.push_back(seq);
        } else {
            seq->reset_for_recompute();
            seq->status = SequenceStatus::waiting;
            waiting_.push_front(seq);
        }
    }

    std::deque<Seq> waiting_, running_, prompted_;
    int max_seqs_;
    int max_batched_tokens_;
    int max_model_len_;
    Token eos_;
    int block_size_;
    int prefill_interval_;
    double watermark_;
    bool stop_preempted_;
    SeqId next_id_ = 0;
    std::uint64_t fork_seed_offset_ = 0;
    int decode_step_ = 0;
};

}  // namespace nanovllm

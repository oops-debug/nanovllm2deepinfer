#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>

#include "sequence.hpp"

namespace nanovllm {

enum class AllocStatus { ok, later, never };

class BlockManager {
    struct Block {
        int refs = 0;
        std::optional<std::uint64_t> hash;
        std::vector<Token> tokens;
        std::list<int>::iterator free_position;
    };

public:
    BlockManager(int count, int block_size) : blocks_(count), block_size_(block_size) {
        for (int id = 0; id < count; ++id) {
            blocks_[id].free_position = free_.insert(free_.end(), id);
        }
    }

    BlockManager(const BlockManager&) = delete;
    BlockManager& operator=(const BlockManager&) = delete;

    int num_blocks() const { return static_cast<int>(blocks_.size()); }
    int free_count() const { return static_cast<int>(free_.size()); }
    int used_count() const { return num_blocks() - free_count(); }

    void clear_prefix_cache() { hash_to_id_.clear(); }

    std::pair<AllocStatus, int> can_allocate(const Sequence& seq) const {
        if (seq.num_blocks() >= num_blocks()) {
            return {AllocStatus::never, 0};
        }
        std::uint64_t hash = hash_seed;
        int cached = 0;
        int needed = seq.num_blocks();
        while (cached < seq.num_blocks() - 1) {
            auto tokens = block_tokens(seq, cached);
            hash = hash_tokens(tokens, hash);
            auto it = hash_to_id_.find(hash);
            if (it == hash_to_id_.end() || blocks_[it->second].tokens != tokens) {
                break;
            }
            needed -= blocks_[it->second].refs > 0;
            ++cached;
        }
        return free_count() < needed ? std::pair{AllocStatus::later, 0} : std::pair{AllocStatus::ok, cached};
    }

    int allocate_block() {
        if (free_.empty()) {
            throw std::logic_error("KV free list is empty");
        }
        int id = free_.front();
        free_.pop_front();
        auto& block = blocks_[id];
        if (block.hash) {
            auto it = hash_to_id_.find(*block.hash);
            if (it != hash_to_id_.end() && it->second == id) {
                hash_to_id_.erase(it);
            }
        }
        block.hash.reset();
        block.tokens.clear();
        block.refs = 1;
        return id;
    }

    void allocate(Sequence& seq, int cached) {
        if (!seq.block_table.empty()) {
            throw std::logic_error("sequence already owns KV blocks");
        }
        std::uint64_t hash = hash_seed;
        for (int i = 0; i < cached; ++i) {
            hash = hash_tokens(block_tokens(seq, i), hash);
            int id = hash_to_id_.at(hash);
            auto& block = blocks_[id];
            if (block.refs++ == 0) {
                free_.erase(block.free_position);
            }
            seq.block_table.push_back(id);
        }
        for (int i = cached; i < seq.num_blocks(); ++i) {
            seq.block_table.push_back(allocate_block());
        }
        seq.num_cached_tokens = cached * block_size_;
    }

    void pin(const std::vector<int>& ids) {
        for (int id : ids) {
            auto& block = blocks_.at(id);
            if (block.refs <= 0) {
                throw std::logic_error("cannot pin a free block");
            }
            ++block.refs;
        }
    }

    void unpin(int id) {
        auto& block = blocks_.at(id);
        if (block.refs <= 0) {
            throw std::logic_error("cannot unpin a free block");
        }
        if (--block.refs == 0) {
            block.free_position = free_.insert(free_.end(), id);
        }
    }

    void deallocate(Sequence& seq) {
        for (auto it = seq.block_table.rbegin(); it != seq.block_table.rend(); ++it) {
            unpin(*it);
        }
        seq.block_table.clear();
        seq.num_cached_tokens = 0;
    }

    bool needs_append(const Sequence& seq) const { return seq.num_tokens % block_size_ == 1; }
    bool can_append(const Sequence& seq) const { return !needs_append(seq) || !free_.empty(); }

    void may_append(Sequence& seq) {
        if (needs_append(seq)) {
            seq.block_table.push_back(allocate_block());
        }
    }

    void hash_blocks(const Sequence& seq) {
        int start = seq.num_cached_tokens / block_size_;
        int end = (seq.num_cached_tokens + seq.num_scheduled_tokens) / block_size_;
        if (start == end) {
            return;
        }
        std::uint64_t hash = start == 0 ? hash_seed : blocks_[seq.block_table[start - 1]].hash.value_or(hash_seed);
        for (int i = start; i < end; ++i) {
            int id = seq.block_table[i];
            auto& block = blocks_[id];
            block.tokens = block_tokens(seq, i);
            hash = hash_tokens(block.tokens, hash);
            block.hash = hash;
            hash_to_id_[hash] = id;
        }
    }

private:
    static constexpr std::uint64_t hash_seed = 14695981039346656037ULL;

    // The hash is private to this cache instance. Include the preceding full
    // block's hash so identical tokens at different prefixes do not share KV.
    static std::uint64_t hash_tokens(const std::vector<Token>& tokens, std::uint64_t hash) {
        for (Token token : tokens) {
            auto value = static_cast<std::uint64_t>(token);
            for (std::size_t byte = 0; byte < sizeof(token); ++byte) {
                hash ^= value & 0xff;
                hash *= 1099511628211ULL;
                value >>= 8;
            }
        }
        return hash;
    }

    std::vector<Token> block_tokens(const Sequence& seq, int block) const {
        auto offset = block * block_size_;
        return {seq.tokens.begin() + offset, seq.tokens.begin() + std::min(offset + block_size_, seq.num_tokens)};
    }

    std::vector<Block> blocks_;
    int block_size_;
    std::list<int> free_;
    std::unordered_map<std::uint64_t, int> hash_to_id_;
};

}  // namespace nanovllm

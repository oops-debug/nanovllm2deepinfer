#pragma once

#include <pybind11/numpy.h>

#include "scheduler.hpp"

namespace nanovllm {

namespace py = pybind11;

template<class T>
using Array = py::array_t<T, py::array::c_style>;

inline std::tuple<int, int, int, int, bool> pack_inputs(
    const Batch& batch, bool prefill, Array<Token> ids, Array<Token> positions,
    Array<int> slots, Array<int> lengths, Array<int> tables, py::object temperatures, bool lookahead) {
    const auto rows = std::ssize(batch);
    if (ids.ndim() != 1 || positions.ndim() != 1 || slots.ndim() != 1 || lengths.ndim() != 1 ||
        tables.ndim() != 2 || tables.shape(0) < rows || lengths.size() < (prefill ? 2 * (rows + 1) : rows)) {
        throw std::invalid_argument("invalid input buffer shape");
    }
    auto* input_ids = ids.mutable_data();
    auto* input_positions = positions.mutable_data();
    auto* slot_mapping = slots.mutable_data();
    auto* seq_lengths = lengths.mutable_data();
    auto* block_tables = tables.mutable_data();
    auto columns = tables.shape(1);
    Array<float> temperature_array;
    float* temperature_data = nullptr;
    if (!temperatures.is_none()) {
        temperature_array = temperatures.cast<Array<float>>();
        if (temperature_array.ndim() != 1 || temperature_array.size() < rows) {
            throw std::invalid_argument("invalid temperature buffer shape");
        }
        temperature_data = temperature_array.mutable_data();
    }

    int token_count = 0, slot_count = 0, max_q = 0, max_k = 0;
    bool has_prefix = false;
    if (prefill) {
        seq_lengths[0] = seq_lengths[rows + 1] = 0;
    }
    for (int row = 0; row < rows; ++row) {
        const auto& seq = *batch[row];
        if (std::ssize(seq.block_table) > columns) {
            throw std::invalid_argument("block table exceeds input capacity");
        }
        auto* table = block_tables + row * columns;
        std::fill_n(table, columns, -1);
        std::copy(seq.block_table.begin(), seq.block_table.end(), table);
        if (temperature_data) {
            temperature_data[row] = static_cast<float>(seq.sampling.temperature);
        }
        int length = seq.num_tokens + (lookahead ? seq.total_inflight_tokens : 0);
        int start = prefill ? seq.num_cached_tokens : length - 1;
        int count = prefill ? seq.num_scheduled_tokens : 1;
        int end = start + count;
        if (start < 0 || count <= 0 || end > length || token_count + count > std::min(ids.size(), positions.size()) ||
            slot_count + count > slots.size() || (prefill && end > std::ssize(seq.tokens))) {
            throw std::invalid_argument("scheduled tokens exceed input capacity");
        }
        for (int position = start; position < end; ++position) {
            input_ids[token_count] = prefill ? seq.tokens[position] : seq.last_token;
            input_positions[token_count++] = position;
            int block = seq.block_table.at(position / seq.block_size);
            slot_mapping[slot_count++] = block * seq.block_size + position % seq.block_size;
        }
        if (prefill) {
            seq_lengths[row + 1] = token_count;
            seq_lengths[rows + row + 2] = seq_lengths[rows + row + 1] + end;
            max_q = std::max(max_q, count);
            max_k = std::max(max_k, end);
            has_prefix |= start > 0;
        } else {
            seq_lengths[row] = length;
        }
    }
    return {token_count, slot_count, max_q, max_k, has_prefix};
}

}  // namespace nanovllm

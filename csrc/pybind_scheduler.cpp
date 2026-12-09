#include <iterator>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "prepare_input.hpp"

namespace py = pybind11;
using namespace nanovllm;

PYBIND11_MODULE(_scheduler_native, m) {
    m.def("pack_inputs", &pack_inputs, py::arg("batch"), py::arg("prefill"), py::arg("ids"),
          py::arg("positions"), py::arg("slots"), py::arg("lengths"), py::arg("tables"),
          py::arg("temperatures"), py::arg("lookahead") = false);
    py::class_<SamplingScalars>(m, "SamplingScalars")
        .def(py::init<double, int, bool, int, std::uint64_t, int, bool>(), py::arg("temperature"),
             py::arg("max_tokens"), py::arg("ignore_eos"), py::arg("n"),
             py::arg("seed") = 0, py::arg("first_n_token_no_eos") = 0, py::arg("structured") = false);

    py::class_<Sequence, Seq>(m, "Sequence")
        .def_property_readonly("seq_id", [](const Sequence& seq) { return seq.id; })
        .def_readonly("num_tokens", &Sequence::num_tokens)
        .def_readonly("num_prompt_tokens", &Sequence::num_prompt_tokens)
        .def_property_readonly("num_completion_tokens", &Sequence::completion_tokens)
        .def_readonly("num_cached_tokens", &Sequence::num_cached_tokens)
        .def_readonly("num_scheduled_tokens", &Sequence::num_scheduled_tokens)
        .def_readonly("num_preemptions", &Sequence::num_preemptions)
        .def_readonly("arrival_time", &Sequence::arrival_time)
        .def_readonly("token_times", &Sequence::token_times)
        .def_readonly("last_token", &Sequence::last_token)
        .def_readonly("block_table", &Sequence::block_table)
        .def_property_readonly("seed", [](const Sequence& seq) { return seq.sampling.seed; })
        .def_property_readonly("ignore_eos", [](const Sequence& seq) { return seq.sampling.ignore_eos; })
        .def_property_readonly("first_n_token_no_eos", [](const Sequence& seq) { return seq.sampling.first_n_token_no_eos; })
        .def_property_readonly("temperature", [](const Sequence& seq) { return seq.sampling.temperature; })
        .def_property_readonly("last_block_num_tokens", [](const Sequence& seq) {
            return seq.num_tokens - (seq.num_blocks() - 1) * seq.block_size;
        })
        .def_property_readonly("completion_token_ids", [](const Sequence& seq) {
            return std::vector<Token>(seq.tokens.begin() + seq.num_prompt_tokens, seq.tokens.end());
        })
        .def_property_readonly("is_finished", &Sequence::finished)
        .def_property_readonly("finish_reason", [](const Sequence& seq) -> py::object {
            switch (seq.status) {
                case SequenceStatus::stopped: return py::str("stop");
                case SequenceStatus::length_capped: return py::str("length");
                case SequenceStatus::aborted: return py::str("abort");
                case SequenceStatus::ignored: return py::str("prompt_length_exceeded");
                case SequenceStatus::preempted: return py::str("insufficient_system_resource");
                default: return py::none();
            }
        })
        .def("__len__", [](const Sequence& seq) { return seq.num_tokens; })
        .def("__getitem__", [](const Sequence& seq, const py::slice& slice) {
            py::ssize_t start, stop, stride, size;
            if (!slice.compute(seq.tokens.size(), &start, &stop, &stride, &size)) {
                throw py::error_already_set();
            }
            std::vector<Token> result;
            result.reserve(size);
            for (py::ssize_t i = 0; i < size; ++i) {
                result.push_back(seq.tokens[start + i * stride]);
            }
            return result;
        })
        .def(py::pickle(
            [](const Sequence& seq) {
                py::object tokens = seq.is_prefill ? py::cast(seq.tokens) : py::cast(seq.last_token);
                return py::make_tuple(seq.block_size, seq.num_tokens, seq.num_prompt_tokens,
                                      seq.num_cached_tokens, seq.num_scheduled_tokens,
                                      seq.total_inflight_tokens, seq.block_table, tokens);
            },
            [](const py::tuple& state) {
                const bool is_prefill = py::isinstance<py::list>(state[7]);
                auto tokens = is_prefill ? state[7].cast<std::vector<Token>>() : std::vector<Token>{state[7].cast<Token>()};
                Sequence seq(-1, state[0].cast<int>(), std::move(tokens), {});
                seq.num_tokens = state[1].cast<int>();
                seq.num_prompt_tokens = state[2].cast<int>();
                seq.num_cached_tokens = state[3].cast<int>();
                seq.num_scheduled_tokens = state[4].cast<int>();
                seq.total_inflight_tokens = state[5].cast<int>();
                seq.block_table = state[6].cast<std::vector<int>>();
                seq.is_prefill = is_prefill;
                if (!is_prefill) {
                    seq.tokens.clear();
                }
                return seq;
            }));

    py::class_<BlockManager>(m, "BlockManager")
        .def_property_readonly("used_count", &BlockManager::used_count)
        .def("clear_prefix_cache", &BlockManager::clear_prefix_cache)
        .def("deallocate", &BlockManager::deallocate);
    py::class_<Scheduler>(m, "Scheduler")
        .def(py::init<int, int, int, Token, int, int, int, double, bool>())
        .def("add", &Scheduler::add)
        .def("create", &Scheduler::create)
        .def("admit", &Scheduler::admit)
        .def_readwrite("fork_pairs", &Scheduler::fork_pairs)
        .def("abort", &Scheduler::abort)
        .def("is_finished", &Scheduler::is_finished)
        .def("schedule", &Scheduler::schedule, py::call_guard<py::gil_scoped_release>())
        .def("reserve_speculative", &Scheduler::reserve_speculative, py::call_guard<py::gil_scoped_release>())
        .def("reserve_speculative_pair", &Scheduler::reserve_speculative_pair, py::call_guard<py::gil_scoped_release>())
        .def("commit_speculative", &Scheduler::commit_speculative, py::arg("batch"), py::arg("tokens"),
             py::arg("keep_next") = false, py::call_guard<py::gil_scoped_release>())
        .def("postprocess", &Scheduler::postprocess, py::call_guard<py::gil_scoped_release>())
        .def("reserve_overlap", &Scheduler::reserve_overlap, py::call_guard<py::gil_scoped_release>())
        .def("begin_decode", &Scheduler::begin_decode, py::call_guard<py::gil_scoped_release>())
        .def("complete_decode", &Scheduler::complete_decode, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("block_manager", [](Scheduler& s) -> BlockManager& { return s.blocks; },
                               py::return_value_policy::reference_internal)
        .def_readwrite("finished", &Scheduler::finished)
        .def_readwrite("preempted", &Scheduler::preempted)
        .def_readwrite("clone_pairs", &Scheduler::clone_pairs)
        .def_readwrite("recomputed_tokens", &Scheduler::recomputed_tokens);
}

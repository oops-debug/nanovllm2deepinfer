#include <iterator>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "scheduler.hpp"

namespace py = pybind11;
using namespace nanovllm;

PYBIND11_MODULE(_scheduler_native, m) {
    py::class_<SamplingScalars>(m, "SamplingScalars")
        .def(py::init<double, int, bool, int>());

    py::class_<Sequence, Seq>(m, "Sequence")
        .def_property_readonly("seq_id", [](const Sequence& seq) { return seq.id; })
        .def_readonly("num_tokens", &Sequence::num_tokens)
        .def_readonly("num_prompt_tokens", &Sequence::num_prompt_tokens)
        .def_readonly("num_cached_tokens", &Sequence::num_cached_tokens)
        .def_readonly("num_scheduled_tokens", &Sequence::num_scheduled_tokens)
        .def_readonly("num_preemptions", &Sequence::num_preemptions)
        .def_readonly("arrival_time", &Sequence::arrival_time)
        .def_readonly("token_times", &Sequence::token_times)
        .def_readonly("last_token", &Sequence::last_token)
        .def_readonly("block_table", &Sequence::block_table)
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
        });

    py::class_<BlockManager>(m, "BlockManager")
        .def_property_readonly("used_count", &BlockManager::used_count)
        .def("deallocate", &BlockManager::deallocate);
    py::class_<Scheduler>(m, "Scheduler")
        .def(py::init<int, int, int, Token, int, int, int, double, bool>())
        .def("add", &Scheduler::add)
        .def("abort", &Scheduler::abort)
        .def("is_finished", &Scheduler::is_finished)
        .def("schedule", &Scheduler::schedule, py::call_guard<py::gil_scoped_release>())
        .def("postprocess", &Scheduler::postprocess, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("block_manager", [](Scheduler& s) -> BlockManager& { return s.blocks; },
                               py::return_value_policy::reference_internal)
        .def_readwrite("finished", &Scheduler::finished)
        .def_readwrite("preempted", &Scheduler::preempted)
        .def_readwrite("clone_pairs", &Scheduler::clone_pairs)
        .def_readwrite("recomputed_tokens", &Scheduler::recomputed_tokens);
}

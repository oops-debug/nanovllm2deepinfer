import itertools
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

native = pytest.importorskip('nanovllm._scheduler_native')

from nanovllm.engine import native_scheduler


def config(**overrides):
    values = dict(max_num_seqs=4, max_num_batched_tokens=5, max_model_len=16,
                  eos=99, kvcache_block_size=4, num_kvcache_blocks=16,
                  prefill_attempt_interval=2, prefill_watermark=0.9,
                  stop_preempted_request=False)
    return SimpleNamespace(**(values | overrides))


@pytest.mark.parametrize('stop', [False, True])
def test_scheduler_replay(monkeypatch, stop):
    monkeypatch.setattr(Sequence, 'counter', itertools.count())
    monkeypatch.setattr(Sequence, 'block_size', 4)
    conf = config(num_kvcache_blocks=8, stop_preempted_request=stop)
    python = Scheduler(conf)
    cpp = native_scheduler.make_scheduler(conf)
    def add(tokens, max_tokens, n=1):
        sampling = SamplingParams(max_tokens=max_tokens, n=n)
        python.add(Sequence(tokens, sampling))
        native_scheduler.add_request(cpp, tokens, sampling)

    add([1, 2, 3, 4, 5, 6], 5, n=2)
    add([1, 2, 3, 4, 9], 8)
    add([10, 11, 12, 13, 14, 15, 16], 8)
    add([4] * 16, 2)  # ignored at admission
    for step in range(120):
        if step == 2:
            python.abort([2])
            cpp.abort([2])
        lhs, lhs_prefill = python.schedule()
        rhs, rhs_prefill = cpp.schedule()
        assert lhs_prefill == rhs_prefill
        assert [(s.seq_id, s.block_table, s.num_scheduled_tokens) for s in lhs] == [
            (s.seq_id, s.block_table, s.num_scheduled_tokens) for s in rhs]
        assert python.preempted == cpp.preempted
        assert python.recomputed_tokens == cpp.recomputed_tokens
        assert python.clone_pairs == cpp.clone_pairs
        assert [(s.seq_id, s.finish_reason, s.completion_token_ids) for s in python.finished] == [
            (s.seq_id, s.finish_reason, s.completion_token_ids) for s in cpp.finished]
        for scheduler in (python, cpp):
            for seq in scheduler.finished:
                scheduler.block_manager.deallocate(seq)
            scheduler.finished = []
            scheduler.preempted = []
            scheduler.clone_pairs = []
            scheduler.recomputed_tokens = 0
        sampled = [20 + (seq.seq_id + step) % 17 for seq in lhs]
        python.postprocess(lhs, sampled, lhs_prefill)
        cpp.postprocess(rhs, sampled, rhs_prefill)
        assert len(python.block_manager.used_block_ids) == cpp.block_manager.used_count
        assert python.is_finished() == cpp.is_finished()
        if cpp.is_finished():
            assert cpp.block_manager.used_count == 0
            break
    else:
        pytest.fail('replay did not finish')


def test_native_input_pack_and_wire():
    cpp = native_scheduler.make_scheduler(config())
    seq = cpp.add([1, 2, 3, 4, 5], native.SamplingScalars(0.75, 3, True, 1))
    ids = np.empty(8, dtype=np.int64)
    positions = np.empty_like(ids)
    slots = np.empty(8, dtype=np.int32)
    lengths = np.empty(10, dtype=np.int32)
    tables = np.empty((4, 4), dtype=np.int32)
    temperatures = np.empty(4, dtype=np.float32)
    batch, prefill = cpp.schedule()
    assert prefill and batch == [seq]
    args = (ids, positions, slots, lengths, tables, temperatures)
    assert native.pack_inputs([pickle.loads(pickle.dumps(seq))], prefill, *args) == (5, 5, 5, 5, False)
    np.testing.assert_array_equal(ids[:5], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(positions[:5], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(slots[:5], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(lengths[:4], [0, 5, 0, 5])
    assert native.pack_inputs(batch, prefill, *args) == (5, 5, 5, 5, False)
    assert temperatures[0] == 0.75
    cpp.postprocess(batch, [6], prefill)
    batch, prefill = cpp.schedule()
    assert not prefill and batch == [seq]
    assert native.pack_inputs([pickle.loads(pickle.dumps(seq))], prefill, *args[:-1], None) == (1, 1, 0, 0, False)
    assert (ids[0], positions[0], slots[0], lengths[0]) == (6, 5, 5, 6)
    np.testing.assert_array_equal(tables[0], [0, 1, -1, -1])

import numpy as np
import pytest

from test_2_6 import config, native, native_scheduler


def test_overlap_reserves_block_and_discards_after_eos():
    cpp = native_scheduler.make_scheduler(config(max_num_batched_tokens=4))
    seq = cpp.add([1, 2, 3], native.SamplingScalars(1.0, 5, False, 1))
    batch, prefill = cpp.schedule()
    assert prefill
    cpp.postprocess(batch, [4], prefill)
    batch, prefill = cpp.schedule()
    assert not prefill and seq.block_table == [0]
    cpp.begin_decode(batch)
    assert cpp.reserve_overlap(batch)
    assert seq.block_table == [0, 1]
    ids = np.zeros(4, dtype=np.int64)
    positions = np.zeros_like(ids)
    slots = np.zeros(4, dtype=np.int32)
    lengths = np.zeros_like(slots)
    tables = np.zeros((4, 4), dtype=np.int32)
    native.pack_inputs(batch, False, ids, positions, slots, lengths, tables, None, True)
    assert (positions[0], slots[0], lengths[0]) == (4, 4, 5)

    cpp.begin_decode(batch)
    cpp.complete_decode(batch, [99])
    assert seq.finish_reason == 'stop'
    assert seq.completion_token_ids == [4, 99]
    assert cpp.block_manager.used_count == 2
    assert not cpp.reserve_overlap(batch)
    cpp.complete_decode(batch, [123])
    assert seq.completion_token_ids == [4, 99]
    assert cpp.block_manager.used_count == 2
    assert cpp.schedule() == ([], True)
    assert cpp.finished == [seq]
    cpp.block_manager.deallocate(seq)
    assert cpp.block_manager.used_count == 0
    with pytest.raises(RuntimeError, match='without an in-flight token'):
        cpp.complete_decode(batch, [0])


def test_overlap_leaves_kv_unchanged_when_under_pressure():
    cpp = native_scheduler.make_scheduler(config(num_kvcache_blocks=2, max_num_batched_tokens=6))
    seqs = [cpp.add([i]*3, native.SamplingScalars(1.0, 5, False, 1)) for i in (1, 2)]
    batch, prefill = cpp.schedule()
    assert prefill and batch == seqs
    cpp.postprocess(batch, [3, 3], prefill)
    batch, prefill = cpp.schedule()
    assert not prefill
    cpp.begin_decode(batch)
    old_tables = [seq.block_table for seq in batch]
    assert not cpp.reserve_overlap(batch)
    assert [seq.block_table for seq in batch] == old_tables
    cpp.complete_decode(batch, [4, 4])


def test_launch_guard_rejects_implicit_sync():
    import torch
    from nanovllm.utils.sync_guard import forbid_cuda_sync

    if not torch.cuda.is_available():
        pytest.skip('requires a CUDA tensor')
    x = torch.ones((), device='cuda')
    previous = torch.cuda.get_sync_debug_mode()
    with pytest.raises(RuntimeError, match='synchronizing CUDA operation'), forbid_cuda_sync():
        x.item()
    assert torch.cuda.get_sync_debug_mode() == previous

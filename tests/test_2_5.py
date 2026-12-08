from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import get_context, reset_context


@pytest.fixture
def runner():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA pinned memory and H2D copies")
    runner = ModelRunner.__new__(ModelRunner)
    runner.rank = 0
    runner.block_size = Sequence.block_size
    runner.config = SimpleNamespace(max_num_batched_tokens=1024, max_num_seqs=2, max_model_len=512)
    runner.init_input_buffers()
    yield runner
    reset_context()


def test_decode_reuses_storage_and_clears_padding(runner):
    long = Sequence([7] * 257)
    long.block_table = [3, 5]
    short = Sequence([9, 10])
    short.block_table = [4]
    ids, positions = runner.prepare_decode([long, short])
    ctx = get_context()
    assert ids.tolist() == [7, 10]
    assert positions.tolist() == [256, 1]
    assert ctx.block_tables.tolist() == [[3, 5], [4, -1]]
    assert ctx.slot_mapping.tolist() == [5 * 256, 4 * 256 + 1]
    assert ctx.context_lens.tolist() == [257, 2]
    temperatures = runner.prepare_sample([short])
    assert temperatures.tolist() == pytest.approx([short.temperature])
    new_ids, _ = runner.prepare_decode([short])
    assert new_ids.data_ptr() == ids.data_ptr()
    assert new_ids.tolist() == [10]
    assert get_context().block_tables.tolist() == [[4, -1]]


def test_chunked_prefill_preserves_slot_and_length_offsets(runner):
    seq = Sequence(list(range(260)))
    seq.num_cached_tokens = 254
    seq.num_scheduled_tokens = 6
    seq.block_table = [3, 5]
    ids, positions = runner.prepare_prefill([seq])
    ctx = get_context()
    assert ids.tolist() == positions.tolist() == list(range(254, 260))
    assert ctx.cu_seqlens_q.tolist() == [0, 6]
    assert ctx.cu_seqlens_k.tolist() == [0, 260]
    assert ctx.slot_mapping.tolist() == [1022, 1023, 1280, 1281, 1282, 1283]
    assert ctx.block_tables.tolist() == [[3, 5]]


def test_batch_capacity_is_checked(runner):
    with pytest.raises(ValueError, match="max_num_seqs"):
        runner.prepare_decode([None] * 3)
    with pytest.raises(ValueError, match="max_num_seqs"):
        runner.prepare_prefill([None] * 3)

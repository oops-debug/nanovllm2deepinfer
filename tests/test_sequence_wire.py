import pickle

import pytest

from nanovllm.engine.sequence import Sequence


@pytest.mark.parametrize('is_prefill', [True, False])
def test_worker_sequence_preserves_block_geometry(is_prefill):
    seq = Sequence(list(range(Sequence.block_size)))
    seq.is_prefill = is_prefill
    seq.num_cached_tokens = 32
    seq.num_scheduled_tokens = 1
    seq.total_inflight_tokens = 1
    seq.block_table = [3, 5]

    worker = pickle.loads(pickle.dumps(seq))

    assert worker.is_prefill is is_prefill
    assert worker.num_cached_tokens == 32
    assert worker.num_scheduled_tokens == 1
    assert worker.num_blocks == seq.num_blocks == 2
    assert worker.last_block_num_tokens == seq.last_block_num_tokens
    assert worker.block_table == seq.block_table
    assert worker.last_token == seq.last_token
    assert worker.token_ids == (seq.token_ids if is_prefill else [])

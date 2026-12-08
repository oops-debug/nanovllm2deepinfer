import gc
import pickle

import pytest

from nanovllm.engine.sequence import Sequence
from nanovllm.engine.step_resources import ObjectPool, SequenceMetadata
from test_2_1 import add, make_engine


def test_metadata_pool_reuses_wrapper_and_worker_snapshot():
    pool = ObjectPool(SequenceMetadata)
    meta = pool.acquire()
    seq = Sequence([1, 2])
    seq.block_table = [3]
    seq.is_prefill = False
    meta.seq = seq
    assert meta.block_table is seq.block_table
    worker = pickle.loads(pickle.dumps(meta))
    assert worker.last_token == 2 and worker.block_table == [3]
    assert worker.seq.token_ids == []
    pool.release(meta)
    assert meta.seq is None and not pool.in_use
    with pytest.raises(KeyError):
        pool.release(meta)
    assert pool.acquire() is meta


def test_engine_releases_after_next_launch_and_clone_survives(monkeypatch):
    engine = make_engine()
    engine._init_step_resources(gc_interval_step=2)
    first = add(engine, 8, max_tokens=1)
    phases = []
    monkeypatch.setattr(gc, 'collect', lambda: phases.append('gc'))

    def run_step(metadata, is_prefill, release):
        phases.append('launch')
        assert not gc.isenabled()
        if len(phases) == 1:
            assert metadata[0].seq is first
            first_metadata.append(metadata[0])
        else:
            assert first_metadata[0].seq is first
        release()
        return [1] * len(metadata)

    first_metadata = []
    engine.model_runner.run_step = run_step
    gc_was_enabled = gc.isenabled()
    assert engine.step()[0] == []
    second = add(engine, 8, max_tokens=1)
    outputs, _ = engine.step()
    borrowed = outputs[0]
    owned = borrowed.clone()
    assert phases == ['launch', 'launch', 'gc']
    assert gc.isenabled() == gc_was_enabled
    assert first_metadata[0].seq is None and not first.block_table
    assert borrowed.seq_id == first.seq_id and borrowed.token_ids == [1]
    outputs.clear()  # caller mutation must not change which objects the engine reclaims
    outputs, _ = engine.step()  # drain without a model launch
    assert outputs[0].seq_id == second.seq_id
    assert owned.seq_id == first.seq_id and owned.token_ids == [1]
    assert not engine.metadata_pool.in_use
    engine.deferred.release()
    assert not engine.output_pool.in_use


def test_decode_skips_sort_only_when_batch_fits(monkeypatch):
    engine = make_engine()
    seq = add(engine, 8)
    engine.step()
    sched = engine.scheduler
    monkeypatch.setattr(sched, '_decode_with_pressure', lambda: pytest.fail('unnecessary sort'))
    assert sched._decode() == [seq]

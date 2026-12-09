from types import SimpleNamespace

from nanovllm.engine.parallel_groups import prefill_vote_kind
from nanovllm.engine.scheduler import Scheduler


def test_vote_schedule_prefers_any_at_overlap():
    assert prefill_vote_kind(0, 70, 100) == 'any'
    assert prefill_vote_kind(70, 70, 100) == 'all'
    assert prefill_vote_kind(100, 70, 100) == 'any'
    assert prefill_vote_kind(700, 70, 100) == 'any'
    assert prefill_vote_kind(71, 70, 100) is None


def test_empty_second_vote_continues_decode():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.decode_step = 70
    scheduler.prefill_attempt_interval = 70
    scheduler.prefill_any_attempt_interval = 100
    scheduler.prefill_watermark = .9
    scheduler.waiting = [object()]
    scheduler.running = [object()]
    scheduler.block_manager = SimpleNamespace(blocks=[1, 2], free_block_ids=[2])
    scheduler._prefill = lambda: []
    scheduler._decode = lambda: scheduler.running
    scheduler._admit_prompted = lambda: None
    calls = []

    def vote(value, *, require_all):
        calls.append((value, require_all))
        return value

    scheduler.dp_vote = vote
    assert scheduler._schedule_dp() == (scheduler.running, False)
    assert scheduler.decode_step == 71
    assert calls == [(True, True), (False, False)]

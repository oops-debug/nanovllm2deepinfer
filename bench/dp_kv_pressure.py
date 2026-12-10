"""Exercise real allocation failures and preemption with the eager DP engine."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from nanovllm import LLM, SamplingParams
from nanovllm.engine.block_manager import AllocStatus, BlockManager


def run_case(engine, rank, case):
    scheduler = engine.scheduler
    manager = BlockManager(3, scheduler.block_size)
    scheduler.block_manager = manager
    scheduler.decode_step = 0
    engine.step_records.clear()
    engine.request_records.clear()
    if case == 'blocked-prefill':
        schedule = {0: [(11, 257, 5), (12, 64, 6)], 1: [(13, 257, 4)]}
    else:
        schedule = {0: [(21, 255, 6), (22, 255, 7), (23, 255, 8)]}
    if rank:
        schedule = {0: [(30 + rank, 32, 5)]} if rank == 1 else {}

    facts = []
    active_step = None
    prefill = scheduler._prefill
    vote = scheduler.dp_vote

    def observed_prefill():
        assert active_step is not None
        if scheduler.waiting and not scheduler.waiting[0].block_table:
            status, _ = manager.can_allocate(scheduler.waiting[0])
            active_step['first_allocation'] = status.name
        seqs = prefill()
        active_step['local_prefill_count'] = len(seqs)
        return seqs

    def observed_vote(value, *, require_all=False):
        result = vote(value, require_all=require_all)
        if active_step is not None:
            active_step['votes'].append([bool(value), require_all, result])
        return result

    scheduler._prefill = observed_prefill
    scheduler.dp_vote = observed_vote
    completed = {}
    expected = {}
    try:
        for step in range(120):
            for token, length, outputs in schedule.get(step, []):
                seq_id = engine.add_request([token] * length, SamplingParams(temperature=0., ignore_eos=True, max_tokens=outputs))
                expected[seq_id] = outputs
            if engine.is_finished():
                break
            active_step = dict(step=step, decode_before=scheduler.decode_step, free_before=len(manager.free_block_ids), votes=[])
            rows, _ = engine.step()
            record = engine.step_records[-1]
            active_step.update(prefill=record.is_prefill, kind=record.step_kind, preempted=record.preempted,
                               scheduled=record.num_seqs, recomputed_tokens=record.recomputed_tokens)
            facts.append(active_step)
            active_step = None
            for row in rows:
                assert row.finish_reason == 'length' and row.seq_id not in completed
                completed[row.seq_id] = row.token_ids
        else:
            raise RuntimeError(f'{case} exceeded the step limit')
    finally:
        scheduler._prefill = prefill
        scheduler.dp_vote = vote
    assert {seq: len(tokens) for seq, tokens in completed.items()} == expected
    assert len(manager.free_block_ids) == 3 and not manager.used_block_ids
    all_steps = [None] * dist.get_world_size()
    dist.all_gather_object(all_steps, [(row['prefill'], row['decode_before']) for row in facts])
    assert all(trace == all_steps[0] for trace in all_steps)
    if rank == 0 and case == 'blocked-prefill':
        assert any(row.get('first_allocation') == AllocStatus.LATER.name
                   and len(row['votes']) == 2 and row['votes'][0][2] and not row['votes'][1][2]
                   and not row['prefill'] and row['scheduled'] for row in facts)
    if rank == 0 and case == 'preempt-and-retry':
        assert any(row['preempted'] and row['recomputed_tokens'] for row in facts)
    return dict(steps=facts, outputs=completed, free_pages=len(manager.free_block_ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    size = int(os.environ['WORLD_SIZE'])
    engine = LLM(args.model, enforce_eager=True, expert_parallel_size=size, max_model_len=512,
                 max_num_seqs=8, max_num_batched_tokens=1024, gpu_memory_utilization=.53,
                 prefill_attempt_interval=2, prefill_any_attempt_interval=3, prefill_watermark=1.)
    results = {case: run_case(engine, rank, case) for case in ('blocked-prefill', 'preempt-and-retry')}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'rank-{rank}.json').write_text(json.dumps(dict(rank=rank, size=size, gpu=torch.cuda.get_device_name(),
                                                                  cases=results), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

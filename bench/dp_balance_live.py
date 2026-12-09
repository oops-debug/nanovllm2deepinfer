"""Replay timed arrivals with completion feedback from two persistent A100 replicas."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
from random import Random
from time import perf_counter

from bench.metrics import percentile


def quota(prompt_tokens, output_tokens):
    return prompt_tokens * (prompt_tokens + output_tokens) + output_tokens**2


def serve(rank, model, inbox, events, port):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    os.environ['NANOVLLM_RENDEZVOUS'] = f'tcp://127.0.0.1:{port + rank}'
    from nanovllm import LLM, SamplingParams

    engine = LLM(model, enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
                 max_num_seqs=8, gpu_memory_utilization=.53)
    engine.generate([[1] * 64], SamplingParams(temperature=0., max_tokens=4, ignore_eos=True), use_tqdm=False)
    events.put(('ready', rank))
    while (job := inbox.get()) is not None:
        request_id, prompt, output = job
        # Clear prefix metadata so repeated trials compare the same prompt work.
        engine.scheduler.block_manager.clear_prefix_cache()
        engine.request_records.clear()
        engine.step_records.clear()
        started = perf_counter()
        result, = engine.generate([prompt], SamplingParams(temperature=0., max_tokens=output, ignore_eos=True),
                                  use_tqdm=False)
        record, = engine.request_records
        assert len(result['token_ids']) == output and record.finish_reason == 'length'
        assert not engine.scheduler.block_manager.used_block_ids
        events.put(('done', dict(id=request_id, rank=rank, started=started, ended=perf_counter(),
                                 first=record.token_times[0], tokens=result['token_ids'])))


def make_requests():
    rng = Random(6310)
    jobs = []
    for wave in range(5):
        for slot, (length, output) in enumerate(((1536, 24), (64, 12), (1024, 32), (96, 16))):
            jobs.append((wave * .64 + slot * .07, [rng.randrange(10_000) for _ in range(length)], output))
    return jobs


def replay(policy, jobs, inboxes, events, workers):
    balances = [0] * len(inboxes)
    depth = [0] * len(inboxes)
    outstanding, assignments, rows = {}, [], []
    start = perf_counter()
    deadline = start + 120
    next_id = 0
    while len(rows) < len(jobs):
        if any(p.exitcode is not None for p in workers) or perf_counter() >= deadline:
            raise RuntimeError(f'worker exited or replay timed out: {[p.exitcode for p in workers]}')
        # Drain already available completions before routing a newly arrived request.
        while True:
            delay = (start + jobs[next_id][0] - perf_counter()) if next_id < len(jobs) else .25
            try:
                kind, row = events.get(timeout=max(0., min(delay, .25)))
            except Empty:
                break
            assert kind == 'done'
            request_id, rank = row['id'], row['rank']
            expected_rank, cost = outstanding.pop(request_id)
            assert rank == expected_rank
            balances[rank] -= cost
            depth[rank] -= 1
            arrival = start + jobs[request_id][0]
            row.update(queue_ms=(row.pop('started')-arrival)*1000,
                       ttft_ms=(row.pop('first')-arrival)*1000,
                       latency_ms=(row.pop('ended')-arrival)*1000)
            rows.append(row)
            if len(rows) == len(jobs):
                break
        while next_id < len(jobs) and start + jobs[next_id][0] <= perf_counter():
            offset, prompt, output = jobs[next_id]
            rank = next_id % len(inboxes) if policy == 'round-robin' else min(
                range(len(inboxes)), key=lambda i: (balances[i], depth[i], i))
            cost = quota(len(prompt), output)
            assignments.append(dict(id=next_id, rank=rank, arrival_s=offset, cost=cost,
                                    pending_cost=balances.copy(), pending_requests=depth.copy(), completed=len(rows)))
            outstanding[next_id] = (rank, cost)
            balances[rank] += cost
            depth[rank] += 1
            inboxes[rank].put((next_id, prompt, output))
            next_id += 1
    assert not outstanding and not any(balances) and not any(depth)
    duration = max(row['latency_ms']/1000 + jobs[row['id']][0] for row in rows)
    metrics = {key: {f'p{p}': percentile([row[key] for row in rows], p) for p in (50, 95, 99)}
               for key in ('queue_ms', 'ttft_ms', 'latency_ms')}
    return dict(policy=policy, assignments=assignments, requests=sorted(rows, key=lambda row: row['id']),
                seconds=duration, throughput=sum(len(row['tokens']) for row in rows)/duration, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=24930)
    args = parser.parse_args()
    ctx = mp.get_context('spawn')
    inboxes = [ctx.Queue(), ctx.Queue()]
    events = ctx.Queue()
    workers = [ctx.Process(target=serve, args=(rank, args.model, inbox, events, args.port))
               for rank, inbox in enumerate(inboxes)]
    for worker in workers:
        worker.start()
    try:
        assert {events.get(timeout=100) for _ in workers} == {('ready', rank) for rank in range(len(workers))}
        data = []
        for policy in ('round-robin', 'live-quota', 'live-quota', 'round-robin'):
            data.append(replay(policy, make_requests(), inboxes, events, workers))
        expected = [r['tokens'] for r in data[0]['requests']]
        assert all([r['tokens'] for r in trial['requests']] == expected for trial in data)
        assert all(any(row['completed'] > 0 for row in trial['assignments']) for trial in data)
        for inbox in inboxes:
            inbox.put(None)
        for worker in workers:
            worker.join(timeout=30)
            if worker.exitcode != 0:
                raise RuntimeError(f'worker exit code {worker.exitcode}')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2) + '\n')
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


if __name__ == '__main__':
    main()

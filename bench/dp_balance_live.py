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


def serve(rank, model, inbox, events, port, batched=False, trace_dir=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    os.environ['NANOVLLM_RENDEZVOUS'] = f'tcp://127.0.0.1:{port + rank}'
    from nanovllm import LLM, SamplingParams

    engine = make_engine(LLM, model)
    engine.generate([[1] * 64], SamplingParams(temperature=0., max_tokens=4, ignore_eos=True), use_tqdm=False)
    engine.step_records.clear()
    engine.request_records.clear()
    events.put(('ready', rank))
    if batched:
        serve_batched(rank, engine, inbox, events, SamplingParams, trace_dir)
        return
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


def make_engine(llm, model):
    return llm(model, enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
               max_num_seqs=8, gpu_memory_utilization=.53)


def batch_signature(records, logical_ids):
    return [dict(prefill=r.is_prefill, tokens=r.num_tokens,
                 requests=[logical_ids[seq] for seq in r.seq_ids]) for r in records]


def serve_batched(rank, engine, inbox, events, sampling_params, trace_dir=None):
    active = {}
    max_decode_batch = 0
    trace = []
    while True:
        admissions = []
        reset = not active
        while len(active) < 8:
            try:
                job = inbox.get_nowait() if active else inbox.get()
            except Empty:
                break
            if job is None:
                assert not active and engine.is_finished()
                if trace_dir is not None:
                    (trace_dir / f'rank-{rank}.json').write_text(json.dumps(trace) + '\n', encoding='utf-8')
                return
            *trial, request_id, prompt, output = job
            if not active:
                engine.scheduler.block_manager.clear_prefix_cache()
                max_decode_batch = 0
            admitted = perf_counter()
            seq = engine.add_request(prompt, sampling_params(temperature=0., max_tokens=output, ignore_eos=True))
            active[seq] = (request_id, admitted, output)
            admissions.append(request_id)
            if trial:
                trial_id, = trial
        finished, scheduled_tokens = engine.step()
        if trace_dir is not None:
            signature = batch_signature(engine.step_records, {seq: job[0] for seq, job in active.items()})
            trace.append(dict(trial=trial_id, admissions=admissions, reset=reset, batches=signature))
        max_decode_batch = max(max_decode_batch, -scheduled_tokens)
        records = {record.seq_id: record for record in engine.request_records}
        for item in finished:
            request_id, admitted, expected = active.pop(item.seq_id)
            assert len(item.token_ids) == expected and item.finish_reason == 'length'
            events.put(('done', dict(id=request_id, rank=rank, started=admitted, ended=perf_counter(),
                                     first=records[item.seq_id].token_times[0], tokens=list(item.token_ids),
                                     max_decode_batch=max_decode_batch)))
        engine.request_records.clear()
        engine.step_records.clear()
        if not active:
            assert engine.is_finished() and not engine.scheduler.block_manager.used_block_ids


def make_requests():
    rng = Random(6310)
    jobs = []
    for wave in range(5):
        for slot, (length, output) in enumerate(((1536, 24), (64, 12), (1024, 32), (96, 16))):
            jobs.append((wave * .64 + slot * .07, [rng.randrange(10_000) for _ in range(length)], output))
    return jobs


def replay(policy, jobs, inboxes, events, workers, trial_id=None):
    balances = [0] * len(inboxes)
    depth = [0] * len(inboxes)
    reserved_pages = [0] * len(inboxes)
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
            expected_rank, cost, pages = outstanding.pop(request_id)
            assert rank == expected_rank
            balances[rank] -= cost
            depth[rank] -= 1
            reserved_pages[rank] -= pages
            arrival = start + jobs[request_id][0]
            row.update(queue_ms=(row.pop('started')-arrival)*1000,
                       ttft_ms=(row.pop('first')-arrival)*1000,
                       latency_ms=(row.pop('ended')-arrival)*1000)
            rows.append(row)
            if len(rows) == len(jobs):
                break
        while next_id < len(jobs) and start + jobs[next_id][0] <= perf_counter():
            offset, prompt, output = jobs[next_id]
            cost = quota(len(prompt), output)
            pages = (len(prompt) + output + 255) // 256
            if policy == 'round-robin':
                rank = next_id % len(inboxes)
            elif policy == 'live-quota':
                rank = min(range(len(inboxes)), key=lambda i: (balances[i], depth[i], i))
            else:
                # Normalize pages by the workload's typical reservation per request.
                rank = min(range(len(inboxes)), key=lambda i: (3 * depth[i] + reserved_pages[i], depth[i], i))
            assignments.append(dict(id=next_id, rank=rank, arrival_s=offset, cost=cost,
                                    pending_cost=balances.copy(), pending_requests=depth.copy(),
                                    reserved_kv_pages=reserved_pages.copy(), completed=len(rows)))
            outstanding[next_id] = (rank, cost, pages)
            balances[rank] += cost
            reserved_pages[rank] += pages
            depth[rank] += 1
            job = (next_id, prompt, output)
            inboxes[rank].put(job if trial_id is None else (trial_id, *job))
            next_id += 1
    assert not outstanding and not any(balances) and not any(depth) and not any(reserved_pages)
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
    parser.add_argument('--batched', action='store_true')
    parser.add_argument('--trace-dir', type=Path, help='Record admission and execution order with --batched')
    args = parser.parse_args()
    if args.trace_dir is not None:
        if not args.batched:
            parser.error('--trace-dir requires --batched')
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    inboxes = [ctx.Queue(), ctx.Queue()]
    events = ctx.Queue()
    workers = [ctx.Process(target=serve, args=(rank, args.model, inbox, events, args.port, args.batched, args.trace_dir))
               for rank, inbox in enumerate(inboxes)]
    for worker in workers:
        worker.start()
    try:
        assert {events.get(timeout=100) for _ in workers} == {('ready', rank) for rank in range(len(workers))}
        data = []

        def run_trial(policy):
            trial_id = len(data) if args.trace_dir is not None else None
            data.append(replay(policy, make_requests(), inboxes, events, workers, trial_id))

        policies = ['round-robin', 'live-quota']
        if args.batched:
            policies.append('kv-and-count')
            run_trial('round-robin')
            data[0]['warmup'] = True
        for policy in policies + policies[::-1]:
            run_trial(policy)
        expected = [r['tokens'] for r in data[int(args.batched)]['requests']]
        for trial in data:
            trial['continuation_mismatches'] = sum(r['tokens'] != baseline for r, baseline in
                                                   zip(trial['requests'], expected, strict=True))
            if args.batched:
                assert max(r['max_decode_batch'] for r in trial['requests']) > 1
            else:
                assert trial['continuation_mismatches'] == 0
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

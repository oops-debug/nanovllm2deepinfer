"""Serial P+D control: same per-request prefill shape, no file transport."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
from time import perf_counter, sleep

from bench.metrics import percentile
from bench.pd_mixed import workload


def worker(rank, model, jobs, port, warm, clock, report):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    os.environ['NANOVLLM_RENDEZVOUS'] = f'tcp://127.0.0.1:{port + rank}'
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.pd_state import prefill_request, try_admit_completion

    engine = LLM(model, enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
                 max_num_seqs=16, gpu_memory_utilization=.53, prefill_attempt_interval=1,
                 stop_preempted_request=True)
    engine.generate([[1] * 32], SamplingParams(temperature=0., max_tokens=4, ignore_eos=True), use_tqdm=False)
    engine.step_records.clear()
    engine.request_records.clear()
    warm.wait(timeout=120)
    start = clock.value
    sampling = {n: SamplingParams(temperature=0., max_tokens=n, ignore_eos=True) for n in (16, 96)}
    rows, active = [], {}
    next_job = 0
    staged = None
    jobs = sorted(jobs, key=lambda job: job['offset'])
    while len(rows) < len(jobs):
        now = perf_counter()
        if staged is None and next_job < len(jobs) and len(active) < 16:
            job = jobs[next_job]
            if start + job['offset'] <= now:
                first, state, first_at = prefill_request(engine, job['prompt'], sampling[job['output']], timestamp=True)
                staged = (job, first, state, first_at)
                next_job += 1
        if staged is not None:
            job, first, state, first_at = staged
            seq = try_admit_completion(engine, job['prompt'], sampling[job['output']], first, state)
            if seq is not None:
                active[seq] = (job, first_at)
                staged = None
        if not active:
            continue
        outputs, _ = engine.step()
        completed = {record.seq_id: record for record in engine.request_records}
        for output in outputs:
            job, first_at = active.pop(output.seq_id)
            record = completed[output.seq_id]
            tokens = list(output.token_ids)
            assert len(tokens) == job['output']
            times = list(record.token_times)
            times[0] = first_at
            rows.append(dict(id=job['id'], long=job['long'], tokens=tokens,
                             ttft_ms=(times[0] - start - job['offset']) * 1000,
                             tbt_ms=[(b - a) * 1000 for a, b in zip(times, times[1:])]))
    assert not engine.scheduler.block_manager.used_block_ids
    report.put(dict(rank=rank, rows=rows, duration_s=perf_counter() - start))


def trial(model, jobs, port, output):
    ctx = mp.get_context('spawn')
    clock, warm, reports = ctx.Value('d', 0.), ctx.Barrier(5, timeout=120), ctx.Queue()
    processes = [ctx.Process(target=worker, args=(rank, model, [j for j in jobs if j['group'] == rank],
                                                  port, warm, clock, reports)) for rank in range(4)]
    for process in processes:
        process.start()
    try:
        while warm.n_waiting < 4:
            if any(process.exitcode is not None for process in processes):
                raise RuntimeError(f'worker exited before warmup: {[p.exitcode for p in processes]}')
            sleep(.01)
        clock.value = perf_counter() + .05
        warm.wait()
        workers = []
        deadline = perf_counter() + 150
        while len(workers) < 4:
            try:
                workers.append(reports.get(timeout=1))
            except Empty:
                if perf_counter() > deadline or any(p.exitcode not in (None, 0) for p in processes):
                    raise RuntimeError(f'worker failed: {[p.exitcode for p in processes]}')
    finally:
        for process in processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join()
    requests = sorted((row for worker_report in workers for row in worker_report['rows']), key=lambda row: row['id'])
    duration = max(worker_report['duration_s'] for worker_report in workers)
    return dict(mode='serial', requests=requests,
                duration_s=duration, throughput=sum(len(row['tokens']) for row in requests) / duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=24970)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = trial(args.model, workload(), args.port, args.output)
    (args.output / 'serial.json').write_text(json.dumps(result) + '\n', encoding='utf-8')
    print('serial', result['throughput'], len(result['requests']))


if __name__ == '__main__':
    main()

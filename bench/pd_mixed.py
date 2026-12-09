"""Compare eight colocated V2-Lite engines with four paired prefill/decode engines."""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from bench.metrics import percentile


def workload():
    rng = Random(5606)
    requests = []
    for group in range(4):
        for slot in range(12):
            long = slot >= 8
            requests.append(dict(id=len(requests), group=group, lane=slot % 2, long=long,
                                 prompt=[rng.randrange(10_000) for _ in range(1536 if long else 32)],
                                 output=16 if long else 96,
                                 offset=round((slot-7)*.18, 3) if long else 0.))
    return requests


def wait_until(deadline):
    if (delay := deadline - perf_counter()) > 0:
        sleep(delay)


def worker(rank, mode, model, jobs, transport, mailbox, clock, warm, report, port, read_ahead):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    os.environ['NANOVLLM_RENDEZVOUS'] = f'tcp://127.0.0.1:{port + rank}'
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.pd_state import prefill_request, try_admit_completion

    engine = LLM(model, enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
                 max_num_seqs=16, gpu_memory_utilization=.53, prefill_attempt_interval=1,
                 stop_preempted_request=mode == 'decode')
    engine.generate([[1] * 32], SamplingParams(temperature=0., max_tokens=4, ignore_eos=True), use_tqdm=False)
    engine.step_records.clear()
    engine.request_records.clear()
    warm.wait(timeout=120)
    start = clock.value
    rows = []
    active = {}
    total = len(jobs)
    staged = None
    reader = ThreadPoolExecutor(max_workers=1) if mode == "decode" and read_ahead else None
    pending_read = None
    next_job = 0
    path = Path(transport)
    sampling = {n: SamplingParams(temperature=0., max_tokens=n, ignore_eos=True) for n in (16, 96)}
    if mode == 'prefill':
        for job in sorted(jobs, key=lambda j: j['offset']):
            wait_until(start + job['offset'])
            first, kv, first_at = prefill_request(engine, job['prompt'], sampling[job['output']], timestamp=True)
            file = path / f"{job['id']}.pt"
            torch.save(dict(first=first, state=kv), file)
            published = perf_counter()
            mailbox.put((job, first_at, published))
            rows.append(dict(id=job['id'], kv_bytes=kv.nbytes, publish_ms=(published-first_at)*1000))
    else:
        jobs = sorted(jobs, key=lambda j: j['offset'])
        while len(rows) < total:
            if mode == 'normal':
                now = perf_counter()
                while next_job < total and start + jobs[next_job]['offset'] <= now:
                    job = jobs[next_job]
                    seq = engine.add_request(job['prompt'], sampling[job['output']])
                    active[seq] = (job, None, None)
                    next_job += 1
            else:
                # Bound per-step imports so consuming a burst cannot monopolize decode.
                if staged is None and len(active) < 16:
                    try:
                        staged = mailbox.get(timeout=.005) if not active else mailbox.get_nowait()
                    except Empty:
                        pass
                    if staged is not None and reader is not None:
                        file = path / f"{staged[0]['id']}.pt"
                        pending_read = reader.submit(torch.load, file, weights_only=True)
                if staged is not None and (pending_read is None or pending_read.done() or not active):
                    job, first_at, published = staged
                    file = path / f"{job['id']}.pt"
                    begin = perf_counter()
                    packet = (torch.load(file, weights_only=True) if pending_read is None
                              else pending_read.result())
                    seq = try_admit_completion(engine, job['prompt'], sampling[job['output']], **packet)
                    if seq is None:
                        if not active:
                            raise RuntimeError('decode KV admission failed with empty engine')
                    else:
                        active[seq] = (job, first_at, ((published - first_at)*1000, (perf_counter()-begin)*1000))
                        file.unlink()
                        staged = None
                        pending_read = None
            if not active:
                if mode == 'normal' and next_job < total:
                    wait_until(start + jobs[next_job]['offset'])
                continue
            outputs, _ = engine.step()
            completed = {r.seq_id: r for r in engine.request_records}
            for output in outputs:
                job, first_at, timings = active.pop(output.seq_id)
                request = completed[output.seq_id]
                tokens = list(output.token_ids)
                assert len(tokens) == job['output'] and output.finish_reason == 'length'
                times = list(request.token_times)
                if first_at is not None:
                    times[0] = first_at
                rows.append(dict(id=job['id'], long=job['long'], tokens=tokens,
                                 ttft_ms=(times[0]-start-job['offset'])*1000,
                                 tbt_ms=[(b-a)*1000 for a,b in zip(times, times[1:])],
                                 publish_ms=timings[0] if timings else None,
                                 import_ms=timings[1] if timings else None))
        if reader is not None:
            reader.shutdown()
        assert not engine.scheduler.block_manager.used_block_ids
        if mode == 'decode':
            assert all(not record.is_prefill for record in engine.step_records)
    report.put(dict(rank=rank, mode=mode, rows=rows, duration_s=perf_counter()-start,
                    prefill_steps=len(rows) if mode == 'prefill' else sum(r.is_prefill for r in engine.step_records),
                    decode_steps=sum(not r.is_prefill for r in engine.step_records)))


def trial(mode, model, jobs, port, output, read_ahead):
    ctx = mp.get_context('spawn')
    clock = ctx.Value('d', 0.)
    warm = ctx.Barrier(9, timeout=120)
    reports = ctx.Queue()
    with TemporaryDirectory(dir=output) as transport:
        mailboxes = [ctx.Queue() for _ in range(4)]
        processes = []
        for rank in range(8):
            if mode == 'normal':
                stage, group = 'normal', rank // 2
                assigned = [j for j in jobs if j['group'] == group and j['lane'] == rank % 2]
            else:
                group = rank % 4
                stage = 'prefill' if rank < 4 else 'decode'
                assigned = [j for j in jobs if j['group'] == group]
            processes.append(ctx.Process(target=worker, args=(rank, stage, model, assigned, transport,
                                                              mailboxes[group], clock, warm, reports, port, read_ahead)))
        for process in processes:
            process.start()
        try:
            # Publish the common start time before releasing any worker.
            while warm.n_waiting < 8:
                if any(p.exitcode is not None for p in processes):
                    raise RuntimeError(f'worker exited before warmup: {[p.exitcode for p in processes]}')
                sleep(.01)
            clock.value = perf_counter() + .05
            warm.wait()
            workers = []
            deadline = perf_counter() + 150
            while len(workers) < len(processes):
                try:
                    workers.append(reports.get(timeout=1))
                except Empty:
                    if perf_counter() > deadline or any(p.exitcode not in (None, 0) for p in processes):
                        raise RuntimeError(f'worker failed: {[p.exitcode for p in processes]}')
            for process in processes:
                process.join(timeout=30)
                if process.exitcode != 0:
                    raise RuntimeError(f'worker exit code {process.exitcode}')
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
    requests = sorted((r for w in workers if w['mode'] != 'prefill' for r in w['rows']), key=lambda r:r['id'])
    assert [r['id'] for r in requests] == [j['id'] for j in jobs]
    def summary(rows):
        metric = lambda v: dict(p50=percentile(v, 50), p99=percentile(v, 99))
        return dict(ttft_ms=metric([r['ttft_ms'] for r in rows]), tbt_ms=metric([t for r in rows for t in r['tbt_ms']]))
    duration = max(w['duration_s'] for w in workers)
    return dict(mode=mode, workers=sorted(workers, key=lambda w:w['rank']),
                short=summary([r for r in requests if not r['long']]), long=summary([r for r in requests if r['long']]),
                duration_s=duration, throughput=sum(len(r['tokens']) for r in requests)/duration), requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=24870)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--read-ahead', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = None
    for i in range(args.repeats):
        for mode in ('normal', 'split') if i % 2 == 0 else ('split', 'normal'):
            metrics, requests = trial(mode, args.model, workload(), args.port, args.output, args.read_ahead)
            continuation = [r['tokens'] for r in requests]
            mismatches = sum(a != b for a,b in zip(reference, continuation)) if reference is not None else 0
            if reference is None:
                reference = continuation
            metrics['reference_mismatches'] = mismatches
            metrics['read_ahead'] = args.read_ahead and mode == 'split'
            (args.output / f'{i}-{mode}.json').write_text(json.dumps(metrics) + '\n')
            print(mode, i, metrics['throughput'], metrics['short'], mismatches, flush=True)


if __name__ == '__main__':
    main()

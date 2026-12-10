"""Run a local E/P/D pipeline with independent persistent processes."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from time import perf_counter


def decode_batch(engine, inbox, outbox, cancel, transport, decode_progress, cancel_signal, sampling, capacity):
    import torch
    from nanovllm.engine.pd_state import try_admit_completion

    active = {}
    pending = None
    closing = False
    scheduled_batches = []
    started = None

    def emit(request, tokens):
        offset = request['emitted']
        if len(tokens) > offset:
            outbox.put(dict(event='tokens', id=request['id'], offset=offset, tokens=list(tokens[offset:]),
                            at=perf_counter()))
            request['emitted'] = len(tokens)

    while active or not closing:
        while not closing and len(active) < capacity:
            if pending is None:
                try:
                    pending = inbox.get_nowait() if active else inbox.get()
                except Empty:
                    break
            if pending is None:
                closing = True
                break
            request = pending
            packet_path = Path(transport) / f'{request["id"]}.pt'
            if cancel.get(request['id']):
                request['status'] = 'cancelled'
            if request.get('status'):
                packet_path.unlink(missing_ok=True)
                outbox.put(request)
                pending = None
                continue
            start = perf_counter()
            packet = torch.load(packet_path, weights_only=True)
            seq_id = try_admit_completion(engine, request['tokens'], sampling, **packet)
            if seq_id is None:
                if not active:
                    raise RuntimeError('cannot admit request into empty decode engine')
                break
            if started is None:
                started = start
            packet_path.unlink()
            request['emitted'] = 0
            emit(request, [packet['first']])
            active[seq_id] = (request, start)
            pending = None
        if not active:
            continue
        for seq_id, (request, _) in active.items():
            if cancel.get(request['id']):
                engine.abort_request([seq_id])
        outputs, scheduled = engine.step()
        assert scheduled <= 0
        if scheduled:
            scheduled_batches.append(-scheduled)
        for seq in engine.scheduler.running:
            request, _ = active[seq.seq_id]
            emit(request, seq.completion_token_ids)
            if request.get('cancel_during_decode') and request['emitted'] == 3 and not decode_progress.is_set():
                decode_progress.set()
                if not cancel_signal.wait(10):
                    raise TimeoutError('frontend did not acknowledge decode progress')
        for output in outputs:
            request, start = active.pop(output.seq_id)
            emit(request, output.token_ids)
            reason = output.finish_reason
            status = {'abort': 'cancelled', 'length': 'complete'}.get(reason, 'failed')
            request.update(status=status, output=list(output.token_ids), finish_reason=reason)
            request['stage_ms']['decode'] = (perf_counter() - start) * 1000
            outbox.put(request)
        engine.step_records.clear()
        engine.request_records.clear()
    assert engine.is_finished() and not engine.scheduler.block_manager.used_block_ids
    outbox.put(dict(event='decode-summary', batch_sizes=scheduled_batches, seconds=0. if started is None else perf_counter() - started,
                    kv_pages_after=0))
    outbox.put(None)


def worker(stage, model, inbox, outbox, cancel, transport, decode_progress, cancel_signal, gpu=None, port=None, decode_capacity=None):
    if gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        os.environ['NANOVLLM_RENDEZVOUS'] = f'tcp://127.0.0.1:{port}'
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.pd_state import prefill_request, try_admit_completion

    if stage == 'encode':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model)
    else:
        engine = LLM(model, enforce_eager=True, max_model_len=1024, max_num_batched_tokens=2048,
                     max_num_seqs=8, gpu_memory_utilization=.53, stop_preempted_request=True)
    sampling = SamplingParams(temperature=0., max_tokens=12, ignore_eos=True)
    if stage == 'decode' and decode_capacity is not None:
        decode_batch(engine, inbox, outbox, cancel, transport, decode_progress, cancel_signal, sampling, decode_capacity)
        return
    while (request := inbox.get()) is not None:
        start = perf_counter()
        packet_path = Path(transport) / f'{request["id"]}.pt'
        try:
            if cancel.get(request['id']):
                request['status'] = 'cancelled'
            if request.get('status'):
                continue
            if stage == 'encode':
                if not request['text'].strip():
                    raise ValueError('prompt must not be empty')
                request['tokens'] = tokenizer.encode(request['text'])
            elif stage == 'prefill':
                first, state = prefill_request(engine, request['tokens'], sampling)
                torch.save(dict(first=first, state=state), packet_path)
            else:
                packet = torch.load(packet_path, weights_only=True)
                seq_id = try_admit_completion(engine, request['tokens'], sampling, **packet)
                if seq_id is None:
                    raise RuntimeError('insufficient decode cache')
                completed = []
                steps = 0
                while not engine.is_finished():
                    if cancel.get(request['id']):
                        engine.abort_request([seq_id])
                    outputs, _ = engine.step()
                    steps += 1
                    if request.get('cancel_during_decode') and steps == 2:
                        decode_progress.set()
                        if not cancel_signal.wait(10):
                            raise TimeoutError('frontend did not acknowledge decode progress')
                    completed.extend((list(output.token_ids), output.finish_reason) for output in outputs)
                (tokens, reason), = completed
                request['status'] = 'cancelled' if reason == 'abort' else 'complete'
                request['output'] = tokens
                request['finish_reason'] = reason
                request['kv_pages_after'] = len(engine.scheduler.block_manager.used_block_ids)
        except Exception as error:
            request.update(status='failed', error=str(error), error_stage=stage)
        finally:
            request.setdefault('stage_ms', {})[stage] = (perf_counter() - start) * 1000
            if stage == 'decode':
                packet_path.unlink(missing_ok=True)
            outbox.put(request)
    outbox.put(None)


def run(model, requests, p_gpu, d_gpu, port, *, decode_capacity=None, on_event=None,
        cancel_requested=None):
    context = mp.get_context('spawn')
    with context.Manager() as manager, TemporaryDirectory() as transport:
        cancelled = manager.dict({r['id']: True for r in requests if r.get('cancel')})
        queues = [context.Queue() for _ in range(4)]
        decode_progress = context.Event()
        cancel_signal = context.Event()
        active_cancel = [r['id'] for r in requests if r.get('cancel_during_decode')]
        if len(active_cancel) > 1:
            raise ValueError('benchmark supports one during-decode cancellation')
        stages = [('encode', None, None), ('prefill', p_gpu, port), ('decode', d_gpu, port + 1)]
        processes = [context.Process(target=worker, args=(stage, model, queues[i], queues[i+1],
                                                         cancelled, transport, decode_progress, cancel_signal, gpu, rendezvous,
                                                         decode_capacity))
                     for i, (stage, gpu, rendezvous) in enumerate(stages)]
        for process in processes:
            process.start()
        try:
            for request in requests:
                queues[0].put(request)
            queues[0].put(None)
            output = []
            tokens = []
            summary = None
            deadline = perf_counter() + 150
            while len(output) < len(requests) or (decode_capacity is not None and summary is None):
                if (active_cancel and decode_progress.is_set() and not cancel_signal.is_set()
                        and (cancel_requested is None or cancel_requested(active_cancel[0]))):
                    cancelled[active_cancel[0]] = True
                    cancel_signal.set()
                try:
                    result = queues[-1].get(timeout=.05)
                except Empty as error:
                    if perf_counter() >= deadline or any(p.exitcode not in (0, None) for p in processes):
                        raise RuntimeError(f'E/P/D failed with process exit codes {[p.exitcode for p in processes]}') from error
                    continue
                if result is None:
                    raise RuntimeError('pipeline exited before completing all requests')
                if on_event is not None:
                    on_event(result)
                if result.get('event') == 'tokens':
                    tokens.append(result)
                elif result.get('event') == 'decode-summary':
                    summary = result
                else:
                    output.append(result)
            for process in processes:
                process.join(timeout=30)
                if process.exitcode != 0:
                    raise RuntimeError(f'pipeline worker exit code {process.exitcode}')
            return output if summary is None else (output, tokens, summary)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prefill-gpu', type=int, default=0)
    parser.add_argument('--decode-gpu', type=int, default=1)
    parser.add_argument('--port', type=int, default=24820)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrent', action='store_true', help='Enqueue a request burst with one live cancel')
    parser.add_argument('--decode-capacity', type=int, choices=(1, 8), help='Collect D-side batches and token stream')
    args = parser.parse_args()
    requests = [dict(id=0, text='The story begins at dawn.'), dict(id=1, text=''),
                dict(id=2, text='Cancelled request', cancel=True),
                dict(id=3, text='A100 inference validation. ' * 50),
                dict(id=4, text='An oversized prompt. ' * 2048)]
    if args.concurrent:
        requests.append(dict(id=5, text='Continue this sentence.', cancel_during_decode=True))
        requests.extend(dict(id=i, text=f'Tokenization request {i}. ' * (i - 3)) for i in range(6, 14))
    result = run(args.model, requests, args.prefill_gpu, args.decode_gpu, args.port, decode_capacity=args.decode_capacity)
    if args.decode_capacity is None:
        rows = result
    else:
        rows, events, summary = result
        observed = {}
        for event in events:
            stream = observed.setdefault(event['id'], [])
            assert len(stream) == event['offset']
            stream.extend(event['tokens'])
        assert observed == {row['id']: row['output'] for row in rows if 'output' in row}
        assert summary['kv_pages_after'] == 0
        assert max(summary['batch_sizes']) == 1 if args.decode_capacity == 1 else max(summary['batch_sizes']) > 1
        rows.sort(key=lambda row: row['id'])
    assert [r['status'] for r in rows[:5]] == ['complete', 'failed', 'cancelled', 'complete', 'failed']
    assert [r.get('error_stage') for r in rows if r['status'] == 'failed'] == ['encode', 'prefill']
    assert all(len(r['output']) == 12 for r in rows if r['status'] == 'complete')
    if args.concurrent:
        by_id = {row['id']: row for row in rows}
        assert len(by_id) == len(requests)
        assert by_id[5]['status'] == 'cancelled' and by_id[5]['finish_reason'] == 'abort'
        assert len(by_id[5]['output']) == 3
        assert all(by_id[i]['status'] == 'complete' for i in range(6, 14))
        assert all(r.get('kv_pages_after', 0) == 0 for r in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = rows if args.decode_capacity is None else dict(requests=rows, events=events, decode=summary)
    args.output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

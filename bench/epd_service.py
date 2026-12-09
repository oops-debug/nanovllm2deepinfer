"""Run a local E/P/D pipeline with independent persistent processes."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from time import perf_counter


def worker(stage, model, inbox, outbox, cancel, transport, gpu=None, port=None):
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
    while (request := inbox.get()) is not None:
        start = perf_counter()
        packet_path = Path(transport) / f'{request["id"]}.pt'
        try:
            if cancel.get(request['id']):
                request['status'] = 'cancelled'
            if request.get('status'):
                outbox.put(request)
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
                while not engine.is_finished():
                    if cancel.get(request['id']):
                        engine.abort_request([seq_id])
                    outputs, _ = engine.step()
                    completed.extend((list(output.token_ids), output.finish_reason) for output in outputs)
                (tokens, reason), = completed
                request['status'] = 'cancelled' if reason == 'abort' else 'complete'
                request['output'] = tokens
        except Exception as error:
            request.update(status='failed', error=str(error), error_stage=stage)
        finally:
            request.setdefault('stage_ms', {})[stage] = (perf_counter() - start) * 1000
            if stage == 'decode':
                packet_path.unlink(missing_ok=True)
        outbox.put(request)
    outbox.put(None)


def run(model, requests, p_gpu, d_gpu, port):
    context = mp.get_context('spawn')
    with context.Manager() as manager, TemporaryDirectory() as transport:
        cancelled = manager.dict({r['id']: True for r in requests if r.get('cancel')})
        queues = [context.Queue() for _ in range(4)]
        stages = [('encode', None, None), ('prefill', p_gpu, port), ('decode', d_gpu, port + 1)]
        processes = [context.Process(target=worker, args=(stage, model, queues[i], queues[i+1],
                                                         cancelled, transport, gpu, rendezvous))
                     for i, (stage, gpu, rendezvous) in enumerate(stages)]
        for process in processes:
            process.start()
        try:
            for request in requests:
                queues[0].put(request)
            queues[0].put(None)
            output = []
            while len(output) < len(requests):
                try:
                    result = queues[-1].get(timeout=120)
                except Empty as error:
                    raise RuntimeError(f'E/P/D timed out with process exit codes {[p.exitcode for p in processes]}') from error
                if result is None:
                    raise RuntimeError('pipeline exited before completing all requests')
                output.append(result)
            for process in processes:
                process.join(timeout=30)
                if process.exitcode != 0:
                    raise RuntimeError(f'pipeline worker exit code {process.exitcode}')
            return output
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
    args = parser.parse_args()
    requests = [dict(id=0, text='The story begins at dawn.'), dict(id=1, text=''),
                dict(id=2, text='Cancelled request', cancel=True),
                dict(id=3, text='A100 inference validation. ' * 50),
                dict(id=4, text='An oversized prompt. ' * 2048)]
    rows = run(args.model, requests, args.prefill_gpu, args.decode_gpu, args.port)
    assert [r['status'] for r in rows] == ['complete', 'failed', 'cancelled', 'complete', 'failed']
    assert [r.get('error_stage') for r in rows if r['status'] == 'failed'] == ['encode', 'prefill']
    assert all(len(r['output']) == 12 for r in rows if r['status'] == 'complete')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

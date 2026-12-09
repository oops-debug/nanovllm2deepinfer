"""Compare round robin and quota routing on two real inference replicas."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from random import Random
from time import perf_counter


def assign(requests, replicas, policy):
    queues = [[] for _ in range(replicas)]
    costs = [0] * replicas
    for request in requests:
        request_id, prompt, output = request
        rank = request_id % replicas if policy == 'round-robin' else min(
            range(replicas), key=lambda i: (costs[i], len(queues[i]), i))
        queues[rank].append(request)
        costs[rank] += len(prompt) * (len(prompt) + output) + output * output
    return queues, costs


def serve(rank, batch, model, barrier, controller, port):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    os.environ['NANOVLLM_RENDEZVOUS'] = f'tcp://127.0.0.1:{port + rank}'
    from nanovllm import LLM, SamplingParams

    engine = LLM(model, enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
                 max_num_seqs=8, gpu_memory_utilization=.53)
    engine.generate([[1] * 64], SamplingParams(temperature=0., max_tokens=3, ignore_eos=True), use_tqdm=False)
    barrier.wait(timeout=90)
    started = perf_counter()
    completed = {}
    for request_id, prompt, output in batch:
        result, = engine.generate([prompt], SamplingParams(temperature=0., max_tokens=output, ignore_eos=True), use_tqdm=False)
        assert len(result['token_ids']) == output
        completed[request_id] = result['token_ids']
    controller.put(dict(rank=rank, wall_s=perf_counter()-started, outputs=completed))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    rng = Random(6300)
    requests = [(i, [rng.randrange(10_000) for _ in range(n)], 16)
                for i, n in enumerate((1536, 64, 1024, 128, 1536, 64, 1024, 128))]
    data = {}
    context = mp.get_context('spawn')
    for i, policy in enumerate(('round-robin', 'quota')):
        batches, quota = assign(requests, 2, policy)
        barrier = context.Barrier(2)
        reports = context.Queue()
        workers = [context.Process(target=serve, args=(rank, batch, args.model, barrier, reports, 24830 + i * 2))
                   for rank, batch in enumerate(batches)]
        for worker in workers:
            worker.start()
        try:
            rows = sorted((reports.get(timeout=180) for _ in workers), key=lambda x: x['rank'])
            for worker in workers:
                worker.join(timeout=30)
                if worker.exitcode != 0:
                    raise RuntimeError(f'worker exited with {worker.exitcode}')
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        data[policy] = dict(quota=quota, ranks=rows)
    direct = {int(k): v for row in data['round-robin']['ranks'] for k, v in row['outputs'].items()}
    placed = {int(k): v for row in data['quota']['ranks'] for k, v in row['outputs'].items()}
    assert direct == placed and len(direct) == len(requests)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

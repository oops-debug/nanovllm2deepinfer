"""Exercise mixed and isolated request streams under eager DP consensus."""

import argparse
import json
import os
from pathlib import Path

import torch.distributed as dist

from nanovllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--size', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    engine = LLM(args.model, enforce_eager=True, expert_parallel_size=args.size, max_model_len=512,
                 max_num_seqs=8, max_num_batched_tokens=1024, gpu_memory_utilization=.53,
                 prefill_attempt_interval=2, prefill_any_attempt_interval=3)
    rank = int(os.environ['RANK'])
    results = {}
    for case in ('isolated', 'mixed'):
        engine.step_records.clear()
        schedule = {0: [([rank + 1] * 12, 6)], 1: [([rank + 2] * 40, 4)]} if rank == 0 else {}
        if case == 'mixed' and rank:
            schedule = {0: [([rank + 1] * (16 + rank), 10)]}
        completed = []
        for step in range(30):
            for prompt, length in schedule.get(step, []):
                engine.add_request(prompt, SamplingParams(temperature=0., ignore_eos=True, max_tokens=length))
            if engine.is_finished():
                break
            outputs, _ = engine.step()
            completed.extend(list(result.token_ids) for result in outputs)
        else:
            raise RuntimeError(f'{case} did not finish')
        assert sorted(map(len, completed)) == sorted(length for batch in schedule.values() for _, length in batch)
        trace = [(r.is_prefill, r.step_kind, r.vote_us) for r in engine.step_records]
        all_traces = [None] * args.size
        dist.all_gather_object(all_traces, [prefill for prefill, _, _ in trace])
        assert all(other == all_traces[0] for other in all_traces)
        assert not engine.scheduler.block_manager.used_block_ids
        results[case] = dict(trace=trace, continuations=completed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'rank-{rank}.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

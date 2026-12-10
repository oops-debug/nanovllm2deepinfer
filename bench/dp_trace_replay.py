"""Replay captured replica admissions step-by-step on the opposite A100."""

import argparse
import json
import os
from pathlib import Path

from bench.dp_balance_live import batch_signature, make_engine, make_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--source-rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from nanovllm import LLM, SamplingParams
    import torch

    jobs = make_requests()
    source = args.source_rank
    trace = json.loads((args.trace_dir / f'rank-{source}.json').read_text(encoding='utf-8'))
    trials = json.loads((args.trace_dir / 'live.json').read_text(encoding='utf-8'))
    groups = [[] for _ in trials]
    for step in trace:
        groups[step['trial']].append(step)
    engine = make_engine(LLM, args.model)
    engine.generate([[1] * 64], SamplingParams(temperature=0., max_tokens=4, ignore_eos=True), use_tqdm=False)
    engine.step_records.clear()
    engine.request_records.clear()
    report = []
    for trial, steps in zip(trials, groups, strict=True):
        active = {}
        outputs = {}
        for index, step in enumerate(steps):
            assert step['reset'] == (not active)
            if step['reset']:
                engine.scheduler.block_manager.clear_prefix_cache()
            for request in step['admissions']:
                _, prompt, count = jobs[request]
                seq = engine.add_request(prompt, SamplingParams(temperature=0., max_tokens=count, ignore_eos=True))
                active[seq] = request
            completed, _ = engine.step()
            signature = batch_signature(engine.step_records, active)
            assert signature == step['batches'], (trial['policy'], index, signature, step['batches'])
            for item in completed:
                request = active.pop(item.seq_id)
                outputs[request] = list(item.token_ids)
            engine.step_records.clear()
            engine.request_records.clear()
        assert not active and engine.is_finished() and not engine.scheduler.block_manager.used_block_ids
        expected = {r['id']: r['tokens'] for r in trial['requests'] if r['rank'] == source}
        assert outputs.keys() == expected.keys()
        report.append(dict(policy=trial['policy'], steps=len(steps), requests=len(outputs),
                           mismatches=[i for i in expected if outputs[i] != expected[i]], outputs=outputs))
    args.output.write_text(json.dumps(dict(source_rank=source, gpu_index=os.getenv('CUDA_VISIBLE_DEVICES'),
                                           gpu=torch.cuda.get_device_name(), trials=report), indent=2) + '\n', encoding='utf-8')
    assert all(not trial['mismatches'] for trial in report)


if __name__ == '__main__':
    main()

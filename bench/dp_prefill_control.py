"""Compare one request's first token under two recorded prefill cohorts."""

import argparse
import json
from pathlib import Path

from bench.dp_balance_live import make_engine, make_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--request', type=int, default=7)
    parser.add_argument('--trials', nargs=2, type=int, default=(1, 3))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from nanovllm import LLM, SamplingParams

    live = json.loads((args.trace_dir / 'live.json').read_text(encoding='utf-8'))
    traces = [json.loads((args.trace_dir / f'rank-{rank}.json').read_text(encoding='utf-8')) for rank in range(2)]
    jobs = make_requests()
    engine = make_engine(LLM, args.model)
    sampling = SamplingParams(temperature=0., max_tokens=1, ignore_eos=True)
    results = []
    for trial in args.trials:
        row, = [r for r in live[trial]['requests'] if r['id'] == args.request]
        batch, = [b for step in traces[row['rank']] if step['trial'] == trial for b in step['batches']
                  if b['prefill'] and args.request in b['requests']]
        cohort = batch['requests']
        prompts = [jobs[i][1] for i in cohort]
        assert batch['tokens'] == sum(map(len, prompts)), 'control requires a complete uncached prefill'
        engine.scheduler.block_manager.clear_prefix_cache()
        outputs = engine.generate(prompts, sampling, use_tqdm=False)
        first = outputs[cohort.index(args.request)]['token_ids'][0]
        results.append(dict(trial=trial, policy=live[trial]['policy'], cohort=cohort, prompt_tokens=batch['tokens'],
                            first=first, original_first=row['tokens'][0]))
    args.output.write_text(json.dumps(dict(request=args.request, results=results), indent=2) + '\n', encoding='utf-8')
    assert all(r['first'] == r['original_first'] for r in results)
    assert results[0]['first'] != results[1]['first']


if __name__ == '__main__':
    main()

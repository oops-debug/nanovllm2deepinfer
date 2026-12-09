"""Locate first-token divergences before KV crosses the P/D transport."""

import argparse
import json
from pathlib import Path

from bench.pd_mixed import workload
from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_state import prefill_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--normal', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    def recorded(path):
        workers = json.loads(path.read_text())['workers']
        return {row['id']: row['tokens'][0] for worker in workers if worker['mode'] != 'prefill'
                for row in worker['rows']}

    normal, split = recorded(args.normal), recorded(args.split)
    jobs = workload()
    mismatched = [job for job in jobs if normal[job['id']] != split[job['id']]]
    if not mismatched:
        raise ValueError('expected first-token divergences in the input reports')
    engine = LLM(args.model, enforce_eager=True, max_model_len=2048, max_num_batched_tokens=4096,
                 max_num_seqs=16, gpu_memory_utilization=.53)
    params = SamplingParams(temperature=0., max_tokens=1, ignore_eos=True)
    results = []
    for job in mismatched:
        assert not job['long']
        cohort = [peer for peer in jobs if peer['group'] == job['group'] and peer['lane'] == job['lane']
                  and peer['offset'] == 0.]
        engine.scheduler.block_manager.clear_prefix_cache()
        batch = engine.generate([peer['prompt'] for peer in cohort], params, use_tqdm=False)
        batched = batch[cohort.index(job)]['token_ids'][0]
        single, _ = prefill_request(engine, job['prompt'], params)
        assert batched == normal[job['id']] and single == split[job['id']]
        results.append(dict(id=job['id'], batch=len(cohort), batched=batched, single=single))
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()

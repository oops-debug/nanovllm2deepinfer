"""Run P→D in two one-GPU processes, and compare with ordinary generation."""

import argparse
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter, sleep

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_state import prefill_request, try_admit_completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=('prompt', 'completion', 'normal'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = Random(5600)
    prompts = [[rng.randint(0, 10000) for _ in range(length)] for length in (255, 256, 257, 513)]
    params = SamplingParams(temperature=0., max_tokens=12, ignore_eos=True)
    llm = LLM(args.model, enforce_eager=True, max_model_len=1024, max_num_batched_tokens=2048,
              max_num_seqs=8, gpu_memory_utilization=.53, stop_preempted_request=args.mode == 'completion')
    rows = []
    for i, prompt in enumerate(prompts):
        state_path = args.output / f'kv-{i}.pt'
        start = perf_counter()
        if args.mode == 'prompt':
            first, state = prefill_request(llm, prompt, params)
            prepared = perf_counter()
            temp = state_path.with_suffix('.tmp')
            torch.save(dict(first=first, state=state), temp)
            os.replace(temp, state_path)
            rows.append(dict(tokens=len(prompt), prefill_ms=(prepared-start)*1000,
                             publish_ms=(perf_counter()-prepared)*1000, bytes=state.nbytes))
        elif args.mode == 'completion':
            while not state_path.exists():
                if perf_counter() - start > 90:
                    raise TimeoutError(state_path)
                sleep(.002)
            start_import = perf_counter()
            packet = torch.load(state_path, weights_only=True)
            seq_id = try_admit_completion(llm, prompt, params, **packet)
            assert seq_id is not None
            torch.cuda.synchronize()
            imported = perf_counter()
            llm.step_records.clear()
            results = []
            while not llm.is_finished():
                outputs, _ = llm.step()
                results.extend((item.seq_id, list(item.token_ids)) for item in outputs)
            assert len(results) == 1 and results[0][0] == seq_id
            assert llm.step_records and all(not step.is_prefill for step in llm.step_records)
            assert not llm.scheduler.block_manager.used_block_ids
            rows.append(dict(tokens=len(prompt), output=results[0][1], import_ms=(imported-start_import)*1000,
                             decode_steps=len(llm.step_records)))
        else:
            result, = llm.generate([prompt], params, use_tqdm=False)
            rows.append(dict(tokens=len(prompt), output=result['token_ids']))
    (args.output / f'{args.mode}.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

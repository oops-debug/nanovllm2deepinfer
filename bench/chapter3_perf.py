"""Measure the V2-Lite decode and prefill experiments that the chapter plan names."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from bench.metrics import summarize_requests, summarize_steps
from bench.run import drive
from bench.workloads import Request
from nanovllm import LLM, SamplingParams


def make_engine(model, mode, args):
    return LLM(
        model,
        enforce_eager=True,
        mla_cache='latent',
        moe_backend='loop' if mode == 'latent' else 'grouped',
        fp8_attn=mode in ('fp8-attn', 'fp8'),
        fp8_mlp=mode in ('fp8-mlp', 'fp8'),
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.batch,
    )


def run_decode(args):
    engine = make_engine(args.model, args.mode, args)
    requests = [Request(args.prompt_len, args.output_len, temperature=0.) for _ in range(args.batch)]
    torch.cuda.synchronize()
    start = perf_counter()
    drive(engine, requests, seed=31337, num_steps=args.num_steps)
    torch.cuda.synchronize()
    duration = perf_counter() - start
    if args.num_steps is None and (
        not engine.is_finished() or len(engine.request_records) != args.batch
        or any(r.num_output_tokens != args.output_len for r in engine.request_records)
    ):
        raise RuntimeError('Decode did not finish the expected workload')
    return dict(mode=args.mode, experiment='decode', gpu=torch.cuda.get_device_name(), batch=args.batch,
                prompt_len=args.prompt_len, output_len=args.output_len, duration_s=duration,
                completed=engine.is_finished(),
                steps=summarize_steps(engine.step_records),
                requests=summarize_requests(engine.request_records, duration))


def run_prefill(args):
    engine = make_engine(args.model, args.mode, args)
    prompt = list(range(1, args.prompt_len + 1))
    torch.cuda.synchronize()
    if args.profile_prefill:
        torch.cuda.cudart().cudaProfilerStart()
    start = perf_counter()
    try:
        engine.generate([prompt], SamplingParams(temperature=0., max_tokens=1, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()
    finally:
        if args.profile_prefill:
            torch.cuda.cudart().cudaProfilerStop()
    duration = perf_counter() - start
    return dict(mode=args.mode, experiment='prefill', gpu=torch.cuda.get_device_name(), batch=1,
                prompt_len=args.prompt_len, output_len=1, duration_s=duration,
                steps=summarize_steps(engine.step_records),
                requests=summarize_requests(engine.request_records, duration))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=('latent', 'grouped', 'fp8-attn', 'fp8-mlp', 'fp8'), required=True)
    parser.add_argument('--experiment', choices=('decode', 'prefill'), required=True)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--prompt-len', type=int, default=256)
    parser.add_argument('--output-len', type=int, default=64)
    parser.add_argument('--num-steps', type=int, help='Optional decode step limit for partial runs')
    parser.add_argument('--profile-prefill', action='store_true', help='Bracket the measured prefill for Nsight Systems')
    parser.add_argument('--max-model-len', type=int, default=2048)
    parser.add_argument('--max-num-batched-tokens', type=int, default=8192)
    parser.add_argument('--gpu-memory-utilization', type=float, default=.53)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    if args.experiment == 'prefill':
        args.batch = 1
        args.max_model_len = max(args.max_model_len, args.prompt_len + 8)
        args.max_num_batched_tokens = max(args.max_num_batched_tokens, args.prompt_len)
        result = run_prefill(args)
    else:
        result = run_decode(args)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()

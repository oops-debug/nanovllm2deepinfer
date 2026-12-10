"""Run aligned V2-Lite request streams with DP attention and sharded experts."""

import argparse
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import torch.distributed as dist

from bench.metrics import summarize_steps
from nanovllm import LLM, SamplingParams
from nanovllm.layers.grouped_moe import GroupedExperts
from nanovllm.utils.context import get_context


def route_probe(engine, num_experts, route_steps):
    """Record global expert counts for the first decode steps on every rank."""
    modules = {module: name for name, module in engine.model_runner.model.named_modules()
               if isinstance(module, GroupedExperts)}
    histograms = {name: [] for name in modules.values()}
    if not modules or route_steps <= 0:
        return histograms, []

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world = engine.model_runner.config.expert_parallel_size
    local = num_experts // max(world, 1)
    start = rank * local

    def capture(module, inputs):
        if get_context().is_prefill or len(histograms[modules[module]]) >= route_steps:
            return
        indices = inputs[2]
        counts = torch.zeros(num_experts, dtype=torch.int64, device=indices.device)
        counts[start:start + local].scatter_add_(
            0, indices.flatten().to(torch.int64), torch.ones_like(indices.flatten(), dtype=torch.int64))
        histograms[modules[module]].append(counts.cpu())

    handles = [module.register_forward_pre_hook(capture) for module in modules]
    return histograms, handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--expert-parallel-size', type=int, default=1)
    parser.add_argument('--rank-offset', type=int, default=0, help='replay the request stream of one DP rank')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--output-len', type=int, default=33)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Compare first-token logits to an EP=1 run')
    parser.add_argument('--prompt-len', type=int, default=16)
    parser.add_argument('--route-steps', type=int, default=8, help='decode steps to record per MoE layer')
    args = parser.parse_args()
    engine = LLM(args.model, enforce_eager=True, mla_cache='latent', moe_backend='grouped',
                 expert_parallel_size=args.expert_parallel_size,
                 max_num_seqs=args.batch, max_model_len=512, max_num_batched_tokens=8192,
                 gpu_memory_utilization=.53)
    rank = int(os.environ.get('RANK', '0')) + args.rank_offset
    rng = Random(5100 + rank)
    prompts = [[rng.randint(0, 10000) for _ in range(args.prompt_len)] for _ in range(args.batch)]
    params = SamplingParams(temperature=0., max_tokens=args.output_len, ignore_eos=True)
    engine.generate(prompts[:8], SamplingParams(temperature=0., max_tokens=3, ignore_eos=True), use_tqdm=False)
    engine.step_records.clear()
    engine.request_records.clear()
    torch.cuda.synchronize()
    if args.expert_parallel_size > 1:
        dist.barrier()
    num_experts = engine.model_runner.config.hf_config.n_routed_experts
    histograms, handles = route_probe(engine, num_experts, args.route_steps)
    start = perf_counter()
    result = engine.generate(prompts, params, use_tqdm=False)
    torch.cuda.synchronize()
    duration = perf_counter() - start
    for handle in handles:
        handle.remove()
    routes = {name: [step.tolist() for step in steps] for name, steps in histograms.items()}
    outputs = [row['token_ids'] for row in result]
    assert len(outputs) == args.batch and all(len(row) == args.output_len for row in outputs)
    request_records = list(engine.request_records)
    assert len(request_records) == args.batch
    assert all(row.num_output_tokens == args.output_len and row.finish_reason == 'length'
               for row in request_records)
    assert not engine.scheduler.block_manager.used_block_ids
    measured_steps = summarize_steps(engine.step_records)
    captured = []
    hook = engine.model_runner.model.lm_head.register_forward_hook(
        lambda module, inputs, logits: captured.append(logits.detach().cpu()))
    try:
        engine.generate(prompts[:32], SamplingParams(temperature=0., max_tokens=1, ignore_eos=True), use_tqdm=False)
    finally:
        hook.remove()
    logits, = captured
    report = dict(rank=rank, size=args.expert_parallel_size, seed=5100 + rank,
                  batch=args.batch, prompt_len=args.prompt_len, output_len=args.output_len,
                  duration_s=duration,
                  blocks=engine.model_runner.kv_cache.size(2), output_tokens=args.batch * args.output_len,
                  steps=measured_steps, outputs=outputs, routes=routes)
    if args.reference and (rank == args.rank_offset or '{rank}' in str(args.reference)):
        reference_path = Path(str(args.reference).format(rank=rank))
        reference = torch.load(reference_path, weights_only=True).float().log_softmax(-1)
        candidate = logits.float().log_softmax(-1)
        kl = (reference.exp() * (reference - candidate)).sum(-1).clamp_min(0)
        report['kl'] = dict(rows=kl.numel(), mean=kl.mean().item(), max=kl.max().item(),
                            greedy_matches=int((reference.argmax(-1) == candidate.argmax(-1)).sum()))
        if kl.max().item() > .01 or report['kl']['greedy_matches'] != kl.numel():
            raise ValueError(f'EP first-token logits mismatch: {report["kl"]}')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.expert_parallel_size == 1 or args.reference:
        torch.save(logits, args.output / f'rank-{rank}-logits.pt')
    (args.output / f'rank-{rank}.json').write_text(json.dumps(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

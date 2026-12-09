"""Capture per-expert routing on real V2-Lite decode batches."""

import argparse
import json
import os
from pathlib import Path

import torch

from bench.run import drive
from bench.workloads import Request
from nanovllm import LLM
from nanovllm.layers.grouped_moe import GroupedExperts
from nanovllm.utils.context import get_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--seed', type=int, default=5100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    rank = int(os.environ.get('PROBE_RANK', '0'))
    engine = LLM(args.model, enforce_eager=True, mla_cache='latent', moe_backend='grouped',
                 max_num_seqs=args.batch, max_model_len=512, max_num_batched_tokens=8192,
                 gpu_memory_utilization=.53)
    histograms = {}

    def capture(module, inputs):
        _, _, indices = inputs
        if not get_context().is_prefill:
            # Keep the probe asynchronous until the workload has drained.
            counts = torch.zeros(module.up.size(0), dtype=torch.int32, device=indices.device)
            counts.scatter_add_(0, indices.flatten(), torch.ones_like(indices.flatten(), dtype=counts.dtype))
            histograms[layer_names[module]].append(counts)

    layer_names = {module: name for name, module in engine.model_runner.model.named_modules()
                   if isinstance(module, GroupedExperts)}
    histograms = {name: [] for name in layer_names.values()}
    handles = [module.register_forward_pre_hook(capture) for module in layer_names]
    try:
        requests = [Request(16, 9, temperature=0.) for _ in range(args.batch)]
        drive(engine, requests, seed=args.seed + rank)
    finally:
        for handle in handles:
            handle.remove()
    if not layer_names or len(engine.request_records) != args.batch or any(
        r.num_output_tokens != 9 for r in engine.request_records
    ):
        raise RuntimeError('routing probe did not complete its full request batch')

    counts = {name: torch.stack(steps).cpu().tolist() for name, steps in histograms.items()}
    assert all(len(steps) == 8 and all(sum(step) == args.batch * 6 for step in steps) for steps in counts.values())
    result = dict(rank=rank, seed=args.seed + rank, batch=args.batch, gpu=torch.cuda.get_device_name(), routes=counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

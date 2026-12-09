"""Check the NCCL reference against a full real V2-Lite expert layer on each rank."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from nanovllm.layers.expert_parallel import expert_parallel_forward
from nanovllm.layers.grouped_moe import GroupedExperts
from nanovllm.models.deepseek_v2 import MLP


def load_experts(model, layer, start, stop, device):
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    config = json.loads((model / 'config.json').read_text())
    prefix = f'model.layers.{layer}.mlp.experts.'
    with ExitStack() as stack:
        shards = {}
        experts = []
        for expert_id in range(start, stop):
            with torch.device(device):
                expert = MLP(config['hidden_size'], config['moe_intermediate_size']).to(torch.bfloat16)
            for name, parameter in expert.named_parameters():
                key = f'{prefix}{expert_id}.{name}'
                shard = index[key]
                if shard not in shards:
                    shards[shard] = stack.enter_context(safe_open(model / shard, framework='pt', device='cpu'))
                parameter.copy_(shards[shard].get_tensor(key))
            experts.append(expert)
    return GroupedExperts(experts)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--profile', action='store_true', help='Capture one warmed full EP iteration')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    try:
        size = dist.get_world_size()
        config = json.loads((args.model / 'config.json').read_text())
        n_experts = config['n_routed_experts']
        n_local, remainder = divmod(n_experts, size)
        if remainder:
            raise ValueError('expert count must divide world size')
        layer = config['first_k_dense_replace']
        local = load_experts(args.model, layer, rank * n_local, (rank + 1) * n_local, device)
        full = load_experts(args.model, layer, 0, n_experts, device)
        torch.testing.assert_close(local.up, full.up[rank*n_local:(rank+1)*n_local], rtol=0, atol=0)
        torch.testing.assert_close(local.down, full.down[rank*n_local:(rank+1)*n_local], rtol=0, atol=0)
        torch.manual_seed(5100 + rank)
        x = torch.randn(256, config['hidden_size'], device=device, dtype=torch.bfloat16)
        scores = torch.rand(256, n_experts, device=device)
        weights, indices = scores.softmax(-1).topk(config['num_experts_per_tok'])
        for label, rows in [('full', len(x)), ('empty-source', 0 if rank == 0 else 17)]:
            expected = full(x[:rows], weights[:rows], indices[:rows])
            actual = expert_parallel_forward(x[:rows], weights[:rows], indices[:rows], local, n_local)
            torch.testing.assert_close(actual, expected, atol=.004, rtol=.02)
            error = (actual.float() - expected.float()).abs().max().item() if rows else 0.
            print(json.dumps(dict(rank=rank, case=label, rows=rows, max_abs=error)), flush=True)
        if args.profile:
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                with torch.cuda.nvtx.range('NCCL expert forward'):
                    expert_parallel_forward(x, weights, indices, local, n_local)
                    torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

"""Verify expert relocation using the first V2-Lite MoE layer's real weights."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from bench.ep_reference import load_experts
from nanovllm.engine.expert_placement import place_experts
from nanovllm.layers.expert_shuffle import shuffle_experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    try:
        world = dist.get_world_size()
        local = 64 // world
        capacity = local + 1
        loaded = load_experts(args.model, 1, rank * local, (rank + 1) * local, device)
        full = load_experts(args.model, 1, 0, 64, device)
        routing = [json.loads((args.routes / f'rank-{i}.json').read_text())['routes'] for i in range(8)]
        first_layer = next(iter(routing[0]))
        counts = sum(torch.tensor(r[first_layer]) for r in routing)[:, None]
        physical, _ = place_experts(counts, world * capacity, capacity)
        placement = physical[0].tolist()
        local_placement = placement[rank * capacity:(rank + 1) * capacity]
        reports = []
        for trial in range(4):
            torch.cuda.synchronize()
            dist.barrier()
            start = perf_counter()
            up = shuffle_experts(loaded.up, placement)
            down = shuffle_experts(loaded.down, placement)
            torch.cuda.synchronize()
            duration = perf_counter() - start
            torch.testing.assert_close(up, full.up[local_placement], atol=0, rtol=0)
            torch.testing.assert_close(down, full.down[local_placement], atol=0, rtol=0)
            reports.append(duration)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'rank-{rank}.json').write_text(json.dumps(dict(
            rank=rank, placement=local_placement, seconds=reports, up_and_down_match=True)) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

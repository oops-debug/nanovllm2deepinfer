"""Verify expert relocation using the first V2-Lite MoE layer's real weights."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from bench.ep_reference import load_experts
from nanovllm.engine.expert_placement import physical_routes, place_experts, replica_slots
from nanovllm.layers.expert_parallel import expert_parallel_forward
from nanovllm.layers.expert_shuffle import shuffle_experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live-forward', action='store_true')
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
            dist.barrier(device_ids=[rank])
            start = perf_counter()
            up = shuffle_experts(loaded.up, placement)
            down = shuffle_experts(loaded.down, placement)
            torch.cuda.synchronize()
            duration = perf_counter() - start
            torch.testing.assert_close(up, full.up[local_placement], atol=0, rtol=0)
            torch.testing.assert_close(down, full.down[local_placement], atol=0, rtol=0)
            reports.append(duration)
        live = None
        if args.live_forward:
            # The grouped kernel operates on physical slots after migration.
            migrated = loaded
            old_up, old_down = migrated.up, migrated.down
            slots = replica_slots(placement, 64, device)
            seed = torch.Generator(device=device).manual_seed(5410 + rank)
            x = torch.randn((256, up.size(-1)), device=device, dtype=up.dtype, generator=seed)
            weights, logical = torch.randn((256, 64), device=device, generator=seed).softmax(-1).topk(6)
            reference = full(x, weights, logical)
            counts = torch.bincount(logical.flatten(), minlength=64)
            counts_by_rank = torch.empty(world * 64, dtype=counts.dtype, device=device)
            dist.all_gather_into_tensor(counts_by_rank, counts)
            offsets = counts_by_rank.view(world, 64)[:rank].sum(0)
            physical = physical_routes(logical, slots, offsets)
            assert torch.equal(torch.tensor(placement, device=device)[physical], logical)
            by_slot = torch.bincount(physical.flatten(), minlength=len(placement))
            dist.all_reduce(by_slot)
            for expert, n in enumerate(counts_by_rank.view(world, 64).sum(0).tolist()):
                loads = by_slot[slots[expert][slots[expert] >= 0]].tolist()
                assert sum(loads) == n and max(loads) - min(loads) <= 1
            timings = {}
            for label, params in [('contiguous', (old_up, old_down, logical, local)),
                                  ('rebalanced', (torch.nn.Parameter(up, requires_grad=False),
                                                   torch.nn.Parameter(down, requires_grad=False), physical, capacity))]:
                migrated.up, migrated.down, routes, width = params
                values = []
                for trial in range(4):
                    dist.barrier(device_ids=[rank])
                    torch.cuda.synchronize()
                    start = perf_counter()
                    result = expert_parallel_forward(x, weights, routes, migrated, width)
                    torch.cuda.synchronize()
                    values.append(perf_counter() - start)
                    torch.testing.assert_close(result, reference, atol=0, rtol=0)
                timings[label] = values[1:]
            live = dict(seconds=timings, max_abs=0., physical_loads=by_slot.tolist())
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'rank-{rank}.json').write_text(json.dumps(dict(
            rank=rank, placement=local_placement, seconds=reports, up_and_down_match=True, live=live)) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

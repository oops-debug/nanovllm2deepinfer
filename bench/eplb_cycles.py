"""Repeat EPLB placement, NCCL weight shuffle, and routed forward on real experts."""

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
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=3)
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
        seed = torch.Generator(device=device).manual_seed(5450 + rank)
        reports = []
        for cycle in range(args.cycles):
            # Each cycle changes the hotspot set. Counts are global across ranks.
            counts = torch.randint(1, 30, (1, 64), device=device, generator=seed)
            counts[:, (cycle * 7) % 64:((cycle * 7) % 64) + 8] *= 4
            all_counts = torch.empty((world, 1, 64), dtype=counts.dtype, device=device)
            dist.all_gather_into_tensor(all_counts, counts.unsqueeze(0))
            physical, copies = place_experts(all_counts.sum(0).unsqueeze(0), world * capacity, capacity)
            placement = physical[0].tolist()
            slots = replica_slots(placement, 64, device)
            local_placement = placement[rank * capacity:(rank + 1) * capacity]
            dist.barrier(device_ids=[rank])
            torch.cuda.synchronize()
            start = perf_counter()
            up = shuffle_experts(loaded.up, placement)
            down = shuffle_experts(loaded.down, placement)
            torch.cuda.synchronize()
            shuffle_ms = (perf_counter() - start) * 1000
            migrated = type(loaded).__new__(type(loaded))
            torch.nn.Module.__init__(migrated)
            migrated.up = torch.nn.Parameter(up, requires_grad=False)
            migrated.down = torch.nn.Parameter(down, requires_grad=False)
            # Identical logical routes are used on each rank, so the global reference is exact.
            x = torch.randn((256, up.size(-1)), device=device, dtype=up.dtype, generator=seed)
            weights, logical = torch.randn((256, 64), device=device, generator=seed).softmax(-1).topk(6)
            reference = full(x, weights, logical)
            counts_local = torch.bincount(logical.flatten(), minlength=64)
            all_route_counts = torch.empty((world, 64), dtype=counts_local.dtype, device=device)
            dist.all_gather_into_tensor(all_route_counts, counts_local)
            offsets = all_route_counts[:rank].sum(0)
            physical_routes_for_rank = physical_routes(logical, slots, offsets)
            dist.barrier(device_ids=[rank])
            torch.cuda.synchronize()
            start = perf_counter()
            result = expert_parallel_forward(x, weights, physical_routes_for_rank, migrated, capacity)
            torch.cuda.synchronize()
            forward_ms = (perf_counter() - start) * 1000
            torch.testing.assert_close(result, reference, atol=0, rtol=0)
            max_abs = (result.float() - reference.float()).abs().max().item()
            loads = torch.bincount(physical_routes_for_rank.flatten(), minlength=world * capacity)
            dist.all_reduce(loads)
            reports.append(dict(cycle=cycle, rank=rank, local_placement=local_placement,
                                copies=copies[0].tolist(), shuffle_ms=shuffle_ms,
                                forward_ms=forward_ms, max_abs=max_abs,
                                max_min_physical_load=int(loads.max() - loads[loads > 0].min())))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'rank-{rank}.json').write_text(json.dumps(reports, indent=2) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

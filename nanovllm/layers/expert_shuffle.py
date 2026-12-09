"""Move fixed-size expert tensors between NCCL ranks."""

import torch
import torch.distributed as dist


def shuffle_experts(weights, placement, group=None):
    """Copy logical experts from their original contiguous shards into physical slots."""
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    local = len(weights)
    capacity = len(placement) // world
    if not capacity or capacity * world != len(placement) or any(
        not 0 <= expert < local * world for expert in placement
    ):
        raise ValueError('invalid expert placement')
    targets = [placement[i:i + capacity] for i in range(0, len(placement), capacity)]
    send = [[expert % local for expert in row if expert // local == rank] for row in targets]
    recv = [[i for i, expert in enumerate(targets[rank]) if expert // local == source]
            for source in range(world)]
    packed = weights[[expert for row in send for expert in row]].contiguous()
    received = torch.empty((capacity, *weights.shape[1:]), dtype=weights.dtype, device=weights.device)
    dist.all_to_all_single(received, packed, [len(row) for row in recv], [len(row) for row in send], group=group)
    result = torch.empty_like(received)
    result[[i for row in recv for i in row]] = received
    return result

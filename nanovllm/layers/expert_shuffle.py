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


def shuffle_replicated_experts(weights, old_placement, new_placement, group=None):
    """Relocate or replicate weights from the current layout to the next one."""
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    old_placement = torch.as_tensor(old_placement, device=weights.device, dtype=torch.long)
    new_placement = torch.as_tensor(new_placement, device=weights.device, dtype=torch.long)
    old_capacity = len(weights)
    if old_placement.numel() != old_capacity * world or new_placement.numel() % world:
        raise ValueError('placement size does not match expert shard sizes')
    if old_placement.numel() == 0 or new_placement.numel() == 0 or (old_placement < 0).any() or (new_placement < 0).any():
        raise ValueError('physical placements must be nonempty and nonnegative')
    new_capacity = new_placement.numel() // world
    experts = int(torch.maximum(old_placement.max(), new_placement.max()).item()) + 1
    source = torch.full((experts,), -1, device=weights.device, dtype=torch.long)
    for slot, logical in enumerate(old_placement.tolist()):
        if source[logical] < 0:
            source[logical] = slot
    if (source < 0).any():
        raise ValueError('old placement must contain every logical expert')

    next_shard = new_placement[rank * new_capacity:(rank + 1) * new_capacity]
    source_slots = source[next_shard]
    send_indices = []
    send_counts = []
    recv_positions = []
    recv_counts = []
    for peer in range(world):
        send = [int(slot % old_capacity) for slot in source[new_placement[peer * new_capacity:(peer + 1) * new_capacity]].tolist()
                if int(slot // old_capacity) == rank]
        receive = [i for i, slot in enumerate(source_slots.tolist()) if int(slot // old_capacity) == peer]
        send_indices.extend(send)
        send_counts.append(len(send))
        recv_positions.extend(receive)
        recv_counts.append(len(receive))
    packed = weights[torch.tensor(send_indices, device=weights.device, dtype=torch.long)].contiguous()
    received = weights.new_empty((sum(recv_counts), *weights.shape[1:]))
    dist.all_to_all_single(received, packed, recv_counts, send_counts, group=group)
    result = weights.new_empty((new_capacity, *weights.shape[1:]))
    result[torch.tensor(recv_positions, device=weights.device, dtype=torch.long)] = received
    return result

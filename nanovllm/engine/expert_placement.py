"""Peak-load placement and deterministic replica routing for expert parallelism."""

import torch


def place_experts(counts, physical_experts, local_experts):
    _, layers, experts = counts.shape
    if physical_experts < experts or local_experts < 1 or physical_experts % local_experts:
        raise ValueError('physical slots must cover all experts and divide evenly across ranks')
    ranks = physical_experts // local_experts
    copies = torch.ones((layers, experts), dtype=torch.int32, device=counts.device)
    logical = torch.arange(experts, device=counts.device).expand(layers, -1)
    slots = [logical]
    layer_ids = torch.arange(layers, device=counts.device)
    for _ in range(physical_experts - experts):
        rates = (counts + logical * 1e-4) / copies
        peak, hottest = rates.max(dim=-1, keepdim=True)
        scores = peak.expand_as(rates).clone()
        rates.scatter_(-1, hottest, (counts / (copies + 1)).gather(-1, hottest))
        scores.scatter_(-1, hottest, rates.amax(-1, keepdim=True))
        chosen = scores.sum(0).argmin(-1)
        copies[layer_ids, chosen] += 1
        slots.append(chosen[:, None])

    physical = torch.cat(slots, dim=-1)
    if local_experts > 1:
        weights = counts.sum(0, dtype=torch.float32) / copies
        order = weights.gather(-1, physical).argsort(descending=True, stable=True)
        vectors = counts.permute(1, 2, 0).float() / copies[..., None]
        loads = vectors.new_zeros((layers, ranks, counts.size(0)))
        peaks = vectors.new_zeros((layers, counts.size(0)))
        occupied = torch.zeros_like(physical[:, :ranks])
        placement = torch.empty_like(physical)
        for slot in order.unbind(dim=1):
            vector = vectors[layer_ids, physical[layer_ids, slot]]
            candidates = loads + vector[:, None]
            objective = candidates.maximum(peaks[:, None]).sum(-1)
            rank = objective.masked_fill(occupied == local_experts, torch.inf).argmin(-1)
            placement[layer_ids, rank * local_experts + occupied[layer_ids, rank]] = physical[layer_ids, slot]
            occupied[layer_ids, rank] += 1
            loads[layer_ids, rank] = candidates[layer_ids, rank]
            peaks = peaks.maximum(loads[layer_ids, rank])
        physical = placement
    return physical, copies


def physical_routes(indices, replicas, offsets):
    """Round-robin logical routes across replicas with a per-rank occurrence offset."""
    flat = indices.flatten()
    order = flat.argsort(stable=True)
    logical = flat[order]
    boundaries = torch.searchsorted(logical, torch.arange(len(replicas), device=flat.device))
    ordinals = torch.arange(len(flat), device=flat.device) - boundaries[logical] + offsets[logical]
    selected = replicas[logical, ordinals % (replicas[logical] >= 0).sum(-1)]
    physical = torch.empty_like(flat)
    physical[order] = selected
    return physical.view_as(indices)


def replica_slots(placement, logical_experts, device):
    slots = [[] for _ in range(logical_experts)]
    for physical, logical in enumerate(placement):
        slots[logical].append(physical)
    if any(not row for row in slots):
        raise ValueError('every logical expert needs a physical slot')
    width = max(map(len, slots))
    return torch.tensor([row + [-1] * (width - len(row)) for row in slots], device=device)

"""Variable-size NCCL reference for expert dispatch and return."""

import torch
import torch.distributed as dist


def expert_parallel_forward(x, weights, indices, local_experts, num_local_experts, group=None):
    """Run a contiguous shard of experts and restore the originating token order."""
    if dist.get_world_size(group) == 1:
        return local_experts(x, weights, indices)

    experts = indices.flatten()
    order = experts.argsort(stable=True)
    destination = experts[order] // num_local_experts
    boundaries = torch.arange(dist.get_world_size(group) + 1, device=x.device, dtype=destination.dtype)
    offsets = torch.searchsorted(destination, boundaries)
    send_counts = offsets.diff()
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    send, recv = send_counts.tolist(), recv_counts.tolist()

    packed = x[order // indices.size(1)].contiguous()
    packed_experts = (experts[order] % num_local_experts).contiguous()
    received = x.new_empty((sum(recv), x.size(1)))
    received_experts = experts.new_empty(sum(recv))
    dist.all_to_all_single(received, packed, recv, send, group=group)
    dist.all_to_all_single(received_experts, packed_experts, recv, send, group=group)
    result = (local_experts(received, weights.new_ones((sum(recv), 1)), received_experts[:, None])
              if sum(recv) else received)
    returned = torch.empty_like(packed)
    dist.all_to_all_single(returned, result.contiguous(), send, recv, group=group)
    restored = torch.empty_like(returned)
    restored[order] = returned
    return (restored.view(*indices.shape, x.size(1)).float() * weights[..., None]).sum(1).to(x.dtype)

"""Measure mirrored context-parallel causal attention on one NVLink node."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from flash_attn import flash_attn_func


def mirror_order(length, size, device):
    chunk = length // (2 * size)
    positions = torch.arange(length, device=device).view(2 * size, chunk)
    return torch.cat((positions[:size], positions[size:].flip(0)), dim=1)


def launch_gather(shard):
    size = dist.get_world_size()
    full = shard.new_empty((size * len(shard), *shard.shape[1:]))
    handle = dist.all_gather_into_tensor(full, shard, async_op=True)

    def wait():
        handle.wait()
        return full

    return wait


def run(length, repeats):
    rank, size = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    if length % (2 * size):
        raise ValueError('prompt length must be aligned to twice the CP size')
    torch.manual_seed(5500)
    hidden = torch.randn(length, 3, 4, 128, device=device, dtype=torch.bfloat16)
    order = mirror_order(length, size, device)
    shard_ids = order[rank]
    reverse = order.flatten().argsort()
    work = (order + 1).sum(-1)
    assert (work == work[0]).all()
    piece = length // (2 * size)
    all_q, all_k, all_v = hidden.unbind(dim=1)
    expected = flash_attn_func(all_q[None].contiguous(), all_k[None].contiguous(),
                               all_v[None].contiguous(), causal=True)[0, shard_ids]
    times = []
    for trial in range(repeats + 1):
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize()
        start = perf_counter()
        if size == 1:
            output = flash_attn_func(all_q[None].contiguous(), all_k[None].contiguous(),
                                    all_v[None].contiguous(), causal=True)[0]
        else:
            wait = launch_gather(hidden[shard_ids, 1:].contiguous())
            q = all_q[shard_ids].contiguous()
            gathered = wait()[reverse]
            k, v = (x.contiguous() for x in gathered.unbind(dim=1))
            output = torch.cat([
                flash_attn_func(q[None, i * piece:(i + 1) * piece], k[None, :end], v[None, :end], causal=True)[0]
                for i, end in enumerate(((rank + 1) * piece, (2 * size - rank) * piece))
            ])
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
        torch.testing.assert_close(output, expected, atol=.004, rtol=.02)
    error = (output.float() - expected.float()).abs().max().item()
    return dict(rank=rank, size=size, length=length, seconds=times[1:], max_abs=error,
                causal_pairs=int(work[rank]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length', type=int, default=65536)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    try:
        report = run(args.length, args.repeats)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'rank-{report["rank"]}.json').write_text(json.dumps(report) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

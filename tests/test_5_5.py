import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bench.cp_attention import launch_gather, mirror_order
from nanovllm.layers.v41_yoco import compact_boundary, consumer_rows


@pytest.mark.parametrize('cp_size', [1, 2, 4, 8])
def test_mirror_order_balances_causal_work_and_aligns(cp_size):
    length = 64 * cp_size
    assert length % (2 * cp_size) == 0
    order = mirror_order(length, cp_size, torch.device('cpu'))
    work = (order + 1).sum(-1)
    assert torch.equal(work, work[:1].expand_as(work))
    assert torch.equal(order.flatten().sort().values, torch.arange(length))


def _cp_yoco_worker(rank, world, port):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    try:
        device = torch.device('cuda', rank)
        torch.manual_seed(5505)
        chunks = [(0, 529, 529), (0, 40, 1024), (67, 60, 127)]
        total = sum(length for _, length, _ in chunks)
        pad = (-total) % (2 * world)
        hidden = torch.randn(total + pad, 64, device=device, dtype=torch.bfloat16)
        residual = hidden.reshape(-1, 4, 16)
        order = mirror_order(total + pad, world, device)
        reverse = order.flatten().argsort()
        shard_hidden = launch_gather(hidden[order[rank]].contiguous())()[reverse][:total]
        shard_res = launch_gather(residual[order[rank]].contiguous())()[reverse][:total]
        torch.testing.assert_close(shard_hidden, hidden[:total], rtol=0, atol=0)
        rows = consumer_rows(chunks, 140, device)
        compact, compact_res = compact_boundary(shard_hidden, shard_res, rows)
        ref_compact, ref_res = compact_boundary(hidden[:total], residual[:total], rows)
        torch.testing.assert_close(compact, ref_compact, rtol=0, atol=0)
        torch.testing.assert_close(compact_res, ref_res, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_cp_all_gather_reverse_and_yoco_boundary_on_two_gpus():
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 GPUs')
    mp.spawn(_cp_yoco_worker, args=(2, 24972), nprocs=2, join=True)

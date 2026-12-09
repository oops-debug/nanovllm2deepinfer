import pytest

from nanovllm.engine.parallel_groups import even_average_blocks, process_groups


def test_deepinfer_layout_dp3_cp2_ep3():
    groups = process_groups(3, 3, 2)
    assert groups['world'] == [[0, 1, 2, 3, 4, 5]]
    assert groups['local'] == groups['enp'] == [[0], [1], [2], [3], [4], [5]]
    assert groups['dp'] == [[0, 2, 4], [1, 3, 5]]
    assert groups['cp'] == [[0, 1], [2, 3], [4, 5]]
    assert groups['ep'] == groups['ep_in_dp'] == [[0, 1, 2], [3, 4, 5]]


def test_invalid_expert_group_size():
    with pytest.raises(ValueError):
        process_groups(3, 4, 2)


def test_block_average_is_rounded_after_reduction():
    assert even_average_blocks(sum([7, 7, 10]), 3) == 8


def _ep_identity_worker(rank, world, port):
    import os
    import torch
    import torch.distributed as dist
    from nanovllm.layers.expert_parallel import expert_parallel_forward

    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    try:
        device = torch.device('cuda', rank)
        torch.manual_seed(5101 + rank)
        x = torch.randn(16, 8, device=device, dtype=torch.bfloat16)
        indices = torch.randint(0, 8, (16, 2), device=device)
        weights = torch.full((16, 2), 0.5, device=device, dtype=torch.float32)
        identity = lambda inp, w, idx: inp
        out = expert_parallel_forward(x, weights, indices, identity, 4)
        torch.testing.assert_close(out, x, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_dispatch_combine_identity_on_two_gpus():
    import torch
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 GPUs')
    mp.spawn(_ep_identity_worker, args=(2, 24971), nprocs=2, join=True)

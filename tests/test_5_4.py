import importlib.util
from pathlib import Path

import pytest
import torch

from nanovllm.engine.expert_placement import place_experts, physical_routes, replica_slots

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / 'reference/DeepInfer/deepinfer/model_executor/eplb/policy.py'


def _policy():
    if not POLICY.exists():
        pytest.skip('DeepInfer reference policy is not checked out')
    spec = importlib.util.spec_from_file_location('pinned_eplb', POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_policy_matches_deepinfer_on_random_loads():
    pinned = _policy()
    generator = torch.Generator().manual_seed(5401)
    for case in range(100):
        counts = torch.randint(0, 100, (5, 3, 16), generator=generator)
        local = 4 if case % 2 else 5
        expected, _, copies = pinned.rebalance_experts_global(counts, local * 4, local)
        actual, actual_copies = place_experts(counts, local * 4, local)
        torch.testing.assert_close(actual.to(expected.dtype), expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_copies, copies, rtol=0, atol=0)


@pytest.mark.parametrize('physical', [64, 72, 96])
def test_every_expert_has_a_slot_and_each_rank_is_full(physical):
    torch.manual_seed(5402)
    counts = torch.randint(0, 100, (4, 3, 64))
    placement, copies = place_experts(counts, physical, physical // 8)
    assert placement.shape == (3, physical)
    assert int(copies.min()) >= 1 and int(copies[0].sum()) == physical
    layout = placement[0].tolist()
    assert set(layout) == set(range(64))
    for rank in range(8):
        shard = layout[rank * (physical // 8):(rank + 1) * (physical // 8)]
        assert len(shard) == physical // 8


def test_placement_is_deterministic():
    torch.manual_seed(5403)
    counts = torch.randint(0, 100, (4, 2, 16))
    first, first_copies = place_experts(counts, 24, 3)
    second, second_copies = place_experts(counts, 24, 3)
    assert torch.equal(first, second)
    assert torch.equal(first_copies, second_copies)


def test_physical_routes_visit_every_replica():
    replicas = torch.tensor([[0, 1, 2], [3, -1, -1]])
    indices = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]])
    offsets = torch.zeros(2, dtype=torch.long)
    physical = physical_routes(indices, replicas, offsets)
    for logical in range(2):
        seen = set(physical[indices == logical].tolist())
        expected = set(replicas[logical][replicas[logical] >= 0].tolist())
        assert seen == expected


def test_replica_slots_cover_every_logical_expert():
    placement = torch.arange(24) % 8
    slots = replica_slots(placement, 8, torch.device('cpu'))
    assert slots.shape[0] == 8
    for logical in range(8):
        row = slots[logical][slots[logical] >= 0]
        assert set(row.tolist()) == set(range(logical, 24, 8))

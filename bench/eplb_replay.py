"""Replay real routing counts through the EPLB placement policy."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from nanovllm.engine.expert_placement import place_experts


def imbalance(counts, placements, local):
    copies = torch.zeros_like(counts[0]).scatter_add_(-1, placements, torch.ones_like(placements))
    loads = (counts / copies).gather(-1, placements.expand(len(counts), -1, -1))
    loads = loads.reshape(*loads.shape[:2], -1, local).sum(-1)
    return (loads.amax(-1) / loads.mean(-1)).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--routes', type=Path, required=True)
    ap.add_argument('--deepinfer-policy', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location('pinned_eplb', args.deepinfer_policy)
    pinned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinned)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(5400)
    for case in range(100):
        counts = torch.randint(0, 100, (5, 3, 16), generator=generator)
        local = 4 if case % 2 else 5
        expected, _, copies = pinned.rebalance_experts_global(counts, local * 4, local)
        actual, actual_copies = place_experts(counts, local * 4, local)
        torch.testing.assert_close(actual.to(expected.dtype), expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_copies, copies, rtol=0, atol=0)
    ranks = [json.loads((args.routes / f'rank-{i}.json').read_text())['routes'] for i in range(8)]
    counts = sum(torch.tensor(list(rank.values())) for rank in ranks).transpose(0, 1)
    identity = torch.arange(64).expand(counts.size(1), -1)
    amplified = counts.clone()
    amplified[..., :8] *= 4
    reports = {}
    for label, load in [('original', counts), ('amplified', amplified)]:
        plan, _ = place_experts(load[:4], 64, 8)
        redundant, _ = place_experts(load[:4], 72, 9)
        reports[label] = dict(before=imbalance(load, identity, 8), permuted=imbalance(load, plan, 8),
                              replicated=imbalance(load, redundant, 9), trained_steps=4)
    args.output.write_text(json.dumps(dict(parity_cases=100, replay=reports), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

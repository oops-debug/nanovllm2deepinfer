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


def summarize(values):
    flat = [value for layer in values for value in layer]
    return dict(mean=sum(flat) / len(flat), max=max(flat))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--routes', type=Path, required=True)
    ap.add_argument('--deepinfer-policy', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--train-steps', type=int, default=4)
    ap.add_argument('--eval-steps', type=int, default=4)
    ap.add_argument('--extra', type=int, nargs='+', default=[0, 8, 16, 32, 64, 128])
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
    if counts.size(0) < args.train_steps + args.eval_steps:
        raise ValueError('route capture is shorter than the requested train + eval window')
    train = counts[:args.train_steps]
    evaluate = counts[args.train_steps:args.train_steps + args.eval_steps]
    identity = torch.arange(64).expand(evaluate.size(1), -1)
    amplified_train = train.clone()
    amplified_train[..., :8] *= 4
    amplified_eval = evaluate.clone()
    amplified_eval[..., :8] *= 4
    reports = {}
    for label, load, fit in [('original', evaluate, train), ('amplified', amplified_eval, amplified_train)]:
        reports[label] = dict(
            before=imbalance(load, identity, 8),
            trained_steps=args.train_steps,
            eval_steps=args.eval_steps,
        )
        planned = {}
        for label_plan, physical in [('permuted', 64), ('replicated', 72)]:
            placement, _ = place_experts(fit, physical, physical // 8)
            planned[label_plan] = imbalance(load, placement, physical // 8)
            reports[label][label_plan] = planned[label_plan]
        reports[label]['sweep'] = []
        for extra in args.extra:
            physical = 64 + extra
            if physical % 8:
                continue
            placement, copies = place_experts(fit, physical, physical // 8)
            values = imbalance(load, placement, physical // 8)
            summary = summarize(values)
            reports[label]['sweep'].append(dict(
                extra=extra, physical=physical, local=physical // 8,
                mean=summary['mean'], max=summary['max'],
                replicas=int(copies.max()),
            ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(parity_cases=100, train_steps=args.train_steps,
                                           eval_steps=args.eval_steps, replay=reports), indent=2) + '\n',
                            encoding='utf-8')


if __name__ == '__main__':
    main()

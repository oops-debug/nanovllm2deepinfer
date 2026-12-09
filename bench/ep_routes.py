"""Summarize per-expert routing counts across DP/EP ranks."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='directory of dp_ep rank-*.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ranks = [json.loads(path.read_text(encoding='utf-8')) for path in sorted(args.input.glob('rank-*.json'))]
    if not ranks:
        raise ValueError('no rank reports found')
    layers = sorted(set.intersection(*(set(rank['routes']) for rank in ranks)))
    if not layers:
        raise ValueError('rank reports contain no routing histograms')
    summary = dict(ranks=[rank['rank'] for rank in ranks], layers={}, steps=None)
    totals = []
    for layer in layers:
        steps = min(len(rank['routes'][layer]) for rank in ranks)
        per_step = []
        for step in range(steps):
            counts = sum(torch.tensor(rank['routes'][layer][step], dtype=torch.int64) for rank in ranks)
            per_step.append(dict(sum=int(counts.sum()), mean=float(counts.float().mean()),
                                 median=float(counts.float().median()), min=int(counts.min()),
                                 max=int(counts.max()), counts=counts.tolist()))
            totals.append(counts.float().mean().item())
        summary['layers'][layer] = per_step
        summary['steps'] = steps
    summary['overall_mean'] = sum(totals) / len(totals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(overall_mean=summary['overall_mean'], layers=len(layers), steps=summary['steps'])))


if __name__ == '__main__':
    main()

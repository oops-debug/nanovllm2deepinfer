"""Check 5.7 hardware and golden fixtures without loading V4.1 weights."""
import argparse
import json
import math
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--golden', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    golden = json.loads(args.golden.read_text(encoding='utf-8'))['nvidia']
    fixtures = {}
    for case in ('short', 'long'):
        ranks = golden[case]
        if sorted(map(int, ranks)) != list(range(len(ranks))) or not ranks:
            raise ValueError(f'invalid rank coverage for {case}')
        fixtures[case] = {}
        for rank, values in ranks.items():
            if not values or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f'invalid PPL for {case}, rank {rank}')
            fixtures[case][rank] = len(values)
    devices = [{'name': torch.cuda.get_device_name(i), 'capability': torch.cuda.get_device_capability(i)}
               for i in range(torch.cuda.device_count())]
    eligible = sum('B200' in device['name'] and device['capability'] == (10, 0) for device in devices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(devices=devices, fixture_samples=fixtures,
                                          expected_b200=8, hardware_ready=eligible >= 8), indent=2) + '\n')


if __name__ == '__main__':
    main()

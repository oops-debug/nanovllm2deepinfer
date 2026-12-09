"""Discover the homogeneous-cache constraint using a V4.1 layout profile."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--layers', type=int, default=4)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))['text_config']
    layers = cfg['compress_ratios'][:args.layers]
    rows = [128 // ratio if ratio else 0 for ratio in layers]
    print(json.dumps(dict(tokens_per_page_by_layer=rows, homogeneous=len(set(rows)) <= 1)))
    if len(set(rows)) > 1:
        parser.exit(1, 'the homogeneous allocator expects a single page shape for every layer\n')


if __name__ == '__main__':
    main()

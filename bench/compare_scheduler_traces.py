"""Compare scheduler decisions in two bench.run traces from the same workload."""

import argparse
from itertools import zip_longest

from bench.trace import read_trace


FIELDS = ("is_prefill", "seq_ids", "finished", "preempted", "num_seqs",
          "num_tokens", "recomputed_tokens", "num_used_blocks")


def compare(before: list[dict], after: list[dict], id_offset: int = 0) -> None:
    if not before or not after:
        raise ValueError("both traces must contain at least one step")
    end = object()
    for step, (left, right) in enumerate(zip_longest(before, after, fillvalue=end)):
        if left is end or right is end:
            side = "before" if left is end else "after"
            raise ValueError(f"step {step}: {side} trace ended first")
        for side, row in (("before", left), ("after", right)):
            if not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] != step:
                raise ValueError(f"step {step}: invalid step in {side} trace")
            missing = [field for field in FIELDS if field not in row]
            if missing:
                raise ValueError(f"step {step}: missing {', '.join(missing)} in {side} trace")
        for field in FIELDS:
            actual = right[field]
            if id_offset and field in ('seq_ids', 'finished', 'preempted'):
                actual = [seq_id + id_offset for seq_id in actual]
            if left[field] != actual:
                raise ValueError(f"step {step}, {field}: before={left[field]!r}, after={actual!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument('--id-offset', type=int, default=0, help='constant to add to candidate IDs')
    args = parser.parse_args()
    try:
        before, after = read_trace(args.before), read_trace(args.after)
        compare(before, after, args.id_offset)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Matched {len(before)} steps")


if __name__ == "__main__":
    main()

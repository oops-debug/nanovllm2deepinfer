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


def effective_schedule(rows: list[dict]) -> tuple[list[tuple], int]:
    """Remove the already launched row after a request's finish was observed."""
    finished = set()
    dropped = set()
    steps = []
    for row in rows:
        live = []
        for seq_id in row['seq_ids']:
            if seq_id not in finished:
                live.append(seq_id)
                continue
            if row['is_prefill'] or seq_id in dropped:
                raise ValueError(f"unexpected reschedule of finished sequence {seq_id}")
            dropped.add(seq_id)
        if live or row['finished'] or row['preempted']:
            steps.append((row['is_prefill'], live, row['finished'], row['preempted'], row['recomputed_tokens']))
        finished.update(row['finished'])
    return steps, len(dropped)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument('--id-offset', type=int, default=0, help='constant to add to candidate IDs')
    parser.add_argument('--overlap', action='store_true', help='compare committed schedule decisions')
    args = parser.parse_args()
    try:
        before, after = read_trace(args.before), read_trace(args.after)
        if args.overlap:
            if args.id_offset:
                raise ValueError('--overlap expects the same backend and ID namespace')
            left, dropped_before = effective_schedule(before)
            right, dropped_after = effective_schedule(after)
            if not left or dropped_before or left != right:
                raise ValueError('effective schedule differs from the synchronous baseline')
            print(f'Matched {len(left)} effective steps and excluded {dropped_after} discarded decode rows')
            return
        compare(before, after, args.id_offset)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Matched {len(before)} steps")


if __name__ == "__main__":
    main()

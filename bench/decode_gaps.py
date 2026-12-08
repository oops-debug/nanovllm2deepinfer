"""Measure successive decode gaps in an Nsight export using launch correlation IDs."""

import argparse
import bisect
import json
from collections import defaultdict
from pathlib import Path
import sqlite3
from statistics import mean, median


def decode_gaps(db_path, trace_path):
    with sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True) as db:
        ranges = defaultdict(list)
        for start, end, text, tid in db.execute(
            "select start,end,text,globalTid from NVTX_EVENTS where text like 'step %' and end is not null"
        ):
            ranges[tid].append((start, end, int(text.split()[1])))
        starts = {}
        for tid, intervals in ranges.items():
            intervals.sort()
            starts[tid] = [interval[0] for interval in intervals]
        by_correlation = {}
        for launch, tid, correlation in db.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
            if tid not in starts:
                continue
            i = bisect.bisect_right(starts[tid], launch) - 1
            if i >= 0 and launch < ranges[tid][i][1]:
                by_correlation[correlation] = ranges[tid][i][2]
        tables = {name for name, in db.execute("select name from sqlite_master where type='table'")}
        activities = defaultdict(list)
        for suffix in ('GRAPH_TRACE', 'KERNEL', 'MEMCPY', 'MEMSET'):
            table = 'CUPTI_ACTIVITY_KIND_' + suffix
            if table in tables:
                for start, end, correlation in db.execute(f'select start,end,correlationId from {table}'):
                    if correlation in by_correlation:
                        activities[by_correlation[correlation]].append((start, end))
    with open(trace_path) as trace:
        records = list(map(json.loads, trace))
    spans = {step: (min(a for a, _ in intervals), max(b for _, b in intervals))
             for step, intervals in activities.items()}
    gaps = []
    for before, after in zip(records, records[1:]):
        if before['is_prefill'] or after['is_prefill']:
            continue
        a, b = before['step'], after['step']
        if a not in spans or b not in spans:
            raise ValueError(f'could not attribute CUDA activity to adjacent steps {a} and {b}')
        gaps.append((spans[b][0] - spans[a][1]) / 1e6)
    if not gaps:
        raise ValueError('no adjacent decode steps')
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite')
    parser.add_argument('trace')
    args = parser.parse_args()
    gaps = decode_gaps(args.sqlite, args.trace)
    print(json.dumps(dict(pairs=len(gaps), mean_ms=mean(gaps), median_ms=median(gaps),
                          min_ms=min(gaps), max_ms=max(gaps)), indent=2))


if __name__ == '__main__':
    main()

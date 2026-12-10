"""Compare E/P/D decode capacities on the same queued mixed-length burst."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from bench.epd_service import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prefill-gpu', type=int, default=1)
    parser.add_argument('--decode-gpu', type=int, default=2)
    parser.add_argument('--port', type=int, default=25262)
    args = parser.parse_args()
    jobs = [dict(id=i, text=f'Inference request {i}: ' + 'A sequence of observations. ' * (2, 8, 32, 96)[i % 4])
            for i in range(32)]
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = None
    for trial, cap in enumerate((1, 8, 8, 1)):
        arrivals = []
        start = perf_counter()
        rows, events, decode = run(args.model, jobs, args.prefill_gpu, args.decode_gpu,
                                   args.port, decode_capacity=cap,
                                   on_event=lambda row: arrivals.append((perf_counter() - start, row)))
        output = {row['id']: row['output'] for row in rows if row['status'] == 'complete'}
        assert len(rows) == len(output) == len(jobs)
        assert set(output) == set(range(len(jobs))) and all(len(ids) == 12 for ids in output.values())
        streamed, ttft, terminal = {}, {}, {}
        for elapsed, row in arrivals:
            if row.get('event') == 'tokens':
                tokens = streamed.setdefault(row['id'], [])
                assert len(tokens) == row['offset']
                tokens.extend(row['tokens'])
                ttft.setdefault(row['id'], elapsed)
            elif row.get('status') == 'complete':
                terminal[row['id']] = elapsed
        assert streamed == output and terminal.keys() == output.keys() and events
        assert decode['kv_pages_after'] == 0
        assert 1 <= max(decode['batch_sizes']) <= cap
        if baseline is None:
            baseline = output
        differences = {i: next(k for k, pair in enumerate(zip(baseline[i], output[i])) if pair[0] != pair[1])
                       for i in output if output[i] != baseline[i]}
        span = max(terminal.values()) - min(ttft.values())
        metrics = dict(trial=trial, capacity=cap, completed=len(rows), output_tokens=sum(map(len, output.values())),
                       peak_decode_batch=max(decode['batch_sizes']), median_decode_batch=median(decode['batch_sizes']),
                       start_to_first_token_p50_s=median(ttft.values()),
                       start_to_first_token_p95_s=quantiles(ttft.values(), n=20, method='inclusive')[18],
                       start_to_last_completion_s=max(terminal.values()),
                       first_token_to_last_completion_s=span, first_differences=differences)
        (args.output / f'burst-{trial}-cap{cap}.json').write_text(json.dumps(
            dict(metrics=metrics, jobs=jobs, requests=rows, events=arrivals, decode=decode), indent=2) + '\n')
        print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()

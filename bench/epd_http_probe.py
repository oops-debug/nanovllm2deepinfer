"""Probe real loopback HTTP streaming and cancellation over the E/P/D workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from time import perf_counter
from urllib.request import Request, urlopen

from bench.epd_service import run


def probe(model, p_gpu, d_gpu, port, capacity):
    requests = [dict(id=i, text=f'Tokenization request {i}. ' * (i + 1)) for i in range(10)]
    requests[0]['cancel_during_decode'] = True
    requests.extend([dict(id=10, text=''), dict(id=11, text='An oversized prompt. ' * 2048),
                     dict(id=12, text='Cancelled before admission', cancel=True)])
    events = Queue()
    cancel = Event()
    started = Lock()

    def pipeline(jobs):
        try:
            run(model, jobs, p_gpu, d_gpu, port, decode_capacity=capacity,
                on_event=events.put, cancel_requested=lambda i: i == 0 and cancel.is_set())
        except Exception as error:
            events.put(dict(event='error', message=repr(error)))
        finally:
            events.put(None)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/generate':
                self.send_error(404)
                return
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size < 65536:
                self.send_error(400)
                return
            try:
                jobs = json.loads(self.rfile.read(size))
            except ValueError:
                self.send_error(400)
                return
            if jobs != requests or not started.acquire(blocking=False):
                self.send_error(400)
                return
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(pipeline, jobs)
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson')
                self.end_headers()
                while (row := events.get(timeout=180)) is not None:
                    self.wfile.write(json.dumps(row).encode() + b'\n')
                    self.wfile.flush()

        def do_DELETE(self):
            if self.path != '/requests/0':
                self.send_error(404)
                return
            cancel.set()
            self.send_response(202)
            self.end_headers()

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        post = Request(base + '/generate', json.dumps(requests).encode(),
                       headers={'Content-Type': 'application/json'})
        rows, arrivals, cancellations = [], [], []
        start = perf_counter()
        try:
            with urlopen(post, timeout=180) as response:
                assert response.status == 200 and response.headers.get_content_type() == 'application/x-ndjson'
                for line in response:
                    row = json.loads(line)
                    rows.append(row)
                    arrivals.append((perf_counter() - start) * 1000)
                    if row.get('event') == 'tokens' and row['id'] == 0 and row['offset'] + len(row['tokens']) == 3:
                        with urlopen(Request(base + '/requests/0', method='DELETE'), timeout=5) as ack:
                            cancellations.append(dict(status=ack.status, ms=(perf_counter() - start) * 1000))
        finally:
            server.shutdown()
            thread.join()
    return dict(capacity=capacity, rows=rows, client_arrival_ms=arrivals, cancellations=cancellations)


def validate(result):
    streamed, final, summary = {}, {}, None
    for row in result['rows']:
        event = row.get('event')
        if event == 'tokens':
            tokens = streamed.setdefault(row['id'], [])
            assert len(tokens) == row['offset']
            tokens.extend(row['tokens'])
        elif event == 'decode-summary':
            summary = row
        elif event == 'error':
            raise RuntimeError(row['message'])
        else:
            assert row['id'] not in final
            final[row['id']] = row
    assert len(result['cancellations']) == 1 and result['cancellations'][0]['status'] == 202
    assert set(final) == set(range(13))
    assert final[0]['finish_reason'] == 'abort' and len(final[0]['output']) == 3
    assert final[10]['error_stage'] == 'encode' and final[11]['error_stage'] == 'prefill'
    assert final[12]['status'] == 'cancelled'
    assert all(final[i]['status'] == 'complete' and len(final[i]['output']) == 12 for i in range(1, 10))
    assert streamed == {i: row['output'] for i, row in final.items() if 'output' in row}
    assert summary['kv_pages_after'] == 0
    peak = max(summary['batch_sizes'])
    assert (peak == 1) if result['capacity'] == 1 else (1 < peak <= result['capacity'])
    return {i: final[i]['output'] for i in range(1, 10)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prefill-gpu', type=int, default=1)
    parser.add_argument('--decode-gpu', type=int, default=2)
    parser.add_argument('--port', type=int, default=24892)
    args = parser.parse_args()
    baseline = None
    for i, cap in enumerate((1, 8, 8, 1)):
        result = probe(args.model, args.prefill_gpu, args.decode_gpu, args.port, cap)
        out = args.output / f'http-{i}-cap{cap}.json'
        out.write_text(json.dumps(result, indent=2) + '\n')
        tokens = validate(result)
        if baseline is None:
            baseline = tokens
        mismatches = {i: next(k for k, (a, b) in enumerate(zip(baseline[i], seq)) if a != b)
                      for i, seq in tokens.items() if seq != baseline[i]}
        print(json.dumps(dict(run=i, cap=cap, mismatches=mismatches)), flush=True)


if __name__ == '__main__':
    main()

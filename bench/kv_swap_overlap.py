"""Compare blocking and pipelined layer-wise host KV swap-in on V2-Lite."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.kv_tiers import PrefixStore
from nanovllm.engine.pd_state import prefill_request


class Transfer:
    def __init__(self, mode):
        self.mode = mode
        self.compute = torch.cuda.current_stream()
        self.copy = torch.cuda.Stream() if mode != 'serial' else self.compute
        self.origin = torch.cuda.Event(enable_timing=True)
        self.copies = []
        self.layers = []

    @contextmanager
    def __call__(self, runner, pages, prefix):
        assert prefix.is_pinned()
        layers = runner.model.model.layers
        block_size = runner.kv_cache.size(3)
        assert len(layers) == prefix.size(1)
        assert len(pages) * block_size == prefix.size(2)
        hooks = []
        self.origin.record(self.compute)
        self.copy.wait_event(self.origin)
        for _ in layers:
            self.copies.append(tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)))

        def schedule(i):
            begin, end = self.copies[i]
            with torch.cuda.stream(self.copy):
                begin.record()
                for j, page in enumerate(pages):
                    part = prefix[:, i, j * block_size:(j + 1) * block_size]
                    runner.kv_cache[:, i, page].copy_(part, non_blocking=True)
                end.record()

        try:
            if self.mode == 'lookahead':
                schedule(0)
            else:
                for i in range(len(layers)):
                    schedule(i)
            for i, layer in enumerate(layers):
                compute_begin = torch.cuda.Event(enable_timing=True)
                compute_end = torch.cuda.Event(enable_timing=True)

                def before(module, inputs, index=i, start=compute_begin):
                    self.compute.wait_event(self.copies[index][1])
                    if self.mode == 'lookahead' and index + 1 < len(layers):
                        schedule(index + 1)
                    start.record(self.compute)

                def after(module, inputs, output, stop=compute_end):
                    stop.record(self.compute)

                hooks.append(layer.register_forward_pre_hook(before))
                hooks.append(layer.register_forward_hook(after))
                self.layers.append((compute_begin, compute_end))
            yield
        finally:
            for hook in hooks:
                hook.remove()
            # The caller may release these cache pages after a failed forward.
            self.copy.synchronize()

    def timeline(self):
        def intervals(events):
            return [[self.origin.elapsed_time(start), self.origin.elapsed_time(end)] for start, end in events]

        copy, compute = intervals(self.copies), intervals(self.layers)
        overlap_ms = sum(max(0., min(b, d) - max(a, c)) for a, b in copy for c, d in compute)
        return dict(h2d_intervals_ms=copy, layer_intervals_ms=compute, overlap_ms=overlap_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    engine = LLM(args.model, enforce_eager=True, max_model_len=4096, max_num_batched_tokens=4096,
                 max_num_seqs=4, gpu_memory_utilization=.53)
    rng = Random(6100)
    source = [rng.randrange(10_000) for _ in range(3072)]
    prompt = source[:2048] + [rng.randrange(10_000) for _ in range(256)]
    sampling = SamplingParams(temperature=0., ignore_eos=True, max_tokens=1)
    _, stored = prefill_request(engine, source, sampling)
    cold, _ = prefill_request(engine, prompt, sampling)
    with TemporaryDirectory() as directory:
        with PrefixStore(directory, page_size=256, model_key='v2-lite-bf16-latent-604d566', host_pages=0) as store:
            store.put(source, stored)
            start = perf_counter()
            hits = store.match(prompt[:-1])
            fetched = store.fetch(hits).result()
            fetch_ms = (perf_counter() - start) * 1000
    torch.testing.assert_close(fetched, stored[:, :, :2048], rtol=0, atol=0)
    start = perf_counter()
    pinned = fetched.pin_memory()
    pin_ms = (perf_counter() - start) * 1000
    reference_token, reference_state = prefill_request(engine, prompt, sampling, fetched)
    assert reference_token == cold
    trials = []
    for repeat in range(args.repeats + 1):
        modes = ('serial', 'eager', 'lookahead')
        if repeat % 2:
            modes = modes[::-1]
        for mode in modes:
            transfer = Transfer(mode)
            torch.cuda.synchronize()
            start = perf_counter()
            token, state = prefill_request(engine, prompt, sampling, pinned, prefix_transfer=transfer)
            wall_ms = (perf_counter() - start) * 1000
            assert token == reference_token
            torch.testing.assert_close(state, reference_state, rtol=0, atol=0)
            assert not engine.scheduler.block_manager.used_block_ids
            trials.append(dict(mode=mode, warmup=repeat == 0, wall_ms=wall_ms, **transfer.timeline()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), hit_tokens=pinned.size(2),
                                          kv_bytes=pinned.nbytes, suffix_tokens=256, token=reference_token,
                                          cache_exact=True, fetch_ms=fetch_ms, pin_ms=pin_ms, trials=trials),
                                      indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

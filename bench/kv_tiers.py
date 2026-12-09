"""Compare cold, host-hit and disk-hit prefill on the V2-Lite engine."""
import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.kv_tiers import PrefixStore
from nanovllm.engine.pd_state import prefill_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    engine = LLM(args.model, enforce_eager=True, max_model_len=4096, max_num_batched_tokens=4096,
                 max_num_seqs=4, gpu_memory_utilization=.53)
    rng = Random(6100)
    source = [rng.randrange(10_000) for _ in range(3072)]
    prompt = source[:2048] + [rng.randrange(10_000) for _ in range(256)]
    sampling = SamplingParams(temperature=0., ignore_eos=True, max_tokens=1)
    _, stored = prefill_request(engine, source, sampling)
    first, expected = prefill_request(engine, prompt, sampling)
    result = {}
    for name, host_pages in [('host', 12), ('disk', 0)]:
        with PrefixStore(args.store, page_size=256, model_key='v2-lite-bf16-latent-604d566', host_pages=host_pages) as store:
            if host_pages:
                store.put(source, stored)
            start = perf_counter()
            hits = store.match(prompt[:-1])
            matched = perf_counter()
            assert len(hits) == 8
            cached = store.fetch(hits).result()
            fetched = perf_counter()
            torch.testing.assert_close(cached, stored[:, :, :2048], atol=0, rtol=0)
            token, actual = prefill_request(engine, prompt, sampling, cached)
            finished = perf_counter()
            assert token == first
            diff = (actual.float() - expected.float()).square().mean().sqrt()
            relative_rmse = (diff / expected.float().square().mean().sqrt()).item()
            result[name] = dict(hit_tokens=2048, suffix_tokens=256, bytes=cached.nbytes,
                                match_ms=(matched-start)*1000, fetch_ms=(fetched-matched)*1000,
                                suffix_and_swap_ms=(finished-fetched)*1000,
                                relative_rmse=relative_rmse)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

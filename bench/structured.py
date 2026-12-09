"""Run a cold JSON grammar arrival alongside ordinary decode traffic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import jsonschema
import torch
import xgrammar as xgr

from nanovllm import LLM, SamplingParams, _scheduler_native


SCHEMA = dict(type='object', properties={'answer': {'type': 'string', 'enum': ['yes', 'no']}},
              required=['answer'], additionalProperties=False)


class MaskSampler:
    def __init__(self, engine, side_stream):
        self.engine = engine
        self.original = engine.model_runner.sample_sequences
        self.matchers = {}
        self.stream = torch.cuda.Stream() if side_stream else None

    def prepare(self, seqs, is_prefill):
        active = [(row, seq, self.matchers[seq.seq_id]) for row, seq in enumerate(seqs)
                  if seq.seq_id in self.matchers and
                  (not is_prefill or seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens)]
        if not active:
            return
        vocab = self.engine.model_runner.model.lm_head.weight.shape[0]
        masks = xgr.allocate_token_bitmask(len(active), vocab).pin_memory()
        for i, (_, seq, (matcher, consumed)) in enumerate(active):
            tokens = seq.completion_token_ids
            for token in tokens[consumed:]:
                if not matcher.accept_token(token):
                    raise RuntimeError(f'grammar rejected committed token {token}')
            self.matchers[seq.seq_id] = matcher, len(tokens)
            matcher.fill_next_token_bitmask(masks, i)
        rows = torch.tensor([row for row, _, _ in active], dtype=torch.long, pin_memory=True)
        stream = self.stream or torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            masks = masks.to('cuda', non_blocking=True)
            rows = rows.to('cuda', non_blocking=True)
        return rows, masks

    @torch.inference_mode()
    def __call__(self, logits, temperatures, seqs, is_prefill):
        # The caller launches forward before preparing the mask. C++ matcher
        # advancement and the side-stream copy can run while forward is queued.
        mask = self.prepare(seqs, is_prefill)
        if mask is not None:
            rows, masks = mask
            stream = torch.cuda.current_stream()
            if self.stream is not None:
                stream.wait_stream(self.stream)
                rows.record_stream(stream)
                masks.record_stream(stream)
            selected = logits.index_select(0, rows)
            # Some backends operate on FP32 only.
            masked = selected.float()
            xgr.apply_token_bitmask_inplace(masked, masks, backend='triton')
            logits.index_copy_(0, rows, masked.to(logits.dtype))
        return self.original(logits, temperatures, seqs, is_prefill)


def run(args):
    engine = LLM(args.model, scheduler_backend='cpp', sampler_force_topk=128,
                 gpu_memory_utilization=.55, max_num_seqs=args.batch, prefill_attempt_interval=args.prefill_interval, max_num_batched_tokens=args.prefill_tokens)
    tokenizer = engine.tokenizer
    vocab = engine.model_runner.model.lm_head.weight.shape[0]
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab)
    compiler = xgr.GrammarCompiler(info, max_threads=4, cache_enabled=False)
    sampler = MaskSampler(engine, args.mode == 'async')
    engine.model_runner.sample_sequences = sampler
    prompt = tokenizer.encode('Write a brief JSON answer to the question. The answer is yes. Output JSON only.')
    # Warm the mask backend and compiled sampler on the same device.
    compiled = compiler.compile_json_schema(SCHEMA, any_whitespace=True, max_whitespace_cnt=1)
    blank = xgr.allocate_token_bitmask(1, vocab)
    probe = xgr.GrammarMatcher(compiled)
    probe.fill_next_token_bitmask(blank)
    xgr.apply_token_bitmask_inplace(torch.zeros((1, vocab), device='cuda'), blank.cuda(), backend='triton')
    engine.generate([prompt] * args.batch, SamplingParams(max_tokens=4, seed=42), use_tqdm=False)
    engine.request_records.clear()
    engine.step_records.clear()
    count = max(1, round(args.batch * .1))
    for index in range(args.batch - count):
        engine.add_request(prompt, SamplingParams(temperature=0, ignore_eos=True, max_tokens=args.steps, seed=index))

    def compile_schema():
        start = perf_counter()
        result = compiler.compile_json_schema(SCHEMA, any_whitespace=True, max_whitespace_cnt=1)
        return result, perf_counter() - start

    pending = None
    admission = None
    compiled_seconds = 0.
    stall = 0.
    rejected = False
    finished = {}
    so_ids = set()
    added_ids = set()
    step = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        while not engine.is_finished() or pending is not None:
            start = perf_counter()
            if step == args.arrival and args.mode == 'arrival':
                for i in range(count):
                    seq = engine.scheduler.add(prompt, _scheduler_native.SamplingScalars(0., 8, True, 1, i))
                    added_ids.add(seq.seq_id)
            if step == args.arrival and args.mode == 'engine':
                admission = perf_counter()
                for i in range(count):
                    so_ids.add(engine.add_request(prompt, SamplingParams(
                        temperature=0, max_tokens=64, seed=i, json_schema=SCHEMA, grammar_timeout_s=args.timeout)))
            if step == args.arrival and args.mode in ('sync', 'async'):
                admission = perf_counter()
                if args.mode == 'sync':
                    pending = pool.submit(compile_schema)
                    pending.result()
                else:
                    pending = pool.submit(compile_schema)
            if pending is not None:
                if args.mode == 'async' and perf_counter() - admission > args.timeout:
                    pending.cancel()
                    pending = None
                    rejected = True
                elif pending.done():
                    compiled, compiled_seconds = pending.result()
                    pending = None
                    for i in range(count):
                        seq = engine.scheduler.add(prompt, _scheduler_native.SamplingScalars(0., 64, False, 1, i))
                        so_ids.add(seq.seq_id)
                        sampler.matchers[seq.seq_id] = xgr.GrammarMatcher(compiled), 0
            if step == args.arrival:
                stall = perf_counter() - start
            if not engine.is_finished():
                outputs, _ = engine.step()
                for output in outputs:
                    if output.seq_id in so_ids:
                        if output.finish_reason == 'xgrammar runtime errors or timeout':
                            rejected = True
                            continue
                        finished[output.seq_id] = output.token_ids.copy()
                        sampler.matchers.pop(output.seq_id, None)
            step += 1
    plain = [record for record in engine.request_records if record.seq_id not in so_ids and record.seq_id not in added_ids]
    structured = [record for record in engine.request_records if record.seq_id in so_ids and record.token_times]
    token_gaps = [gap * 1000 for record in plain for gap in record.tbt]
    for tokens in finished.values():
        jsonschema.validate(json.loads(tokenizer.decode(tokens, skip_special_tokens=True)), SCHEMA)
    assert rejected or len(finished) == len(so_ids)
    return dict(mode=args.mode, prefill_interval=args.prefill_interval, prefill_tokens=args.prefill_tokens, plain=len(plain), validated=len(finished), rejected=rejected,
                compile_ms=compiled_seconds*1000, arrival_stall_ms=stall*1000,
                ordinary_tbt_p50_ms=median(token_gaps), ordinary_tbt_p99_ms=quantiles(token_gaps, n=100)[98],
                structured_ttft_ms=median((record.token_times[0]-admission)*1000 for record in structured)
                if structured else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=['plain', 'arrival', 'sync', 'async', 'engine'], required=True)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--arrival', type=int, default=20)
    parser.add_argument('--prefill-interval', type=int, default=1)
    parser.add_argument('--prefill-tokens', type=int, default=16384)
    parser.add_argument('--timeout', type=float, default=20.)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if min(args.prefill_interval, args.prefill_tokens) < 1 or args.batch < 4 or not 0 < args.arrival < args.steps - 1:
        parser.error('require positive prefill settings, batch >= 4 and arrival inside the ordinary decode')
    result = json.dumps(run(args), indent=2)
    if args.json:
        args.json.write_text(result + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()

"""Fixed-batch A100 experiment using the Qwen3 target and an EAGLE-3 drafter."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import torch

from nanovllm.engine.draft_budget import RuntimeCurve, allocate_on_device, choose_budget, load_curve, save_curve
from nanovllm import LLM
from nanovllm.layers.verify_triton import verify_compact
from nanovllm.models.eagle3 import Eagle3
from nanovllm.utils.context import reset_context, set_context


class PagedBatch:
    def __init__(self, runner, batch, capacity):
        self.device = runner.kv_cache.device
        self.block_size = runner.block_size
        self.width = (capacity + self.block_size - 1) // self.block_size
        self.blocks = batch * self.width
        if self.blocks > runner.kv_cache.shape[2]:
            raise ValueError('fixed batch exceeds available KV blocks')

    def tensor(self, values, dtype=torch.long):
        return torch.tensor(values, device=self.device, dtype=dtype)

    def context(self, rows, starts, sizes):
        ends = [start + size for start, size in zip(starts, sizes)]
        positions = [position for start, end in zip(starts, ends) for position in range(start, end)]
        slots = [row * self.width * self.block_size + position
                 for row, start, end in zip(rows, starts, ends) for position in range(start, end)]
        table_ids = [list(range(row * self.width, (row + 1) * self.width)) for row in rows]
        tables = self.tensor(table_ids, torch.int32)
        mapping = self.tensor(slots, torch.int32)
        if max(sizes) == 1 and any(starts):
            set_context(False, slot_mapping=mapping, context_lens=self.tensor(ends, torch.int32), block_tables=tables)
        else:
            q, k = [0], [0]
            for size, end in zip(sizes, ends):
                q.append(q[-1] + size)
                k.append(k[-1] + end)
            set_context(True, self.tensor(q, torch.int32), self.tensor(k, torch.int32), max(sizes), max(ends),
                        mapping, None, tables if any(starts) else None)
        return self.tensor(positions)


def sample(probs, generator):
    noise = torch.empty_like(probs).exponential_(generator=generator)
    return (probs / noise.clamp_min(torch.finfo(noise.dtype).tiny)).argmax(dim=-1)


def greedy_or_probs(logits, temperature):
    if temperature == 0:
        greedy = logits.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, greedy, 1.)
    return (logits.float() / temperature).softmax(dim=-1)


class Experiment:
    def __init__(self, runner, drafter, batch, prompt_len, output_len, depth, temperature, seed, adaptive=False):
        self.runner, self.drafter = runner, drafter
        self.batch, self.prompt_len, self.output_len = batch, prompt_len, output_len
        self.depth, self.temperature = depth, temperature
        self.cache = PagedBatch(runner, batch, prompt_len + output_len + depth + 1)
        self.generator = torch.Generator(device=self.cache.device).manual_seed(seed)
        self.verify_seed = seed
        self.adaptive = adaptive
        self.curve = None
        if drafter is not None:
            drafter.set_cache(torch.empty((2, self.cache.blocks, runner.block_size, drafter.kv_heads, drafter.head_dim),
                                          device=self.cache.device, dtype=runner.kv_cache.dtype))
            vocab = runner.model.lm_head.weight.shape[0]
            draft_ids = torch.arange(drafter.d2t.numel(), device=self.cache.device)
            self.inverse = torch.full((vocab,), -1, dtype=torch.int32, device=self.cache.device)
            self.inverse[drafter.target_token_ids(draft_ids)] = draft_ids.to(torch.int32)
            layers = len(runner.model.model.layers)
            self.feature_layers = (2, layers // 2, layers - 3)

    def target(self, tokens, rows, starts, sizes, *, logits_for_last=False):
        positions = self.cache.context(rows, starts, sizes)
        try:
            model = self.runner.model
            if self.drafter is None:
                hidden = model(tokens, positions)
                features = None
            else:
                hidden, features = model.model(tokens, positions, self.feature_layers)
            if logits_for_last:
                last = self.cache.tensor(sizes).cumsum(0) - 1
                hidden = hidden[last]
            logits = model.lm_head.project(hidden)
            return greedy_or_probs(logits, self.temperature), features
        finally:
            reset_context()

    def profile(self, prompts):
        rows = list(range(self.batch))
        first, _, _ = self.prefill(prompts, rows)
        start = list(map(len, prompts))
        buckets = tuple(self.batch * width for width in range(1, self.depth + 2))
        samples = []
        for width in range(1, self.depth + 2):
            ids = first.repeat_interleave(width)
            times = []
            for attempt in range(4):
                torch.cuda.synchronize()
                t = perf_counter()
                self.target(ids, rows, start, [width] * self.batch)
                torch.cuda.synchronize()
                if attempt:
                    times.append(perf_counter() - t)
            samples.append(sorted(times)[1])
        self.curve = RuntimeCurve(buckets, tuple(samples))

    def draft(self, tokens, features, rows, starts, sizes):
        positions = self.cache.context(rows, starts, sizes)
        try:
            return self.drafter(tokens, positions, features)
        finally:
            reset_context()

    def prefill(self, prompts, rows):
        sizes = list(map(len, prompts))
        ids = self.cache.tensor([token for prompt in prompts for token in prompt])
        probs, features = self.target(ids, rows, [0] * len(rows), sizes, logits_for_last=True)
        first = sample(probs, self.generator)
        if self.drafter is None:
            return first, None, None
        offset = 0
        ends = []
        for size in sizes:
            offset += size
            ends.append(offset - 1)
        tails = self.cache.tensor(ends)
        shifted = ids.roll(-1)
        shifted.index_copy_(0, tails, first)
        logits, hidden = self.draft(shifted, features, rows, [0] * len(rows), sizes)
        return first, logits.index_select(0, tails), hidden.index_select(0, tails)

    @torch.inference_mode()
    def run(self, prompts):
        rows = list(range(self.batch))
        prompt_lengths = list(map(len, prompts))
        committed = [[] for _ in prompts]
        proposed_by_position = [0] * self.depth
        accepted_by_position = [0] * self.depth
        torch.cuda.synchronize()
        start = perf_counter()
        first, logits, hidden = self.prefill(prompts, rows)
        for row, token in enumerate(first.tolist()):
            committed[row].append(token)
        histories = [[0.55] * self.depth for _ in prompts]
        lengths_histogram = [0] * (self.depth + 1)
        query_rows = 0
        drafted_positions = 0
        decode_steps = 0
        while rows:
            rows = [row for row in rows if len(committed[row]) < self.output_len]
            if not rows:
                break
            decode_steps += 1
            count = len(rows)
            starts = [prompt_lengths[row] + len(committed[row]) - 1 for row in rows]
            last = self.cache.tensor([committed[row][-1] for row in rows])
            if self.drafter is None:
                probs, _ = self.target(last, rows, starts, [1]*count)
                for row, token in zip(rows, sample(probs, self.generator).tolist()):
                    committed[row].append(token)
                query_rows += count
                continue

            sizes = [min(self.depth, self.output_len - len(committed[row]) - 1) for row in rows]
            selected_rows = self.cache.tensor(rows)
            next_logits, next_hidden = logits[selected_rows], hidden[selected_rows]
            if self.adaptive:
                history = [histories[row] for row in rows]
                budget = choose_budget([rates[:limit] for rates, limit in zip(history, sizes)], self.curve)
                sizes = allocate_on_device(self.cache.tensor(history, torch.float32), budget,
                                           limits=self.cache.tensor(sizes)).tolist()
            proposed, draft_probs = [], []
            active = list(range(count))
            for depth in range(self.depth):
                column = torch.zeros(count, dtype=torch.long, device=last.device)
                probs = torch.zeros((count, logits.shape[-1]), dtype=torch.float32, device=last.device)
                if self.adaptive:
                    keep = [i for i, row in enumerate(active) if sizes[row] > depth]
                    active = [active[i] for i in keep]
                    if active:
                        indices = self.cache.tensor(keep)
                        next_logits, next_hidden = next_logits[indices], next_hidden[indices]
                if active:
                    q = greedy_or_probs(next_logits, self.temperature)
                    token = self.drafter.target_token_ids(sample(q, self.generator))
                    output_rows = self.cache.tensor(active)
                    column[output_rows], probs[output_rows] = token, q
                    advance = [i for i, row in enumerate(active) if not self.adaptive or sizes[row] > depth + 1]
                    if depth + 1 < self.depth and advance:
                        indices = self.cache.tensor(advance)
                        advance_rows = [active[i] for i in advance]
                        next_logits, next_hidden = self.draft(token[indices], next_hidden[indices],
                            [rows[i] for i in advance_rows], [starts[i] + depth for i in advance_rows], [1]*len(advance_rows))
                        active = advance_rows
                drafted_positions += len(active) if not self.adaptive else sum(size > depth for size in sizes)
                proposed.append(column)
                draft_probs.append(probs)
            proposal = torch.stack(proposed, dim=1)
            for size in sizes:
                lengths_histogram[size] += 1
            target_tokens = torch.cat((last[:, None], proposal), dim=1)
            width = self.depth + 1
            if self.adaptive:
                query_sizes = [size + 1 for size in sizes]
                indices = self.cache.tensor([row * width + j for row, size in enumerate(query_sizes) for j in range(size)])
                flat_probs, feature = self.target(target_tokens.flatten()[indices], rows, starts, query_sizes)
                probs = torch.empty((count * width, flat_probs.shape[-1]), device=last.device, dtype=flat_probs.dtype)
                probs[indices] = flat_probs
                offsets = [0]
                for size in query_sizes:
                    offsets.append(offsets[-1] + size)
            else:
                query_sizes = [width] * count
                probs, feature = self.target(target_tokens.flatten(), rows, starts, query_sizes)
                offsets = list(range(0, (count + 1) * width, width))
            uniforms = torch.rand((count, self.depth), device=last.device, generator=self.generator)
            tokens, accepted = verify_compact(probs.reshape(count, width, -1).contiguous(),
                                              torch.stack(draft_probs, dim=1), proposal, self.inverse,
                                              uniforms, self.cache.tensor(sizes, torch.int32), seed=self.verify_seed)
            self.verify_seed += 1
            packed = torch.cat((tokens, accepted[:, None]), dim=1).tolist()
            query_rows += sum(query_sizes)
            refresh, refresh_starts, refresh_sizes, sample_rows, feature_rows = [], [], [], [], []
            for index, (row, values) in enumerate(zip(rows, packed)):
                accepted_len = values[-1]
                additions = values[:accepted_len+1]
                committed[row].extend(additions)
                for j in range(sizes[index]):
                    proposed_by_position[j] += 1
                    accepted_by_position[j] += j < accepted_len
                    if j <= accepted_len:
                        histories[row][j] = 0.85 * histories[row][j] + 0.15 * (j < accepted_len)
                if len(committed[row]) < self.output_len:
                    # Replace provisional draft KV with the accepted target states.
                    refresh.append(row)
                    refresh_starts.append(starts[index])
                    refresh_sizes.append(len(additions))
                    sample_rows.extend(additions)
                    feature_rows.extend(range(offsets[index], offsets[index] + len(additions)))
            if refresh:
                features = feature[self.cache.tensor(feature_rows)]
                updated_logits, updated_hidden = self.draft(self.cache.tensor(sample_rows), features, refresh,
                                                            refresh_starts, refresh_sizes)
                tails = self.cache.tensor(refresh_sizes).cumsum(0) - 1
                ids = self.cache.tensor(refresh)
                logits[ids] = updated_logits[tails]
                hidden[ids] = updated_hidden[tails]
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        return dict(batch=self.batch, depth=self.depth, output_tokens=sum(map(len, committed)), seconds=seconds,
                    decode_steps=decode_steps, verified_positions=query_rows, drafted_positions=drafted_positions,
                    accepted_by_position=accepted_by_position, proposed_by_position=proposed_by_position,
                    tokens=committed, draft_length_histogram=lengths_histogram)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--draft')
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--batch-invariant', action='store_true')
    parser.add_argument('--curve-cache', type=Path)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--prompt-length', type=int, default=256)
    parser.add_argument('--output-length', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    depth = args.depth if args.draft else 0
    if min(args.batch, args.prompt_length, args.output_length) < 1 or not 0 <= depth <= 32 or args.temperature < 0:
        parser.error('invalid batch, input, output, proposal depth or temperature')
    if args.batch_invariant and args.adaptive:
        parser.error('batch-invariant verification requires a fixed draft depth')
    engine = LLM(args.model, max_num_seqs=args.batch, max_model_len=4096, enforce_eager=True,
                 gpu_memory_utilization=args.gpu_memory_utilization, batch_invariant=args.batch_invariant)
    runner = engine.model_runner
    draft = Eagle3.load(args.draft, device=runner.kv_cache.device) if depth else None
    rng = random.Random(args.seed)
    prompts = [[rng.randint(0,10000) for _ in range(args.prompt_length)] for _ in range(args.batch)]
    trial = Experiment(runner, draft, args.batch, args.prompt_length, args.output_length,
                       depth, args.temperature, args.seed, adaptive=args.adaptive and bool(depth))
    cache_hit = False
    if trial.adaptive:
        model_revision = [[p.name, p.stat().st_size, p.stat().st_mtime_ns]
                          for p in sorted(Path(args.model).glob('*.safetensors'))]
        key = dict(schema=1, model=model_revision, device=torch.cuda.get_device_name(), torch=torch.__version__,
                   device_index=torch.cuda.current_device(), dtype=str(runner.kv_cache.dtype), batch=args.batch,
                   prompt_length=args.prompt_length, depth=depth, temperature=args.temperature)
        if args.curve_cache is not None:
            trial.curve = load_curve(args.curve_cache, key)
            cache_hit = trial.curve is not None
        if trial.curve is None:
            with torch.inference_mode():
                trial.profile(prompts)
            if args.curve_cache is not None:
                save_curve(args.curve_cache, key, trial.curve)
    trial.run(prompts)
    trial.generator.manual_seed(args.seed)
    trial.verify_seed = args.seed
    summary = trial.run(prompts)
    if trial.curve is not None:
        summary['curve_cache_hit'] = cache_hit
        summary['latency_curve'] = dict(buckets=trial.curve.buckets, seconds=trial.curve.seconds)
    summary['throughput'] = summary['output_tokens'] / summary['seconds']
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print({key: value for key, value in summary.items() if key != 'tokens'})


if __name__ == '__main__':
    main()

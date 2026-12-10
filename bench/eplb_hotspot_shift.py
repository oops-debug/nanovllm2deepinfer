"""Measure full-model EPLB recovery while a synthetic hotspot shifts between decode windows."""

import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter
from types import MethodType

import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanovllm import LLM, SamplingParams
from nanovllm.engine.expert_placement import place_experts, replica_slots
from nanovllm.layers.expert_shuffle import shuffle_replicated_experts
from nanovllm.models.deepseek_v2 import MoE


@torch.no_grad()
def run(engine, args):
    runner = engine.model_runner
    group = runner.expert_group
    rank, world = group.rank(), group.size()
    device = runner.kv_cache.device
    layers = [(name, module) for name, module in runner.model.named_modules() if isinstance(module, MoE)]
    experts = layers[0][1].gate.out_features
    layouts = [list(range(experts)) for _ in layers]
    capacity = experts // world + args.extra_per_rank
    phase_state = {'decode_step': 0}
    if args.synthetic_hotspot:
        if experts < 7 or layers[0][1].top_k != 6:
            raise ValueError('synthetic hotspot currently requires at least 7 experts and top_k=6')
        base_hot = torch.arange(6, device=device)
        base_cold = torch.arange(1, 7, device=device)
        for _, moe in layers:
            def forced_route(self, x, state=phase_state, hot_base=base_hot, cold_base=base_cold):
                phase = (state['decode_step'] // args.switch_every) % 4
                offset = phase * 6
                hot = (hot_base + offset) % experts
                cold = (cold_base + offset) % experts
                select_hot = torch.arange(x.size(0), device=x.device).remainder(4).eq(0)
                indices = torch.where(select_hot[:, None], hot[None], cold[None])
                scores = F.linear(x.float(), self.gate.weight.float()).softmax(-1)
                weights = scores.gather(1, indices)
                if self.normalize:
                    weights = weights / weights.sum(-1, keepdim=True)
                else:
                    weights = weights * self.scaling
                return weights, indices
            moe.route = MethodType(forced_route, moe)
    rng = Random(5455 + rank)
    prompts = [[rng.randrange(1, 10000) for _ in range(16 + (i % 4) * 8)] for i in range(args.batch)]
    params = SamplingParams(temperature=0., max_tokens=args.steps + 1, ignore_eos=True)

    def wave(probe=False, rebalance=False):
        phase_state['decode_step'] = 0
        engine.scheduler.block_manager.clear_prefix_cache()
        engine.step_records.clear()
        engine.request_records.clear()
        ids = {engine.add_request(prompt, params): i for i, prompt in enumerate(prompts)}
        output, steps, migrations, window = {}, [], [], []
        per_layer = [None] * len(layers)
        handles = []
        kv_checks = []
        run_model = runner.run

        def check_kv(seqs, is_prefill, **kwargs):
            sampled = run_model(seqs, is_prefill, **kwargs)
            for seq in seqs:
                if seq.seq_id not in ids:
                    continue
                length = seq.num_cached_tokens + seq.num_scheduled_tokens
                pages = (length + runner.block_size - 1) // runner.block_size
                kv = runner.kv_cache[:, :, seq.block_table[:pages]].flatten(2, 3)
                data = kv[:, :, :length].contiguous().view(torch.uint8).cpu().numpy()
                kv_checks.append(dict(request=ids[seq.seq_id], prefill=is_prefill, length=length,
                                      bytes=data.nbytes, sha256=hashlib.sha256(data).hexdigest()))
            return sampled

        def capture(layer):
            def hook(module, inputs):
                indices = inputs[2].flatten()
                counts = torch.zeros(len(layouts[layer]) // world, dtype=torch.long, device=device)
                counts.scatter_add_(0, indices, torch.ones_like(indices))
                per_layer[layer] = counts
            return hook

        if probe:
            handles = [moe.grouped.register_forward_pre_hook(capture(i)) for i, (_, moe) in enumerate(layers)]
        if probe and args.check_kv:
            runner.run = check_kv
        try:
            while not engine.is_finished():
                per_layer[:] = [None] * len(layers)
                rows, _ = engine.step()
                for row in rows:
                    assert row.finish_reason == 'length'
                    output[ids[row.seq_id]] = list(row.token_ids)
                if len(engine.step_records) == len(steps):
                    continue
                record = engine.step_records[-1]
                phase = phase_state['decode_step'] // args.switch_every
                entry = dict(prefill=record.is_prefill, requests=[ids[i] for i in record.seq_ids],
                             tokens=record.num_tokens, wall_ms=record.wall * 1000,
                             forward_ms=record.gpu_forward * 1000, kv_pages=record.num_used_blocks,
                             hotspot_phase=phase)
                if not record.is_prefill and record.num_tokens > 0:
                    phase_state['decode_step'] += 1
                steps.append(entry)
                if not probe or record.is_prefill:
                    continue
                active = torch.tensor(record.num_tokens, device='cpu')
                dist.all_reduce(active)
                if active.item() == 0:
                    continue  # collective placeholder while returning the final outputs
                width = len(layouts[0]) // world
                local = torch.stack([row if row is not None else torch.zeros(width, device=device, dtype=torch.long)
                                     for row in per_layer])
                gathered = local.new_empty((world * len(layers), width))
                dist.all_gather_into_tensor(gathered, local, group=group)
                physical = gathered.view(world, len(layers), width).transpose(0, 1).reshape(len(layers), -1)
                logical_map = torch.tensor(layouts, device=device)
                logical = local.new_zeros((len(layers), experts)).scatter_add_(1, logical_map, physical)
                assert torch.all(physical.sum(1) == world * args.batch * layers[0][1].top_k)
                entry['physical_counts'] = physical.tolist()
                entry['logical_counts'] = logical.tolist()
                rank_loads = physical.view(len(layers), world, width).sum(-1)
                entry['rank_loads'] = rank_loads.tolist()
                entry['moe_lb'] = (rank_loads.max(-1).values.float() / rank_loads.float().mean(-1).clamp_min(1)).tolist()
                window.append(logical)
                if not rebalance or len(window) != args.interval or len(migrations) >= args.cycles:
                    continue
                torch.cuda.synchronize()
                start = perf_counter()
                placement, _ = place_experts(torch.stack(window), world * capacity, capacity)
                next_layouts = placement.tolist()
                policy_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                for layer, (_, moe) in enumerate(layers):
                    new = next_layouts[layer]
                    for name in ('up', 'down'):
                        weight = getattr(moe.grouped, name)
                        value = shuffle_replicated_experts(weight, layouts[layer], new, group)
                        setattr(moe.grouped, name, torch.nn.Parameter(value, requires_grad=False))
                    moe.physical_to_logical = new
                    moe.replicas = replica_slots(new, experts, device)
                torch.cuda.synchronize()
                migrations.append(dict(after_step=len(steps) - 1, policy_ms=policy_ms,
                                       shuffle_ms=(perf_counter() - start) * 1000, placement=next_layouts))
                layouts[:] = next_layouts
                window.clear()
        finally:
            if probe and args.check_kv:
                runner.run = run_model
            for handle in handles:
                handle.remove()
        tokens = [output[i] for i in range(args.batch)]
        assert all(len(row) == args.steps + 1 for row in tokens)
        assert not engine.scheduler.block_manager.used_block_ids
        return dict(steps=steps, migrations=migrations, outputs=tokens, kv_checks=kv_checks)

    wave()  # warm the requested batch before benchmarking
    baseline = wave(probe=True)
    online = wave(probe=True, rebalance=True)
    signature_keys = ('prefill', 'requests', 'tokens', 'kv_pages')
    signature = lambda result: [tuple(step[key] for key in signature_keys) for step in result['steps']]
    report = dict(rank=rank, world=world, prompts=prompts, layers=[name for name, _ in layers],
                  synthetic_hotspot=args.synthetic_hotspot,
                  baseline=baseline, online=online, matched_batches=signature(baseline) == signature(online),
                  matched_outputs=baseline['outputs'] == online['outputs'])
    if args.check_kv:
        a, b = baseline['kv_checks'], online['kv_checks']
        assert a and len(a) == len(b)
        assert all((x['request'], x['prefill'], x['length']) == (y['request'], y['prefill'], y['length'])
                   for x, y in zip(a, b, strict=True))
        report['kv_mismatches'] = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'rank-{rank}.json').write_text(json.dumps(report) + '\n', encoding='utf-8')
    assert report['matched_batches'] and report['matched_outputs']
    assert len(online['migrations']) == args.cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--interval', type=int, default=4)
    parser.add_argument('--cycles', type=int, default=2)
    parser.add_argument('--extra-per-rank', type=int, default=1)
    parser.add_argument('--synthetic-hotspot', action='store_true',
                         help='route a fixed quarter of tokens through a moving six-expert hotspot')
    parser.add_argument('--switch-every', type=int, default=4,
                         help='move the hotspot after this many decode steps')
    parser.add_argument('--check-kv', action='store_true', help='hash valid KV after each forward; not for timing')
    args = parser.parse_args()
    if min(args.batch, args.interval, args.cycles, args.extra_per_rank) < 1 or args.steps <= args.interval * args.cycles:
        parser.error('positive batch, interval, cycles and replicas required, with decode steps after the final migration')
    engine = LLM(args.model, enforce_eager=True, expert_parallel_size=int(os.environ['WORLD_SIZE']),
                 max_num_seqs=args.batch, max_model_len=512, max_num_batched_tokens=max(2048, args.batch * 40),
                 gpu_memory_utilization=.53)
    atexit.unregister(engine.exit)
    try:
        run(engine, args)
    finally:
        engine.exit()


if __name__ == '__main__':
    main()

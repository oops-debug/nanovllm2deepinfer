"""Run the same V2-Lite workload for every chapter 3 backend on one GPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from bench.metrics import summarize_requests, summarize_steps
from bench.run import drive
from bench.workloads import Request
from nanovllm import LLM, SamplingParams
from nanovllm.utils.context import reset_context, set_context


@torch.inference_mode()
def score_engine(engine, ids, split):
    runner = engine.model_runner
    ids = torch.tensor(ids, device='cuda')
    positions = torch.arange(ids.numel(), device='cuda')
    cu = torch.tensor([0, split], device='cuda', dtype=torch.int32)
    table = torch.tensor([[0, 1]], device='cuda', dtype=torch.int32)
    outputs = []
    try:
        set_context(True, cu, cu, split, split, positions[:split].int())
        hidden = runner.model(ids[:split], positions[:split])
        outputs.append(runner.model.lm_head.project(hidden))
        for i in range(split, len(ids)):
            pos = positions[i:i + 1]
            set_context(False, slot_mapping=pos.int(), context_lens=(pos + 1).int(), block_tables=table)
            outputs.append(runner.run_model(ids[i:i + 1], pos, False))
        cu = torch.tensor([0, len(ids)], device='cuda', dtype=torch.int32)
        set_context(True, cu, cu, len(ids), len(ids), positions.int())
        full = runner.model.lm_head.project(runner.model(ids, positions))
    finally:
        reset_context()
    return full.float().cpu(), torch.cat(outputs).float().cpu()


def compare(ref, measured):
    log_p, log_q = ref.log_softmax(-1), measured.log_softmax(-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1).clamp_min(0)
    return dict(kl_mean=kl.mean().item(), kl_max=kl.max().item(),
                greedy_matches=(ref.argmax(-1) == measured.argmax(-1)).sum().item(), rows=len(ref))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=('hf', 'expanded', 'latent', 'grouped', 'fp8-attn', 'fp8-mlp', 'fp8'), required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--bf16-reference', type=Path)
    parser.add_argument('--json', type=Path, required=True)
    parser.add_argument('--skip-pressure', action='store_true')
    parser.add_argument('--golden', type=Path, help='Check the saved greedy continuation on this backend')
    parser.add_argument('--hf-checkpoint-code', action='store_true', help='use the audited local snapshot modeling code')
    parser.add_argument('--gpu-memory-utilization', type=float, default=.53)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = ('The history of astronomy spans thousands of years. Ancient observers mapped the seasons by tracking bright stars. '
            'Modern telescopes measure the spectra of galaxies. Each spectrum records patterns that reveal the composition of matter. ')
    ids = tokenizer.encode(text * 12, add_special_tokens=False)[:264]
    assert len(ids) == 264
    if args.mode == 'hf':
        from transformers import AutoModelForCausalLM

        cfg_kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation='eager', trust_remote_code=args.hf_checkpoint_code)
        model = AutoModelForCausalLM.from_pretrained(args.model, **cfg_kwargs).cuda().eval()
        logits = model(torch.tensor([ids], device='cuda'), use_cache=False).logits[0].float().cpu()
        torch.save(logits, args.reference)
        args.json.write_text(json.dumps(dict(model_type=type(model).__name__, tokens=len(ids))))
        return

    engine = LLM(args.model, enforce_eager=True, mla_cache='expanded' if args.mode == 'expanded' else 'latent',
                 moe_backend='loop' if args.mode in ('expanded', 'latent') else 'grouped',
                 fp8_attn=args.mode in ('fp8-attn', 'fp8'), fp8_mlp=args.mode in ('fp8-mlp', 'fp8'),
                 gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=1024, max_num_batched_tokens=4096, max_num_seqs=64)
    runner = engine.model_runner
    model_bytes = sum(t.nbytes for t in runner.model.state_dict().values())
    cache = runner.kv_cache
    block_count, page_tokens = cache.shape[2:4]
    full, decode = score_engine(engine, ids, 255)
    ref = torch.load(args.reference, weights_only=True)
    report = dict(mode=args.mode, gpu=torch.cuda.get_device_name(), pages=block_count,
                  bytes_per_token=cache.nbytes // (block_count * page_tokens), capacity_tokens=block_count * page_tokens,
                  model_bytes=model_bytes, gpu_memory_utilization=args.gpu_memory_utilization,
                  hf=compare(ref, full), self_consistency=compare(full[255:], decode[255:]),
                  teacher_forced_greedy=full[-16:].argmax(-1).tolist())
    generated = engine.generate([ids[:255]], SamplingParams(temperature=0., max_tokens=16, ignore_eos=True), use_tqdm=False)
    report['greedy_continuation'] = dict(prompt_ids=ids[:255], token_ids=generated[0]['token_ids'])
    assert len(generated[0]['token_ids']) == 16
    if args.golden:
        expected = json.loads(args.golden.read_text(encoding='utf-8'))
        if expected['mode'] != args.mode or expected['greedy_continuation'] != report['greedy_continuation']:
            raise ValueError(f'Greedy continuation did not match {args.golden} in {args.mode} mode')
    engine.step_records.clear()
    engine.request_records.clear()
    if args.bf16_reference:
        if args.mode == 'grouped':
            torch.save(full, args.bf16_reference)
        else:
            report['bf16'] = compare(torch.load(args.bf16_reference, weights_only=True), full)
    if not args.skip_pressure:
        # Fixed burst, shared options. The expanded layout can fit the prompt set but not all continuations.
        requests = [Request(480 + i % 4 * 8, 64, temperature=0.) for i in range(32)]
        drive(engine, [Request(480, 4, temperature=0.)], seed=30)
        engine.step_records.clear()
        engine.request_records.clear()
        start = perf_counter()
        drive(engine, requests, seed=31)
        report['pressure'] = dict(steps=summarize_steps(engine.step_records),
                                  requests=summarize_requests(engine.request_records, perf_counter() - start))
        assert report['pressure']['requests']['output_tokens'] == 2048
    args.json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

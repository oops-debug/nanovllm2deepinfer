"""Compare the same continuation under different CUDA batch shapes."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from bench.speculative import PagedBatch
from nanovllm import LLM
from nanovllm.utils.context import reset_context


@torch.inference_mode()
def replay(runner, prompts, continuation, *, packed=False, num_layers=2):
    rows = list(range(len(prompts)))
    sizes = list(map(len, prompts))
    cache = PagedBatch(runner, len(rows), max(sizes) + len(continuation))
    intermediates = {}
    hooks = []

    def capture(name):
        def hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            intermediates.setdefault(name, tensor[:sizes[0]].clone())
        return hook

    for i, layer in enumerate(runner.model.model.layers[:num_layers]):
        for name in ('input_layernorm', 'self_attn.qkv_proj', 'self_attn', 'post_attention_layernorm', 'mlp'):
            hooks.append(layer.get_submodule(name).register_forward_hook(capture(f'{i}.{name}')))
    tokens = cache.tensor([t for p in prompts for t in p])
    if packed:
        prompts = [p + continuation[:-1] for p in prompts]
        tokens = cache.tensor([t for p in prompts for t in p])
    positions = cache.context(rows, [0]*len(rows), list(map(len, prompts)))
    try:
        hidden = runner.model(tokens, positions)
    finally:
        reset_context()
        for hook in hooks:
            hook.remove()
    if packed:
        hidden = hidden[sizes[0]-1:sizes[0]+len(continuation)-1]
        logits = runner.model.lm_head.project(hidden).float()
    else:
        last = cache.tensor(sizes).cumsum(0)-1
        logits = [runner.model.lm_head.project(hidden[last])[0].float()]
        for i, token in enumerate(continuation[:-1]):
            positions = cache.context(rows, [size+i for size in sizes], [1]*len(rows))
            try:
                logits.append(runner.run_model(cache.tensor([token]*len(rows)), positions, False)[0].float())
            finally:
                reset_context()
        logits = torch.stack(logits)
    logp = logits.log_softmax(dim=-1)
    return logp, intermediates


def compare(left, right, continuation):
    tokens = torch.tensor(continuation, device=left.device)[:, None]
    lp = left.gather(-1, tokens).squeeze(1)
    rp = right.gather(-1, tokens).squeeze(1)
    top_left, top_right = left.topk(5), right.topk(5)
    first = (lp != rp).nonzero().flatten().tolist()
    kl = F.kl_div(right.double(), left.double(), reduction='batchmean', log_target=True).item()
    return dict(equal=torch.equal(left, right), first_changed_token=first[0] if first else None,
                forced_logprob_delta=(lp-rp).abs().max().item(), kl=kl,
                argmax_equal=torch.equal(top_left.indices[:,0], top_right.indices[:,0]),
                top5_equal=torch.equal(top_left.indices, top_right.indices) and torch.equal(top_left.values, top_right.values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--invariant', action='store_true')
    p.add_argument('--eager', action='store_true')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--json', type=Path, required=True)
    golden = p.add_mutually_exclusive_group()
    golden.add_argument('--write-golden', type=Path)
    golden.add_argument('--golden', type=Path)
    args = p.parse_args()
    engine = LLM(args.model, gpu_memory_utilization=.55, max_num_seqs=args.batch, enforce_eager=args.eager, batch_invariant=args.invariant)
    tokenizer = engine.tokenizer
    prompt = tokenizer.encode('Write one sentence about the Pacific Ocean.')
    continuation = tokenizer.encode('The Pacific Ocean is the largest ocean in the world.', add_special_tokens=False)
    others = [tokenizer.encode('Count to five. ' * (i % 8 + 1)) for i in range(args.batch - 1)]
    outputs = {}
    hidden = {}
    for key, prompts, packed in [('single', [prompt], False), ('mixed', [prompt, *others], False), ('packed', [prompt], True)]:
        start = perf_counter()
        outputs[key], hidden[key] = replay(engine.model_runner, prompts, continuation, packed=packed)
        torch.cuda.synchronize()
        print(key, round(perf_counter()-start,3), flush=True)
    layers = {k: (hidden['single'][k].float()-hidden['mixed'][k].float()).abs().max().item() for k in hidden['single']}
    result = dict(batch=args.batch, eager=args.eager, continuation=continuation, layer_deltas=layers,
                  batch_comparison=compare(outputs['single'], outputs['mixed'], continuation),
                  decode_prefill_comparison=compare(outputs['single'], outputs['packed'], continuation))
    canonical = outputs['single'].contiguous().cpu().numpy()
    snapshot = dict(format=1, continuation=continuation, dtype=str(canonical.dtype), shape=list(canonical.shape),
                    sha256=hashlib.sha256(canonical.tobytes()).hexdigest())
    if args.invariant and not all(result[key]['equal'] for key in ('batch_comparison', 'decode_prefill_comparison')):
        raise SystemExit('batch invariant replay diverged')
    if args.write_golden:
        if not args.invariant:
            p.error('--write-golden requires --invariant')
        args.write_golden.write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
    if args.golden and json.loads(args.golden.read_text(encoding='utf-8')) != snapshot:
        raise SystemExit('exact logprob golden mismatch')
    args.json.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Measure nucleus sampling on fixed logits and verify batch-row independence."""
import argparse
import json
from statistics import median

import torch

from nanovllm.layers.fused_sample import sample_topk


def reference(logits, k, p):
    values, ids = logits.topk(k, sorted=True)
    weights = values.float().softmax(dim=-1)
    weights.masked_fill_(weights.cumsum(dim=-1) - weights >= p, 0.)
    return weights / weights.sum(dim=-1, keepdim=True), ids


def time_ms(fn, repeats=30):
    for _ in range(5):
        fn()
    pairs = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    return median(start.elapsed_time(end) for start, end in pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    count, vocab, k, p = 256, 151936, 4096, .9
    logits = torch.randn(count, vocab, device='cuda')
    seeds = torch.arange(count, device='cuda') + args.seed
    pos = torch.full_like(seeds, 42)
    row = 127
    legacy = lambda x: x.argmax(dim=-1) if x.shape[-1] == 1 else (x.softmax(dim=-1) / torch.empty_like(x).exponential_()).argmax(dim=-1)
    torch.manual_seed(args.seed)
    legacy_single = legacy(logits[row:row+1]).item()
    torch.manual_seed(args.seed)
    legacy_batch = legacy(logits)[row].item()
    expected, ids = reference(logits, k, p)
    tokens, logprobs = sample_topk(logits, seeds, pos, top_k=k, top_p=p)
    one = sample_topk(logits[row:row+1], seeds[row:row+1], pos[row:row+1], top_k=k, top_p=p)
    assert one[0].item() == tokens[row].item()
    torch.testing.assert_close(one[1], logprobs[row:row+1])
    perm = torch.randperm(count, device='cuda')
    shuffled = sample_topk(logits[perm], seeds[perm], pos[perm], top_k=k, top_p=p)
    torch.testing.assert_close(shuffled[0], tokens[perm])
    torch.testing.assert_close(shuffled[1], logprobs[perm])
    chosen = (expected * (ids == tokens[:, None])).sum(dim=-1)
    torch.testing.assert_close(logprobs, chosen.log(), atol=2e-5, rtol=1e-5)

    total = 100000
    small = torch.linspace(-2, 2, 16, device='cuda')[None, :].expand(total, -1).contiguous()
    draws, _ = sample_topk(small, torch.arange(total, device='cuda'), torch.zeros(total, device='cuda', dtype=torch.long), top_k=16, top_p=p)
    probabilities, order = reference(small[:1], 16, p)
    empirical = torch.bincount(draws, minlength=16).float()[order[0]] / total
    support = probabilities[0] > 0
    assert empirical[~support].sum() == 0
    kl = (empirical[support] * (empirical[support] / probabilities[0, support]).log()).sum().item()
    assert kl < 1e-3

    def torch_sample(width):
        probs, token_ids = reference(logits, width, p)
        idx = (probs / torch.empty_like(probs).exponential_()).argmax(dim=-1, keepdim=True)
        return token_ids.gather(-1, idx)

    print(json.dumps(dict(batch=count, vocab=vocab, top_k=k, kl=kl, legacy_single=legacy_single,
                          legacy_batch=legacy_batch, seeded_token=tokens[row].item(),
                          torch_full_top_p_ms=time_ms(lambda: torch_sample(vocab)),
                          torch_top_k_top_p_ms=time_ms(lambda: torch_sample(k)),
                          fused_top_k_top_p_ms=time_ms(lambda: sample_topk(logits, seeds, pos, top_k=k, top_p=p))), indent=2))


if __name__ == '__main__':
    main()

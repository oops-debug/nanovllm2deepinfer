import torch
import triton
import triton.language as tl


@triton.jit
def _sample(values, ids, seeds, positions, tokens, logprobs, width: tl.constexpr,
            block: tl.constexpr, temperature: tl.constexpr, top_p: tl.constexpr, tag: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, block)
    value = tl.load(values + row * width + i, i < width, other=-float('inf')).to(tl.float32)
    if temperature == 0.0:
        winner = tl.full((), 0, tl.int32)
        logprob = tl.full((), 0., tl.float32)
    else:
        weight = tl.exp((value - tl.max(value, 0)) / temperature)
        prefix = tl.cumsum(weight)
        weight = tl.where((i < width) & ((prefix - weight < tl.sum(weight, 0) * top_p) | (i == 0)), weight, 0.)
        total = tl.sum(weight, 0)
        seed = tl.load(seeds + row).to(tl.uint64)
        position = tl.load(positions + row).to(tl.uint64)
        # Mix absolute position and independent sampling domains into the key.
        key = seed + (position * 0x9E3779B97F4A7C15 + tag * 0xD1B54A32D192ED03).to(tl.uint64)
        key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9
        key = (key ^ (key >> 27)) * 0x94D049BB133111EB
        key = key ^ (key >> 31)
        u = tl.rand(key, 0)
        winner = tl.min(tl.where((tl.cumsum(weight) > u * total) & (i < width), i, width), 0)
        winner = tl.minimum(winner, tl.max(tl.where(weight > 0., i, 0), 0))
        logprob = tl.log(tl.sum(tl.where(i == winner, weight, 0.), 0) / total)
    token = tl.load(ids + row * width + winner)
    tl.store(tokens + row, token)
    tl.store(logprobs + row, logprob)


def sample_topk(logits, seeds, positions, *, top_k=4096, top_p=1.0, temperature=1.0, tag=0):
    """Sample each row using its request seed and absolute token position."""
    if logits.ndim != 2 or logits.shape[1] == 0 or not logits.is_cuda:
        raise ValueError('expected nonempty CUDA logits [batch, vocab]')
    batch, vocab = logits.shape
    if any(x.shape != (batch,) or x.device != logits.device or x.dtype != torch.int64 for x in (seeds, positions)):
        raise ValueError('expected one int64 seed and absolute position per row')
    if not 1 <= top_k <= 4096 or not 0 < top_p <= 1 or not temperature >= 0:
        raise ValueError('invalid sampling settings')
    values, ids = logits.topk(min(top_k, vocab), dim=-1, sorted=True)
    width = values.shape[1]
    tokens = torch.empty(batch, dtype=torch.int64, device=logits.device)
    logprobs = torch.empty(batch, dtype=torch.float32, device=logits.device)
    if batch:
        _sample[(batch,)](values, ids, seeds.contiguous(), positions.contiguous(), tokens, logprobs,
                          width, triton.next_power_of_2(width), temperature, top_p, tag)
    return tokens, logprobs

import torch
import triton
import triton.language as tl


@triton.jit
def _accepted_prefix(target, draft, proposals, target_to_draft, uniforms, lengths, accepted,
                     DEPTH: tl.constexpr, VOCAB: tl.constexpr, DRAFT_VOCAB: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    step = tl.arange(0, BLOCK)
    limit = tl.load(lengths + row)
    active = (step < DEPTH) & (step < limit)
    token = tl.load(proposals + row * DEPTH + step, active, other=0)
    draft_id = tl.load(target_to_draft + token, active, other=-1)
    target_p = tl.load(target + (row * (DEPTH + 1) + step) * VOCAB + token, active, other=0.)
    draft_p = tl.load(draft + (row * DEPTH + step) * DRAFT_VOCAB + draft_id,
                      active & (draft_id >= 0), other=0.)
    random = tl.load(uniforms + row * DEPTH + step, active, other=0.)
    reject = active & ((draft_p <= 0.) | (target_p <= 0.) | (random * draft_p > target_p))
    first = tl.min(tl.where(reject, step, DEPTH), axis=0)
    tl.store(accepted + row, tl.minimum(first, limit))


@triton.jit
def _sample_tiles(target, draft, target_to_draft, lengths, accepted, noise, candidate_scores, candidates,
                  seed, DEPTH: tl.constexpr, VOCAB: tl.constexpr, DRAFT_VOCAB: tl.constexpr,
                  TILES: tl.constexpr, BLOCK: tl.constexpr, EXTERNAL_NOISE: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    token = tile * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(lengths + row)
    step = tl.load(accepted + row)
    mapped = tl.load(target_to_draft + token, token < VOCAB, other=-1)
    p = tl.load(target + (row * (DEPTH + 1) + step) * VOCAB + token, token < VOCAB, other=0.)
    q = tl.load(draft + (row * DEPTH + step) * DRAFT_VOCAB + mapped,
                (token < VOCAB) & (mapped >= 0) & (step < limit), other=0.)
    if EXTERNAL_NOISE:
        exponential = tl.load(noise + row * VOCAB + token, token < VOCAB, other=1.)
    else:
        uniform = tl.rand(seed, row * VOCAB + token)
        exponential = -tl.log(tl.maximum(uniform, 1.17549435e-38))
    weight = tl.maximum(p - q, 0.)
    score = tl.where(token < VOCAB, weight / tl.maximum(exponential, 1.17549435e-38), -float('inf'))
    winner = tl.argmax(score, axis=0)
    tl.store(candidate_scores + row * TILES + tile, tl.max(score, axis=0))
    tl.store(candidates + row * TILES + tile, tile * BLOCK + winner)


@triton.jit
def _commit(proposals, accepted, candidate_scores, candidates, committed,
            DEPTH: tl.constexpr, TILES: tl.constexpr, TILE_BLOCK: tl.constexpr, STEP_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, TILE_BLOCK)
    scores = tl.load(candidate_scores + row * TILES + tile, tile < TILES, other=-float('inf'))
    winning_tile = tl.argmax(scores, axis=0)
    token = tl.load(candidates + row * TILES + winning_tile)
    step = tl.arange(0, STEP_BLOCK)
    prefix = tl.load(accepted + row)
    draft_token = tl.load(proposals + row * DEPTH + step, step < prefix, other=-1)
    output = tl.where(step == prefix, token, draft_token)
    tl.store(committed + row * (DEPTH + 1) + step, output, step <= DEPTH)


def verify_compact(target, draft, proposals, target_to_draft, uniforms, lengths, *, seed=0, noise=None):
    """Verify compact-vocabulary proposals without expanding draft probabilities to the full vocabulary."""
    batch, positions, vocab = target.shape
    depth = positions - 1
    if depth < 1 or depth > 32 or batch < 1 or draft.shape[:2] != (batch, depth):
        raise ValueError('expected a nonempty batch and 1–32 draft positions')
    if proposals.shape != (batch, depth) or uniforms.shape != (batch, depth):
        raise ValueError('invalid proposal or uniform shape')
    if target_to_draft.shape != (vocab,) or lengths.shape != (batch,):
        raise ValueError('invalid vocabulary map or lengths')
    inputs = (target, draft, proposals, target_to_draft, uniforms, lengths)
    if noise is not None:
        if noise.shape != (batch, vocab):
            raise ValueError('noise must contain one exponential draw per candidate token')
        inputs += (noise,)
    if not target.is_cuda or any(x.device != target.device or not x.is_contiguous() for x in inputs):
        raise ValueError('verification requires contiguous tensors on one CUDA device')

    options = dict(device=target.device)
    accepted = torch.empty(batch, dtype=torch.int32, **options)
    committed = torch.empty((batch, positions), dtype=torch.int64, **options)
    block = 1024
    tiles = triton.cdiv(vocab, block)
    scores = torch.empty((batch, tiles), dtype=torch.float32, **options)
    candidates = torch.empty((batch, tiles), dtype=torch.int32, **options)
    _accepted_prefix[(batch,)](target, draft, proposals, target_to_draft, uniforms, lengths, accepted,
                               depth, vocab, draft.shape[-1], triton.next_power_of_2(depth), num_warps=1)
    _sample_tiles[(batch, tiles)](target, draft, target_to_draft, lengths, accepted,
                                  target if noise is None else noise, scores, candidates, seed,
                                  depth, vocab, draft.shape[-1], tiles, block, noise is not None)
    _commit[(batch,)](proposals, accepted, scores, candidates, committed,
                      depth, tiles, triton.next_power_of_2(tiles), triton.next_power_of_2(positions))
    return committed, accepted

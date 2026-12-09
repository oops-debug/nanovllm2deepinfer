import torch


def verify_draft(target, draft, proposed, uniforms, *, generator=None, lengths=None, noise=None):
    """Sample a committed prefix using speculative rejection sampling.

    target: [batch, depth + 1, vocab], draft: [batch, depth, vocab].
    Both distributions are normalized in a common target vocabulary.
    proposed and uniforms describe the same draws from draft.
    Returns padded token IDs and the number of accepted draft tokens.
    """
    batch, positions, vocab = target.shape
    depth = positions - 1
    if draft.shape != (batch, depth, vocab) or proposed.shape != (batch, depth) or uniforms.shape != (batch, depth):
        raise ValueError('distributions, proposals and uniforms must have matching shapes')
    p = target.float()
    q = draft.float()
    if lengths is None:
        lengths = torch.full((batch,), depth, dtype=torch.long, device=target.device)
    elif lengths.shape != (batch,):
        raise ValueError('expected one draft length per request')

    row = torch.arange(batch, device=target.device)
    if depth:
        step = torch.arange(depth, device=target.device)
        # Comparing u*q <= p avoids division by a tiny proposal probability.
        # A zero-mass proposal can never have been drawn from q.
        proposal_p = p[:, :depth].gather(-1, proposed[..., None]).squeeze(-1)
        proposal_q = q.gather(-1, proposed[..., None]).squeeze(-1)
        rejected = (step < lengths[:, None]) & ((uniforms * proposal_q > proposal_p) | (proposal_q <= 0) | (proposal_p <= 0))
        first_rejection = torch.where(rejected, step, depth).amin(dim=1)
        accepted = torch.minimum(first_rejection, lengths)
        rejected_here = first_rejection < lengths
        proposal_at_reject = q[row, accepted.clamp_max(depth - 1)]
        bonus = p[row, accepted]
        corrected = (bonus - proposal_at_reject).clamp_min(0)
        weights = torch.where(rejected_here[:, None], corrected, bonus)
    else:
        accepted = lengths
        weights = p[:, 0]

    # An exponential race accepts unnormalized positive weights directly,
    # and avoids waiting for device validation of multinomial weights.
    if noise is None:
        noise = torch.empty_like(weights).exponential_(1.0, generator=generator)
    next_token = (weights / noise.clamp_min(torch.finfo(noise.dtype).tiny)).argmax(dim=1)
    committed = torch.full((batch, positions), -1, dtype=proposed.dtype, device=target.device)
    if depth:
        committed[:, :depth] = torch.where(step < accepted[:, None], proposed, -1)
    committed[row, accepted] = next_token
    return committed, accepted

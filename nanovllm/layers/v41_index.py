"""Reference sparse indexer with causal lengths and candidate block re-ranking."""
import torch


def mqa_scores(query, keys, weights):
    return (torch.einsum('qhd,qkd->qhk', query.float(), keys.float()).relu() * weights.float()[..., None]).sum(1)


def select_tokens(query, keys, weights, lengths, topk, candidate_blocks=None, block_size=8):
    if not len(keys):
        return torch.full((len(query), topk), -1, device=query.device, dtype=torch.long)
    if candidate_blocks is None:
        indices = torch.arange(len(keys), device=keys.device).expand(len(query), -1)
    else:
        rows = torch.arange(block_size, device=keys.device)
        indices = (candidate_blocks[..., None] * block_size + rows).flatten(1)
    valid = (indices >= 0) & (indices < lengths[:, None]) & (indices < len(keys))
    scores = mqa_scores(query, keys[indices.clamp(0, len(keys) - 1)], weights)
    # Resolve ties in logical token order, independently of candidate ordering.
    by_index = indices.argsort(dim=-1, stable=True)
    scores = scores.masked_fill(~valid, -torch.inf).gather(1, by_index)
    order = scores.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    selected = scores.gather(1, order)
    indices = indices.gather(1, by_index.gather(1, order)).masked_fill(selected == -torch.inf, -1)
    return torch.nn.functional.pad(indices, (0, topk - indices.size(1)), value=-1)


def select_blocks(scores, lengths, block_size, topk):
    positions = torch.arange(scores.size(1), device=scores.device)
    scores = scores.masked_fill(positions >= lengths[:, None], -torch.inf)
    padded = torch.nn.functional.pad(scores, (0, -scores.size(1) % block_size), value=-torch.inf)
    block_scores = padded.unflatten(-1, (-1, block_size)).amax(-1)
    selected, indices = block_scores.topk(min(topk, block_scores.size(1)), dim=-1)
    return torch.nn.functional.pad(indices.masked_fill(selected == -torch.inf, -1),
                                   (0, topk - indices.size(1)), value=-1)


def page_indices(indices, tables, rows_per_page):
    """Map request-relative compressed indices to physical rows."""
    page = tables.gather(1, indices.clamp_min(0) // rows_per_page).long()
    return (page * rows_per_page + indices % rows_per_page).masked_fill((indices < 0) | (page < 0), -1)

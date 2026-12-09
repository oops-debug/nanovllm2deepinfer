"""Single-card YoCo consumer suffix compaction."""
import torch


def consumer_rows(chunks, keep_tokens, device=None):
    if keep_tokens <= 0:
        raise ValueError('keep_tokens must be positive')
    rows = []
    offset = 0
    for start, length, total in chunks:
        if not 0 <= start < start + length <= total:
            raise ValueError('invalid query interval')
        # DeepInfer preserves one anchor row even when a chunk is fully clipped.
        clip = min(max(total - keep_tokens - start, 0), length - 1)
        rows.extend(range(offset + clip, offset + length))
        offset += length
    return torch.tensor(rows, dtype=torch.long, device=device)


def compact_boundary(hidden, residual, rows):
    return hidden.index_select(0, rows), residual.index_select(0, rows)

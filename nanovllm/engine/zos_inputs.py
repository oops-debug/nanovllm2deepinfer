import torch


def build_remap(previous_ids, current_ids):
    """Map each current request to its previous-batch row, or -1 for a fresh request."""
    positions = {seq_id: row for row, seq_id in enumerate(previous_ids)}
    return [positions.get(seq_id, -1) for seq_id in current_ids]


def gather_input_ids(fresh_tokens, previous_sampled, previous_predictions, remap, seqlens):
    """Build [last sampled, previous draft predictions, fresh] without CPU token sync."""
    if remap.ndim != 1 or seqlens.ndim != 1 or remap.shape != seqlens.shape:
        raise ValueError('remap and seqlens must be one-dimensional with matching shapes')
    batch, width = remap.numel(), int(seqlens.max().item())
    if fresh_tokens.shape != (batch,) or previous_sampled.ndim != 1:
        raise ValueError('invalid token buffer shape')
    if previous_predictions.ndim != 2 or previous_predictions.shape[0] != previous_sampled.shape[0]:
        raise ValueError('invalid prediction buffer shape')
    row = torch.arange(batch, device=remap.device)
    step = torch.arange(width, device=remap.device)
    old = remap.clamp_min(0).long()
    old_tokens = previous_sampled[old]
    old_predictions = previous_predictions[old]
    old_values = torch.cat((old_tokens[:, None], old_predictions), dim=1)
    fresh = fresh_tokens[:, None].expand(-1, width)
    values = torch.where(remap[:, None].ge(0), old_values[:, :width], fresh)
    return values.masked_fill(step[None, :].ge(seqlens[:, None]), 0)

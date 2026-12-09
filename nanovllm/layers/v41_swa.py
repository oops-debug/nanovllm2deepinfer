"""Bounded SWA storage and a BF16 reference attention backend."""
import torch


class SWARing:
    def __init__(self, storage, window, rollback):
        if window <= 0 or rollback < 0 or storage.size(1) != window + rollback:
            raise ValueError('invalid SWA storage geometry')
        self.storage = storage
        self.window = window

    def attend(self, state_id, start, query, kv, sink, scale):
        """Attend a contiguous chunk before committing its tail to the ring.

        The caller owns the cursor. After speculative rejection, pass the next
        accepted position as start. The rollback margin preserves its history.
        """
        ring = self.storage[state_id]
        length = kv.size(0)
        positions = torch.arange(start, start + length, device=kv.device)
        history = torch.arange(max(0, start - self.window + 1), start, device=kv.device)
        # Copy retained history before writes can wrap into those slots.
        keys = torch.cat((ring[history % len(ring)], kv), dim=0)
        first = max(0, start - self.window + 1)
        indices = positions[:, None] - torch.arange(self.window - 1, -1, -1, device=kv.device)
        valid = indices >= first
        values = keys[(indices - first).clamp_min(0)].float()
        scores = torch.einsum('thd,twd->thw', query.float(), values) * scale
        scores.masked_fill_(~valid[:, None], -torch.inf)
        logits = torch.cat((scores, sink.float().expand(length, -1)[..., None]), dim=-1)
        weights = logits.softmax(dim=-1)[..., :-1]
        result = torch.einsum('thw,twd->thd', weights, values).to(query.dtype)
        tail = min(length, len(ring))
        if tail:
            ring.index_copy_(0, positions[-tail:] % len(ring), kv[-tail:])
        return result

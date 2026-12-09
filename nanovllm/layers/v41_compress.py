"""C1/C2 compressor reference for contiguous chunks and bounded rollback."""
import torch
from torch import nn


class Compressor(nn.Module):
    def __init__(self, ratio):
        super().__init__()
        if ratio not in (1, 2):
            raise ValueError('expected C1 or C2')
        self.ratio = ratio

    def forward(self, projected, start, state=None):
        if self.ratio == 1:
            return projected
        if state is None or state.ndim != 3 or state.size(1) != 2 or state.dtype != torch.float32:
            raise ValueError('C2 requires an FP32 [ring, 2, width] state')
        if projected.dtype != torch.float32 or projected.size(-1) != 2 * state.size(-1):
            raise ValueError('C2 projects FP32 score and latent separately')
        width = state.size(-1)
        rows = projected.reshape(-1, 2, width)
        if start % 2:
            prefix = state[(start - 1) % len(state)].unsqueeze(0)
            rows = torch.cat((prefix, rows), dim=0)
        pairs = rows[:len(rows) // 2 * 2].reshape(-1, 2, 2, width)
        result = (pairs[:, :, 0].softmax(dim=1) * pairs[:, :, 1]).sum(dim=1).bfloat16()
        tail = min(len(projected), len(state))
        if tail:
            positions = torch.arange(start + len(projected) - tail, start + len(projected), device=projected.device)
            state.index_copy_(0, positions % len(state), projected[-tail:].reshape(-1, 2, width))
        return result

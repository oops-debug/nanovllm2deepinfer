"""Single-GPU BF16 grouped expert GEMM for SM80 and newer."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F


@triton.jit
def grouped_nt(X, W, Y, Starts, Tiles, N: tl.constexpr, K: tl.constexpr,
               M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               EXPERTS: tl.constexpr, EXPERT_TILE: tl.constexpr):
    tile, col = tl.program_id(0), tl.program_id(1)
    if tile < tl.load(Tiles + EXPERTS):
        expert_ids = tl.arange(0, EXPERT_TILE)
        boundaries = tl.load(Tiles + expert_ids, expert_ids < EXPERTS, 2147483647)
        expert = tl.sum((boundaries <= tile).to(tl.int32), 0) - 1
        tile -= tl.load(Tiles + expert)
        lo, hi = tl.load(Starts + expert), tl.load(Starts + expert + 1)
        rows = lo + tile * M + tl.arange(0, M)
        cols = col * BN + tl.arange(0, BN)
        depth = tl.arange(0, BK)
        accum = tl.zeros((M, BN), tl.float32)
        for step in range(tl.cdiv(K, BK)):
            k = step * BK + depth
            a = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < hi) & (k[None, :] < K), 0)
            b = tl.load(W + (expert * N + cols[None, :]) * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), 0)
            accum = tl.dot(a, b, accum)
        tl.store(Y + rows[:, None] * N + cols[None, :], accum, (rows[:, None] < hi) & (cols[None, :] < N))


def expert_tiles(starts):
    blocks = (starts.diff() + 15) // 16
    return F.pad(blocks.cumsum(0, dtype=torch.int32), (1, 0))


def grouped_linear(x, w, starts, tiles):
    experts, out, width = w.shape
    y = torch.empty((x.size(0), out), device=x.device, dtype=x.dtype)
    # A partial tile can waste at most 15 rows per nonempty expert.
    max_tiles = (x.size(0) + 15 * min(x.size(0), experts)) // 16
    grouped_nt[(max_tiles, triton.cdiv(out, 64))](
        x, w, y, starts, tiles, out, width, 16, 64, 32, experts, triton.next_power_of_2(experts),
    )
    return y


class GroupedExperts(nn.Module):
    def __init__(self, experts):
        super().__init__()
        first = experts[0]
        width = first.gate_proj.in_features
        inter = first.gate_proj.out_features
        opts = dict(device=first.gate_proj.weight.device, dtype=first.gate_proj.weight.dtype)
        self.up = nn.Parameter(torch.empty(len(experts), inter * 2, width, **opts), requires_grad=False)
        self.down = nn.Parameter(torch.empty(len(experts), width, inter, **opts), requires_grad=False)
        with torch.no_grad():
            for i, expert in enumerate(experts):
                self.up[i, :inter].copy_(expert.gate_proj.weight)
                self.up[i, inter:].copy_(expert.up_proj.weight)
                self.down[i].copy_(expert.down_proj.weight)

    def forward(self, x, weights, indices):
        order = indices.flatten().argsort(stable=True)
        sorted_experts = indices.flatten()[order]
        # Search sorted routes for each expert's row interval.
        boundaries = torch.arange(self.up.size(0) + 1, device=x.device, dtype=indices.dtype)
        starts = torch.searchsorted(sorted_experts, boundaries, out_int32=True)
        tiles = expert_tiles(starts)
        packed = x[order // indices.size(1)]
        gate, up = grouped_linear(packed, self.up, starts, tiles).chunk(2, -1)
        expert_out = grouped_linear(F.silu(gate) * up, self.down, starts, tiles)
        routed = torch.empty_like(expert_out)
        routed[order] = expert_out
        return (routed.view(*indices.shape, x.size(-1)).float() * weights[..., None]).sum(1).to(x.dtype)

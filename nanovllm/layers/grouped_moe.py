"""Single-GPU BF16 grouped expert GEMM for SM80 and newer."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F


@triton.jit
def decode_e4m3(bits):
    # E4M3 finite values share the FP16 bit layout after shifting sign and magnitude.
    # The exponent bias difference is applied with the dequantization scale.
    wide = bits.to(tl.uint16)
    half_bits = ((wide & 128) << 8) | ((wide & 127) << 7)
    return half_bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.

@triton.jit
def grouped_nt(X, W, Y, Starts, Tiles, Scales, N: tl.constexpr, K: tl.constexpr,
               M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               EXPERTS: tl.constexpr, EXPERT_TILE: tl.constexpr, FP8: tl.constexpr):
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
            if FP8:
                tile_n = cols // 128
                tile_k = k // 128
                scale_index = (expert * tl.cdiv(N, 128) + tile_n[None, :]) * tl.cdiv(K, 128) + tile_k[:, None]
                scale = tl.load(Scales + scale_index, (cols[None, :] < N) & (k[:, None] < K), 0.)
                b = (decode_e4m3(b) * scale).to(a.dtype)
            accum = tl.dot(a, b, accum)
        tl.store(Y + rows[:, None] * N + cols[None, :], accum, (rows[:, None] < hi) & (cols[None, :] < N))


def expert_tiles(starts):
    blocks = (starts.diff() + 15) // 16
    return F.pad(blocks.cumsum(0, dtype=torch.int32), (1, 0))


def grouped_linear(x, w, starts, tiles, scales=None):
    experts, out, width = w.shape
    y = torch.empty((x.size(0), out), device=x.device, dtype=x.dtype)
    # A partial tile can waste at most 15 rows per nonempty expert.
    max_tiles = (x.size(0) + 15 * min(x.size(0), experts)) // 16
    grouped_nt[(max_tiles, triton.cdiv(out, 64))](
        x, w, y, starts, tiles, scales, out, width, 16, 64, 32, experts, triton.next_power_of_2(experts), scales is not None,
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

    def quantize(self):
        from nanovllm.layers.fp8 import quantize_weight

        for name in ('up', 'down'):
            original = getattr(self, name)
            values = torch.empty_like(original, dtype=torch.uint8)
            scale_list = []
            # Bound startup workspace to a single expert.
            for dst, matrix in zip(values, original, strict=True):
                q, scale = quantize_weight(matrix)
                dst.copy_(q)
                scale_list.append(scale)
            delattr(self, name)
            self.register_buffer(name, values)
            self.register_buffer(name + '_scales', torch.stack(scale_list))

    def forward(self, x, weights, indices):
        order = indices.flatten().argsort(stable=True)
        sorted_experts = indices.flatten()[order]
        # Search sorted routes for each expert's row interval.
        boundaries = torch.arange(self.up.size(0) + 1, device=x.device, dtype=indices.dtype)
        starts = torch.searchsorted(sorted_experts, boundaries, out_int32=True)
        tiles = expert_tiles(starts)
        packed = x[order // indices.size(1)]
        up_scales = getattr(self, 'up_scales', None)
        if up_scales is not None:
            from nanovllm.layers.fp8 import round_activation, swiglu_round_activation

            packed = round_activation(packed)
            gate_up = grouped_linear(packed, self.up, starts, tiles, up_scales)
            hidden = swiglu_round_activation(gate_up)
        else:
            gate, up = grouped_linear(packed, self.up, starts, tiles).chunk(2, -1)
            hidden = F.silu(gate) * up
        expert_out = grouped_linear(hidden, self.down, starts, tiles, getattr(self, 'down_scales', None))
        routed = torch.empty_like(expert_out)
        routed[order] = expert_out
        return (routed.view(*indices.shape, x.size(-1)).float() * weights[..., None]).sum(1).to(x.dtype)

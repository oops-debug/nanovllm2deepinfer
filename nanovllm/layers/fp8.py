"""E4M3 storage with FP32 scales and BF16 Tensor Core compute on Ampere."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch import nn
from torch.nn import functional as F

from nanovllm.layers.grouped_moe import expert_tiles, grouped_linear


@torch.no_grad()
def quantize_weight(w):
    """Scale one 128x128 block at a time. Preserve the original weight shape."""
    n, k = w.shape[-2:]
    pn, pk = (-n % 128), (-k % 128)
    blocks = F.pad(w, (0, pk, 0, pn)).float().unflatten(-2, (-1, 128)).unflatten(-1, (-1, 128))
    peak = blocks.abs().amax(dim=(-3, -1), keepdim=True)
    scale = torch.where(peak > 0, peak / 448, 1.)
    values = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    values = values.flatten(-2).flatten(-3, -2)[..., :n, :k].contiguous()
    return values, scale.squeeze(-1).squeeze(-2).contiguous()


def quantize_activation(x):
    blocks = F.pad(x, (0, -x.size(-1) % 128)).float().unflatten(-1, (-1, 128))
    peak = blocks.abs().amax(-1, keepdim=True)
    scale = torch.where(peak > 0, peak / 448, 1.)
    return (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


@triton.jit
def round_activation_kernel(X, Y, WIDTH: tl.constexpr, SWIGLU: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    idx = row * WIDTH + col
    if SWIGLU:
        gate = tl.load(X + row * (2 * WIDTH) + col, col < WIDTH, 0)
        up = tl.load(X + row * (2 * WIDTH) + WIDTH + col, col < WIDTH, 0)
        gate_fp32 = gate.to(tl.float32)
        silu = (gate_fp32 * tl.sigmoid(gate_fp32)).to(gate.dtype)
        x = (silu.to(tl.float32) * up.to(tl.float32)).to(gate.dtype).to(tl.float32)
    else:
        x = tl.load(X + idx, col < WIDTH, 0).to(tl.float32)
    peak = tl.max(tl.abs(x), 0)
    scale = tl.where(peak > 0, peak / 448., 1.)
    normalized = tl.div_rn(x, scale)
    # E4M3 has three fraction bits and a minimum subnormal spacing of 2^-9.
    exponent = ((tl.abs(normalized).to(tl.int32, bitcast=True) >> 23) & 255) - 127
    quantum = tl.exp2(tl.maximum(exponent - 3, -9).to(tl.float32))
    q = libdevice.rint(normalized / quantum) * quantum
    tl.store(Y + idx, q * scale, col < WIDTH)


def round_activation(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    width = x.size(-1)
    round_activation_kernel[(x.numel() // width, triton.cdiv(width, 128))](x, y, width, False)
    return y

def swiglu_round_activation(gate_up):
    rows, joined_width = gate_up.shape
    width = joined_width // 2
    y = gate_up.new_empty((rows, width))
    round_activation_kernel[(rows, triton.cdiv(width, 128))](gate_up, y, width, True)
    return y

class FP8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        values, scale = quantize_weight(linear.weight.unsqueeze(0))
        self.register_buffer('values', values)
        self.register_buffer('scales', scale)

    def forward(self, x):
        flat = round_activation(x.flatten(0, -2))
        starts = torch.tensor([0, flat.size(0)], device=x.device, dtype=torch.int32)
        return grouped_linear(flat, self.values, starts, expert_tiles(starts), self.scales).reshape(*x.shape[:-1], -1)
